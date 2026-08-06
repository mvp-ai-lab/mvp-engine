"""Base training engine pipeline and hook definitions."""

import logging
import math
import os
import platform
import secrets
import shutil
import socket
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from os import PathLike
from pathlib import Path
from typing import Any, ClassVar

import torch
from accelerate.utils import set_seed
from omegaconf import DictConfig, OmegaConf
from torch.distributed.fsdp import FSDPModule
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from mvp_engine.config.schema import BaseEngineConfig
from mvp_engine.distributed import ParallelMesh, ParallelPlan, grad_accumulation_scope
from mvp_engine.distributed.init import initialize_process_group
from mvp_engine.distributed.utils import (
    broadcast_from_main,
    get_local_rank,
    is_main_process,
)
from mvp_engine.engine.hooks import (
    EngineStage,
    HookManager,
    hook,
    wrap_engine_hook_stages,
)
from mvp_engine.kit.runtime import TraceHook
from mvp_engine.observability import MetricHub, Timer, init_logger, logger
from mvp_engine.observability.backend import FileBackend, TerminalBackend, WandbBackend
from mvp_engine.optim import clip_grad_norm_
from mvp_engine.utils.checkpointing.parallel_sl_util import (
    load_checkpoint,
    resolve_resume_path,
    save_checkpoint,
    write_latest_run_pointer,
)
from mvp_engine.utils.misc import calculate_model_size, get_device, get_git_info

from .loop import EngineLoop, MicrobatchContext

logging.captureWarnings(True)
logging.basicConfig(level=os.environ.get("LOGLEVEL", "ERROR").upper())


class Engine(ABC):
    """Abstract base class for training and evaluation workflows.

    Provides a structured pipeline for deep learning experiments with support for:
    - Distributed training (DDP)
    - Mixed precision (bf16, fp32)
    - Gradient accumulation
    - Gradient clipping
    - Checkpointing
    - Flexible logging backends

    Subclasses must implement:
        - prepare_model()
        - prepare_optimizer()
        - prepare_scheduler()
        - prepare_dataloader()
        - evaluate()

    Attributes:
        config: Validated Pydantic configuration for the experiment.
        train_loader: DataLoader for training data.
        evaluate_loader: DataLoader for evaluation data.
        model: Bound parallelized model.
        parallel_plan: Immutable plan paired with ``model`` by ``parallelize_model``.
        optimizer: Optimizer instance.
        scheduler: Learning rate scheduler.
        train_loop: Training progress and boundary state.
    """

    ConfigClass: ClassVar[type[BaseEngineConfig]] = BaseEngineConfig
    config: BaseEngineConfig

    parallel_mesh: ParallelMesh
    parallel_plan: ParallelPlan

    train_loader: DataLoader
    evaluate_loader: DataLoader

    model: torch.nn.Module | DistributedDataParallel | FSDPModule

    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler

    train_loop: EngineLoop

    timer: Timer  # timer for tracking per-batch time and ETA
    metrics: MetricHub

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Wrap direct overrides of inherited Engine Hook stages."""
        super().__init_subclass__(**kwargs)
        wrap_engine_hook_stages(cls)

    def __init__(self, config: DictConfig):
        """Parse config, init distributed state, resolve runtime config fields, seed, log."""
        self.hooks = HookManager(self)
        self.config = self.parse_config(config)
        self.prepare_hooks()
        self.prepare_parallel()
        self.resolve_config()
        self.metrics = MetricHub(device=self.device, auto_register=True)
        self.prepare_runtime_info()
        self.set_seed(self.config.seed, self.config.deterministic)
        self.prepare_logger()

    def prepare_hooks(self) -> None:
        """Register Hooks that do not require initialized runtime state."""
        if self.config.hooks.trace.enabled:
            self.hooks.register(TraceHook.from_config(self.config.hooks.trace), priority=-(2**31))

    def dispose(self) -> None:
        """Release resources owned by registered Hooks."""
        hook_manager = self.__dict__.get("hooks")
        if hook_manager is not None:
            hook_manager.dispose()

    def parse_config(self, config: DictConfig) -> BaseEngineConfig:
        """Convert an OmegaConf config into the validated Pydantic config model.

        Static only: type/field checks. Placeholder values such as ``-1`` for batching
        or ``loop.total_steps`` remain until later resolve stages.
        """
        d = OmegaConf.to_container(config, resolve=True)
        return self.ConfigClass.model_validate(d)

    def resolve_config(self) -> None:
        """Resolve runtime-dependent config fields after ``prepare_parallel``.

        Mutates ``self.config`` only. Does not build model/dataloader/dataset objects.
        Subclasses may override to append recipe-specific resolvers after ``super()``.
        """
        from mvp_engine.config.batching import resolve_batching_config

        resolve_batching_config(self.config, data_parallel_world_size=self.parallel_mesh.dp.world_size)

    @property
    def device(self) -> torch.device:
        """Return the torch device assigned to the current local rank."""
        return get_device(index=get_local_rank())

    @property
    def device_type(self) -> str:
        """Return device type string for torch.autocast."""
        device = self.device
        if device.type == "cuda":
            return "cuda"
        elif device.type == "npu":
            return "npu"
        return "cpu"

    @property
    def dtype(self) -> torch.dtype:
        """Return the forward/autocast dtype (BF16 or FP32 only)."""
        dtype_str = self.config.optim.mixed_precision
        if dtype_str == "fp32":
            return torch.float32
        if dtype_str == "bf16":
            return torch.bfloat16
        raise ValueError("Engine supports only optim.mixed_precision='bf16' or 'fp32'; FP16 is unsupported.")

    @property
    def total_steps(self) -> int:
        """Total number of optimization steps for the training run."""
        configured_total = self.config.loop.total_steps
        if self.loop_policy == "iter":
            if configured_total is not None and configured_total > 0:
                return int(configured_total)
            raise ValueError("`loop.total_steps` must be resolved before training starts.")

        try:
            microbatches_per_epoch = len(self.train_loader)
        except (AttributeError, TypeError):
            if configured_total is not None and configured_total > 0:
                return int(configured_total)
            raise ValueError("An epoch loop without total_steps requires a sized training dataloader.") from None

        total_epochs = int(self.config.loop.total_epochs)
        window_size = int(self.config.optim.gradient_accumulation_steps)
        return math.ceil(microbatches_per_epoch * total_epochs / window_size)

    @property
    def project_dir(self) -> Path:
        """Experiment root: ``{project.local_root}/{project.name}``."""
        return Path(self.config.project.local_root) / self.config.project.name

    @property
    def run_dir(self) -> Path:
        """Per-run output root (``runtime.output_dir``): logs, config, checkpoints."""
        return Path(self.config.runtime.output_dir)

    @property
    def run_id(self) -> str:
        """Unique identifier for this training run."""
        return self.config.runtime.run_id

    @property
    def loop_policy(self) -> str:
        """Training loop policy: 'iter' or 'epoch'."""
        return self.config.loop.policy

    def prepare_loop(self, workflow: str) -> EngineLoop:
        """Create an independent progress loop for a workflow."""
        if workflow == "train":
            config = self.config.loop
            return EngineLoop(
                policy=config.policy,
                total_steps=config.total_steps,
                total_epochs=config.total_epochs,
                window_size=self.config.optim.gradient_accumulation_steps,
            )
        return EngineLoop(
            policy="epoch",
            total_epochs=1,
            window_size=1,
        )

    @property
    def unwrapped_model(self) -> torch.nn.Module:
        """Return the underlying model, unwrapping DistributedDataParallel if needed."""
        if isinstance(self.model, DistributedDataParallel):
            return self.model.module
        return self.model

    def set_seed(self, seed: int, deterministic: bool = False) -> None:
        """Set random seed for reproducibility.

        Args:
            seed: Random seed value.
            deterministic: Whether to enable deterministic mode (slower but reproducible).
        """
        set_seed(seed, deterministic)

    @hook(EngineStage.PREPARE_PARALLEL)
    def prepare_parallel(self) -> None:
        """Initialize distributed training backend."""
        initialize_process_group()
        mesh_cfg = self.config.parallel.mesh.model_dump()
        self.parallel_mesh = ParallelMesh.initialize(self.device.type, mesh_cfg)

    @hook(EngineStage.PREPARE_RUNTIME_INFO)
    def prepare_runtime_info(self) -> None:
        """Inject runtime metadata and group outputs under the experiment root.

        Layout::

            {project.local_root}/
            └── {project.name}/                 # experiment id
                ├── {run_id}/                   # single launch
                │   ├── config_*, log_*
                │   └── checkpoints/
                └── latest                      # pointer file -> run_id
        """
        git_info = get_git_info()
        runtime = self.config.runtime
        runtime.git_info = f"<{git_info['branch']}> {git_info['commit_hash']}"
        runtime.world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        runtime.hostname = socket.gethostname()
        runtime.python_version = platform.python_version()
        runtime.torch_version = torch.__version__

        if not runtime.run_id:
            local_run_id = f"{time.strftime('%Y%m%d%H%M%S', time.localtime())}_{secrets.token_hex(2)}"
            runtime.run_id = broadcast_from_main(local_run_id)

        # project.name is the experiment id; run_id is one launch under it.
        runtime.output_dir = str(Path(self.config.project.local_root) / self.config.project.name / runtime.run_id)

    @hook(EngineStage.PREPARE_LOGGER)
    def prepare_logger(self) -> None:
        """Initialize logging backends based on configuration."""
        logger_backends = []
        if self.config.dev_mode:
            logger_backends = [TerminalBackend(id=self.config.runtime.run_id)]
        else:
            logger_backends = []
            config_backends = self.config.log.backends

            for backend in config_backends:
                if backend == "terminal":
                    logger_backends.append(TerminalBackend(id=self.config.runtime.run_id))
                elif backend == "file":
                    logger_backends.append(
                        FileBackend(
                            id=self.run_id,
                            path=Path(self.config.runtime.output_dir),
                        )
                    )
                elif backend == "wandb":
                    logger_backends.append(
                        WandbBackend(
                            id=self.run_id,
                            project=self.config.project.name,
                            path=Path(self.config.runtime.output_dir),
                        )
                    )
                else:
                    raise ValueError(f"Invalid log backend: {backend}")

        global logger
        logger = init_logger(
            logger_backends,
            interval=self.config.log.interval,
        )

    @hook(EngineStage.PREPARE_MODEL)
    @abstractmethod
    def prepare_model(self) -> tuple[torch.nn.Module, ParallelPlan]:
        """Build and return the bound ``parallelize_model`` pair ``(model, plan)``."""

    @hook(EngineStage.PREPARE_OPTIMIZER)
    @abstractmethod
    def prepare_optimizer(self) -> torch.optim.Optimizer:
        """Build and return the optimizer instance."""

    @hook(EngineStage.PREPARE_SCHEDULER)
    @abstractmethod
    def prepare_scheduler(self) -> torch.optim.lr_scheduler.LRScheduler:
        """Build and return the scheduler instance."""

    @hook(EngineStage.PREPARE_DATALOADER)
    @abstractmethod
    def prepare_dataloader(self, workflow: str = "train") -> DataLoader:
        """Build and return the dataloader instance for the given stage."""

    @hook(EngineStage.SAVE)
    def save(self, force: bool = False) -> None:
        """Save training checkpoint to disk.

        Args:
            force: If True, save regardless of save_interval.
        """
        save_interval = self.config.checkpoint.interval
        steps_completed = self.train_loop.state.steps_completed
        epochs_completed = self.train_loop.state.epochs_completed
        if (not force and (steps_completed % save_interval != 0)) or self.config.dev_mode:
            return
        if self.train_loop.state.micro_step:
            logger.warning("Skipping checkpoint because an accumulation window is still open.")
            return
        logger.info(f"Saving checkpoint for step {steps_completed}...")

        checkpoints_dir: Path = self.run_dir / "checkpoints"

        # Check if checkpoints directory exists
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        cur_checkpoint_dir = checkpoints_dir / (
            f"{self.loop_policy}_{epochs_completed if self.loop_policy == 'epoch' else steps_completed}"
        )
        checkpoint_exists = broadcast_from_main(cur_checkpoint_dir.exists() if is_main_process() else False)
        if checkpoint_exists:
            logger.info(f"Checkpoint {cur_checkpoint_dir} already exists; skipping duplicate save.")
            return

        staging_checkpoint_dir = checkpoints_dir / f".{cur_checkpoint_dir.name}.tmp"
        if is_main_process():
            shutil.rmtree(staging_checkpoint_dir, ignore_errors=True)
            staging_checkpoint_dir.mkdir(parents=True)
        torch.distributed.barrier()

        hook_state = self.hooks.state_dict()
        save_checkpoint(
            self.parallel_plan,
            staging_checkpoint_dir,
            self.model,
            self.optimizer,
            scheduler=self.scheduler,
            engine_state={
                "loops": {"train": self.train_loop.state_dict()},
            },
            data_state=self.data_state_dict(),
            hf_enable=self.config.checkpoint.hf_enable,
            hook_state=hook_state or None,
        )

        torch.distributed.barrier()
        if is_main_process():
            if cur_checkpoint_dir.exists():
                raise FileExistsError(f"Checkpoint already exists at {cur_checkpoint_dir}.")
            os.replace(staging_checkpoint_dir, cur_checkpoint_dir)

            prefix = f"{self.loop_policy}_"
            checkpoint_paths = sorted(
                (
                    path
                    for path in checkpoints_dir.iterdir()
                    if path.is_dir() and path.name.startswith(prefix) and path.name.removeprefix(prefix).isdigit()
                ),
                key=lambda path: int(path.name.removeprefix(prefix)),
            )
            for delete_path in checkpoint_paths[: -self.config.checkpoint.keep_n]:
                shutil.rmtree(delete_path)

            # Point experiment-level ``latest`` at this run after a successful publish.
            write_latest_run_pointer(self.project_dir, self.run_id)
        torch.distributed.barrier()

    @hook(EngineStage.LOAD)
    def load(
        self,
        ckpt_path: str | PathLike,
        restore_training_state: bool = True,
        restore_rng_state: bool = True,
    ) -> None:
        """Load training checkpoint from disk.

        Args:
            ckpt_path: Path to checkpoint directory, or ``"auto"`` to resolve
                the latest available checkpoint through the shared util.
            restore_training_state: Whether to restore optimizer, scheduler,
                and engine state in addition to model weights.
            restore_rng_state: Whether to restore RNG state when loading a
                training checkpoint.
        """
        if str(ckpt_path) == "auto":
            ckpt_path = resolve_resume_path(
                ckpt_path,
                project_dir=self.project_dir,
                loop_policy=self.loop_policy,
            )
            if ckpt_path is None:
                return
        action = "Loading checkpoint" if restore_training_state else "Initializing model from checkpoint"
        logger.info(f"{action} {ckpt_path}...")

        engine_state = load_checkpoint(
            self.parallel_plan,
            ckpt_path,
            self.model,
            self.optimizer if restore_training_state else None,
            self.scheduler if restore_training_state else None,
            restore_engine_state=restore_training_state,
            restore_rng_state=restore_rng_state,
            restore_data_state=restore_training_state,
            restore_hook_state=restore_training_state,
            hf_enable=self.config.checkpoint.hf_enable,
        )
        if engine_state is None:
            return

        self.train_loop.load_state_dict(engine_state["loops"]["train"])

        data_state = engine_state.get("_rank_data_state")
        if data_state is not None:
            self.load_data_state_dict(data_state)
        if "hooks" in engine_state:
            self.hooks.load_state_dict(engine_state["hooks"])

        if hasattr(self, "timer"):
            self.timer.set_progress(self.train_loop.state.steps_completed, self.total_steps)

    def data_state_dict(self) -> dict[str, Any] | None:
        """Return rank-local training dataloader state when supported."""
        state_dict = getattr(self.train_loader, "state_dict", None)
        if not callable(state_dict):
            return None
        return {"train": state_dict()}

    def load_data_state_dict(self, state: dict[str, Any]) -> None:
        """Restore rank-local training dataloader state when supported."""
        load_state_dict = getattr(self.train_loader, "load_state_dict", None)
        if callable(load_state_dict) and "train" in state:
            load_state_dict(state["train"])

    """
    Train workflow:
     |   1. before_train: Initialize components (model, optimizer, dataloaders)
     |   2. do_train: Execute training loop
     |       a. train_pre_step: Preprocess batch data
     |       b. train_exec_step: Forward pass, backward pass, and optimizer step
     |       c. train_post_step: Step-level logging and checkpointing
     v   3. after_train: Final checkpoint and evaluation
    """

    @hook(EngineStage.TRAIN)
    def train(self) -> None:
        """Execute complete training pipeline."""
        self.before_train()
        self.do_train()
        self.after_train()

    @hook(EngineStage.BEFORE_TRAIN)
    def before_train(self) -> None:
        """Initialize all components before training starts."""
        logger.log_config(self.config.model_dump())

        logger.info("Building DataLoader...")
        self.train_loader = self.prepare_dataloader("train")
        self.evaluate_loader = self.prepare_dataloader("evaluate")
        self.train_loop = self.prepare_loop("train")

        logger.info("Building Model...")
        self.model, self.parallel_plan = self.prepare_model()
        model_size, trainable_size = calculate_model_size(self.model)
        logger.info(f" - Model size: {model_size / 1e9:.4f} B")
        logger.info(f" - Trainable model size: {trainable_size / 1e9:.4f} B")

        logger.info("Building Optimizer...")
        self.optimizer = self.prepare_optimizer()

        logger.info("Building Scheduler...")
        self.scheduler = self.prepare_scheduler()

        if self.config.resume is not None:
            self.load(
                self.config.resume,
                restore_training_state=True,
                restore_rng_state=True,
            )

        logger.info("Initializing Timer...")
        self.timer = Timer(
            total_progress=self.total_steps,
            window_size=self.config.log.timer_window_size,
        )

    @hook(EngineStage.DO_TRAIN)
    def do_train(self) -> None:
        """Execute the main training loop based on loop_policy."""
        logger.info(
            "Start training: "
            + (
                f"{self.model.module.__class__.__name__} / "
                if hasattr(self.model, "module")
                else f"{self.model.__class__.__name__} / "
            )
            + (
                f"{self.optimizer.__class__.__name__} / "
                if hasattr(self, "optimizer") and self.optimizer is not None
                else ""
            )
            + (
                f"{self.scheduler.__class__.__name__}"
                if hasattr(self, "scheduler") and self.scheduler is not None
                else ""
            )
            + "..."
        )

        self.model.train()
        self.timer.start()
        self.timer.set_progress(self.train_loop.state.steps_completed)

        while not self.train_loop.should_stop:
            microbatches_before = self.train_loop.state.microbatches_completed
            train_loader_iter = iter(self.train_loader)
            while not self.train_loop.should_stop:
                with self.timer.scope("data_time"):
                    try:
                        data = self.data_step(train_loader_iter)
                    except StopIteration:
                        if self.train_loop.state.microbatches_completed == microbatches_before:
                            raise ValueError("The training dataloader must yield at least one micro-batch.") from None
                        self.train_loop.complete_epoch()
                        logger.info(f"Starting epoch {self.train_loop.state.epochs_completed}...")
                        break

                with self.train_loop.microbatch() as ctx:
                    ctx.data = data
                    prepared = self.train_pre_step(ctx)
                    if prepared is not None and prepared is not ctx:
                        ctx.data = prepared

                    with self.timer.scope("exec_time"):
                        self.train_exec_step(ctx)

                    assert ctx.outputs is not None, "The forward step must populate ctx.outputs."

                if ctx.is_step_end:
                    self.timer.tick()
                    self.train_post_step(ctx)
                    self.save()

    @hook(EngineStage.DATA_STEP)
    def data_step(self, loader_iter: Iterator[Any]) -> Any:
        """Fetch one batch from the active dataloader iterator."""
        return next(loader_iter)

    @hook(EngineStage.TRAIN_PRE_STEP)
    def train_pre_step(self, ctx: MicrobatchContext) -> MicrobatchContext:
        """Preprocess the input data before training step."""

    @hook(EngineStage.TRAIN_EXEC_STEP)
    def train_exec_step(self, ctx: MicrobatchContext) -> None:
        """Run one micro-batch under plan-owned gradient communication, then maybe update."""
        with grad_accumulation_scope(
            self.model,
            self.parallel_plan,
            ctx.micro_step,
            window_size=ctx.window_size,
        ):
            self.forward_step(ctx)
            self.loss_step(ctx)
            self.backward_step(ctx)
        if ctx.is_step_end:
            self.optimizer_step(ctx)

    @hook(EngineStage.FORWARD_STEP)
    def forward_step(self, ctx: MicrobatchContext) -> None:
        """Run the model forward pass and store outputs in the step context."""
        with torch.autocast(
            device_type=self.device_type,
            dtype=self.dtype,
            enabled=self.dtype != torch.float32,
        ):
            outputs = self.model(ctx.data)
        ctx.outputs = outputs

    @hook(EngineStage.LOSS_STEP)
    def loss_step(self, ctx: MicrobatchContext) -> None:
        """Compute the micro-batch training objective and store it in ``ctx.loss``.

        The base path is the equal-weight mean over the accumulation window:
        ``ctx.loss = outputs["loss"] / window_size``. Subclasses with other
        objectives (e.g. token-normalized SUM loss) override this method and
        own any matching optimizer-step rescale.

        Args:
            ctx: Micro-batch context populated by ``forward_step``.

        Raises:
            AssertionError: If ``ctx.outputs`` is missing or has no ``"loss"``
                or ``"logs"`` key.
            ValueError: If the model loss is not a scalar tensor.
        """
        assert ctx.outputs is not None, "The forward step must populate ctx.outputs."
        assert "loss" in ctx.outputs, "The model output must contain 'loss' key."
        assert "logs" in ctx.outputs, "The model output must contain 'logs' key."

        loss = ctx.outputs["loss"]
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise ValueError("The mean loss path requires a scalar loss tensor.")

        ctx.loss = loss / ctx.window_size

    @hook(EngineStage.BACKWARD_STEP)
    def backward_step(self, ctx: MicrobatchContext) -> None:
        """Backpropagate the loss stored by ``loss_step``.

        DP, CP, and TP gradient communication are owned by
        ``grad_accumulation_scope``.

        Args:
            ctx: Micro-batch context whose ``loss`` was set by ``loss_step``.
        """
        assert ctx.loss is not None, "loss_step must set ctx.loss before backward."
        ctx.loss.backward()

    @hook(EngineStage.OPTIMIZER_STEP)
    def optimizer_step(self, ctx: MicrobatchContext) -> None:
        """Apply optimizer, scheduler, and zero-grad updates at window end.

        Runs optional gradient clipping, then ``optimizer.step``,
        ``scheduler.step``, and ``optimizer.zero_grad``. The mean loss path
        applies no deferred gradient scale.

        Args:
            ctx: Micro-batch context whose window just completed.
        """
        max_grad_norm = self.config.optim.clip_grad_norm
        if max_grad_norm is not None:
            clip_grad_norm_(self.model, max_grad_norm)

        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)

    @hook(EngineStage.TRAIN_POST_STEP)
    def train_post_step(self, ctx: MicrobatchContext) -> None:
        """Log optimizer-step metrics and save checkpoints."""
        other_logs = {
            "eta": self.timer.eta_string,
            "perf/data_time": self.timer.get_scope_time("data_time"),
            "perf/exec_time": self.timer.get_scope_time("exec_time"),
        }

        current_lrs = self.scheduler.get_last_lr()
        for i, lr in enumerate(current_lrs):
            other_logs[f"lr/group_{i}"] = lr

        self.record_metrics(
            {**ctx.outputs["logs"], **other_logs},
        )

    def record_metrics(self, values: dict[str, Any]) -> None:
        """Accumulate metrics and log the aggregated interval result."""
        for name, value in values.items():
            self.metrics.update(name, value)

        step = self.train_loop.state.steps_completed
        if not logger.should_log(step):
            return

        logger.log_metrics(
            self.metrics.aggregate(reset=True),
            step=step,
            total_steps=self.total_steps,
        )

    @hook(EngineStage.AFTER_TRAIN)
    def after_train(self) -> None:
        """Finalize training with checkpoint save, evaluation, and cleanup."""
        self.save(force=True and not self.config.dev_mode)
        logger.info("Training finished!")
        logger.destroy()

    """
    Evaluate workflow:
     |   1. before_evaluate
     |   2. do_evaluate
     v   3. after_evaluate
    """

    @hook(EngineStage.EVALUATE)
    @torch.no_grad()
    def evaluate(self):
        """Evaluate the model on the evaluation dataset."""
        raise NotImplementedError("The evaluate method must be implemented in subclasses.")
