"""Training engine for the kingllm text-only recipe."""

from __future__ import annotations

from functools import partial
from os import PathLike
from typing import Any

import torch

from mvp_engine.distributed import ParallelPlan, parallelize_model
from mvp_engine.distributed.utils import broadcast_from_main, is_main_process
from mvp_engine.engine import (
    ENGINE_REGISTRY,
    EngineStage,
    LLMEngine,
    MicrobatchContext,
    hook,
)
from mvp_engine.kit import (
    LLMDistributionSpec,
    LLMModelKit,
    LLMStepEstimationKit,
    MFUHook,
)
from mvp_engine.kit.llm import (
    ModelInputs,
    TokenMixHook,
    prepare_packed_text_model_inputs,
)
from mvp_engine.kit.loss import patch_chunked_token_loss
from mvp_engine.kit.runtime import (
    AcceleratorMemoryHook,
    PeriodicMemoryCleanupHook,
    StepEarlyStopHook,
)
from mvp_engine.observability import MetricHub, logger
from mvp_engine.utils.storage import StorageSyncHook

from .._temp.checkpoint_manager import CheckpointManager, LoadScope
from ..configs.schema import KingllmConfig
from ..kit import (
    KingllmDataKit,
    build_kingllm_data_spec,
    build_kingllm_eval_balance_group,
)
from ..model import (
    KingllmParallelPlanProvider,
    calculate_kingllm_batch_flops,
    patch_kingllm_model_flops,
)
from ..utils import evaluation_mode, write_evaluation_result
from .evaluation_schedule import KingllmEvaluationScheduleHook


@ENGINE_REGISTRY.register()
class KingllmEngine(LLMEngine):
    """Recipe-local engine for kingllm text-only stages."""

    ConfigClass = KingllmConfig
    config: KingllmConfig

    tokenizer: Any

    data_kit: KingllmDataKit
    model_kit: LLMModelKit
    step_estimation_kit: LLMStepEstimationKit

    # -------------------------------------------------------------------------
    # Engine setup and hooks
    # -------------------------------------------------------------------------

    def __init__(self, config):
        """Initialize recipe-local distributed state and reusable kits."""
        super().__init__(config)
        self.data_kit = KingllmDataKit()
        self.model_kit = LLMModelKit()
        self.step_estimation_kit = LLMStepEstimationKit()
        # TEMP(checkpoint-manager): replace this recipe-local manager when the
        # shared checkpoint-manager refactor lands.
        self.checkpoint_manager = CheckpointManager(self)
        self.hooks.register(self.checkpoint_manager.iterator_hook)

    @hook(EngineStage.SAVE)
    def save(self, force: bool = False) -> None:
        """Delegate checkpoint publication to the temporary manager."""
        self.checkpoint_manager.save(force=force)

    @hook(EngineStage.LOAD)
    def load(
        self,
        ckpt_path: str | PathLike,
        restore_training_state: bool = True,
        restore_rng_state: bool = True,
    ) -> None:
        """Delegate scoped checkpoint restoration to the temporary manager."""
        if str(ckpt_path) == "auto":
            ckpt_path = self.checkpoint_manager.resolve_resume_path()
            if ckpt_path is None:
                return
        scope = LoadScope.full() if restore_training_state else LoadScope.model_only()
        if not restore_rng_state:
            scope = scope.without_rng()
        self.checkpoint_manager.load(ckpt_path, scope=scope)

    def dispose(self) -> None:
        """Drain pending checkpoint work before disposing registered Hooks."""
        try:
            manager = getattr(self, "checkpoint_manager", None)
            if manager is not None:
                manager.dispose()
        finally:
            super().dispose()

    def prepare_hooks(self) -> None:
        """Register shared LLM, storage synchronization, and runtime control hooks."""
        super().prepare_hooks()

        self.hooks.register(TokenMixHook(tuple(source.name for source in self.config.data.sources)))

        if self.config.evaluation.enabled:
            self.hooks.register(KingllmEvaluationScheduleHook.from_config(self.config.evaluation))

        config = self.config.hooks

        if config.storage_sync.enabled:
            self.hooks.register(StorageSyncHook.from_config(config.storage_sync))
        if config.mfu.enabled:
            self.hooks.register(
                MFUHook.from_config(
                    config.mfu,
                    device=self.device,
                    model_flops_provider=partial(
                        calculate_kingllm_batch_flops,
                        freeze_llm=bool(self.config.model.freeze_llm),
                    ),
                )
            )
        if config.memory.enabled:
            self.hooks.register(AcceleratorMemoryHook.from_config(config.memory))
        if config.gc.enabled:
            self.hooks.register(PeriodicMemoryCleanupHook.from_config(config.gc))
        if config.early_stop.stop_steps is not None:
            self.hooks.register(StepEarlyStopHook.from_config(config.early_stop))

    # -------------------------------------------------------------------------
    # Data pipeline construction
    # -------------------------------------------------------------------------

    def prepare_dataloader(self, workflow: str = "train"):
        """Build packed KingLLM dataloaders for training or evaluation.

        Args:
            workflow: Workflow name passed by the shared engine.

        Returns:
            One training loader, a mapping of named evaluation loaders, or
            ``None`` for unsupported workflows.
        """
        if workflow not in {"train", "evaluate"}:
            logger.warning(f"kingllm pretrain engine does not support workflow '{workflow}'.")
            return

        if not hasattr(self, "tokenizer"):
            self.tokenizer = self.data_kit.build_tokenizer(self.config.model.pretrained_model_name_or_path)
        distribution = self.data_kit.build_distribution_spec(parallel_mesh=self.parallel_mesh)
        if workflow == "evaluate":
            return self._prepare_evaluation_dataloaders(distribution)
        return self._prepare_training_dataloaders(distribution)

    def _prepare_training_dataloaders(self, distribution: LLMDistributionSpec) -> Any:
        """Build the training loader and resolve optional step estimation."""
        data_spec = build_kingllm_data_spec(
            self.config.data,
            tokenizer=self.tokenizer,
            distribution=distribution,
            seed=int(self.config.seed),
        )

        # A finite packed pass determines the training horizon when requested.
        if self.config.loop.total_steps == -1:
            estimation_spec = build_kingllm_data_spec(
                self.config.data,
                tokenizer=self.tokenizer,
                distribution=distribution,
                seed=int(self.config.seed),
                resample=False,
                drop_last=False,
                post_mix_shuffle=False,
            )
            estimation_dataset = self.data_kit.build_dataset(estimation_spec, guard_mode="skip")
            estimate = self.step_estimation_kit.estimate_total_steps(
                estimation_dataset,
                batch_size=estimation_spec.loader.batch_size,
                gradient_accumulation_steps=int(self.config.optim.gradient_accumulation_steps),
                data_parallel_world_size=self.parallel_mesh.dp.world_size,
                data_parallel_group=self.parallel_mesh.dp.group,
                device=self.device,
            )
            self.config.loop.total_steps = estimate.total_steps

        dataset = self.data_kit.build_dataset(data_spec, guard_mode="skip")
        return self.data_kit.build_dataloader(dataset, data_spec, device=self.device)

    def _prepare_evaluation_dataloaders(self, distribution: LLMDistributionSpec) -> dict[str, Any]:
        """Build snapshot-backed loaders for configured named evaluation datasets."""
        if not self.config.evaluation.enabled:
            return {}

        balance_group = build_kingllm_eval_balance_group(self.parallel_mesh)
        loaders = {}
        for name, data_config in self.config.evaluation.datasets.items():
            data_spec = build_kingllm_data_spec(
                data_config,
                tokenizer=self.tokenizer,
                distribution=distribution,
                seed=int(self.config.seed),
                resample=False,
                drop_last=False,
                post_mix_shuffle=False,
            )
            dataset = self.data_kit.build_eval_dataset(data_spec)
            loaders[name] = self.data_kit.build_eval_dataloader(
                dataset,
                data_spec,
                device=self.device,
                balance_process_group=balance_group,
                balance_device_process_group=self.parallel_mesh.dp.group,
            )
        return loaders

    # -------------------------------------------------------------------------
    # Model construction and parallelization
    # -------------------------------------------------------------------------

    def prepare_model(self) -> tuple[torch.nn.Module, ParallelPlan]:
        """Build, patch, compile, and parallelize the recipe model.

        Returns:
            The distributed-ready kingllm text model and bound parallel plan.
        """
        model = self.model_kit.build_model(
            self.config.model.pretrained_model_name_or_path,
            load_pretrained_model=self.config.model.load_pretrained_model,
            random_init_seed=int(self.config.seed),
            torch_dtype=getattr(self.config.model, "torch_dtype", "auto"),
            attn_implementation=self.config.model.attn_implementation,
        ).to(self.device)
        logger.info(f"Model name: {model.__class__.__name__}")

        model = self.model_kit.apply_model_patches(model, [patch_kingllm_model_flops, patch_chunked_token_loss])
        model = self.model_kit.apply_freeze_policy(model, freeze_llm=self.config.model.freeze_llm)

        for parameter in model.parameters():
            if parameter.requires_grad and parameter.dtype != torch.float32:
                parameter.data = parameter.data.to(dtype=torch.float32)

        if self.config.model.gradient_checkpointing.enabled:
            model = self.model_kit.apply_gradient_checkpointing(
                model,
                use_reentrant=self.config.model.gradient_checkpointing.use_reentrant,
                mode="hf",
            )

        if self.config.model.compile.enabled:
            model = self.model_kit.apply_model_compile(
                model,
                backend=self.config.model.compile.backend,
                mode=self.config.model.compile.mode,
            )

        provider = KingllmParallelPlanProvider(
            sequence_parallel=self.config.parallel.tensor_parallel.sequence_parallel,
        )
        return parallelize_model(model, self.parallel_mesh, self.config.parallel.model_dump(), provider)

    # -------------------------------------------------------------------------
    # Evaluation execution
    # -------------------------------------------------------------------------

    def evaluate(self) -> dict[str, float | int]:
        """Execute the complete KingLLM evaluation workflow."""
        standalone = not hasattr(self, "train_loop")
        try:
            self.before_evaluate()
            metrics = self.do_evaluate()
            self.after_evaluate(metrics)
            return metrics
        finally:
            if standalone:
                logger.destroy()

    @hook("before_evaluate")
    def before_evaluate(self) -> None:
        """Prepare missing evaluation resources for standalone execution."""
        if not self.config.evaluation.enabled:
            return

        prepare_model = not hasattr(self, "model") or self.model is None
        resume_path = None
        if prepare_model:
            resume_path = self.checkpoint_manager.resolve_resume_path()
            if resume_path is None and not self.config.model.load_pretrained_model:
                raise ValueError(
                    "Standalone evaluation requires a resume checkpoint or `model.load_pretrained_model=true`."
                )

        if not hasattr(self, "evaluate_loader") or self.evaluate_loader is None:
            self.evaluate_loader = self.prepare_dataloader("evaluate")

        if prepare_model:
            logger.log_config(self.config.model_dump())
            logger.info("Building Model for evaluation...")
            self.model, self.parallel_plan = self.prepare_model()
            try:
                if resume_path is not None:
                    self.load(
                        resume_path,
                        restore_training_state=False,
                        restore_rng_state=False,
                    )
            except BaseException:
                self.model = None
                self.parallel_plan = None
                raise

    @hook("do_evaluate")
    def do_evaluate(self) -> dict[str, float | int]:
        """Evaluate every named loader and return token-normalized metrics."""
        if not self.config.evaluation.enabled:
            return {}
        loaders = getattr(self, "evaluate_loader", None)
        if not loaders:
            return {}
        if not isinstance(loaders, dict):
            raise TypeError("KingLLM evaluation loaders must be a name-to-loader mapping.")

        metrics: dict[str, float | int] = {}
        with evaluation_mode(self.model):
            for name, loader in loaders.items():
                logger.info(f"Evaluating {name!r}...")
                stats_group = self.token_loss_kit.stats_group
                evaluation_metrics = MetricHub(device=self.device)
                evaluation_metrics.register(
                    "loss",
                    accumulate="mean",
                    reduce="mean" if stats_group is not None else "none",
                    group=stats_group,
                )

                with self.hooks.suspend((EngineStage.FORWARD_STEP,)):
                    for batch in loader:
                        step = self.train_loop.state.steps_completed if hasattr(self, "train_loop") else 0
                        ctx = MicrobatchContext(
                            step_before=step,
                            target_step=step,
                            epoch=0,
                            micro_step=1,
                            window_size=1,
                            is_step_end=True,
                            data=batch,
                        )
                        prepared = self.evaluation_pre_step(ctx)
                        if prepared is not None and prepared is not ctx:
                            ctx.data = prepared
                        self.forward_step(ctx)

                        data: ModelInputs = ctx.data
                        metadata = data["metadata"]
                        is_dummy = bool(metadata.get("is_dummy_batch", False))
                        outputs = ctx.outputs
                        if not isinstance(outputs, dict) or "loss" not in outputs:
                            raise ValueError("KingLLM forward_step must provide evaluation loss.")
                        loss = outputs["loss"]
                        if (
                            not isinstance(loss, torch.Tensor)
                            or loss.ndim == 0
                            or not loss.is_floating_point()
                            or loss.is_complex()
                        ):
                            raise ValueError("KingLLM evaluation requires unreduced real per-token loss.")
                        if is_dummy:
                            continue

                        evaluation_metrics.update(
                            "loss",
                            loss.detach().to(dtype=torch.float32).sum(),
                            count=int(metadata["loss_token_count"]),
                        )

                aggregated = evaluation_metrics.aggregate()
                if "loss" not in aggregated:
                    raise ValueError(f"Evaluation dataset {name!r} contains no supervised tokens.")
                loss_value = float(aggregated["loss"])
                if not bool(torch.isfinite(torch.tensor(loss_value)).item()):
                    raise ValueError(f"Evaluation dataset {name!r} produced non-finite loss.")

                prefix = f"eval/{name}"
                metrics.update(
                    {
                        f"{prefix}/loss": loss_value,
                        f"{prefix}/perplexity": float(torch.exp(torch.tensor(loss_value, dtype=torch.float64)).item()),
                    }
                )
        return metrics

    def evaluation_pre_step(self, ctx: MicrobatchContext) -> MicrobatchContext:
        """Move and prepare one evaluation batch independently of training hooks."""
        batch = self.data_kit.to_device(ctx.data, self.device)
        ctx.data = prepare_packed_text_model_inputs(
            batch,
            attn_implementation=getattr(self.unwrapped_model.config, "_attn_implementation", None),
            mask_dtype=self.dtype if self.dtype.is_floating_point else torch.float32,
        )
        return ctx

    @hook("after_evaluate")
    def after_evaluate(self, metrics: dict[str, float | int]) -> None:
        """Publish one completed evaluation result."""
        has_train_loop = hasattr(self, "train_loop")
        if metrics:
            step = self.train_loop.state.steps_completed if has_train_loop else 0
            logger.log_metrics(
                metrics,
                step=step,
                total_steps=(self.total_steps if has_train_loop else None),
                force=True,
            )
            write_error = None
            if is_main_process():
                try:
                    write_evaluation_result(
                        self.run_dir / "evaluation" / f"step_{step:08d}" / "result.json",
                        run_id=self.run_id,
                        step=step,
                        metrics=metrics,
                        config=self.config.model_dump(mode="json"),
                    )
                except Exception as exc:  # noqa: BLE001
                    # Every rank must fail together if the single writer fails.
                    write_error = f"{type(exc).__name__}: {exc}"
            write_error = broadcast_from_main(write_error)
            if write_error is not None:
                raise RuntimeError(f"Failed to write evaluation result artifact: {write_error}")
