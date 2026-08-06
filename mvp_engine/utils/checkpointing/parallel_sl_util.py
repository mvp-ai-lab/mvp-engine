import gc
import os.path
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)

from mvp_engine.distributed.core.plan import ParallelPlan
from mvp_engine.distributed.utils import broadcast_from_main, get_rank, is_main_process
from mvp_engine.observability import simple_info
from mvp_engine.optim import GradientScaler

OPTIM_STATE_KEY = "state"
HF_MODEL_DIRNAME = "hf_model"
LATEST_RUN_POINTER = "latest"


def write_latest_run_pointer(project_dir: str | Path, run_id: str) -> None:
    """Atomically write ``{project_dir}/latest`` with a one-line relative ``run_id``.

    The pointer is a plain text file (not a symlink) so local FS and object
    stores can share the same protocol.
    """
    run_id = run_id.strip()
    if not run_id:
        raise ValueError("Cannot write empty run_id to the latest pointer.")
    root = Path(project_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / LATEST_RUN_POINTER
    tmp = root / f".{LATEST_RUN_POINTER}.tmp"
    tmp.write_text(f"{run_id}\n", encoding="utf-8")
    tmp.replace(target)


def resolve_auto_resume_checkpoint(project_dir: str | Path, loop_policy: str) -> Path | None:
    """Resolve ``resume: auto`` under an experiment directory.

    Reads ``{project_dir}/latest`` for the latest run id, then returns the
    highest ``{loop_policy}_N`` directory under that run's ``checkpoints/``.
    Returns ``None`` when the pointer or any matching checkpoint is missing.
    """
    root = Path(project_dir)
    latest_file = root / LATEST_RUN_POINTER
    if not latest_file.is_file():
        return None
    run_id = latest_file.read_text(encoding="utf-8").strip()
    if not run_id:
        return None
    checkpoints_dir = root / run_id / "checkpoints"
    if not checkpoints_dir.is_dir():
        return None
    prefix = f"{loop_policy}_"
    candidates: list[tuple[int, Path]] = []
    for path in checkpoints_dir.iterdir():
        if not path.is_dir() or not path.name.startswith(prefix):
            continue
        step_text = path.name.removeprefix(prefix)
        if step_text.isdigit():
            candidates.append((int(step_text), path))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def resolve_resume_path(
    resume: str | None,
    *,
    project_dir: str | Path,
    loop_policy: str,
) -> str | None:
    """Resolve ``config.resume`` to a concrete checkpoint path on all ranks.

    - ``None``: do not resume
    - ``\"auto\"``: follow ``{project_dir}/latest`` then the max-step checkpoint;
      missing pointer/ckpt returns ``None`` (start fresh)
    - any other string: use as an explicit checkpoint path
    """
    if resume is None:
        return None
    if resume != "auto":
        return str(resume)

    local_path = ""
    if is_main_process():
        checkpoint = resolve_auto_resume_checkpoint(project_dir, loop_policy)
        if checkpoint is None:
            simple_info(f"Resume auto found no checkpoint under {project_dir}; starting from scratch.")
        else:
            local_path = str(checkpoint)
            simple_info(f"Resume auto selected checkpoint {local_path}.")
    resolved = broadcast_from_main(local_path)
    return resolved or None


def _get_base_model(model: nn.Module) -> nn.Module:
    """Unwrap torch.compile optimized modules before checkpoint I/O."""
    return getattr(model, "_orig_mod", model)


def _get_checkpoint_process_group():
    if dist.is_available() and dist.is_initialized():
        return dist.group.WORLD
    return None


def _checkpoint_backend(plan: ParallelPlan) -> str:
    """Resolve checkpoint I/O from the complete applied parallel plan."""
    if not isinstance(plan, ParallelPlan):
        raise TypeError("Checkpoint I/O requires a concrete ParallelPlan.")
    plan.validate()
    if not plan.binding_id:
        raise ValueError("Checkpoint I/O requires an applied and bound ParallelPlan.")
    return plan.data_parallel_backend


def _get_accelerator_rng_state() -> tuple[str | None, torch.Tensor | None]:
    """Capture RNG state for the active accelerator when supported."""
    if torch.cuda.is_available():
        return "cuda", torch.cuda.get_rng_state()

    npu_module = getattr(torch, "npu", None)
    if npu_module is not None and hasattr(npu_module, "get_rng_state"):
        return "npu", npu_module.get_rng_state()

    return None, None


def _set_accelerator_rng_state(device_type: str | None, rng_state: torch.Tensor | None) -> None:
    """Restore RNG state for the accelerator encoded in the checkpoint."""
    if device_type is None or rng_state is None:
        return

    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_rng_state(rng_state)
        return

    npu_module = getattr(torch, "npu", None)
    if device_type == "npu" and npu_module is not None and hasattr(npu_module, "set_rng_state"):
        npu_module.set_rng_state(rng_state)


def _optimizer_state_contains_fqn(optim_state: dict[str, Any], fqn: str) -> bool:
    state = optim_state.get(OPTIM_STATE_KEY)
    if not isinstance(state, dict):
        return False
    if fqn in state:
        return True
    if fqn.startswith("_orig_mod.") and fqn[len("_orig_mod.") :] in state:
        return True
    if f"_orig_mod.{fqn}" in state:
        return True
    return False


def _fill_missing_optimizer_states(model: nn.Module, optim_state: dict[str, Any]) -> int:
    state = optim_state.get(OPTIM_STATE_KEY)
    if not isinstance(state, dict):
        return 0

    missing_count = 0
    for fqn, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _optimizer_state_contains_fqn(optim_state, fqn):
            continue

        state[fqn] = {}
        missing_count += 1

    return missing_count


def _get_hf_checkpoint_dir(checkpoint_dir: Path, prefix: str) -> Path:
    return checkpoint_dir / f"{prefix}{HF_MODEL_DIRNAME}"


def _get_hf_checkpoint_path(checkpoint_dir: Path, prefix: str) -> Path:
    return _get_hf_checkpoint_dir(checkpoint_dir, prefix) / "model.safetensors"


def _get_dcp_model_checkpoint_path(checkpoint_dir: Path, prefix: str) -> Path:
    if prefix == "":
        return checkpoint_dir / "model"
    return checkpoint_dir / f"{prefix}model"


def _get_dcp_optimizer_checkpoint_path(checkpoint_dir: Path, prefix: str) -> Path:
    if prefix == "":
        return checkpoint_dir / "optimizer"
    return checkpoint_dir / f"{prefix}optimizer"


def _has_dcp_checkpoint(checkpoint_path: Path) -> bool:
    return (checkpoint_path / ".metadata").exists()


def _has_traditional_model_checkpoint(backend: str, checkpoint_dir: Path, prefix: str) -> bool:
    if backend == "ddp":
        return (checkpoint_dir / f"{prefix}model.pt").exists()
    return _has_dcp_checkpoint(_get_dcp_model_checkpoint_path(checkpoint_dir, prefix))


def _normalize_hf_state_dict(state_dict: dict[str, Any]) -> dict[str, torch.Tensor]:
    normalized: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"HF checkpoint only supports tensor state entries, but `{key}` is {type(value).__name__}.")
        normalized[key] = value.detach().cpu().contiguous()
    return normalized


def _get_hf_model_state_dict(plan: ParallelPlan, model: nn.Module) -> dict[str, torch.Tensor]:
    backend = _checkpoint_backend(plan)
    if backend == "ddp":
        base_model = _get_base_model(model)
        if hasattr(base_model, "module"):
            return _normalize_hf_state_dict(base_model.module.state_dict())

        simple_info("DDP backend detected but model is not wrapped!")
        return _normalize_hf_state_dict(base_model.state_dict())

    options = StateDictOptions(
        full_state_dict=True,
        cpu_offload=True,
    )
    return _normalize_hf_state_dict(get_model_state_dict(model, options=options))


def _save_hf_checkpoint(plan: ParallelPlan, checkpoint_dir: Path, model: nn.Module, prefix: str) -> None:
    state_dict = _get_hf_model_state_dict(plan, model)
    if not is_main_process():
        return

    hf_checkpoint_dir = _get_hf_checkpoint_dir(checkpoint_dir, prefix)
    hf_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_file(state_dict, str(hf_checkpoint_dir / "model.safetensors"))


def _load_hf_checkpoint(plan: ParallelPlan, checkpoint_dir: Path, model: nn.Module, prefix: str) -> None:
    checkpoint_path = _get_hf_checkpoint_path(checkpoint_dir, prefix)
    state_dict = load_file(str(checkpoint_path), device="cpu")
    backend = _checkpoint_backend(plan)

    if backend == "ddp":
        base_model = _get_base_model(model)
        if hasattr(base_model, "module"):
            base_model.module.load_state_dict(state_dict)
            return

        simple_info("DDP backend detected but model is not wrapped!")
        base_model.load_state_dict(state_dict)
        return

    options = StateDictOptions(
        full_state_dict=True,
        cpu_offload=True,
        strict=False,
    )
    set_model_state_dict(model, state_dict, options=options)


def _save_dcp_state_dict(checkpoint_path: Path, state_dict: dict[str, Any]) -> None:
    writer = dcp.FileSystemWriter(checkpoint_path)
    dcp.save(
        state_dict,
        checkpoint_id=str(checkpoint_path),
        process_group=_get_checkpoint_process_group(),
        storage_writer=writer,
    )


def _load_dcp_state_dict(checkpoint_path: Path, state_dict: dict[str, Any]) -> None:
    dcp.load(
        state_dict,
        checkpoint_id=str(checkpoint_path),
        process_group=_get_checkpoint_process_group(),
    )


def save_checkpoint(
    plan: ParallelPlan,
    cur_checkpoint_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler = None,
    scaler: GradientScaler = None,
    prefix: str = "",
    hf_enable: bool = False,
    engine_state: dict[str, Any] | None = None,
    data_state: dict[str, Any] | None = None,
    hook_state: list[dict[str, Any]] | None = None,
) -> None:
    """Save model, optimizer, and engine state for the bound parallel plan."""
    if prefix == "" and engine_state is None:
        raise ValueError("engine_state is required for a full checkpoint.")

    backend = _checkpoint_backend(plan)

    if prefix == "":
        accelerator_type, accelerator_rng_state = _get_accelerator_rng_state()
        rng_state = {
            "torch_rng_state": torch.get_rng_state(),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
        }
        if accelerator_type is not None and accelerator_rng_state is not None:
            rng_state["accelerator_type"] = accelerator_type
            rng_state["accelerator_rng_state"] = accelerator_rng_state
        rank = get_rank()
        engine_path = cur_checkpoint_dir / "engine"
        engine_path.mkdir(parents=True, exist_ok=True)

        dist.barrier()
        rank_state = {"rng": rng_state, "data": data_state}
        if hook_state is not None:
            rank_state["hooks"] = hook_state
        torch.save(rank_state, engine_path / f"rank_{rank}.pt")

    if backend == "ddp" and not is_main_process():
        return

    if backend == "ddp":
        base_model = _get_base_model(model)
        if hasattr(base_model, "module"):
            torch.save(
                base_model.module.state_dict(),
                cur_checkpoint_dir / f"{prefix}model.pt",
            )
        else:
            simple_info("DDP backend detected but model is not wrapped!")
            torch.save(
                base_model.state_dict(),
                cur_checkpoint_dir / f"{prefix}model.pt",
            )
        if optimizer is not None:
            torch.save(
                optimizer.state_dict(),
                cur_checkpoint_dir / f"{prefix}optimizer.pt",
            )
    else:
        options = StateDictOptions(
            full_state_dict=False,
            cpu_offload=True,
        )
        model_sd = get_model_state_dict(model, options=options)
        model_checkpoint_path = _get_dcp_model_checkpoint_path(cur_checkpoint_dir, prefix)
        _save_dcp_state_dict(model_checkpoint_path, {"model": model_sd})
        del model_sd
        gc.collect()

        if optimizer is not None:
            optim_sd = get_optimizer_state_dict(model, optimizer, options=options)
            missing_count = _fill_missing_optimizer_states(model, optim_sd)
            if missing_count > 0 and is_main_process():
                simple_info(f"Filled {missing_count} missing optimizer state entries before checkpoint save.")
            optimizer_checkpoint_path = _get_dcp_optimizer_checkpoint_path(cur_checkpoint_dir, prefix)
            _save_dcp_state_dict(optimizer_checkpoint_path, {"optimizer": optim_sd})
            del optim_sd
            gc.collect()

    if hf_enable:
        _save_hf_checkpoint(plan, cur_checkpoint_dir, model, prefix)

    if prefix != "":
        return

    if is_main_process():
        saved_engine_state = dict(engine_state)
        if scheduler is not None:
            saved_engine_state["scheduler"] = scheduler.state_dict()
        if scaler is not None:
            saved_engine_state["scaler"] = scaler.state_dict()
        torch.save(saved_engine_state, cur_checkpoint_dir / "engine.pt")


def load_checkpoint(
    plan: ParallelPlan,
    ckpt_path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler = None,
    scaler: GradientScaler = None,
    prefix: str = "",
    restore_engine_state: bool = True,
    restore_rng_state: bool = True,
    hf_enable: bool = False,
    restore_data_state: bool = True,
    restore_hook_state: bool = False,
) -> dict[str, Any] | None:
    """Load checkpoint from disk.

    Args:
        plan: Complete bound plan paired with the checkpointed model.
        ckpt_path: Path to checkpoint directory.
        model: Model to load state into.
        optimizer: (Optional) Optimizer to load state into.
        scheduler: (Optional) Learning rate scheduler to load state into.
        scaler: (Optional) Gradient scaler to load state into.
        prefix: (Optional) Prefix to load state into.
        restore_engine_state: Whether to restore workflow and training state.
        restore_rng_state: Whether to restore RNG state.
        restore_data_state: Whether to return rank-local data state.
        restore_hook_state: Whether to restore registered Hook state.

    Returns:
        The saved engine state.
    """
    backend = _checkpoint_backend(plan)
    checkpoint_dir = Path(ckpt_path)
    use_traditional_model_checkpoint = _has_traditional_model_checkpoint(backend, checkpoint_dir, prefix)
    hf_checkpoint_path = _get_hf_checkpoint_path(checkpoint_dir, prefix)
    loaded_from_hf = False

    if use_traditional_model_checkpoint:
        if backend == "ddp":
            base_model = _get_base_model(model)
            if hasattr(base_model, "module"):
                base_model.module.load_state_dict(torch.load(checkpoint_dir / f"{prefix}model.pt", map_location="cpu"))
            else:
                simple_info("DDP backend detected but model is not wrapped!")
                base_model.load_state_dict(torch.load(checkpoint_dir / f"{prefix}model.pt", map_location="cpu"))
            if optimizer is not None:
                optimizer.load_state_dict(torch.load(checkpoint_dir / f"{prefix}optimizer.pt", map_location="cpu"))
        else:
            options = StateDictOptions(full_state_dict=False, cpu_offload=True, strict=False)
            model_sd = get_model_state_dict(model, options=options)
            model_state_dict = {"model": model_sd}

            model_checkpoint_path = _get_dcp_model_checkpoint_path(checkpoint_dir, prefix)
            _load_dcp_state_dict(model_checkpoint_path, model_state_dict)

            set_model_state_dict(model, model_state_dict["model"])
            if optimizer is not None:
                optim_sd = get_optimizer_state_dict(model, optimizer, options=options)
                optimizer_state_dict = {"optimizer": optim_sd}
                optimizer_checkpoint_path = _get_dcp_optimizer_checkpoint_path(checkpoint_dir, prefix)
                _load_dcp_state_dict(optimizer_checkpoint_path, optimizer_state_dict)
                missing_count = _fill_missing_optimizer_states(model, optimizer_state_dict["optimizer"])
                if missing_count > 0 and is_main_process():
                    simple_info(f"Filled {missing_count} missing optimizer state entries before checkpoint load.")
                set_optimizer_state_dict(model, optimizer, optimizer_state_dict["optimizer"])
    elif hf_enable and hf_checkpoint_path.exists():
        _load_hf_checkpoint(plan, checkpoint_dir, model, prefix)
        loaded_from_hf = True
    elif backend == "ddp":
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_dir / f'{prefix}model.pt'} or {hf_checkpoint_path}."
        )
    else:
        raise FileNotFoundError(
            "Checkpoint metadata not found at "
            f"{_get_dcp_model_checkpoint_path(checkpoint_dir, prefix) / '.metadata'} "
            f"or {hf_checkpoint_path}."
        )

    if prefix != "":
        return None

    if loaded_from_hf:
        return None

    if not restore_engine_state:
        return None

    # Load scheduler and scaler if available in checkpoint
    engine_state = torch.load(checkpoint_dir / "engine.pt", map_location="cpu")

    if scheduler is not None and "scheduler" in engine_state:
        scheduler.load_state_dict(engine_state["scheduler"])
    if scaler is not None and "scaler" in engine_state:
        scaler.load_state_dict(engine_state["scaler"])

    rank_state = None
    rank = get_rank()
    rank_state_path = checkpoint_dir / "engine" / f"rank_{rank}.pt"
    if (restore_rng_state or restore_data_state or restore_hook_state) and os.path.exists(rank_state_path):
        rank_state = torch.load(
            rank_state_path,
            map_location="cpu",
            weights_only=False,
        )

        # Restore RNG states if available in checkpoint
        if restore_rng_state:
            rng_state = rank_state.get("rng", {})
            if "torch_rng_state" in rng_state:
                torch.set_rng_state(rng_state["torch_rng_state"])
            accelerator_type = rng_state.get("accelerator_type")
            accelerator_rng_state = rng_state.get("accelerator_rng_state")
            if accelerator_type is None and "cuda_rng_state" in rng_state:
                # Backward compatibility for older CUDA checkpoints.
                accelerator_type = "cuda"
                accelerator_rng_state = rng_state["cuda_rng_state"]
            _set_accelerator_rng_state(accelerator_type, accelerator_rng_state)
            if "python_rng_state" in rng_state:
                random.setstate(rng_state["python_rng_state"])
            if "numpy_rng_state" in rng_state:
                np.random.set_state(rng_state["numpy_rng_state"])

    if restore_data_state and isinstance(rank_state, dict) and rank_state.get("data") is not None:
        engine_state["_rank_data_state"] = rank_state["data"]
    if restore_hook_state and isinstance(rank_state, dict) and rank_state.get("hooks") is not None:
        engine_state["hooks"] = rank_state["hooks"]
    return engine_state
