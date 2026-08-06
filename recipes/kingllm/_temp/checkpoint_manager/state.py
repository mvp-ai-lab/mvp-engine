"""Scoped distributed and rank-local checkpoint state helpers."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)

from mvp_engine.distributed import ParallelPlan


@dataclass(frozen=True, slots=True)
class LoadScope:
    """Select checkpoint sections restored by one load operation."""

    model: bool = True
    optimizer: bool = True
    scheduler: bool = True
    train: bool = True
    data: bool = True
    hooks: bool = True
    rng: bool = True

    @classmethod
    def full(cls) -> "LoadScope":
        """Restore a complete training checkpoint."""
        return cls()

    @classmethod
    def model_only(cls) -> "LoadScope":
        """Restore model weights without training state."""
        return cls(
            optimizer=False,
            scheduler=False,
            train=False,
            data=False,
            hooks=False,
            rng=False,
        )

    def without_rng(self) -> "LoadScope":
        """Return this scope with RNG restoration disabled."""
        return LoadScope(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            train=self.train,
            data=self.data,
            hooks=self.hooks,
            rng=False,
        )


def build_dcp_state(
    plan: ParallelPlan,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, Any]:
    """Build a DCP-compatible model and optional optimizer payload."""
    payload: dict[str, Any] = {"model": _model_state_dict(plan, model)}
    if optimizer is not None:
        payload["optimizer"] = _optimizer_state_dict(plan, model, optimizer)
    return payload


def build_dcp_load_target(
    plan: ParallelPlan,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scope: LoadScope,
) -> dict[str, Any]:
    """Build the current-layout target used by DCP resharding on load."""
    payload: dict[str, Any] = {}
    if scope.model:
        payload["model"] = _model_state_dict(plan, model, strict=False)
    if scope.optimizer and optimizer is not None:
        payload["optimizer"] = _optimizer_state_dict(
            plan,
            model,
            optimizer,
            strict=False,
        )
    return payload


def apply_dcp_state(
    plan: ParallelPlan,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    payload: dict[str, Any],
    scope: LoadScope,
) -> None:
    """Apply a loaded DCP payload to the current model and optimizer."""
    backend = plan.data_parallel_backend
    if scope.model and "model" in payload:
        if backend == "ddp":
            _ddp_model(model).load_state_dict(payload["model"])
        else:
            set_model_state_dict(
                model,
                payload["model"],
                options=StateDictOptions(strict=False),
            )
    if scope.optimizer and optimizer is not None and "optimizer" in payload:
        _fill_missing_optimizer_states(model, payload["optimizer"])
        set_optimizer_state_dict(
            model,
            optimizer,
            payload["optimizer"],
            options=StateDictOptions(
                full_state_dict=backend == "ddp",
                strict=False,
            ),
        )


def capture_rank_state(engine: Any, data_state: dict[str, Any] | None) -> dict[str, Any]:
    """Capture rank-local RNG, active data iterator, and Hook state."""
    accelerator_type, accelerator_rng_state = _get_accelerator_rng_state()
    return {
        "rng": {
            "torch": torch.get_rng_state(),
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "accelerator_type": accelerator_type,
            "accelerator": accelerator_rng_state,
        },
        "data": data_state,
        "hooks": engine.hooks.state_dict(),
    }


def restore_rank_state(
    engine: Any,
    rank_state: dict[str, Any],
    scope: LoadScope,
    *,
    resumed_loader: Any | None,
) -> None:
    """Restore selected rank-local checkpoint state."""
    if scope.data and resumed_loader is not None:
        engine.train_loader = resumed_loader
    if scope.hooks and "hooks" in rank_state:
        engine.hooks.load_state_dict(rank_state["hooks"])
    if scope.rng and "rng" in rank_state:
        rng = rank_state["rng"]
        torch.set_rng_state(rng["torch"])
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        _set_accelerator_rng_state(
            rng.get("accelerator_type"),
            rng.get("accelerator"),
        )


def full_hf_state_dict(plan: ParallelPlan, model: nn.Module) -> dict[str, torch.Tensor]:
    """Gather a CPU full state dict suitable for safetensors export."""
    if plan.data_parallel_backend == "ddp" and plan.mesh.tp.world_size == 1:
        state = _ddp_model(model).state_dict()
    else:
        state = get_model_state_dict(
            model,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
    normalized: dict[str, torch.Tensor] = {}
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"HF checkpoint only supports tensor state entries, got {type(value).__name__} for {name!r}."
            )
        normalized[name] = value.detach().cpu().contiguous().clone()
    return normalized


def state_schema(payload: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Return a JSON-serializable structural schema for DCP state."""
    return {section: _state_schema_entries(value) for section, value in sorted(payload.items())}


def _model_state_dict(
    plan: ParallelPlan,
    model: nn.Module,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    if plan.data_parallel_backend == "ddp":
        return _ddp_model(model).state_dict()
    return get_model_state_dict(
        model,
        options=StateDictOptions(
            full_state_dict=False,
            cpu_offload=True,
            strict=strict,
        ),
    )


def _optimizer_state_dict(
    plan: ParallelPlan,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    backend = plan.data_parallel_backend
    state = get_optimizer_state_dict(
        model,
        optimizer,
        options=StateDictOptions(
            full_state_dict=backend == "ddp",
            cpu_offload=True,
            strict=strict,
        ),
    )
    _fill_missing_optimizer_states(model, state)
    return state


def _ddp_model(model: nn.Module) -> nn.Module:
    previous = None
    while model is not previous:
        previous = model
        model = getattr(model, "module", model)
        model = getattr(model, "_orig_mod", model)
    return model


def _fill_missing_optimizer_states(
    model: nn.Module,
    optimizer_state: dict[str, Any],
) -> None:
    state = optimizer_state.get("state")
    if not isinstance(state, dict):
        return
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        aliases = {name, f"_orig_mod.{name}"}
        if name.startswith("_orig_mod."):
            aliases.add(name.removeprefix("_orig_mod."))
        if not any(alias in state for alias in aliases):
            state[name] = {}


def _state_schema_entries(value: Any) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    def visit(item: Any, path: str) -> None:
        if isinstance(item, torch.Tensor):
            entries.append(
                {
                    "path": path,
                    "kind": "tensor",
                    "shape": list(item.shape),
                    "dtype": str(item.dtype),
                }
            )
            return
        if isinstance(item, dict):
            entries.append({"path": path, "kind": "dict", "length": len(item)})
            for key in sorted(item, key=str):
                visit(item[key], f"{path}.{key}" if path else str(key))
            return
        if isinstance(item, (list, tuple)):
            entries.append(
                {
                    "path": path,
                    "kind": type(item).__name__,
                    "length": len(item),
                }
            )
            for index, child in enumerate(item):
                visit(child, f"{path}[{index}]")
            return
        entries.append(
            {
                "path": path,
                "kind": "scalar",
                "type": type(item).__name__,
            }
        )

    visit(value, "")
    return entries


def _get_accelerator_rng_state() -> tuple[str | None, torch.Tensor | None]:
    if torch.cuda.is_available():
        return "cuda", torch.cuda.get_rng_state()
    npu_module = getattr(torch, "npu", None)
    if npu_module is not None and hasattr(npu_module, "get_rng_state"):
        return "npu", npu_module.get_rng_state()
    return None, None


def _set_accelerator_rng_state(
    device_type: str | None,
    rng_state: torch.Tensor | None,
) -> None:
    if device_type is None or rng_state is None:
        return
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_rng_state(rng_state)
        return
    npu_module = getattr(torch, "npu", None)
    if device_type == "npu" and npu_module is not None:
        npu_module.set_rng_state(rng_state)


__all__ = [
    "LoadScope",
    "apply_dcp_state",
    "build_dcp_load_target",
    "build_dcp_state",
    "capture_rank_state",
    "full_hf_state_dict",
    "restore_rank_state",
    "state_schema",
]
