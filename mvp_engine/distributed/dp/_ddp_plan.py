"""DDP configuration, plans, builder, and static validation."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn as nn

from ..core.rules import freeze_additional_args
from .dtype import resolve_reduce_dtype

if TYPE_CHECKING:
    from ..core.provider import ParallelPlanProvider
    from ..core.rules import ModuleRule, ModuleRuleSpec

GradientReduction = Literal["sum", "mean"]
GradientReductionInterval = Literal["auto", "window"] | int

_CONFIG_KEYS = {
    "gradient_reduction",
    "reduce_dtype",
    "gradient_reduction_interval",
    "prefetch",
    "ddp_backend_args",
    "fsdp_backend_args",
    "additional_args",
}


def validate_gradient_reduction(reduction: GradientReduction, interval: GradientReductionInterval) -> None:
    """Validate data-parallel reduction semantics."""
    if reduction not in ("sum", "mean"):
        raise ValueError(f"Unsupported gradient_reduction {reduction!r}.")
    invalid = isinstance(interval, bool) or not isinstance(interval, int) or interval < 1
    if interval not in ("auto", "window") and invalid:
        raise ValueError("gradient_reduction_interval must be 'auto', 'window', or a positive integer.")


def _validate_ddp_backend(plan: Any) -> None:
    """Validate installed DDP capability without constructing or mutating a model."""
    from torch.nn.parallel import DistributedDataParallel

    parameters = inspect.signature(DistributedDataParallel).parameters
    unsupported = set(plan.backend_args).difference(parameters)
    if unsupported:
        raise ValueError(f"Unsupported DDP backend_args: {sorted(unsupported)}.")
    if any(isinstance(value, Mapping) for value in plan.backend_args.values()):
        raise ValueError("DDP backend_args do not support nested policy mappings.")
    if plan.gradient_reduction == "mean":
        if "mixed_precision" not in parameters:
            raise RuntimeError("Installed DDP cannot provide native mean reduction.")
        from torch.nn.parallel.distributed import _MixedPrecision

        _MixedPrecision(reduce_dtype=plan.reduce_dtype)
    elif not hasattr(DistributedDataParallel, "register_comm_hook"):
        raise RuntimeError("Installed DDP cannot register the runtime-owned SUM hook.")


@dataclass(frozen=True, slots=True)
class DataParallelConfig:
    """Backend-independent DP input normalized into a DDP component plan."""

    gradient_reduction: GradientReduction
    reduce_dtype: torch.dtype = torch.float32
    gradient_reduction_interval: GradientReductionInterval = "auto"
    prefetch: bool = False

    def __post_init__(self) -> None:
        validate_gradient_reduction(self.gradient_reduction, self.gradient_reduction_interval)
        if not isinstance(self.prefetch, bool):
            raise TypeError("data_parallel.prefetch must be bool.")
        object.__setattr__(self, "reduce_dtype", resolve_reduce_dtype(self.reduce_dtype))

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "DataParallelConfig":
        """Parse explicit DDP configuration intent before plan binding."""
        if "gradient_reduction" not in config:
            raise ValueError("data_parallel.gradient_reduction must be explicitly set to 'sum' or 'mean'.")
        return cls(
            config["gradient_reduction"],
            config.get("reduce_dtype", torch.float32),
            config.get("gradient_reduction_interval", "auto"),
            config.get("prefetch", False),
        )


@dataclass(frozen=True, slots=True)
class DDPPlanSpec:
    """Unbound DDP rule intent."""

    rules: tuple["ModuleRuleSpec[Any]", ...] = ()

    def __post_init__(self) -> None:
        from ..core.rules import ModuleRuleSpec

        rules = tuple(self.rules)
        if any(not isinstance(rule, ModuleRuleSpec) for rule in rules):
            raise TypeError("DDPPlanSpec.rules must contain only ModuleRuleSpec instances.")
        if rules:
            raise ValueError("DDPPlanSpec.rules must be empty.")
        object.__setattr__(self, "rules", rules)


@dataclass(frozen=True, slots=True)
class DDPArgs:
    """Resolved DDP semantics."""

    gradient_reduction: GradientReduction
    reduce_dtype: torch.dtype = torch.float32
    gradient_reduction_interval: GradientReductionInterval = "auto"

    def __post_init__(self) -> None:
        validate_gradient_reduction(self.gradient_reduction, self.gradient_reduction_interval)
        object.__setattr__(self, "reduce_dtype", resolve_reduce_dtype(self.reduce_dtype))


@dataclass(frozen=True, slots=True)
class DDPPlan:
    """Resolved DDP component.

    ``backend_args`` holds PyTorch ``DistributedDataParallel`` kwargs (keys must
    match the PyTorch API). ``additional_args`` is an opaque provider-facing
    mapping that is never forwarded to the PyTorch runtime.
    """

    parallel_args: DDPArgs
    rules: tuple["ModuleRule[Any]", ...] = ()
    backend_args: Mapping[str, Any] = field(default_factory=dict)
    additional_args: Mapping[str, Any] = field(default_factory=dict)
    backend: Literal["ddp"] = field(default="ddp", init=False)

    def __post_init__(self) -> None:
        rules = tuple(self.rules)
        object.__setattr__(self, "rules", rules)
        if rules:
            raise ValueError("DDPPlan rules must be empty.")
        object.__setattr__(self, "backend_args", freeze_additional_args(self.backend_args))
        object.__setattr__(self, "additional_args", freeze_additional_args(self.additional_args))

    @property
    def gradient_reduction(self) -> GradientReduction:
        return self.parallel_args.gradient_reduction

    @property
    def reduce_dtype(self) -> torch.dtype:
        return self.parallel_args.reduce_dtype

    @property
    def gradient_reduction_interval(self) -> GradientReductionInterval:
        return self.parallel_args.gradient_reduction_interval


def build_ddp_plan(model: nn.Module, config: Mapping[str, Any], provider: "ParallelPlanProvider") -> DDPPlan:
    """Build the DDP component plan from DDP configuration input."""
    _validate_config_keys(config)
    component_config = DataParallelConfig.from_config(config)
    backend_args = freeze_additional_args(config.get("ddp_backend_args", {}))
    additional_args = freeze_additional_args(config.get("additional_args", {}))
    spec = provider.build_ddp_plan_spec(model)
    if not isinstance(spec, DDPPlanSpec):
        raise TypeError("ParallelPlanProvider.build_ddp_plan_spec must return DDPPlanSpec.")
    if spec.rules:
        raise ValueError("DDPPlanSpec rules must be empty.")
    return DDPPlan(
        DDPArgs(
            component_config.gradient_reduction,
            component_config.reduce_dtype,
            component_config.gradient_reduction_interval,
        ),
        backend_args=backend_args,
        additional_args=additional_args,
    )


def _validate_config_keys(config: Mapping[str, Any]) -> None:
    unknown = set(config).difference(_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"Unsupported data_parallel keys: {sorted(unknown)}.")


def validate_ddp_plan(ddp_mesh: Any, ddp_world_size: int, plan: DDPPlan) -> None:
    """Validate DDP capability and options before model mutation."""
    if ddp_world_size == 1:
        return
    if ddp_mesh is None:
        raise ValueError("DDP requires a concrete one-dimensional canonical DDP DeviceMesh.")
    if ddp_mesh.ndim != 1:
        raise ValueError("DDP requires a one-dimensional DeviceMesh, not a flattened FSDP mesh.")
    _validate_ddp_backend(plan)


__all__ = [
    "DDPArgs",
    "DDPPlan",
    "DDPPlanSpec",
    "DataParallelConfig",
    "GradientReduction",
    "GradientReductionInterval",
    "build_ddp_plan",
    "validate_ddp_plan",
    "validate_gradient_reduction",
]
