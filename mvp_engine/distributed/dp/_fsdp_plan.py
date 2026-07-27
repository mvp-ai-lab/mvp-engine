"""FSDP configuration, plans, builder, and static validation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy

from ..core.rules import freeze_additional_args, validate_bound_rules
from ._ddp_plan import (
    GradientReduction,
    GradientReductionInterval,
    validate_gradient_reduction,
)
from .dtype import resolve_reduce_dtype

if TYPE_CHECKING:
    from ..core.provider import ParallelPlanProvider
    from ..core.rules import ModuleRule, ModuleRuleSpec

_CONFIG_KEYS = {
    "gradient_reduction",
    "reduce_dtype",
    "gradient_reduction_interval",
    "prefetch",
    "ddp_backend_args",
    "fsdp_backend_args",
    "additional_args",
}


def _build_policy(policy: Any, default_reduce_dtype: torch.dtype) -> Any:
    if policy is None:
        return MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=default_reduce_dtype,
            output_dtype=torch.bfloat16,
        )
    if not isinstance(policy, Mapping):
        raise TypeError("FSDP mp_policy must be a mapping.")
    unsupported = set(policy).difference({"param_dtype", "reduce_dtype", "output_dtype", "cast_forward_inputs"})
    if unsupported:
        raise ValueError(f"Unsupported FSDP mp_policy keys: {sorted(unsupported)}.")
    reduce_dtype = (
        resolve_reduce_dtype(
            policy["reduce_dtype"],
            allow_none=False,
            invalid_message="Unsupported FSDP reduce dtype",
            warning_message="Non-FP32 FSDP communication dtype",
        )
        if "reduce_dtype" in policy
        else default_reduce_dtype
    )
    cast_forward_inputs = policy.get("cast_forward_inputs", True)
    if not isinstance(cast_forward_inputs, bool):
        raise TypeError("FSDP mp_policy.cast_forward_inputs must be bool.")
    return MixedPrecisionPolicy(
        param_dtype=_dtype(policy.get("param_dtype")),
        reduce_dtype=reduce_dtype,
        output_dtype=_dtype(policy.get("output_dtype")),
        cast_forward_inputs=cast_forward_inputs,
    )


def _dtype(value: Any) -> torch.dtype | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("FSDP precision dtypes must be strings in plan additional_args.")
    dtype = getattr(torch, value.removeprefix("torch."), None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported dtype {value!r}.")
    return dtype


@dataclass(frozen=True, slots=True)
class FSDPArgs:
    """Resolved FSDP2/HSDP semantics."""

    gradient_reduction: GradientReduction
    reduce_dtype: torch.dtype = torch.float32
    gradient_reduction_interval: GradientReductionInterval = "auto"

    def __post_init__(self) -> None:
        validate_gradient_reduction(self.gradient_reduction, self.gradient_reduction_interval)
        object.__setattr__(self, "reduce_dtype", resolve_reduce_dtype(self.reduce_dtype))


@dataclass(frozen=True, slots=True)
class FSDPAction:
    """FSDP child wrapping or ignoring intent."""

    wrap: bool = True
    precision: Literal["default", "full"] = "default"


@dataclass(frozen=True, slots=True)
class FSDPPrefetchPlan:
    """Typed FSDP2 prefetch strategy applied after FSDP wrapping."""

    apply: Callable[[nn.Module], None] = field(repr=False, compare=False)
    strategy: str = "custom"

    def __post_init__(self) -> None:
        if not callable(self.apply):
            raise TypeError("FSDPPrefetchPlan.apply must be callable.")
        if not isinstance(self.strategy, str) or not self.strategy:
            raise ValueError("FSDPPrefetchPlan.strategy must be a non-empty string.")


@dataclass(frozen=True, slots=True)
class FSDPPlanSpec:
    """Unbound FSDP rule intent."""

    rules: tuple["ModuleRuleSpec[FSDPAction]", ...] = ()

    def __post_init__(self) -> None:
        from ..core.rules import ModuleRuleSpec

        rules = tuple(self.rules)
        if any(not isinstance(rule, ModuleRuleSpec) for rule in rules):
            raise TypeError("FSDPPlanSpec.rules must contain only ModuleRuleSpec instances.")
        object.__setattr__(self, "rules", rules)


@dataclass(frozen=True, slots=True)
class FSDPConfig:
    """FSDP-specific data-parallel intent selected before backend binding."""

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
    def from_config(cls, config: Mapping[str, Any]) -> "FSDPConfig":
        """Parse explicit FSDP configuration intent before plan binding."""
        if "gradient_reduction" not in config:
            raise ValueError("data_parallel.gradient_reduction must be explicitly set to 'sum' or 'mean'.")
        return cls(
            config["gradient_reduction"],
            config.get("reduce_dtype", torch.float32),
            config.get("gradient_reduction_interval", "auto"),
            config.get("prefetch", False),
        )


@dataclass(frozen=True, slots=True)
class FSDPPlan:
    """Resolved FSDP2/HSDP component.

    ``backend_args`` holds PyTorch ``fully_shard`` kwargs (keys must match the
    PyTorch API; e.g. ``reshard_after_forward``, ``mp_policy``,
    ``offload_policy``). ``additional_args`` is an opaque provider-facing
    mapping that is never forwarded to the PyTorch runtime.
    """

    parallel_args: FSDPArgs
    rules: tuple["ModuleRule[FSDPAction]", ...] = ()
    backend_args: Mapping[str, Any] = field(default_factory=dict)
    additional_args: Mapping[str, Any] = field(default_factory=dict)
    prefetch: FSDPPrefetchPlan | None = field(default=None, repr=False, compare=False)
    backend: Literal["fsdp2"] = field(default="fsdp2", init=False)

    def __post_init__(self) -> None:
        rules = tuple(self.rules)
        if any(not isinstance(rule.action, FSDPAction) for rule in rules):
            raise TypeError("FSDPPlan.rules must use FSDPAction.")
        if self.prefetch is not None and not isinstance(self.prefetch, FSDPPrefetchPlan):
            raise TypeError("FSDPPlan.prefetch must be an FSDPPrefetchPlan.")
        object.__setattr__(self, "rules", rules)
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


def build_fsdp_plan(model: nn.Module, config: Mapping[str, Any], provider: "ParallelPlanProvider") -> FSDPPlan:
    """Build the FSDP component plan from FSDP configuration input."""
    _validate_config_keys(config)
    component_config = FSDPConfig.from_config(config)
    backend_args = freeze_additional_args(config.get("fsdp_backend_args", {}))
    additional_args = freeze_additional_args(config.get("additional_args", {}))
    spec = provider.build_fsdp_plan_spec(model)
    if not isinstance(spec, FSDPPlanSpec):
        raise TypeError("ParallelPlanProvider.build_fsdp_plan_spec must return FSDPPlanSpec.")
    prefetch = provider.build_fsdp_prefetch_plan(model) if component_config.prefetch else None
    if component_config.prefetch and not isinstance(prefetch, FSDPPrefetchPlan):
        raise TypeError("ParallelPlanProvider.build_fsdp_prefetch_plan must return FSDPPrefetchPlan.")
    if any(not isinstance(rule.action, FSDPAction) for rule in spec.rules):
        raise TypeError("FSDPPlanSpec.rules must use FSDPAction.")
    from ..core.rules import bind_module_rules

    return FSDPPlan(
        FSDPArgs(
            component_config.gradient_reduction,
            component_config.reduce_dtype,
            component_config.gradient_reduction_interval,
        ),
        bind_module_rules(model, spec.rules),
        backend_args,
        additional_args,
        prefetch,
    )


def _validate_config_keys(config: Mapping[str, Any]) -> None:
    unknown = set(config).difference(_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"Unsupported data_parallel keys: {sorted(unknown)}.")


def _validate_fsdp_backend(plan: FSDPPlan) -> None:
    """Validate installed FSDP2 capability and policy options without mutation."""
    if plan.gradient_reduction == "sum":
        if not callable(getattr(FSDPModule, "set_force_sum_reduction_for_comms", None)):
            raise RuntimeError("Installed FSDP2 backend cannot force SUM communication reduction.")
        if not callable(getattr(FSDPModule, "set_gradient_divide_factor", None)):
            raise RuntimeError("Installed FSDP2 backend cannot configure gradient divide factors.")
    unsupported = set(plan.backend_args).difference({"reshard_after_forward", "mp_policy", "offload_policy"})
    if unsupported:
        raise ValueError(f"Unsupported FSDP backend_args: {sorted(unsupported)}.")
    reshard_after_forward = plan.backend_args.get("reshard_after_forward", True)
    if isinstance(reshard_after_forward, bool) or not isinstance(reshard_after_forward, int):
        if not isinstance(reshard_after_forward, bool):
            raise TypeError("FSDP reshard_after_forward must be bool or a positive integer.")
    elif reshard_after_forward < 1:
        raise ValueError("FSDP reshard_after_forward integer must be positive.")
    _build_policy(plan.backend_args.get("mp_policy"), plan.reduce_dtype)


def validate_fsdp_plan(fsdp_mesh: Any, plan: FSDPPlan) -> None:
    """Validate FSDP actions, reduction interval, and backend capability without mutation."""
    validate_bound_rules(plan.rules, "FSDPPlan.rules")
    if fsdp_mesh is None:
        raise RuntimeError("FSDPPlan requires a concrete FSDP DeviceMesh.")
    _validate_fsdp_backend(plan)
    claimed: set[int] = set()
    for rule in plan.rules:
        for path, module in zip(rule.module_paths, rule.selector.modules, strict=True):
            if id(module) in claimed:
                raise ValueError(f"FSDP module is selected more than once: {path!r}.")
            claimed.add(id(module))
            if rule.action.precision not in {"default", "full"}:
                raise ValueError(f"Unsupported FSDP precision action for {path!r}.")


__all__ = [
    "FSDPAction",
    "FSDPArgs",
    "FSDPConfig",
    "FSDPPrefetchPlan",
    "FSDPPlan",
    "FSDPPlanSpec",
    "build_fsdp_plan",
    "validate_fsdp_plan",
]
