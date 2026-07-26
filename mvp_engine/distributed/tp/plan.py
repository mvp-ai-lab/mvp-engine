"""Tensor-parallel component plans and preflight validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Literal

import torch.nn as nn

from ..core.rules import ModuleRuleSpec, bind_module_rules, freeze_additional_args, validate_bound_rules
from ..grad.plan import (
    BoundParameterGradSum,
    ParameterGradSumAction,
    bind_parameter_grad_sums,
    validate_bound_parameter_grad_sums,
)

if TYPE_CHECKING:
    from ..core.provider import ParallelPlanProvider
    from ..core.rules import ModuleRule


@dataclass(frozen=True, slots=True)
class TPArgs:
    """Resolved tensor-parallel runtime options."""

    sequence_parallel: bool = False


@dataclass(frozen=True, slots=True)
class TPPlacement:
    """One named tensor-parallel placement."""

    name: str
    style: Literal["col", "row", "sequence"]

    def __post_init__(self) -> None:
        if not self.name or self.style not in ("col", "row", "sequence"):
            raise ValueError("TPPlacement requires a name and col, row, or sequence style.")


@dataclass(frozen=True, slots=True)
class TPAction:
    """Tensor-parallel placements and optional plan-owned postprocess."""

    placements: tuple[TPPlacement, ...]
    postprocess: Callable[[nn.Module, Any], None] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "placements", tuple(self.placements))
        if any(not isinstance(placement, TPPlacement) for placement in self.placements):
            raise TypeError("TPAction.placements must contain TPPlacement values.")
        if not self.placements or len({placement.name for placement in self.placements}) != len(self.placements):
            raise ValueError("TPAction requires uniquely named placements.")
        if self.postprocess is not None and not callable(self.postprocess):
            raise TypeError("TPAction.postprocess must be callable.")


@dataclass(frozen=True, slots=True)
class TPPlanSpec:
    """Unbound tensor-parallel and explicit parameter-gradient SUM intent."""

    rules: tuple[ModuleRuleSpec[TPAction], ...] = ()
    parameter_grad_sums: tuple[ModuleRuleSpec[ParameterGradSumAction], ...] = ()

    def __post_init__(self) -> None:
        rules = tuple(self.rules)
        grad_sums = tuple(self.parameter_grad_sums)
        if any(not isinstance(rule, ModuleRuleSpec) for rule in rules):
            raise TypeError("TPPlanSpec.rules must contain only ModuleRuleSpec instances.")
        if any(not isinstance(rule, ModuleRuleSpec) for rule in grad_sums):
            raise TypeError("TPPlanSpec.parameter_grad_sums must contain only ModuleRuleSpec instances.")
        if any(not isinstance(rule.action, TPAction) for rule in rules):
            raise TypeError("TPPlanSpec.rules must use TPAction.")
        if any(not isinstance(rule.action, ParameterGradSumAction) for rule in grad_sums):
            raise TypeError("TPPlanSpec.parameter_grad_sums must use ParameterGradSumAction.")
        object.__setattr__(self, "rules", rules)
        object.__setattr__(self, "parameter_grad_sums", grad_sums)


@dataclass(frozen=True, slots=True)
class TPPlan:
    """Resolved tensor-parallel component."""

    parallel_args: TPArgs
    rules: tuple[ModuleRule[TPAction], ...]
    additional_args: Mapping[str, Any] = field(default_factory=dict)
    parameter_grad_sums: tuple[BoundParameterGradSum, ...] = ()

    def __post_init__(self) -> None:
        rules = tuple(self.rules)
        grad_sums = tuple(self.parameter_grad_sums)
        if any(not isinstance(rule.action, TPAction) for rule in rules):
            raise TypeError("TPPlan.rules must use TPAction.")
        if any(not isinstance(rule, BoundParameterGradSum) for rule in grad_sums):
            raise TypeError("TPPlan.parameter_grad_sums must use BoundParameterGradSum.")
        object.__setattr__(self, "rules", rules)
        object.__setattr__(self, "parameter_grad_sums", grad_sums)
        object.__setattr__(self, "additional_args", freeze_additional_args(self.additional_args))
        if not self.rules:
            raise ValueError("TPPlan requires at least one bound rule.")


@dataclass(frozen=True, slots=True)
class TensorParallelConfig:
    """Validated tensor-parallel input configuration.

    TP activation is decided solely by the resolved ``ParallelMesh`` (tensor
    dimension size > 1), so this config carries only plan semantics and the
    provider-facing ``additional_args`` surface.
    """

    sequence_parallel: bool = False
    additional_args: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "TensorParallelConfig":
        unknown = set(config).difference({"sequence_parallel", "additional_args"})
        if unknown:
            raise ValueError(f"Unsupported tensor_parallel keys: {sorted(unknown)}.")
        sequence_parallel = config.get("sequence_parallel", False)
        if not isinstance(sequence_parallel, bool):
            raise TypeError("tensor_parallel.sequence_parallel must be bool.")
        additional = config.get("additional_args", {})
        if isinstance(additional, Mapping) and "sequence_parallel" in additional:
            raise ValueError("tensor_parallel.additional_args cannot override plan-owned fields.")
        return cls(sequence_parallel, freeze_additional_args(additional))


def build_tp_plan(
    model: nn.Module, config: Mapping[str, Any], provider: "ParallelPlanProvider"
) -> TPPlan:
    """Build the tensor-parallel plan.

    TP activation is owned by the caller (``build_parallel_plan``), which only
    invokes this builder when the resolved tensor mesh dimension is active.
    """
    component_config = TensorParallelConfig.from_config(config)
    spec = provider.build_tp_plan_spec(model)
    if not isinstance(spec, TPPlanSpec):
        raise TypeError("ParallelPlanProvider.build_tp_plan_spec must return TPPlanSpec.")
    rules = bind_module_rules(model, spec.rules)
    plan = TPPlan(
        TPArgs(component_config.sequence_parallel),
        rules,
        component_config.additional_args,
        bind_parameter_grad_sums(model, spec.parameter_grad_sums, "tensor_sequence"),
    )
    if plan.parallel_args.sequence_parallel and not any(
        placement.style == "sequence" for rule in rules for placement in rule.action.placements
    ):
        raise ValueError("tensor_parallel.sequence_parallel requires a sequence TP placement.")
    return plan


def validate_tp_plan(tp_mesh: Any, plan: TPPlan) -> None:
    """Validate plan actions and selected module layouts without mutation."""
    if tp_mesh is None:
        raise RuntimeError("TPPlan requires a concrete tensor DeviceMesh.")
    validate_bound_rules(plan.rules, "TPPlan.rules")
    validate_bound_parameter_grad_sums(
        plan.parameter_grad_sums, name="TPPlan.parameter_grad_sums", owner="tensor_sequence"
    )
    claimed: set[int] = set()
    for rule in plan.rules:
        if not isinstance(rule.action, TPAction):
            raise TypeError(f"TP rule {rule.name!r} must use TPAction.")
        if rule.action.postprocess is not None and not callable(rule.action.postprocess):
            raise TypeError(f"TP rule {rule.name!r} has a non-callable postprocess.")
        for path, module in zip(rule.module_paths, rule.selector.modules, strict=True):
            if id(module) in claimed:
                raise ValueError(f"TP module is selected more than once: {path!r}.")
            claimed.add(id(module))
            for placement in rule.action.placements:
                if placement.name not in module._modules:
                    raise ValueError(f"TP placement {placement.name!r} is not a direct child of {path!r}.")
                target = module._modules[placement.name]
                if placement.style in {"col", "row"} and not isinstance(target, nn.Linear):
                    raise TypeError(
                        f"TP {placement.style} placement {placement.name!r} under {path!r} requires nn.Linear."
                    )
                if placement.style == "sequence" and not isinstance(target, nn.LayerNorm):
                    raise TypeError(
                        f"TP sequence placement {placement.name!r} under {path!r} requires nn.LayerNorm."
                    )
                if placement.style == "sequence" and not plan.parallel_args.sequence_parallel:
                    raise ValueError("Sequence TP placement requires sequence_parallel=True.")


__all__ = [
    "TPAction",
    "TPArgs",
    "TPPlacement",
    "TPPlan",
    "TPPlanSpec",
    "TensorParallelConfig",
    "build_tp_plan",
    "validate_tp_plan",
]
