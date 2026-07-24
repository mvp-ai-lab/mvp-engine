"""Context-parallel component plans and preflight validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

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
class CPArgs:
    """Resolved context-parallel runtime options."""

    implementation: str = "ulysses"
    attn_implementation: str = "flash_attention_2"


@dataclass(frozen=True, slots=True)
class CPAction:
    """Context-parallel attention layout and backend constraint."""

    qkv_layout: Literal["BSHD", "BHSD"] = "BSHD"
    implementation: str = "ulysses"

    def __post_init__(self) -> None:
        if self.qkv_layout not in ("BSHD", "BHSD"):
            raise ValueError(f"Unsupported CP QKV layout {self.qkv_layout!r}.")


@dataclass(frozen=True, slots=True)
class CPPlanSpec:
    """Unbound context-parallel and explicit parameter-gradient SUM intent."""

    rules: tuple[ModuleRuleSpec[CPAction], ...] = ()
    parameter_grad_sums: tuple[ModuleRuleSpec[ParameterGradSumAction], ...] = ()

    def __post_init__(self) -> None:
        rules = tuple(self.rules)
        grad_sums = tuple(self.parameter_grad_sums)
        if any(not isinstance(rule, ModuleRuleSpec) for rule in rules):
            raise TypeError("CPPlanSpec.rules must contain only ModuleRuleSpec instances.")
        if any(not isinstance(rule, ModuleRuleSpec) for rule in grad_sums):
            raise TypeError("CPPlanSpec.parameter_grad_sums must contain only ModuleRuleSpec instances.")
        if any(not isinstance(rule.action, CPAction) for rule in rules):
            raise TypeError("CPPlanSpec.rules must use CPAction.")
        if any(not isinstance(rule.action, ParameterGradSumAction) for rule in grad_sums):
            raise TypeError("CPPlanSpec.parameter_grad_sums must use ParameterGradSumAction.")
        object.__setattr__(self, "rules", rules)
        object.__setattr__(self, "parameter_grad_sums", grad_sums)


@dataclass(frozen=True, slots=True)
class CPPlan:
    """Resolved context-parallel component."""

    parallel_args: CPArgs
    rules: tuple[ModuleRule[CPAction], ...]
    additional_args: Mapping[str, Any] = field(default_factory=dict)
    parameter_grad_sums: tuple[BoundParameterGradSum, ...] = ()

    def __post_init__(self) -> None:
        rules = tuple(self.rules)
        grad_sums = tuple(self.parameter_grad_sums)
        if any(not isinstance(rule.action, CPAction) for rule in rules):
            raise TypeError("CPPlan.rules must use CPAction.")
        if any(not isinstance(rule, BoundParameterGradSum) for rule in grad_sums):
            raise TypeError("CPPlan.parameter_grad_sums must use BoundParameterGradSum.")
        object.__setattr__(self, "rules", rules)
        object.__setattr__(self, "parameter_grad_sums", grad_sums)
        object.__setattr__(self, "additional_args", freeze_additional_args(self.additional_args))
        if not self.rules:
            raise ValueError("CPPlan requires at least one bound rule.")


@dataclass(frozen=True, slots=True)
class ContextParallelConfig:
    """Validated context-parallel input configuration."""

    enabled: bool = False
    implementation: str = "ulysses"
    attn_implementation: str = "flash_attention_2"
    additional_args: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "ContextParallelConfig":
        unknown = set(config).difference({"enabled", "implementation", "attn_implementation", "additional_args"})
        if unknown:
            raise ValueError(f"Unsupported context_parallel keys: {sorted(unknown)}.")
        enabled = config.get("enabled", False)
        if not isinstance(enabled, bool):
            raise TypeError("context_parallel.enabled must be bool.")
        additional = config.get("additional_args", {})
        if isinstance(additional, Mapping) and {"implementation", "attn_implementation"}.intersection(additional):
            raise ValueError("context_parallel.additional_args cannot override plan-owned fields.")
        return cls(
            enabled,
            config.get("implementation", "ulysses"),
            config.get("attn_implementation", "flash_attention_2"),
            freeze_additional_args(additional),
        )


def build_cp_plan(
    model: nn.Module, config: Mapping[str, Any], provider: "ParallelPlanProvider"
) -> CPPlan | None:
    """Build the context-parallel plan when explicitly enabled."""
    component_config = ContextParallelConfig.from_config(config)
    if not component_config.enabled:
        return None
    spec = provider.build_cp_plan_spec(model)
    if not isinstance(spec, CPPlanSpec):
        raise TypeError("ParallelPlanProvider.build_cp_plan_spec must return CPPlanSpec.")
    return CPPlan(
        CPArgs(component_config.implementation, component_config.attn_implementation),
        bind_module_rules(model, spec.rules),
        component_config.additional_args,
        bind_parameter_grad_sums(model, spec.parameter_grad_sums, "context"),
    )


def validate_cp_plan(cp_mesh: Any, plan: CPPlan) -> None:
    """Validate all CP actions without touching model or global runtime state."""
    if cp_mesh is None:
        raise RuntimeError("CPPlan requires a concrete context DeviceMesh.")
    validate_bound_rules(plan.rules, "CPPlan.rules")
    validate_bound_parameter_grad_sums(
        plan.parameter_grad_sums, name="CPPlan.parameter_grad_sums", owner="context"
    )
    if plan.additional_args:
        raise ValueError("Context parallel backend does not support additional_args.")
    if plan.parallel_args.implementation != "ulysses":
        raise NotImplementedError(f"Unsupported context parallel implementation {plan.parallel_args.implementation!r}.")
    if plan.parallel_args.attn_implementation not in {"sdpa", "flash_attention_2"}:
        raise NotImplementedError(
            f"Unsupported context attention implementation {plan.parallel_args.attn_implementation!r}."
        )
    from transformers.modeling_utils import AttentionInterface

    if not isinstance(AttentionInterface._global_mapping, dict):
        raise RuntimeError("Transformers AttentionInterface global mapping is unavailable.")
    claimed: set[int] = set()
    for rule in plan.rules:
        if rule.action.implementation != plan.parallel_args.implementation:
            raise ValueError(f"CP rule {rule.name!r} implementation conflicts with CPPlan.")
        for path, module in zip(rule.module_paths, rule.selector.modules, strict=True):
            if id(module) in claimed:
                raise ValueError(f"CP module is selected more than once: {path!r}.")
            claimed.add(id(module))
            if getattr(module, "config", None) is None:
                raise ValueError(f"CP module {path!r} must expose a mutable config object.")


__all__ = [
    "CPAction",
    "CPArgs",
    "CPPlan",
    "CPPlanSpec",
    "ContextParallelConfig",
    "build_cp_plan",
    "validate_cp_plan",
]
