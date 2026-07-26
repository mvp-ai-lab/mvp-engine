"""Shared selector and bound-rule contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Generic, Literal, TypeVar

import torch.nn as nn

RuleAction = TypeVar("RuleAction")


@dataclass(frozen=True, slots=True)
class ModuleSelector:
    """Stable exact path or module-type selector."""

    path: str | None = None
    module_type: str | type[nn.Module] | None = None

    def __post_init__(self) -> None:
        if (self.path is None) == (self.module_type is None):
            raise ValueError("ModuleSelector requires exactly one of path or module_type.")
        if self.path == "" or self.module_type == "":
            raise ValueError("ModuleSelector values must be non-empty.")
        if self.module_type is not None and not isinstance(self.module_type, (str, type)):
            raise TypeError("ModuleSelector.module_type must be a class or class name.")

    def matches(self, path: str, module: nn.Module) -> bool:
        if self.path is not None:
            return path == self.path
        if isinstance(self.module_type, str):
            return module.__class__.__name__ == self.module_type
        return isinstance(module, self.module_type)


@dataclass(frozen=True, slots=True)
class BoundModuleSelector:
    """Selector bound to actual paths and instances before mutation."""

    source: ModuleSelector
    paths: tuple[str, ...]
    modules: tuple[nn.Module, ...] = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class ModuleRuleSpec(Generic[RuleAction]):
    """Unbound component rule intent owned by a component spec."""

    name: str
    selector: ModuleSelector | str
    action: RuleAction
    expect: int | Literal["one_or_more"] = 1

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ModuleRuleSpec.name must be non-empty.")
        if isinstance(self.selector, str):
            object.__setattr__(self, "selector", ModuleSelector(path=self.selector))
        if not isinstance(self.selector, ModuleSelector):
            raise TypeError("ModuleRuleSpec.selector must be a ModuleSelector or exact module path.")
        _validate_expect(self.expect)


@dataclass(frozen=True, slots=True)
class ModuleRule(Generic[RuleAction]):
    """Bound module action consumed directly by a runtime applicator."""

    name: str
    selector: BoundModuleSelector
    action: RuleAction
    expect: int | Literal["one_or_more"] = 1

    def __post_init__(self) -> None:
        if not isinstance(self.selector, BoundModuleSelector):
            raise TypeError("ModuleRule.selector must be a bound selector.")

    @property
    def module_paths(self) -> tuple[str, ...]:
        """Concrete selected module paths."""
        return self.selector.paths


def bind_module_rules(
    model: nn.Module, rules: Sequence[ModuleRuleSpec[RuleAction]], *, allow_module_overlap: bool = False
) -> tuple[ModuleRule[RuleAction], ...]:
    """Bind all module selectors before the first model mutation."""
    modules = list(model.named_modules(remove_duplicate=False))
    bound: list[ModuleRule[RuleAction]] = []
    seen_names: set[str] = set()
    used_modules: set[int] = set()
    for rule in rules:
        if not isinstance(rule, ModuleRuleSpec):
            raise TypeError("bind_module_rules requires ModuleRuleSpec instances.")
        if rule.name in seen_names:
            raise ValueError(f"Duplicate parallel rule name {rule.name!r}.")
        selected: list[tuple[str, nn.Module]] = []
        local_ids: set[int] = set()
        for path, module in modules:
            if rule.selector.matches(path, module) and id(module) not in local_ids:
                selected.append((path, module))
                local_ids.add(id(module))
        valid = bool(selected) if rule.expect == "one_or_more" else len(selected) == rule.expect
        if not valid:
            raise ValueError(f"Rule {rule.name!r} expected {rule.expect} matching modules, found {len(selected)}.")
        overlap = used_modules.intersection(local_ids)
        if overlap and not allow_module_overlap:
            raise ValueError(f"Multiple rules claim the same module in one parallel component: {rule.name!r}.")
        used_modules.update(local_ids)
        seen_names.add(rule.name)
        bound.append(
            ModuleRule(
                rule.name,
                BoundModuleSelector(
                    rule.selector,
                    tuple(path for path, _ in selected),
                    tuple(module for _, module in selected),
                ),
                rule.action,
                rule.expect,
            )
        )
    return tuple(bound)


def validate_bound_rules(rules: tuple[ModuleRule[Any], ...], name: str) -> None:
    """Validate that every resolved rule retains its complete selector binding."""
    for rule in rules:
        if not rule.module_paths or len(rule.module_paths) != len(rule.selector.modules):
            raise ValueError(f"{name} contains unbound rule {rule.name!r}.")


def _validate_expect(expect: int | Literal["one_or_more"]) -> None:
    if expect == "one_or_more":
        return
    if isinstance(expect, bool) or not isinstance(expect, int) or expect < 1:
        raise ValueError("Rule expect must be a positive integer or 'one_or_more'.")


_FORBIDDEN_ADDITIONAL_ARGS = frozenset(
    {
        "mesh",
        "device_mesh",
        "process_group",
        "parallel_args",
        "rules",
        "additional_args",
        "comm_hook",
        "register_comm_hook",
        "gradient_reduction",
        "gradient_divide_factor",
        "reduce_op",
        "mixed_precision",
    }
)


def _freeze_value(value: Any, *, name: str) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_value(item, name=name) for key, item in value.items()})
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(_freeze_value(item, name=name) for item in value)
    raise TypeError(f"{name} must contain only serializable primitive values, got {type(value).__name__}.")


def freeze_additional_args(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Copy component-local backend options into an immutable mapping."""
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise TypeError("additional_args must be a mapping.")
    invalid = set(value).intersection(_FORBIDDEN_ADDITIONAL_ARGS)
    if invalid:
        raise ValueError(f"additional_args cannot override runtime-owned fields: {sorted(invalid)}.")
    return MappingProxyType(
        {str(key): _freeze_value(item, name=f"additional_args[{key!r}]") for key, item in value.items()}
    )


__all__ = [
    "BoundModuleSelector",
    "ModuleRule",
    "ModuleRuleSpec",
    "ModuleSelector",
    "bind_module_rules",
    "freeze_additional_args",
    "validate_bound_rules",
]
