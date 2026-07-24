"""Parameter-gradient SUM contracts, binding, and static validation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch.nn as nn

from ..core.rules import BoundModuleSelector, ModuleRuleSpec, bind_module_rules

ParameterGradOwner = Literal["context", "tensor_sequence"]

_WILDCARD_CHARACTERS = frozenset("*?[]")


@dataclass(frozen=True, slots=True)
class ParameterGradSumAction:
    """Declare exact parameter gradients that require an explicit SUM."""

    parameter_paths: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.parameter_paths, tuple):
            raise TypeError("Parameter gradient paths must be an immutable tuple.")
        if not self.parameter_paths:
            raise ValueError("Parameter gradient SUM requires at least one parameter path.")
        for path in self.parameter_paths:
            if not isinstance(path, str) or not path or path.startswith(".") or path.endswith("."):
                raise ValueError(f"Parameter path must be a non-empty relative path, got {path!r}.")
            if "." in path and any(not part for part in path.split(".")):
                raise ValueError(f"Parameter path must not contain empty segments, got {path!r}.")
            if any(character in path for character in _WILDCARD_CHARACTERS):
                raise ValueError(f"Parameter path must be exact and must not contain wildcards, got {path!r}.")


@dataclass(frozen=True, slots=True)
class ParameterGradTarget:
    """Canonical logical parameter identity for an explicit SUM."""

    canonical_path: str
    aliases: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.aliases:
            raise ValueError(f"Parameter target {self.canonical_path!r} has no aliases.")
        if not isinstance(self.aliases, tuple):
            raise TypeError("Parameter target aliases must be an immutable tuple.")
        if self.canonical_path != min(self.aliases) or self.canonical_path not in self.aliases:
            raise ValueError("Parameter target has an invalid canonical alias identity.")
        if tuple(sorted(set(self.aliases))) != self.aliases:
            raise ValueError("Parameter target aliases must be sorted, unique, and immutable.")


@dataclass(frozen=True, slots=True)
class BoundParameterGradSum:
    """Bound explicit parameter-gradient SUM rule with resolved targets."""

    name: str
    selector: BoundModuleSelector
    action: ParameterGradSumAction
    owner: ParameterGradOwner
    targets: tuple[ParameterGradTarget, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("BoundParameterGradSum.name must be non-empty.")
        if not isinstance(self.selector, BoundModuleSelector):
            raise TypeError("BoundParameterGradSum.selector must be a BoundModuleSelector.")
        if not isinstance(self.action, ParameterGradSumAction):
            raise TypeError("BoundParameterGradSum.action must be ParameterGradSumAction.")
        if self.owner not in ("context", "tensor_sequence"):
            raise ValueError(f"Unsupported parameter-gradient owner {self.owner!r}.")
        if not isinstance(self.targets, tuple) or not self.targets:
            raise ValueError(f"BoundParameterGradSum {self.name!r} requires non-empty immutable targets.")
        if any(not isinstance(target, ParameterGradTarget) for target in self.targets):
            raise TypeError("BoundParameterGradSum.targets must contain ParameterGradTarget values.")

    @property
    def module_paths(self) -> tuple[str, ...]:
        """Concrete selected module paths."""
        return self.selector.paths


def bind_parameter_grad_sums(
    model: nn.Module,
    rules: Sequence[ModuleRuleSpec[ParameterGradSumAction]],
    owner: ParameterGradOwner,
) -> tuple[BoundParameterGradSum, ...]:
    """Bind explicit parameter-gradient SUM rules to canonical logical identities.

    Runs at plan-build time on the bare (pre-wrap) model. For each unbound
    ``ModuleRuleSpec[ParameterGradSumAction]`` this function:

    1. Resolves the module selector to concrete module paths.
    2. Resolves each relative ``parameter_paths`` entry under those modules.
    3. Collapses weight-tied names that share one ``nn.Parameter`` into a single
       ``ParameterGradTarget`` (``canonical_path = min(aliases)``).
    4. Ensures the logical parameter is claimed at most once under ``owner``.
    5. Returns frozen ``BoundParameterGradSum`` values for ``CPPlan`` / ``TPPlan``.

    Does not run collectives and does not read or write ``.grad``. Post-wrap
    parameter lookup and the actual SUM live in ``reduce_cp_tp_parameter_grads``.

    Args:
        model: Unwrapped module whose ``named_parameters`` paths match the rules.
        rules: Provider-declared SUM intents (selector + relative parameter paths).
        owner: Process-group owner for these rules. ``"context"`` maps to
            ``mesh.cp.group``; ``"tensor_sequence"`` maps to ``mesh.tp.group``.

    Returns:
        Immutable bound rules with resolved ``targets``, ready to store on the
        component plan as ``parameter_grad_sums``.
    """
    # Restrict owner to the two groups that may hold additive partial grads.
    if owner not in ("context", "tensor_sequence"):
        raise ValueError(f"Unsupported parameter-gradient owner {owner!r}.")

    # Bind selectors first. Module overlap is allowed because uniqueness is
    # enforced per logical parameter id below, not per selected module.
    bound_modules = bind_module_rules(model, rules, allow_module_overlap=True)

    # name → Parameter reference table (no tensor copy). Keep tied aliases:
    # remove_duplicate=False retains every registered path for one object.
    parameters = dict(model.named_parameters(remove_duplicate=False))

    # id(Parameter) → sorted paths sharing that object. Sorting makes
    # canonical_path = min(aliases) stable across ranks and processes.
    aliases_by_identity: dict[int, tuple[str, ...]] = {}
    for path, parameter in parameters.items():
        aliases_by_identity[id(parameter)] = tuple(sorted((*aliases_by_identity.get(id(parameter), ()), path)))

    result: list[BoundParameterGradSum] = []
    # Parameter object ids already claimed by an earlier rule under this owner.
    # Blocks two SUM rules from double-reducing the same logical parameter.
    claimed: set[int] = set()
    for rule in bound_modules:
        if not isinstance(rule.action, ParameterGradSumAction):
            raise TypeError("Parameter gradient SUM rules must use ParameterGradSumAction.")

        # Per-rule targets keyed by parameter id so tied paths collapse in-rule.
        targets: dict[int, ParameterGradTarget] = {}
        for module_path in rule.module_paths:
            for relative_path in rule.action.parameter_paths:
                # Absolute path as reported by named_parameters (bare if root).
                path = f"{module_path}.{relative_path}" if module_path else relative_path
                parameter = parameters.get(path)
                # Exact match only: no wildcards, no best-effort guessing.
                if parameter is None:
                    raise ValueError(
                        f"Gradient SUM path {relative_path!r} does not resolve under {module_path!r}."
                    )
                # Frozen parameters never produce grads; a SUM rule is invalid.
                if not parameter.requires_grad:
                    raise ValueError(f"Frozen parameter cannot have a gradient SUM rule: {path!r}.")
                aliases = aliases_by_identity[id(parameter)]
                # Same id overwrites with an equivalent target (in-rule de-dupe).
                targets[id(parameter)] = ParameterGradTarget(min(aliases), aliases)

        # Uniqueness is per owner only. The same parameter may be claimed by both
        # context and tensor_sequence (orthogonal groups; one SUM each, fixed order).
        overlap = claimed.intersection(targets)
        if overlap:
            raise ValueError(f"Multiple {owner} gradient SUM rules claim a logical parameter.")
        claimed.update(targets)

        result.append(
            BoundParameterGradSum(
                rule.name,
                rule.selector,
                rule.action,
                owner,
                # Deterministic target order for later runtime schedule building.
                tuple(sorted(targets.values(), key=lambda target: target.canonical_path)),
            )
        )
    # Frozen tuple stored on CPPlan/TPPlan.parameter_grad_sums.
    return tuple(result)


def validate_bound_parameter_grad_sums(
    rules: tuple[BoundParameterGradSum, ...],
    *,
    name: str,
    owner: ParameterGradOwner,
) -> None:
    """Validate bound parameter-gradient SUM rules for one component plan."""
    if not isinstance(rules, tuple):
        raise TypeError(f"{name} must be an immutable tuple.")
    claimed: set[str] = set()
    for rule in rules:
        if not isinstance(rule, BoundParameterGradSum):
            raise TypeError(f"{name} must contain BoundParameterGradSum instances.")
        if rule.owner != owner:
            raise ValueError(f"{name} rule {rule.name!r} has owner {rule.owner!r}, expected {owner!r}.")
        if not rule.module_paths or len(rule.module_paths) != len(rule.selector.modules):
            raise ValueError(f"{name} contains unbound rule {rule.name!r}.")
        for target in rule.targets:
            if target.canonical_path in claimed:
                raise ValueError(f"{name} reclaims canonical parameter {target.canonical_path!r}.")
            claimed.add(target.canonical_path)


__all__ = [
    "BoundParameterGradSum",
    "ParameterGradOwner",
    "ParameterGradSumAction",
    "ParameterGradTarget",
    "bind_parameter_grad_sums",
    "validate_bound_parameter_grad_sums",
]
