"""Explicit CP then TP parameter-gradient SUM runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor

from ..utils import get_world_size
from .plan import BoundParameterGradSum, ParameterGradOwner, ParameterGradTarget

if TYPE_CHECKING:
    from ..core.plan import ParallelPlan

# binding_id -> (model_id, context_params, tensor_params)
_SCHEDULE_CACHE: dict[str, tuple[int, tuple[nn.Parameter, ...], tuple[nn.Parameter, ...]]] = {}


@dataclass(frozen=True, slots=True)
class _ResolvedTarget:
    canonical_path: str
    aliases: tuple[str, ...]
    parameter: nn.Parameter


def reduce_cp_tp_parameter_grads(*, model: nn.Module, plan: "ParallelPlan") -> None:
    """SUM validated CP parameter gradients, then TP sequence parameter gradients."""
    _validate_runtime_pair(model=model, plan=plan)
    context_params, tensor_params = _resolve_schedules(model=model, plan=plan)
    if not context_params and not tensor_params:
        return
    if context_params:
        _reduce_group(context_params, group=plan.mesh.cp.group)
    if tensor_params:
        _reduce_group(tensor_params, group=plan.mesh.tp.group)


def _validate_runtime_pair(*, model: nn.Module, plan: "ParallelPlan") -> None:
    if not isinstance(model, nn.Module):
        raise TypeError("reduce_cp_tp_parameter_grads requires a torch.nn.Module.")

    from ..core.binding import verify_model_plan_binding
    from ..core.plan import ParallelPlan

    if not isinstance(plan, ParallelPlan):
        raise TypeError("reduce_cp_tp_parameter_grads requires a genuine bound ParallelPlan.")
    plan.validate()
    verify_model_plan_binding(model, plan)


def _resolve_schedules(
    *, model: nn.Module, plan: "ParallelPlan"
) -> tuple[tuple[nn.Parameter, ...], tuple[nn.Parameter, ...]]:
    cached = _SCHEDULE_CACHE.get(plan.binding_id)
    if cached is not None and cached[0] == id(model):
        return cached[1], cached[2]

    context = _resolve_owner_schedule(
        model=model,
        rules=() if plan.cp is None else plan.cp.parameter_grad_sums,
        owner="context",
    )
    tensor = _resolve_owner_schedule(
        model=model,
        rules=() if plan.tp is None else plan.tp.parameter_grad_sums,
        owner="tensor_sequence",
    )
    context_params = tuple(item.parameter for item in context)
    tensor_params = tuple(item.parameter for item in tensor)
    _SCHEDULE_CACHE[plan.binding_id] = (id(model), context_params, tensor_params)
    return context_params, tensor_params


def _resolve_owner_schedule(
    *,
    model: nn.Module,
    rules: tuple[BoundParameterGradSum, ...],
    owner: ParameterGradOwner,
) -> tuple[_ResolvedTarget, ...]:
    if not rules:
        return ()
    if not isinstance(rules, tuple):
        raise TypeError(f"{owner} parameter_grad_sums must be immutable.")

    named = tuple(model.named_parameters(remove_duplicate=False))
    by_path: dict[str, nn.Parameter] = {}
    for path, parameter in named:
        by_path[path] = parameter

    resolved: dict[int, _ResolvedTarget] = {}
    for rule in rules:
        if not isinstance(rule, BoundParameterGradSum):
            raise TypeError(f"{owner} parameter_grad_sums must contain BoundParameterGradSum.")
        if rule.owner != owner:
            raise ValueError(f"{owner} rule {rule.name!r} has owner {rule.owner!r}.")
        for target in rule.targets:
            parameter = _resolve_target_parameter(by_path=by_path, named=named, target=target, owner=owner)
            previous = resolved.get(id(parameter))
            item = _ResolvedTarget(target.canonical_path, target.aliases, parameter)
            if previous is not None:
                if previous.canonical_path != item.canonical_path or previous.aliases != item.aliases:
                    raise ValueError(
                        f"{owner} bound targets identify the same physical parameter inconsistently: "
                        f"{previous.canonical_path!r} and {target.canonical_path!r}."
                    )
                raise ValueError(f"{owner} bound target {target.canonical_path!r} is claimed more than once.")
            if _native_ownership(parameter) != "none":
                raise ValueError(
                    f"{owner} target {target.canonical_path!r} has native partial ownership "
                    f"that conflicts with explicit SUM."
                )
            if not parameter.requires_grad:
                raise ValueError(f"Frozen parameter must not have a gradient SUM rule: {target.canonical_path!r}.")
            resolved[id(parameter)] = item

    schedule = tuple(sorted(resolved.values(), key=lambda item: item.canonical_path))
    paths = tuple(item.canonical_path for item in schedule)
    if len(paths) != len(set(paths)):
        raise ValueError(f"{owner} bound targets reuse a canonical parameter path.")
    return schedule


def _resolve_target_parameter(
    *,
    by_path: dict[str, nn.Parameter],
    named: tuple[tuple[str, nn.Parameter], ...],
    target: ParameterGradTarget,
    owner: str,
) -> nn.Parameter:
    """Resolve every pre-wrap alias to one post-wrap physical parameter."""
    aliases: list[nn.Parameter] = []
    for alias in target.aliases:
        parameter = by_path.get(alias)
        if parameter is None:
            matches = {
                id(parameter): parameter
                for path, parameter in named
                if path.endswith(f".{alias}")
            }
            if not matches:
                raise ValueError(
                    f"{owner} bound target lost pre-wrap alias {alias!r} for "
                    f"{target.canonical_path!r} after wrapping."
                )
            if len(matches) != 1:
                raise ValueError(
                    f"{owner} bound target alias {alias!r} split into multiple physical parameters."
                )
            parameter = next(iter(matches.values()))
        aliases.append(parameter)
    parameter = aliases[0]
    if any(candidate is not parameter for candidate in aliases[1:]):
        raise ValueError(
            f"{owner} bound target aliases for {target.canonical_path!r} no longer share one identity."
        )
    return parameter


def _reduce_group(parameters: tuple[nn.Parameter, ...], *, group: dist.ProcessGroup | None) -> None:
    if not parameters or get_world_size(group) == 1:
        return

    for parameter in parameters:
        _validate_parameter_layout(parameter)

    presence = _presence_mask(parameters, group=group)
    active: list[nn.Parameter] = []
    for index, parameter in enumerate(parameters):
        if not presence[index]:
            continue
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        local_grad = _local_tensor(parameter.grad)
        if local_grad.is_sparse or not local_grad.is_floating_point():
            raise ValueError("Invalid gradient discovered after presence consensus.")
        active.append(parameter)
    if not active:
        return

    _bucketed_sum(active, group=group)


def _presence_mask(
    parameters: tuple[nn.Parameter, ...], *, group: dist.ProcessGroup | None
) -> list[bool]:
    """One all-reduce of presence flags for the whole owner schedule."""
    device = _local_tensor(parameters[0]).device
    flags = torch.tensor(
        [1.0 if parameter.grad is not None else 0.0 for parameter in parameters],
        device=device,
        dtype=torch.float32,
    )
    dist.all_reduce(flags, op=dist.ReduceOp.SUM, group=group)
    return [bool(value > 0) for value in flags.tolist()]


def _bucketed_sum(parameters: list[nn.Parameter], *, group: dist.ProcessGroup | None) -> None:
    """Flatten same-device local grads into one FP32 buffer, SUM once, write back."""
    locals_: list[torch.Tensor] = []
    sizes: list[int] = []
    for parameter in parameters:
        local = _local_tensor(parameter.grad)
        flat = local.detach().reshape(-1)
        locals_.append(local)
        sizes.append(flat.numel())

    if not sizes:
        return
    total = sum(sizes)
    device = locals_[0].device
    bucket = torch.empty(total, device=device, dtype=torch.float32)
    offset = 0
    for local, size in zip(locals_, sizes, strict=True):
        bucket[offset : offset + size].copy_(local.detach().reshape(-1).to(dtype=torch.float32))
        offset += size

    dist.all_reduce(bucket, op=dist.ReduceOp.SUM, group=group)

    offset = 0
    for local, size in zip(locals_, sizes, strict=True):
        reduced = bucket[offset : offset + size].view_as(local).to(dtype=local.dtype)
        local.copy_(reduced)
        offset += size


def _validate_parameter_layout(parameter: nn.Parameter) -> None:
    if not parameter.requires_grad:
        raise ValueError("Frozen parameter must not have a gradient SUM rule.")
    parameter_local = _local_tensor(parameter)
    grad = parameter.grad
    if grad is None:
        return
    grad_local = _local_tensor(grad)
    if grad_local.is_sparse:
        raise ValueError("Parameter gradient SUM does not support sparse gradients.")
    if not grad_local.is_floating_point():
        raise ValueError(f"Parameter gradient SUM requires floating gradients, got {grad_local.dtype}.")
    if tuple(grad_local.shape) != tuple(parameter_local.shape):
        raise ValueError(
            f"Gradient local shape {tuple(grad_local.shape)} is incompatible with parameter local shape "
            f"{tuple(parameter_local.shape)}."
        )
    if isinstance(parameter, DTensor) or isinstance(grad, DTensor):
        if not isinstance(parameter, DTensor) or not isinstance(grad, DTensor):
            raise ValueError("DTensor layout mismatch for parameter-gradient SUM.")
        if parameter.device_mesh != grad.device_mesh or parameter.placements != grad.placements:
            raise ValueError("DTensor placement mismatch for parameter-gradient SUM.")


def _native_ownership(parameter: nn.Parameter) -> str:
    if not isinstance(parameter, DTensor):
        return "none"
    return "partial" if any(type(placement).__name__ == "Partial" for placement in parameter.placements) else "none"


def _local_tensor(value: torch.Tensor) -> torch.Tensor:
    local = value.to_local() if isinstance(value, DTensor) else value
    wait = getattr(local, "wait", None)
    return wait() if callable(wait) else local


def clear_parameter_grad_schedule_cache() -> None:
    """Drop cached post-wrap parameter schedules (tests / re-parallelize)."""
    _SCHEDULE_CACHE.clear()


__all__ = [
    "clear_parameter_grad_schedule_cache",
    "reduce_cp_tp_parameter_grads",
]
