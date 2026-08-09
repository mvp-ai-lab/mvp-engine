"""Explicit CP then TP parameter-gradient SUM runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor, Partial, Replicate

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
            matches = {id(parameter): parameter for path, parameter in named if path.endswith(f".{alias}")}
            if not matches:
                raise ValueError(
                    f"{owner} bound target lost pre-wrap alias {alias!r} for {target.canonical_path!r} after wrapping."
                )
            if len(matches) != 1:
                raise ValueError(f"{owner} bound target alias {alias!r} split into multiple physical parameters.")
            parameter = next(iter(matches.values()))
        aliases.append(parameter)
    parameter = aliases[0]
    if any(candidate is not parameter for candidate in aliases[1:]):
        raise ValueError(f"{owner} bound target aliases for {target.canonical_path!r} no longer share one identity.")
    return parameter


def _reduce_group(parameters: tuple[nn.Parameter, ...], *, group: dist.ProcessGroup | None) -> None:
    if not parameters or get_world_size(group) == 1:
        return

    for parameter in parameters:
        _validate_parameter_layout(parameter)

    presence, needs_sum = _presence_mask(parameters, group=group)
    active: list[nn.Parameter] = []
    for index, parameter in enumerate(parameters):
        if not presence[index]:
            continue
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        local_grad = _local_tensor(parameter.grad)
        if local_grad.is_sparse or not local_grad.is_floating_point():
            raise ValueError("Invalid gradient discovered after presence consensus.")
        if needs_sum[index] > 0:
            active.append(parameter)
    if not active:
        return

    _bucketed_sum(active, group=group)
    for parameter in active:
        _finalize_partial_grad(parameter, group=group)


def _presence_mask(
    parameters: tuple[nn.Parameter, ...], *, group: dist.ProcessGroup | None
) -> tuple[list[float], list[float]]:
    """One all-reduce of presence flags and per-parameter SUM-need votes.

    The second flag makes the ``_needs_group_sum`` decision unanimous across the
    group: any rank voting "needs SUM" forces every rank to participate, so a
    rank-local placement mismatch (e.g. a missing grad synthesized with the
    parameter's finalized placement while a peer still holds ``Partial(sum)``)
    can never split the group and hang the bucket all-reduce.
    """
    device = _local_tensor(parameters[0]).device
    flags = torch.tensor(
        [
            [1.0 if parameter.grad is not None else 0.0, 1.0 if _needs_group_sum(parameter, group=group) else 0.0]
            for parameter in parameters
        ],
        device=device,
        dtype=torch.float32,
    )
    dist.all_reduce(flags, op=dist.ReduceOp.SUM, group=group)
    return flags[:, 0].tolist(), flags[:, 1].tolist()


def _needs_group_sum(parameter: nn.Parameter, *, group: dist.ProcessGroup | None) -> bool:
    """Whether this rank's grad still requires the explicit group SUM.

    FSDP2 finalizes the tensor-parallel ``Partial(sum)`` of DTensor parameters
    during backward (its post-backward path redistributes partials over the
    TP mesh dim), so SUMming such a grad over the tensor group again would
    double-count it. Detection is placement-based on the mesh dimensions whose
    process group matches ``group`` exactly: a non-Partial placement there means
    the group contribution is already included. Plain (non-DTensor) grads
    always need the explicit SUM because their per-rank partiality is
    invisible. Size-one mesh dimensions never match, since their group cannot
    equal a larger reduce group.
    """
    grad = parameter.grad
    if grad is None:
        return True
    if not isinstance(grad, DTensor) or not isinstance(parameter, DTensor):
        return True
    matched = _matched_group_dims(grad.device_mesh, group)
    if not matched:
        # The group is not a mesh dimension of this grad, so its contribution
        # is invisible to the DTensor and still needs the explicit SUM.
        return True
    for dimension in matched:
        placement = grad.placements[dimension]
        if isinstance(placement, Partial):
            if placement.reduce_op == "sum":
                return True
            raise ValueError("Parameter gradient SUM supports only Partial(sum) gradients.")
        # Replicate/Shard placements there are owned by torch or FSDP2 and are
        # already finalized over this group.
    return False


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
        if parameter.device_mesh != grad.device_mesh:
            raise ValueError("DTensor placement mismatch for parameter-gradient SUM.")
        for parameter_placement, grad_placement in zip(parameter.placements, grad.placements, strict=True):
            if parameter_placement == grad_placement:
                continue
            if (
                isinstance(parameter_placement, Replicate)
                and isinstance(grad_placement, Partial)
                and grad_placement.reduce_op == "sum"
            ):
                # Sequence-parallel ranks see only their local sequence-slice
                # contribution: a replicated parameter legitimately carries a
                # Partial(sum) gradient that the explicit SUM finalizes.
                continue
            raise ValueError("DTensor placement mismatch for parameter-gradient SUM.")


def _finalize_partial_grad(parameter: nn.Parameter, *, group: dist.ProcessGroup | None) -> None:
    """Rewrite Partial(sum) grad placements back to the parameter's placements.

    ``_bucketed_sum`` already wrote the fully reduced local values, so this only
    re-wraps the same local storage with the finalized placements on mesh dims
    whose process group matches ``group`` exactly; otherwise the optimizer
    would reduce the same Partial(sum) gradient a second time. Other dims keep
    their Partial placement for a later SUM.

    The grad is replaced with a fresh DTensor via ``from_local`` on purpose:
    mutating the existing grad spec in place would corrupt the cached specs
    shared with the DTensor sharding-propagation machinery and silently break
    later backward passes. Global shape/stride are passed explicitly so that
    unchanged sharded dims keep their exact logical metadata.
    """
    grad = parameter.grad
    if grad is None or not isinstance(grad, DTensor) or not isinstance(parameter, DTensor):
        return
    if grad.placements == parameter.placements:
        return
    new_placements = list(grad.placements)
    for dimension in _matched_group_dims(grad.device_mesh, group):
        if not isinstance(grad.placements[dimension], Partial):
            continue
        parameter_placement = parameter.placements[dimension]
        if not isinstance(parameter_placement, Replicate):
            raise ValueError("DTensor placement mismatch for parameter-gradient SUM.")
        new_placements[dimension] = parameter_placement
    if tuple(new_placements) == grad.placements:
        return
    parameter.grad = DTensor.from_local(
        _local_tensor(grad),
        grad.device_mesh,
        tuple(new_placements),
        run_check=False,
        shape=grad.shape,
        stride=grad.stride(),
    )


def _matched_group_dims(mesh: Any, group: dist.ProcessGroup | None) -> list[int]:
    """Mesh dimensions whose process group exactly matches ``group``."""
    if group is None:
        return []
    group_ranks = frozenset(dist.get_process_group_ranks(group))
    return [
        dimension
        for dimension in range(mesh.ndim)
        if frozenset(dist.get_process_group_ranks(mesh.get_group(dimension))) == group_ranks
    ]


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
