"""Build, preflight, apply, and bind immutable parallel plans."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch.nn as nn

from .core.binding import establish_model_plan_binding, is_model_bound
from .core.builder import build_parallel_plan
from .core.mesh import ParallelMesh
from .core.plan import ParallelPlan
from .core.provider import ParallelPlanProvider, require_parallel_plan_provider
from .cp import plan as cp_plan
from .cp.cp import apply_cp_plan
from .dp import _ddp_plan as ddp_plan
from .dp import _fsdp_plan as fsdp_plan
from .dp.ddp import apply_ddp_plan
from .dp.fsdp import apply_fsdp_plan
from .tp import plan as tp_plan
from .tp.tp import apply_tp_plan


def parallelize_model(
    model: nn.Module,
    mesh: ParallelMesh,
    config: Mapping[str, Any],
    provider: ParallelPlanProvider,
) -> tuple[nn.Module, ParallelPlan]:
    """Return the only valid model/plan pair for a parallelized model.

    The plan is fully bound and every backend capability is checked before the
    first model or global-runtime mutation.
    """
    if is_model_bound(model):
        raise ValueError("Model is already bound to a parallel plan.")
    provider = require_parallel_plan_provider(provider)
    plan = build_parallel_plan(model, mesh, config, provider)
    _preflight(model, plan)

    parallelized_model = model
    if plan.cp is not None:
        apply_cp_plan(model, mesh.cp.mesh, plan.cp)
    if plan.tp is not None:
        apply_tp_plan(model, mesh.tp.mesh, plan.tp)
    if isinstance(plan.dp, fsdp_plan.FSDPPlan):
        parallelized_model = apply_fsdp_plan(model, mesh.fsdp.mesh, plan.dp)
    else:
        parallelized_model = apply_ddp_plan(
            model, mesh.ddp.mesh, mesh.ddp.group, mesh.ddp.world_size, plan.dp
        )
    establish_model_plan_binding(parallelized_model, plan)
    return parallelized_model, plan


def _preflight(model: nn.Module, plan: ParallelPlan) -> None:
    if plan.tp is not None:
        tp_plan.validate_tp_plan(plan.mesh.tp.mesh, plan.tp)
    if plan.cp is not None:
        cp_plan.validate_cp_plan(plan.mesh.cp.mesh, plan.cp)
    if isinstance(plan.dp, fsdp_plan.FSDPPlan):
        fsdp_plan.validate_fsdp_plan(plan.mesh.fsdp.mesh, plan.dp)
    else:
        ddp_plan.validate_ddp_plan(plan.mesh.ddp.mesh, plan.mesh.ddp.world_size, plan.dp)
    plan.validate()


__all__ = ["parallelize_model"]
