"""Aggregate component plan builder."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch.nn as nn

from .mesh import ParallelMesh
from .plan import ParallelPlan
from .provider import ParallelPlanProvider


def build_parallel_plan(
    model: nn.Module, mesh: ParallelMesh, config: Mapping[str, Any], provider: ParallelPlanProvider
) -> ParallelPlan:
    """Delegate component plan construction and aggregate the resulting plans.

    TP/CP activation is decided solely by the resolved ``ParallelMesh``: a
    component plan is built only when its mesh dimension has resolved size > 1
    (the mesh resolves YAML ``-1`` against the runtime world size).
    """
    if not isinstance(model, nn.Module) or not isinstance(mesh, ParallelMesh) or not isinstance(config, Mapping):
        raise TypeError("build_parallel_plan requires a module, ParallelMesh, and mapping config.")
    data_config = config["data_parallel"]
    tensor_config = config.get("tensor_parallel", {})
    context_config = config.get("context_parallel", {})
    from ..cp.plan import build_cp_plan
    from ..tp.plan import build_tp_plan

    active_mesh_dims = {name for name in mesh.dim_names if mesh.dim_size(name) > 1}
    fsdp_active = bool(set(mesh.fsdp.dim_names).difference(mesh.ddp.dim_names).intersection(active_mesh_dims))
    if fsdp_active:
        from ..dp._fsdp_plan import build_fsdp_plan

        dp_plan = build_fsdp_plan(model, data_config, provider)
    else:
        from ..dp._ddp_plan import build_ddp_plan

        dp_plan = build_ddp_plan(model, data_config, provider)

    tp_plan = build_tp_plan(model, tensor_config, provider) if mesh.dim_size("tensor") > 1 else None
    cp_plan = build_cp_plan(model, context_config, provider) if mesh.dim_size("context") > 1 else None

    return ParallelPlan(
        mesh,
        dp_plan,
        tp_plan,
        cp_plan,
    )


__all__ = ["build_parallel_plan"]
