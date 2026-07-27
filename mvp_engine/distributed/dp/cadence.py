"""Data-parallel reduction cadence decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ._ddp_plan import DDPPlan, GradientReductionInterval
from ._fsdp_plan import FSDPPlan

if TYPE_CHECKING:
    from ..core.mesh import ParallelMesh


@dataclass(frozen=True, slots=True)
class DPReductionCompletion:
    """DP collectives to enable for this microbatch."""

    backend: Literal["ddp", "fsdp", "hsdp"]
    ddp_all_reduce: bool = False
    reduce_scatter: bool = False
    replica_all_reduce: bool = False


def reduction_completion(
    dp_plan: DDPPlan | FSDPPlan,
    mesh: "ParallelMesh",
    *,
    completed_microbatches: int,
    window_closed: bool,
) -> DPReductionCompletion:
    """Return which DP collectives should run for this microbatch."""
    if not isinstance(dp_plan, (DDPPlan, FSDPPlan)):
        raise TypeError("reduction_completion requires a genuine DDPPlan or FSDPPlan.")
    if completed_microbatches < 1:
        raise ValueError("completed_microbatches must be positive.")

    interval = dp_plan.gradient_reduction_interval
    if dp_plan.backend == "ddp":
        due = _due(interval, completed_microbatches, window_closed=window_closed, every_step_if_auto=False)
        return DPReductionCompletion("ddp", ddp_all_reduce=due)

    active = {name for name in mesh.dim_names if mesh.dim_size(name) > 1}
    hsdp = (
        bool(set(mesh.fsdp.dim_names).difference(mesh.ddp.dim_names).intersection(active)) and mesh.ddp.world_size > 1
    )
    if hsdp:
        reduce_scatter = _due(interval, completed_microbatches, window_closed=window_closed, every_step_if_auto=True)
        return DPReductionCompletion(
            "hsdp",
            reduce_scatter=reduce_scatter,
            replica_all_reduce=window_closed,
        )

    due = _due(interval, completed_microbatches, window_closed=window_closed, every_step_if_auto=True)
    return DPReductionCompletion("fsdp", reduce_scatter=due)


def _due(
    interval: GradientReductionInterval,
    completed: int,
    *,
    window_closed: bool,
    every_step_if_auto: bool,
) -> bool:
    if interval == "auto":
        return True if every_step_if_auto else window_closed
    if interval == "window":
        return window_closed
    return window_closed or completed % interval == 0


__all__ = ["DPReductionCompletion", "reduction_completion"]
