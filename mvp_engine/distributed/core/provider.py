"""Explicit model-plan provider contract."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

import torch.nn as nn

if TYPE_CHECKING:
    from ..cp.plan import CPPlanSpec
    from ..dp._ddp_plan import DDPPlanSpec
    from ..dp._fsdp_plan import FSDPPrefetchPlan, FSDPPlanSpec
    from ..tp.plan import TPPlanSpec


@runtime_checkable
class ParallelPlanProvider(Protocol):
    """Provide all component intent and optional FSDP prefetch plans explicitly."""

    def build_ddp_plan_spec(self, model: nn.Module) -> "DDPPlanSpec":
        """Return the DDP rule specification for ``model``."""
        ...

    def build_fsdp_plan_spec(self, model: nn.Module) -> "FSDPPlanSpec":
        """Return the FSDP rule specification for ``model``."""
        ...

    def build_tp_plan_spec(self, model: nn.Module) -> "TPPlanSpec":
        """Return the TP rule specification for ``model``."""
        ...

    def build_cp_plan_spec(self, model: nn.Module) -> "CPPlanSpec":
        """Return the CP rule specification for ``model``."""
        ...

    def build_fsdp_prefetch_plan(self, model: nn.Module) -> "FSDPPrefetchPlan | None":
        """Return the typed FSDP prefetch plan, when one is supported."""
        ...


def require_parallel_plan_provider(provider: object) -> ParallelPlanProvider:
    """Validate and return an explicitly supplied plan provider."""
    if not isinstance(provider, ParallelPlanProvider):
        raise TypeError("provider must implement ParallelPlanProvider.")
    return provider


__all__ = ["ParallelPlanProvider"]
