"""Explicit model-plan provider contract."""

from __future__ import annotations

import torch.nn as nn


class ParallelPlanProvider:
    """Base class for recipe plan providers.

    Each ``build_*`` method returns an empty component spec by default.
    Subclasses override only the methods for the parallel modes they actually
    support; unsupported modes never run because the resolved mesh keeps the
    corresponding dimension at 1.
    """

    def build_ddp_plan_spec(self, model: nn.Module):
        """Return the DDP rule specification for ``model``."""
        from ..dp._ddp_plan import DDPPlanSpec

        return DDPPlanSpec()

    def build_fsdp_plan_spec(self, model: nn.Module):
        """Return the FSDP rule specification for ``model``."""
        from ..dp._fsdp_plan import FSDPPlanSpec

        return FSDPPlanSpec()

    def build_tp_plan_spec(self, model: nn.Module):
        """Return the TP rule specification for ``model``."""
        from ..tp.plan import TPPlanSpec

        return TPPlanSpec()

    def build_cp_plan_spec(self, model: nn.Module):
        """Return the CP rule specification for ``model``."""
        from ..cp.plan import CPPlanSpec

        return CPPlanSpec()

    def build_fsdp_prefetch_plan(self, model: nn.Module):
        """Return the typed FSDP prefetch plan, when one is supported."""
        return None


def require_parallel_plan_provider(provider: object) -> ParallelPlanProvider:
    """Validate and return an explicitly supplied plan provider."""
    if not isinstance(provider, ParallelPlanProvider):
        raise TypeError("provider must be a ParallelPlanProvider subclass.")
    return provider


__all__ = ["ParallelPlanProvider"]
