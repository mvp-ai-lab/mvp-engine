"""Parallel plan provider for the Magic Transformer recipe."""

from __future__ import annotations

from mvp_engine.distributed.core.provider import ParallelPlanProvider


class MagicTransformerParallelPlanProvider(ParallelPlanProvider):
    """FSDP-only plan provider for the Magic Transformer recipe.

    All component specs are the empty defaults; the recipe relies on the
    default mesh resolving to FSDP without any recipe-specific rules.
    """


__all__ = ["MagicTransformerParallelPlanProvider"]
