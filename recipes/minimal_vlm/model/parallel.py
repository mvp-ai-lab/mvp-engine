"""Parallel plan provider for the minimal VLM recipe."""

from __future__ import annotations

import torch.nn as nn

from mvp_engine.distributed.core.provider import ParallelPlanProvider
from mvp_engine.distributed.core.rules import ModuleRuleSpec, ModuleSelector
from mvp_engine.distributed.dp._fsdp_plan import FSDPAction, FSDPPlanSpec


class MinimalVLMParallelPlanProvider(ParallelPlanProvider):
    """FSDP-only plan provider for the minimal VLM recipe.

    Only ``build_fsdp_plan_spec`` is overridden; DDP/TP/CP use the empty
    defaults inherited from ``ParallelPlanProvider`` and never run because the
    recipe always resolves to an FSDP mesh.
    """

    def build_fsdp_plan_spec(self, model: nn.Module) -> FSDPPlanSpec:
        """Return FSDP rules for Qwen3-VL decoder layers and vision blocks."""
        return FSDPPlanSpec(
            rules=(
                ModuleRuleSpec(
                    name="decoder_layers",
                    selector=ModuleSelector(module_type="Qwen3VLTextDecoderLayer"),
                    action=FSDPAction(wrap=True, precision="default"),
                    expect="one_or_more",
                ),
                ModuleRuleSpec(
                    name="vision_blocks",
                    selector=ModuleSelector(module_type="Qwen3VLVisionBlock"),
                    action=FSDPAction(wrap=True, precision="default"),
                    expect="one_or_more",
                ),
            )
        )


__all__ = ["MinimalVLMParallelPlanProvider"]
