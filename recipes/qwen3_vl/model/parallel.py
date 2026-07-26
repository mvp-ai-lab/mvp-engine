"""Qwen3-VL parallel plan provider."""

from __future__ import annotations

import torch.nn as nn

from mvp_engine.distributed.core.provider import ParallelPlanProvider
from mvp_engine.distributed.core.rules import ModuleRuleSpec, ModuleSelector
from mvp_engine.distributed.dp._fsdp_plan import FSDPAction, FSDPPlanSpec


class Qwen3VLParallelPlanProvider(ParallelPlanProvider):
    """FSDP-only plan provider for the Qwen3-VL recipe."""

    def build_fsdp_plan_spec(self, model: nn.Module) -> FSDPPlanSpec:
        """Return FSDP rules for Qwen3-VL text decoder layers and vision blocks."""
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


__all__ = ["Qwen3VLParallelPlanProvider"]
