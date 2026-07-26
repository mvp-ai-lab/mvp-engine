"""Parallel plan provider for the ViT classification recipe."""

from __future__ import annotations

import torch.nn as nn

from mvp_engine.distributed.core.rules import ModuleRuleSpec, ModuleSelector
from mvp_engine.distributed.cp.plan import CPPlanSpec
from mvp_engine.distributed.dp._ddp_plan import DDPPlanSpec
from mvp_engine.distributed.dp._fsdp_plan import (
    FSDPAction,
    FSDPPlanSpec,
    FSDPPrefetchPlan,
)
from mvp_engine.distributed.tp.plan import TPPlanSpec


class ViTClassificationParallelPlanProvider:
    """Provide FSDP wrapping and full-precision normalization rules for ViT."""

    def build_fsdp_plan_spec(self, model: nn.Module) -> FSDPPlanSpec:
        """Return FSDP rules for ViT encoder blocks and LayerNorm modules."""
        return FSDPPlanSpec(
            rules=(
                ModuleRuleSpec(
                    name="vit_encoder_layers",
                    selector=ModuleSelector(module_type="ViTLayer"),
                    action=FSDPAction(wrap=True, precision="default"),
                    expect="one_or_more",
                ),
                ModuleRuleSpec(
                    name="layer_norms",
                    selector=ModuleSelector(module_type="LayerNorm"),
                    action=FSDPAction(wrap=True, precision="full"),
                    expect="one_or_more",
                ),
            )
        )


__all__ = ["ViTClassificationParallelPlanProvider"]
