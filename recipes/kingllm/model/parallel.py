"""kingllm parallel plan provider."""

from __future__ import annotations

import torch.nn as nn
from torch.distributed.fsdp import FSDPModule

from mvp_engine.distributed.core.provider import ParallelPlanProvider
from mvp_engine.distributed.core.rules import ModuleRuleSpec, ModuleSelector
from mvp_engine.distributed.dp import FSDPAction, FSDPPlanSpec, FSDPPrefetchPlan
from mvp_engine.distributed.grad.plan import ParameterGradSumAction
from mvp_engine.distributed.tp import TPAction, TPPlacement, TPPlanSpec


def apply_fsdp2_contiguous_prefetching(model: nn.Module) -> None:
    """Install one-step contiguous forward/backward prefetch on Qwen3 decoder layers.

    Called after FSDP2 wrapping. Each layer prefetches the next layer in forward
    and the previous layer in backward (rolling/contiguous strategy).
    """
    if getattr(model, "_fsdp2_prefetching_configured", False):
        return

    backbone = getattr(model, "model", None)
    layer_modules = getattr(backbone, "layers", None) if backbone is not None else None
    if isinstance(layer_modules, nn.ModuleList) and len(layer_modules) > 0:
        layers = list(layer_modules)
    else:
        layers = [module for module in model.modules() if module.__class__.__name__ == "Qwen3DecoderLayer"]

    if len(layers) < 2:
        model._fsdp2_prefetching_configured = True
        return

    for layer in layers:
        if not isinstance(layer, FSDPModule):
            raise TypeError(
                "kingllm FSDP prefetch expects Qwen3DecoderLayer modules to be FSDP2-wrapped "
                f"(got {type(layer).__name__})."
            )

    for idx, layer in enumerate(layers):
        if idx + 1 < len(layers):
            layer.set_modules_to_forward_prefetch([layers[idx + 1]])
        if idx > 0:
            layer.set_modules_to_backward_prefetch([layers[idx - 1]])

    model._fsdp2_prefetching_configured = True


class KingllmParallelPlanProvider(ParallelPlanProvider):
    """FSDP + TP + contiguous FSDP2 prefetch provider for the kingllm (Qwen3) recipe."""

    def build_fsdp_plan_spec(self, model: nn.Module) -> FSDPPlanSpec:
        """Return FSDP rules for Qwen3 decoder layers."""
        return FSDPPlanSpec(
            rules=(
                ModuleRuleSpec(
                    name="decoder_layers",
                    selector=ModuleSelector(module_type="Qwen3DecoderLayer"),
                    action=FSDPAction(wrap=True, precision="default"),
                    expect="one_or_more",
                ),
            )
        )

    def build_fsdp_prefetch_plan(self, model: nn.Module) -> FSDPPrefetchPlan:
        """Return contiguous layer-to-layer FSDP2 prefetch edges for Qwen3 stacks."""
        return FSDPPrefetchPlan(
            apply=apply_fsdp2_contiguous_prefetching,
            strategy="contiguous",
        )

    def build_tp_plan_spec(self, model: nn.Module) -> TPPlanSpec:
        """Return TP rules for Qwen3 attention and gated MLP linears.

        Qwen3Attention reshapes Q/K/V with ``head_dim`` and an inferred head
        count (``-1``), so local head metadata needs no postprocess after
        column-parallel sharding. GQA groups stay valid when both attention and
        KV head counts are divisible by the TP size.

        ``parameter_grad_sums`` keeps replicated parameters whose gradients are
        partial per TP rank in sync: per-head Q/K norms (``q_norm``/``k_norm``)
        operate on the local column-sharded Q/K slices, so every rank
        accumulates gradients only for its local heads; the engine SUMs them
        over the TP group before the optimizer step. Decoder layer norms are
        excluded: their input and the input-side gradients of the column
        projections are replicated over TP ranks, so their gradients are
        already rank-identical and a SUM would over-scale them (empirically
        verified on the FSDP2 + TP and DDP + TP paths).
        """
        return TPPlanSpec(
            rules=(
                ModuleRuleSpec(
                    name="attention_tp",
                    selector=ModuleSelector(module_type="Qwen3Attention"),
                    action=TPAction(
                        placements=(
                            TPPlacement("q_proj", "col"),
                            TPPlacement("k_proj", "col"),
                            TPPlacement("v_proj", "col"),
                            TPPlacement("o_proj", "row"),
                        ),
                    ),
                    expect="one_or_more",
                ),
                ModuleRuleSpec(
                    name="mlp_tp",
                    selector=ModuleSelector(module_type="Qwen3MLP"),
                    action=TPAction(
                        placements=(
                            TPPlacement("gate_proj", "col"),
                            TPPlacement("up_proj", "col"),
                            TPPlacement("down_proj", "row"),
                        ),
                    ),
                    expect="one_or_more",
                ),
            ),
            parameter_grad_sums=(
                ModuleRuleSpec(
                    name="qk_norm_tp_grad_sum",
                    selector=ModuleSelector(module_type="Qwen3Attention"),
                    action=ParameterGradSumAction(
                        parameter_paths=("q_norm.weight", "k_norm.weight"),
                    ),
                    expect="one_or_more",
                ),
            ),
        )


__all__ = [
    "KingllmParallelPlanProvider",
    "apply_fsdp2_contiguous_prefetching",
]
