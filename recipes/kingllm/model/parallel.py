"""kingllm parallel plan provider."""

from __future__ import annotations

import torch.nn as nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import Replicate, Shard

from mvp_engine.distributed.core.provider import ParallelPlanProvider
from mvp_engine.distributed.core.rules import ModuleRuleSpec, ModuleSelector
from mvp_engine.distributed.dp import FSDPAction, FSDPPlanSpec, FSDPPrefetchPlan
from mvp_engine.distributed.grad.plan import ParameterGradSumAction
from mvp_engine.distributed.tp import TPAction, TPPlacement, TPPlanSpec, TPPrepareAction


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

    def __init__(self, *, sequence_parallel: bool = False) -> None:
        self._sequence_parallel = sequence_parallel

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

        Sequence parallel shards ``[batch, seq, hidden]`` activations on
        dimension 1 only between decoder boundaries. Decoder RMSNorms consume
        local-token shards, while Q/K norms consume local TP head slices, so
        those replicated parameters require explicit tensor-mesh gradient SUMs.
        Embedding, final norm, and LM-head operate outside the boundaries on the
        full sequence and therefore must not be over-reduced.
        """
        sequence_rules = ()
        prepare_rules = ()
        sequence_grad_sums = ()
        if self._sequence_parallel:
            decoder_paths = tuple(
                path for path, module in model.named_modules() if module.__class__.__name__ == "Qwen3DecoderLayer"
            )
            if not decoder_paths:
                raise ValueError("KingLLM sequence parallelism requires at least one Qwen3DecoderLayer.")
            sequence_rules = (
                ModuleRuleSpec(
                    name="decoder_sequence_parallel",
                    selector=ModuleSelector(module_type="Qwen3DecoderLayer"),
                    action=TPAction(
                        placements=(
                            TPPlacement("input_layernorm", "sequence"),
                            TPPlacement("post_attention_layernorm", "sequence"),
                        ),
                        sequence_dim=1,
                    ),
                    expect="one_or_more",
                ),
            )
            sequence_grad_sums = (
                ModuleRuleSpec(
                    name="decoder_norm_sequence_grad_sum",
                    selector=ModuleSelector(module_type="Qwen3DecoderLayer"),
                    action=ParameterGradSumAction(
                        parameter_paths=("input_layernorm.weight", "post_attention_layernorm.weight"),
                    ),
                    expect="one_or_more",
                ),
            )
            if len(decoder_paths) == 1:
                prepare_rules = (
                    ModuleRuleSpec(
                        name="decoder_sequence_input_output",
                        selector=ModuleSelector(path=decoder_paths[0]),
                        action=TPPrepareAction(
                            input_layouts=Replicate(),
                            desired_input_layouts=Shard(1),
                            output_layouts=Shard(1),
                            desired_output_layouts=Replicate(),
                            use_local_input=True,
                            use_local_output=True,
                        ),
                    ),
                )
            else:
                prepare_rules = (
                    ModuleRuleSpec(
                        name="first_decoder_sequence_input",
                        selector=ModuleSelector(path=decoder_paths[0]),
                        action=TPPrepareAction(
                            input_layouts=Replicate(),
                            desired_input_layouts=Shard(1),
                            use_local_input=True,
                        ),
                    ),
                    ModuleRuleSpec(
                        name="last_decoder_sequence_output",
                        selector=ModuleSelector(path=decoder_paths[-1]),
                        action=TPPrepareAction(
                            output_layouts=Shard(1),
                            desired_output_layouts=Replicate(),
                            use_local_output=True,
                        ),
                    ),
                )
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
                        sequence_dim=1,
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
                        sequence_dim=1,
                    ),
                    expect="one_or_more",
                ),
                *sequence_rules,
            ),
            prepare_rules=prepare_rules,
            parameter_grad_sums=(
                ModuleRuleSpec(
                    name="qk_norm_tp_grad_sum",
                    selector=ModuleSelector(module_type="Qwen3Attention"),
                    action=ParameterGradSumAction(
                        parameter_paths=("q_norm.weight", "k_norm.weight"),
                    ),
                    expect="one_or_more",
                ),
                *sequence_grad_sums,
            ),
        )


__all__ = [
    "KingllmParallelPlanProvider",
    "apply_fsdp2_contiguous_prefetching",
]
