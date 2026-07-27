"""Context-parallel runtime application and mutation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .attention import _HF_QKV_LAYOUT, _NATIVE_QKV_LAYOUT, UlyssesSPAttention


def apply_cp_plan(model: nn.Module, cp_mesh: Any, plan: Any) -> nn.Module:
    """Apply only bound CP actions from ``plan`` after preflight succeeds."""
    from transformers.modeling_utils import AttentionInterface

    attention = UlyssesSPAttention(
        cp_mesh=cp_mesh,
        attn_implementation=plan.parallel_args.attn_implementation,
    )
    module_qkv_layouts: dict[int, str] = {}

    def ulysses_sp_attention(
        module: nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        scaling: float | None = None,
        dropout: float = 0.0,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
            raise ValueError(
                "Ulysses SP attention expects 4D query/key/value tensors, "
                f"got {tuple(query.shape)}, {tuple(key.shape)}, {tuple(value.shape)}."
            )

        qkv_layout = module_qkv_layouts.get(id(module), _NATIVE_QKV_LAYOUT)
        if qkv_layout == _HF_QKV_LAYOUT:
            query = query.transpose(1, 2).contiguous()
            key = key.transpose(1, 2).contiguous()
            value = value.transpose(1, 2).contiguous()

        return (
            attention(
                query,
                key,
                value,
                attention_mask=attention_mask,
                cu_seq_lens_q=kwargs.get("cu_seq_lens_q"),
                cu_seq_lens_k=kwargs.get("cu_seq_lens_k"),
                max_length_q=kwargs.get("max_length_q"),
                max_length_k=kwargs.get("max_length_k"),
                dropout_p=dropout,
                scaling=scaling,
                is_causal=bool(kwargs.get("is_causal", getattr(module, "is_causal", True))),
                window_size=kwargs.get("window_size", (-1, -1)),
                softcap=float(kwargs.get("softcap", 0.0)),
                alibi_slopes=kwargs.get("alibi_slopes"),
                deterministic=bool(kwargs.get("deterministic", False)),
                return_attn_probs=bool(kwargs.get("return_attn_probs", False)),
            ),
            None,
        )

    AttentionInterface._global_mapping["ulysses_sp"] = ulysses_sp_attention
    for rule in plan.rules:
        for module in rule.selector.modules:
            module_qkv_layouts[id(module)] = rule.action.qkv_layout
            module.config._attn_implementation = "ulysses_sp"

    return model


__all__ = ["apply_cp_plan"]
