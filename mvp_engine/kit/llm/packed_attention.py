"""Packed causal-attention helpers shared by LLM and MLLM kits."""

from __future__ import annotations

from typing import Any

import torch

from mvp_engine.distributed.cp.attention import supports_packed_varlen


def prepare_packed_attention_inputs(
    batch: dict[str, Any],
    *,
    position_ids: torch.Tensor | None,
    attn_implementation: str | None,
    mask_dtype: torch.dtype,
) -> dict[str, Any]:
    """Attach position IDs and backend-specific packed attention inputs."""
    attention_segment_ids = batch["metadata"]["attention_segment_ids"]
    if position_ids is not None:
        batch["position_ids"] = position_ids
    if supports_packed_varlen(attn_implementation):
        batch["attention_mask"] = None
        batch.update(build_packed_fa2_varlen_kwargs(attention_segment_ids))
    else:
        batch["attention_mask"] = build_packed_block_causal_mask(
            attention_segment_ids,
            dtype=mask_dtype,
        )
    return batch


def build_packed_fa2_varlen_kwargs(
    attention_segment_ids: torch.Tensor,
) -> dict[str, torch.Tensor | int]:
    """Build FlashAttention varlen arguments from packed segment IDs."""
    validate_packed_attention_segment_ids(attention_segment_ids)

    segment_lengths = []
    for row in attention_segment_ids:
        starts = torch.cat(
            [
                torch.zeros(1, device=row.device, dtype=torch.long),
                torch.nonzero(row[1:] != row[:-1], as_tuple=False).flatten() + 1,
            ]
        )
        ends = torch.cat(
            [
                starts[1:],
                torch.tensor([row.numel()], device=row.device, dtype=torch.long),
            ]
        )
        segment_lengths.append(ends - starts)

    if not segment_lengths:
        raise ValueError("attention_segment_ids must contain at least one token.")

    seqlens = torch.cat(segment_lengths).to(dtype=torch.int32)
    cu_seqlens = torch.zeros(
        seqlens.numel() + 1,
        device=attention_segment_ids.device,
        dtype=torch.int32,
    )
    cu_seqlens[1:] = torch.cumsum(seqlens, dim=0)
    max_length = int(seqlens.max().item())
    return {
        "cu_seq_lens_q": cu_seqlens,
        "cu_seq_lens_k": cu_seqlens,
        "max_length_q": max_length,
        "max_length_k": max_length,
    }


def build_packed_block_causal_mask(
    attention_segment_ids: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build a 4D additive causal mask that isolates packed segments."""
    validate_packed_attention_segment_ids(attention_segment_ids)

    batch_size, sequence_length = attention_segment_ids.shape
    token_positions = torch.arange(
        sequence_length,
        device=attention_segment_ids.device,
    )
    causal_mask = token_positions.unsqueeze(0) <= token_positions.unsqueeze(1)
    valid_tokens = attention_segment_ids.ne(0)
    same_segment = attention_segment_ids.unsqueeze(-1) == attention_segment_ids.unsqueeze(-2)
    allowed = valid_tokens.unsqueeze(-1) & valid_tokens.unsqueeze(-2) & same_segment & causal_mask.unsqueeze(0)

    attention_mask = torch.full(
        (batch_size, 1, sequence_length, sequence_length),
        torch.finfo(dtype).min,
        dtype=dtype,
        device=attention_segment_ids.device,
    )
    attention_mask.masked_fill_(allowed.unsqueeze(1), 0)
    return attention_mask


def validate_packed_attention_segment_ids(
    attention_segment_ids: torch.Tensor,
) -> None:
    """Require non-empty contiguous segments followed by optional padding."""
    if attention_segment_ids.ndim != 2:
        raise ValueError(f"Expected 2D attention_segment_ids, got shape {tuple(attention_segment_ids.shape)}.")

    for row in attention_segment_ids:
        valid_length = int(row.ne(0).sum().item())
        if valid_length <= 0:
            raise ValueError("Each packed attention row must contain at least one non-padding token.")
        active = row[:valid_length]
        if bool(active.eq(0).any().item()) or bool(row[valid_length:].ne(0).any().item()):
            raise ValueError("Packed attention padding must be a single zero-valued suffix.")
        if bool(active.lt(0).any().item()):
            raise ValueError("Packed attention segment IDs must be positive integers.")
        if active.unique_consecutive().numel() != active.unique().numel():
            raise ValueError("Each packed attention segment ID must occupy one contiguous run.")


__all__ = [
    "build_packed_block_causal_mask",
    "build_packed_fa2_varlen_kwargs",
    "prepare_packed_attention_inputs",
    "validate_packed_attention_segment_ids",
]
