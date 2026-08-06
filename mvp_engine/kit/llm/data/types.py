"""Shared text-LM data type definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict

import torch

LLM_METADATA_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class LLMSegment:
    """One ordered text segment and whether it contributes supervised loss."""

    type: str
    loss: bool
    value: Any


class SampleSpan(TypedDict):
    """One token range mapped to a local sample record."""

    token_start: int
    token_end: int
    sample_record_index: int


class BatchMetadata(TypedDict):
    """Non-forward fields attached to one collated text-LM batch."""

    schema_version: int
    attention_segment_ids: torch.Tensor
    isolate_samples: bool
    ignore_index: int
    input_token_count: int
    loss_token_count: int
    sample_count: int
    token_source_ids: NotRequired[torch.Tensor]
    loss_token_source_ids: NotRequired[torch.Tensor]
    source_input_token_counts: NotRequired[torch.Tensor]
    source_loss_token_counts: NotRequired[torch.Tensor]
    sample_records: NotRequired[list[list[dict[str, Any]]]]
    sample_spans: NotRequired[list[list[SampleSpan]]]
    global_pack_indices: NotRequired[list[int | None]]


class ModelInputs(TypedDict):
    """Model-forward tensors plus one nested non-forward metadata mapping."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor | None
    labels: torch.Tensor
    shift_labels: torch.Tensor
    metadata: BatchMetadata
    position_ids: NotRequired[torch.Tensor]
    cu_seq_lens_q: NotRequired[torch.Tensor]
    cu_seq_lens_k: NotRequired[torch.Tensor]
    max_length_q: NotRequired[int]
    max_length_k: NotRequired[int]
