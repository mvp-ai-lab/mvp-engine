"""Packed text causal-LM model-input preparation."""

from __future__ import annotations

from typing import Any

import torch

from .packed_attention import prepare_packed_attention_inputs


def prepare_packed_text_model_inputs(
    batch: dict[str, Any],
    *,
    attn_implementation: str | None,
    mask_dtype: torch.dtype,
) -> dict[str, Any]:
    """Prepare packed text attention inputs.

    The batch metadata selects sample isolation. Position IDs are attached by
    the data pipeline when isolation is enabled; otherwise the model builds
    continuous positions.
    """
    metadata = batch["metadata"]
    isolate_samples = metadata.get("isolate_samples")
    if not isinstance(isolate_samples, bool):
        raise TypeError("Packed text metadata must include boolean isolate_samples.")
    if not isolate_samples:
        batch.pop("position_ids", None)
        has_padding = int(metadata["input_token_count"]) != int(batch["input_ids"].numel())
        if attn_implementation == "flash_attention_2" and not has_padding:
            batch["attention_mask"] = None
        return batch
    return prepare_packed_attention_inputs(
        batch,
        position_ids=batch.get("position_ids"),
        attn_implementation=attn_implementation,
        mask_dtype=mask_dtype,
    )


__all__ = ["prepare_packed_text_model_inputs"]
