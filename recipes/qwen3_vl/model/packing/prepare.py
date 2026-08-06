"""Prepare canonical packed Qwen3-VL batches for model forward."""

from typing import Any

import torch

from mvp_engine.kit.llm import prepare_packed_attention_inputs

from .qwen3_vl import build_qwen3_vl_packed_position_ids


def prepare_packed_model_inputs(
    batch: dict[str, Any],
    *,
    model_config: Any,
    attn_implementation: str | None,
    mask_dtype: torch.dtype,
) -> dict[str, Any]:
    """Add Qwen3-VL position IDs and shared packed attention inputs."""
    attention_segment_ids = batch["metadata"]["attention_segment_ids"]
    position_ids = build_qwen3_vl_packed_position_ids(
        input_ids=batch["input_ids"],
        attention_segment_ids=attention_segment_ids,
        image_grid_thw=batch.get("image_grid_thw"),
        model_config=model_config,
    )
    return prepare_packed_attention_inputs(
        batch,
        position_ids=position_ids,
        attn_implementation=attn_implementation,
        mask_dtype=mask_dtype,
    )


__all__ = ["prepare_packed_model_inputs"]
