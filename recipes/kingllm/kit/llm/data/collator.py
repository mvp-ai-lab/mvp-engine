"""Recipe-local batch collation with token-source observation."""

from __future__ import annotations

from typing import Any

import torch

from mvp_engine.kit.llm.data.collator import LLMBatchCollator


class KingllmBatchCollator(LLMBatchCollator):
    """Validate source IDs and derive per-source input/loss token counts."""

    def __init__(
        self,
        pad_token_id: int,
        *,
        ignore_index: int = -100,
        source_count: int,
    ) -> None:
        """Store padding values and source-count validation."""
        super().__init__(pad_token_id, ignore_index=ignore_index)
        if source_count <= 0:
            raise ValueError("source_count must be positive.")
        self.source_count = int(source_count)

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        """Collate packs and derive compact source observation vectors."""
        model_inputs = super().__call__(batch)
        metadata = model_inputs["metadata"]
        source_ids = metadata["token_source_ids"]

        input_source_ids = source_ids[model_inputs["attention_mask"].ne(0)]
        shifted_source_ids = torch.nn.functional.pad(
            source_ids[:, 1:],
            (0, 1),
            value=-1,
        )
        loss_source_ids = shifted_source_ids[model_inputs["shift_labels"].ne(self.ignore_index)]

        metadata["source_input_token_counts"] = torch.bincount(
            input_source_ids,
            minlength=self.source_count,
        )
        metadata["loss_token_source_ids"] = shifted_source_ids.masked_fill(
            model_inputs["shift_labels"].eq(self.ignore_index),
            -1,
        )
        metadata["source_loss_token_counts"] = torch.bincount(
            loss_source_ids,
            minlength=self.source_count,
        )
        return model_inputs
