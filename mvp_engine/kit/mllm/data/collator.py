"""Batch collation for standard MLLM packed samples."""

from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence

from .media import MLLMMediaHandler
from .types import MLLM_METADATA_SCHEMA_VERSION


class MLLMBatchCollator:
    """Pad forward fields, merge media, and collect non-forward metadata."""

    def __init__(
        self,
        pad_token_id: int,
        media_handler: MLLMMediaHandler,
        *,
        ignore_index: int = -100,
    ) -> None:
        """Store padding values and modality-specific collation behavior."""
        self.pad_token_id = pad_token_id
        self.media_handler = media_handler
        self.ignore_index = ignore_index

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        """Collate model fields and nested packing/accounting metadata."""
        if not batch:
            raise ValueError("Cannot collate an empty MLLM batch.")
        row_metadata = []
        for sample in batch:
            metadata = sample.get("metadata")
            if not isinstance(metadata, dict):
                raise TypeError("Packed MLLM samples must include a metadata mapping.")
            if metadata.get("schema_version") != MLLM_METADATA_SCHEMA_VERSION:
                raise ValueError("Packed MLLM metadata schema version is unsupported.")
            if "attention_segment_ids" not in metadata:
                raise ValueError("Packed MLLM metadata must include attention_segment_ids.")
            if int(metadata.get("sample_count", 0)) <= 0:
                raise ValueError("Packed MLLM metadata must include a positive sample_count.")
            row_metadata.append(metadata)

        model_inputs: dict[str, Any] = {
            "input_ids": pad_sequence(
                [sample["input_ids"] for sample in batch],
                batch_first=True,
                padding_value=self.pad_token_id,
            ),
            "attention_mask": pad_sequence(
                [sample["attention_mask"] for sample in batch],
                batch_first=True,
                padding_value=0,
            ),
            "labels": pad_sequence(
                [sample["labels"] for sample in batch],
                batch_first=True,
                padding_value=self.ignore_index,
            ),
        }
        model_inputs.update(self.media_handler.collate(batch))

        attention_segment_ids = pad_sequence(
            [metadata["attention_segment_ids"] for metadata in row_metadata],
            batch_first=True,
            padding_value=0,
        )
        shift_labels = torch.nn.functional.pad(
            model_inputs["labels"][:, 1:],
            (0, 1),
            value=self.ignore_index,
        )
        same_segment = torch.nn.functional.pad(
            attention_segment_ids[:, 1:] == attention_segment_ids[:, :-1],
            (0, 1),
            value=False,
        )
        shift_labels = shift_labels.masked_fill(
            ~(same_segment & attention_segment_ids.ne(0)),
            self.ignore_index,
        )
        loss_token_count = int(shift_labels.ne(self.ignore_index).sum().item())
        if loss_token_count <= 0:
            raise ValueError("Collated MLLM batches must contain at least one loss token.")
        model_inputs["shift_labels"] = shift_labels
        model_inputs["metadata"] = {
            "schema_version": MLLM_METADATA_SCHEMA_VERSION,
            "attention_segment_ids": attention_segment_ids,
            "ignore_index": self.ignore_index,
            "input_token_count": int(model_inputs["attention_mask"].sum().item()),
            "loss_token_count": loss_token_count,
            "sample_count": sum(int(metadata["sample_count"]) for metadata in row_metadata),
            "sample_records": [list(metadata.get("sample_records", [])) for metadata in row_metadata],
            "sample_spans": [list(metadata.get("sample_spans", [])) for metadata in row_metadata],
        }
        return model_inputs
