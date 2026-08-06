"""Batch collation for standard packed text-only LM samples."""

from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence

from .types import LLM_METADATA_SCHEMA_VERSION, ModelInputs


class LLMBatchCollator:
    """Pad model fields and collect all non-forward values under ``metadata``."""

    def __init__(self, pad_token_id: int, *, ignore_index: int = -100) -> None:
        """Store padding values used during batch collation."""
        self.pad_token_id = int(pad_token_id)
        self.ignore_index = int(ignore_index)

    def __call__(self, batch: list[dict[str, Any]]) -> ModelInputs:
        """Collate packed rows into forward tensors and nested metadata."""
        if not batch:
            raise ValueError("Cannot collate an empty LLM batch.")

        row_metadata = [sample["metadata"] for sample in batch]

        isolate_samples = bool(row_metadata[0]["isolate_samples"])
        if any(bool(metadata["isolate_samples"]) != isolate_samples for metadata in row_metadata[1:]):
            raise ValueError("Every row in an LLM batch must use the same isolate_samples policy.")

        input_ids = pad_sequence(
            [sample["input_ids"] for sample in batch],
            batch_first=True,
            padding_value=self.pad_token_id,
        )
        attention_mask = pad_sequence(
            [sample["attention_mask"] for sample in batch],
            batch_first=True,
            padding_value=0,
        )
        labels = pad_sequence(
            [sample["labels"] for sample in batch],
            batch_first=True,
            padding_value=self.ignore_index,
        )
        attention_segment_ids = pad_sequence(
            [metadata["attention_segment_ids"] for metadata in row_metadata],
            batch_first=True,
            padding_value=0,
        )

        model_inputs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if isolate_samples:
            model_inputs["position_ids"] = pad_sequence(
                [sample["position_ids"] for sample in batch],
                batch_first=True,
                padding_value=0,
            )

        shift_labels = torch.nn.functional.pad(
            labels[:, 1:],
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
        model_inputs["shift_labels"] = shift_labels

        metadata: dict[str, Any] = {
            "schema_version": LLM_METADATA_SCHEMA_VERSION,
            "attention_segment_ids": attention_segment_ids,
            "isolate_samples": isolate_samples,
            "ignore_index": self.ignore_index,
            "input_token_count": int(attention_mask.sum().item()),
            "loss_token_count": loss_token_count,
            "sample_count": sum(int(item["sample_count"]) for item in row_metadata),
            "sample_records": [list(item.get("sample_records", [])) for item in row_metadata],
            "sample_spans": [list(item.get("sample_spans", [])) for item in row_metadata],
        }
        if any("global_pack_index" in item for item in row_metadata):
            metadata["global_pack_indices"] = [item.get("global_pack_index") for item in row_metadata]
        if any("token_source_ids" in item for item in row_metadata):
            if not all("token_source_ids" in item for item in row_metadata):
                raise ValueError("token_source_ids must be present on every packed row or none.")
            metadata["token_source_ids"] = pad_sequence(
                [item["token_source_ids"] for item in row_metadata],
                batch_first=True,
                padding_value=-1,
            )
        model_inputs["metadata"] = metadata
        return model_inputs
