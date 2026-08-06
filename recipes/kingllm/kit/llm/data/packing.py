"""Recipe-local packing that preserves per-token source attribution."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import torch
from mvp_dataset.core.resume import stable_fingerprint

from mvp_engine.kit.llm.data.packing import LLMPackingAssembler
from mvp_engine.kit.llm.data.sample import LLMSample
from mvp_engine.kit.llm.data.spec import LLMPackingSpec
from mvp_engine.kit.llm.data.types import LLM_METADATA_SCHEMA_VERSION, SampleSpan

from .attribution import TOKEN_SOURCE_ID_KEY


@dataclass(frozen=True, slots=True)
class KingllmPack:
    """Packed stream chunk with per-token source IDs."""

    input_ids: list[int]
    labels: list[int]
    attention_mask: list[int]
    attention_segment_ids: list[int]
    sample_count: int
    token_source_ids: list[int]
    isolate_samples: bool
    position_ids: list[int] | None = None
    sample_records: list[dict[str, Any]] = field(default_factory=list)
    sample_spans: list[SampleSpan] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate the required packing policy."""
        if not isinstance(self.isolate_samples, bool):
            raise TypeError("KingllmPack.isolate_samples must be a bool.")

    def to_model_inputs(self) -> dict[str, Any]:
        """Return forward tensors plus nested metadata."""
        metadata: dict[str, Any] = {
            "schema_version": LLM_METADATA_SCHEMA_VERSION,
            "attention_segment_ids": torch.tensor(
                self.attention_segment_ids,
                dtype=torch.long,
            ),
            "isolate_samples": self.isolate_samples,
            "sample_count": int(self.sample_count),
            "sample_records": [dict(record) for record in self.sample_records],
            "sample_spans": [dict(span) for span in self.sample_spans],
            "token_source_ids": torch.tensor(
                self.token_source_ids,
                dtype=torch.long,
            ),
        }
        model_inputs: dict[str, Any] = {
            "input_ids": torch.tensor(self.input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask, dtype=torch.long),
            "labels": torch.tensor(self.labels, dtype=torch.long),
            "metadata": metadata,
        }
        if self.position_ids is not None:
            model_inputs["position_ids"] = torch.tensor(self.position_ids, dtype=torch.long)
        return model_inputs


class KingllmSequentialPackingAssembler(LLMPackingAssembler):
    """Sequential packing that expands raw-row source IDs to token level."""

    def __init__(
        self,
        spec: LLMPackingSpec,
        assemble_context: Any | None = None,
    ) -> None:
        """Configure sequential packing with source tracking."""
        super().__init__(spec, assemble_context)
        self.pending_token_source_ids: list[int] = []

    def push(self, sample: LLMSample) -> Iterable[KingllmPack]:
        """Append one sample and emit full packs with source IDs."""
        if sample.token_length <= 0:
            return []
        source_id = sample._raw[TOKEN_SOURCE_ID_KEY]
        if not isinstance(source_id, int) or isinstance(source_id, bool) or source_id < 0:
            raise ValueError("Token source ID must be a non-negative integer.")
        sample._metadata["source_id"] = source_id
        self.pending_token_source_ids.extend([source_id] * sample.token_length)
        return list(super().push(sample))

    def finish(self, *, drop_last: bool = False) -> Iterable[KingllmPack]:
        """Flush the stream tail and clear pending source IDs."""
        emitted = list(super().finish(drop_last=drop_last))
        self.pending_token_source_ids.clear()
        return emitted

    def state_dict(self) -> dict[str, object]:
        """Return sequential packing state including pending source IDs."""
        return {
            **super().state_dict(),
            "pending_token_source_ids": list(self.pending_token_source_ids),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore sequential packing state including pending source IDs."""
        super().load_state_dict(state)
        self.pending_token_source_ids = list(state["pending_token_source_ids"])
        if len(self.pending_token_source_ids) != len(self.pending_input_ids):
            raise ValueError("Pending token source IDs do not match pending input tokens.")

    def fingerprint(self) -> str:
        """Return a stable packing fingerprint including attribution policy."""
        return stable_fingerprint(
            {
                "kind": self.__class__.__name__,
                "base": super().fingerprint(),
                "token_source_schema_version": 1,
            }
        )

    def _build_pack(
        self,
        length: int,
        *,
        pad_to_length: int | None = None,
    ) -> KingllmPack:
        """Build one pack and align padding with source-ID sentinel -1."""
        source_ids = self.pending_token_source_ids[:length]
        pack = super()._build_pack(length, pad_to_length=pad_to_length)
        del self.pending_token_source_ids[:length]
        pad_length = 0 if pad_to_length is None else pad_to_length - length
        source_ids = list(source_ids) + [-1] * pad_length
        return KingllmPack(
            input_ids=pack.input_ids,
            labels=pack.labels,
            attention_mask=pack.attention_mask,
            attention_segment_ids=pack.attention_segment_ids,
            sample_count=pack.sample_count,
            isolate_samples=pack.isolate_samples,
            position_ids=pack.position_ids,
            sample_records=pack.sample_records,
            sample_spans=pack.sample_spans,
            token_source_ids=source_ids,
        )
