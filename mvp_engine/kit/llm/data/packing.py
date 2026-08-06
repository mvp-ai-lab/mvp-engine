"""Sequential token-stream packing utilities for text-only language model data."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

from mvp_dataset.core import Assembler
from mvp_dataset.core.resume import stable_fingerprint

from .sample import LLMPack, LLMSample
from .spec import LLMPackingSpec
from .types import LLM_METADATA_SCHEMA_VERSION, SampleSpan


class LLMPackingAssembler(Assembler[LLMSample, LLMPack]):
    """Concatenate samples in order and split the token stream into fixed-size packs."""

    def __init__(
        self,
        spec: LLMPackingSpec,
        assemble_context: Any | None = None,
    ) -> None:
        """Configure the sequential token-stream packer."""
        del assemble_context
        self.spec = spec
        self.pending_input_ids: list[int] = []
        self.pending_labels: list[int] = []
        self.pending_sample_ids: list[int] = []
        self.pending_sample_records: dict[int, dict[str, Any]] = {}
        self.next_sample_id = 1
        self.pad_token_id: int | None = None
        self.ignore_index: int = -100

    def push(self, sample: LLMSample) -> Iterable[LLMPack]:
        """Append one tokenized sample to the stream and emit full packs."""
        if sample.token_length <= 0:
            return []

        tokenizer = sample.tokenization_handler.tokenizer
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is not None:
            self.pad_token_id = int(pad_token_id)
        self.ignore_index = int(sample.tokenization_handler.ignore_index)

        sample_id = self.next_sample_id
        self.next_sample_id += 1
        self.pending_input_ids.extend(sample.input_ids)
        self.pending_labels.extend(sample.labels)
        self.pending_sample_ids.extend([sample_id] * sample.token_length)
        self.pending_sample_records[sample_id] = sample.metadata
        return self._drain_full_packs()

    def finish(self, *, drop_last: bool = False) -> Iterable[LLMPack]:
        """Flush the final stream tail according to the configured tail policy."""
        emitted = self._drain_full_packs()
        if self.pending_input_ids and self.spec.tail_policy == "pad" and not drop_last:
            emitted.append(self._build_pack(len(self.pending_input_ids), pad_to_length=self.spec.max_seq_len))

        self.pending_input_ids.clear()
        self.pending_labels.clear()
        self.pending_sample_ids.clear()
        self.pending_sample_records.clear()
        return emitted

    def state_dict(self) -> dict[str, object]:
        """Return resumable packing state."""
        return {
            "pending_input_ids": list(self.pending_input_ids),
            "pending_labels": list(self.pending_labels),
            "pending_sample_ids": list(self.pending_sample_ids),
            "pending_sample_records": {
                sample_id: dict(record) for sample_id, record in self.pending_sample_records.items()
            },
            "next_sample_id": self.next_sample_id,
            "pad_token_id": self.pad_token_id,
            "ignore_index": self.ignore_index,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore resumable packing state."""
        pending_input_ids = list(state.get("pending_input_ids", []))
        pending_labels = list(state.get("pending_labels", []))
        pending_sample_ids = list(state.get("pending_sample_ids", []))
        if not (len(pending_input_ids) == len(pending_labels) == len(pending_sample_ids)):
            raise ValueError("LLMPackingAssembler pending token fields must have matching lengths.")
        pending_sample_records = state.get("pending_sample_records", {})
        if not isinstance(pending_sample_records, dict) or not all(
            isinstance(record, dict) for record in pending_sample_records.values()
        ):
            raise TypeError("LLMPackingAssembler.pending_sample_records must be a mapping of record mappings.")
        restored_sample_records = {int(sample_id): dict(record) for sample_id, record in pending_sample_records.items()}
        if set(restored_sample_records) != set(pending_sample_ids):
            raise ValueError("LLMPackingAssembler records do not match pending sample IDs.")
        pad_token_id = state.get("pad_token_id")

        self.pending_input_ids = pending_input_ids
        self.pending_labels = pending_labels
        self.pending_sample_ids = pending_sample_ids
        self.pending_sample_records = restored_sample_records
        self.next_sample_id = int(state.get("next_sample_id", 1))
        self.pad_token_id = int(pad_token_id) if pad_token_id is not None else None
        self.ignore_index = int(state.get("ignore_index", -100))

    def fingerprint(self) -> str:
        """Return a stable resume fingerprint for this assembler configuration."""
        return stable_fingerprint(
            {
                "max_seq_len": self.spec.max_seq_len,
                "tail_policy": self.spec.tail_policy,
                "isolate_samples": self.spec.isolate_samples,
                "metadata_schema_version": LLM_METADATA_SCHEMA_VERSION,
            }
        )

    def _drain_full_packs(self) -> list[LLMPack]:
        """Emit all currently available full-length stream packs."""
        emitted = []
        while len(self.pending_input_ids) >= self.spec.max_seq_len:
            emitted.append(self._build_pack(self.spec.max_seq_len))
        return emitted

    def _build_pack(self, length: int, *, pad_to_length: int | None = None) -> LLMPack:
        """Build one pack from the stream head and remove consumed tokens."""
        input_ids = self.pending_input_ids[:length]
        labels = self.pending_labels[:length]
        sample_ids = self.pending_sample_ids[:length]
        ordered_sample_ids = list(dict.fromkeys(sample_ids))
        record_indices = {sample_id: index for index, sample_id in enumerate(ordered_sample_ids)}
        packed_token_counts = Counter(sample_ids)
        sample_records = []
        for sample_id in ordered_sample_ids:
            record = dict(self.pending_sample_records[sample_id])
            record["packed_token_count"] = packed_token_counts[sample_id]
            sample_records.append(record)
        sample_spans = self._build_sample_spans(sample_ids, record_indices)
        del self.pending_input_ids[:length]
        del self.pending_labels[:length]
        del self.pending_sample_ids[:length]
        remaining_sample_ids = set(self.pending_sample_ids)
        for sample_id in set(sample_ids) - remaining_sample_ids:
            self.pending_sample_records.pop(sample_id)

        pad_length = 0 if pad_to_length is None else pad_to_length - length
        if pad_length < 0:
            raise ValueError("Cannot pad a pack to a length shorter than its token count.")
        if pad_length:
            if self.pad_token_id is None:
                raise ValueError("Tokenizer must expose pad_token_id when LLMPackingSpec.tail_policy='pad'.")
            input_ids = input_ids + [self.pad_token_id] * pad_length
            labels = labels + [self.ignore_index] * pad_length

        attention_mask = self._build_attention_mask(sample_ids, pad_length)
        attention_segment_ids = self._build_attention_segment_ids(sample_ids, pad_length)
        position_ids = self._build_position_ids(sample_ids, pad_length) if self.spec.isolate_samples else None
        return LLMPack(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
            attention_segment_ids=attention_segment_ids,
            position_ids=position_ids,
            sample_count=len(ordered_sample_ids),
            isolate_samples=self.spec.isolate_samples,
            sample_records=sample_records,
            sample_spans=sample_spans,
        )

    def _build_attention_mask(self, sample_ids: list[int], pad_length: int) -> list[int]:
        """Build the 1D token-validity mask used for token counting."""
        return [1] * len(sample_ids) + [0] * pad_length

    def _build_attention_segment_ids(self, sample_ids: list[int], pad_length: int) -> list[int]:
        """Build segment ids consumed by packed attention-mask preparation."""
        if not self.spec.isolate_samples:
            return [1] * len(sample_ids) + [0] * pad_length

        segment_ids = []
        current_sample_id = None
        current_segment_id = 0
        for sample_id in sample_ids:
            if sample_id != current_sample_id:
                current_sample_id = sample_id
                current_segment_id += 1
            segment_ids.append(current_segment_id)
        return segment_ids + [0] * pad_length

    @staticmethod
    def _build_sample_spans(
        sample_ids: list[int],
        record_indices: dict[int, int],
    ) -> list[SampleSpan]:
        """Build contiguous token ranges pointing at local sample records."""
        spans: list[SampleSpan] = []
        if not sample_ids:
            return spans
        token_start = 0
        current_sample_id = sample_ids[0]
        for token_end, sample_id in enumerate(sample_ids[1:], start=1):
            if sample_id == current_sample_id:
                continue
            spans.append(
                {
                    "token_start": token_start,
                    "token_end": token_end,
                    "sample_record_index": record_indices[current_sample_id],
                }
            )
            token_start = token_end
            current_sample_id = sample_id
        spans.append(
            {
                "token_start": token_start,
                "token_end": len(sample_ids),
                "sample_record_index": record_indices[current_sample_id],
            }
        )
        return spans

    def _build_position_ids(self, sample_ids: list[int], pad_length: int) -> list[int]:
        """Build optional isolated position ids for visible sample boundaries."""
        position_ids = []
        current_sample_id = None
        current_position = 0
        for sample_id in sample_ids:
            if sample_id != current_sample_id:
                current_sample_id = sample_id
                current_position = 0
            position_ids.append(current_position)
            current_position += 1
        return position_ids + [0] * pad_length


class LLMNeatPackingAssembler(Assembler[LLMSample, LLMPack]):
    """Pack complete samples with deterministic next-fit placement and isolation."""

    def __init__(
        self,
        spec: LLMPackingSpec,
        assemble_context: Any | None = None,
    ) -> None:
        """Configure sample-isolated packing with fixed-length padded outputs."""
        del assemble_context
        if not spec.isolate_samples:
            raise ValueError("LLMNeatPackingAssembler requires sample isolation.")
        self.spec = spec
        self.pending_samples: list[tuple[list[int], list[int], dict[str, Any]]] = []
        self.pending_length = 0
        self.pad_token_id: int | None = None
        self.ignore_index: int | None = None

    def push(self, sample: LLMSample) -> Iterable[LLMPack]:
        """Append one complete sample and close the current pack when it cannot fit."""
        sample_length = sample.token_length
        if sample_length <= 0:
            return []
        if sample_length > self.spec.max_seq_len:
            raise ValueError(f"Sample length {sample_length} exceeds max_seq_len {self.spec.max_seq_len}.")

        self._set_token_values(sample)
        emitted: list[LLMPack] = []
        if self.pending_samples and self.pending_length + sample_length > self.spec.max_seq_len:
            emitted.append(self._build_pack())

        self.pending_samples.append((list(sample.input_ids), list(sample.labels), sample.metadata))
        self.pending_length += sample_length
        if self.pending_length == self.spec.max_seq_len:
            emitted.append(self._build_pack())
        return emitted

    def finish(self, *, drop_last: bool = False) -> Iterable[LLMPack]:
        """Flush the final open pack according to the configured tail policy."""
        if not self.pending_samples:
            return []
        if drop_last or self.spec.tail_policy == "drop":
            self.pending_samples.clear()
            self.pending_length = 0
            return []
        return [self._build_pack()]

    def state_dict(self) -> dict[str, object]:
        """Return resumable next-fit packing state."""
        return {
            "pending_samples": [
                {
                    "input_ids": list(input_ids),
                    "labels": list(labels),
                    "metadata": dict(metadata),
                }
                for input_ids, labels, metadata in self.pending_samples
            ],
            "pending_length": self.pending_length,
            "pad_token_id": self.pad_token_id,
            "ignore_index": self.ignore_index,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore resumable next-fit packing state."""
        pending = state.get("pending_samples", [])
        if not isinstance(pending, list) or not all(isinstance(item, dict) for item in pending):
            raise ValueError("LLMNeatPackingAssembler.pending_samples must be a list of mappings.")

        restored_samples: list[tuple[list[int], list[int], dict[str, Any]]] = []
        for item in pending:
            input_ids = item.get("input_ids")
            labels = item.get("labels")
            metadata = item.get("metadata")
            if not isinstance(input_ids, list) or not isinstance(labels, list):
                raise TypeError("Pending neat-packing samples must contain input_ids and labels lists.")
            if not isinstance(metadata, dict):
                raise TypeError("Pending neat-packing samples must contain a metadata mapping.")
            if not input_ids or len(input_ids) != len(labels):
                raise ValueError("Pending neat-packing input_ids and labels must be non-empty and aligned.")
            if len(input_ids) > self.spec.max_seq_len:
                raise ValueError("Pending neat-packing sample exceeds max_seq_len.")
            restored_samples.append((list(input_ids), list(labels), dict(metadata)))

        expected_length = sum(len(input_ids) for input_ids, _, _ in restored_samples)
        pending_length = int(state.get("pending_length", expected_length))
        if pending_length != expected_length:
            raise ValueError("LLMNeatPackingAssembler.pending_length does not match pending samples.")
        if pending_length >= self.spec.max_seq_len:
            raise ValueError("Pending neat-packing state must describe an incomplete pack.")

        pad_token_id = state.get("pad_token_id")
        ignore_index = state.get("ignore_index")
        restored_pad_token_id = int(pad_token_id) if pad_token_id is not None else None
        restored_ignore_index = int(ignore_index) if ignore_index is not None else None
        if restored_samples and (restored_pad_token_id is None or restored_ignore_index is None):
            raise ValueError("Pending neat-packing state requires pad_token_id and ignore_index.")

        self.pending_samples = restored_samples
        self.pending_length = pending_length
        self.pad_token_id = restored_pad_token_id
        self.ignore_index = restored_ignore_index

    def fingerprint(self) -> str:
        """Return a stable next-fit packing fingerprint."""
        return stable_fingerprint(
            {
                "kind": self.__class__.__name__,
                "algorithm": "next_fit",
                "max_seq_len": self.spec.max_seq_len,
                "tail_policy": self.spec.tail_policy,
                "isolate_samples": self.spec.isolate_samples,
                "metadata_schema_version": LLM_METADATA_SCHEMA_VERSION,
            }
        )

    def _set_token_values(self, sample: LLMSample) -> None:
        tokenizer = sample.tokenization_handler.tokenizer
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            raise ValueError("Tokenizer must expose pad_token_id for neat packing.")
        pad_token_id = int(pad_token_id)
        ignore_index = int(sample.tokenization_handler.ignore_index)
        if self.pad_token_id is not None and self.pad_token_id != pad_token_id:
            raise ValueError("Neat packing cannot mix samples with different pad_token_id values.")
        if self.ignore_index is not None and self.ignore_index != ignore_index:
            raise ValueError("Neat packing cannot mix samples with different ignore_index values.")
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index

    def _build_pack(self) -> LLMPack:
        if not self.pending_samples:
            raise RuntimeError("Cannot build an empty neat pack.")
        if self.pad_token_id is None or self.ignore_index is None:
            raise RuntimeError("Neat packing token values are not initialized.")

        input_ids: list[int] = []
        labels: list[int] = []
        attention_segment_ids: list[int] = []
        position_ids: list[int] = []
        sample_records: list[dict[str, Any]] = []
        sample_spans: list[SampleSpan] = []
        token_offset = 0
        for segment_id, (sample_input_ids, sample_labels, metadata) in enumerate(self.pending_samples, start=1):
            input_ids.extend(sample_input_ids)
            labels.extend(sample_labels)
            attention_segment_ids.extend([segment_id] * len(sample_input_ids))
            position_ids.extend(range(len(sample_input_ids)))
            record = dict(metadata)
            record["packed_token_count"] = len(sample_input_ids)
            sample_records.append(record)
            sample_spans.append(
                {
                    "token_start": token_offset,
                    "token_end": token_offset + len(sample_input_ids),
                    "sample_record_index": segment_id - 1,
                }
            )
            token_offset += len(sample_input_ids)

        sample_count = len(self.pending_samples)
        pad_length = self.spec.max_seq_len - len(input_ids)
        input_ids.extend([self.pad_token_id] * pad_length)
        labels.extend([self.ignore_index] * pad_length)
        attention_mask = [1] * self.pending_length + [0] * pad_length
        attention_segment_ids.extend([0] * pad_length)
        position_ids.extend([0] * pad_length)

        self.pending_samples.clear()
        self.pending_length = 0
        return LLMPack(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
            attention_segment_ids=attention_segment_ids,
            sample_count=sample_count,
            isolate_samples=self.spec.isolate_samples,
            position_ids=position_ids,
            sample_records=sample_records,
            sample_spans=sample_spans,
        )
