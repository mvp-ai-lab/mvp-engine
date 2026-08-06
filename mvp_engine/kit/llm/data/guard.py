"""Validation guards for text-only LM data boundaries."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import torch
from mvp_dataset.core import Assembler
from mvp_dataset.core.resume import stable_fingerprint

from mvp_engine.observability import simple_info

from .sample import LLMSample
from .schema import LLMPretrainTextSchemaHandler, LLMSchemaHandler
from .types import LLM_METADATA_SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Result of one data-guard validation pass."""

    is_valid: bool
    reason: str | None = None


class LLMGuard(Assembler[Any, Any]):
    """Base validator that either skips or rejects invalid items at a pipeline boundary."""

    def __init__(
        self,
        assemble_context: Any | None = None,
        *,
        mode: Literal["skip", "failfast"],
        verbose: bool = True,
    ) -> None:
        """Configure invalid-item handling and compact skip logging."""
        del assemble_context
        if mode not in {"skip", "failfast"}:
            raise ValueError("LLM guard mode must be 'skip' or 'failfast'.")
        self.mode = mode
        self.verbose = bool(verbose)

    def check(self, sample: Any) -> CheckResult:
        """Validate one item."""
        raise NotImplementedError

    def push(self, sample: Any) -> Iterable[Any]:
        """Emit the item only when it passes validation."""
        result = self.check(sample)
        if result.is_valid:
            return [sample]
        if self.mode == "failfast":
            raise ValueError(
                f"{self.__class__.__name__} rejected sample: reason={result.reason} sample={self._sample_info(sample)}"
            )
        if self.verbose and result.reason:
            simple_info(
                f"Data guard skip: reason={result.reason} sample={self._sample_info(sample)}",
                level="warning",
            )
        return []

    def finish(self, *, drop_last: bool = False) -> Iterable[Any]:
        """Flush guard state."""
        del drop_last
        return []

    def state_dict(self) -> dict[str, object]:
        """Return resumable state."""
        return {}

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore resumable state."""
        if state:
            raise ValueError(f"{self.__class__.__name__} does not have resumable state.")

    def fingerprint(self) -> str:
        """Return a stable guard fingerprint."""
        return stable_fingerprint({"kind": self.__class__.__name__, "mode": self.mode})

    @staticmethod
    def _sample_info(sample: Any) -> dict[str, Any] | str:
        """Return compact row metadata for skip logs."""
        if isinstance(sample, LLMSample):
            sample = sample._raw
        if isinstance(sample, dict):
            return {
                key: sample[key]
                for key in ("id", "source", "__source__", "__key__", "__global_index__")
                if key in sample
            }
        text = repr(sample)
        return text if len(text) <= 200 else text[:200] + "..."


class LLMRawRowGuard(LLMGuard):
    """Validate raw rows before they become text-LM samples."""

    def __init__(
        self,
        assemble_context: Any | None = None,
        *,
        mode: Literal["skip", "failfast"],
        schema_handler: LLMSchemaHandler | None = None,
        verbose: bool = True,
    ) -> None:
        """Store the schema handler used for cheap row validation."""
        super().__init__(assemble_context, mode=mode, verbose=verbose)
        self.schema_handler = schema_handler or LLMPretrainTextSchemaHandler()

    def check(self, sample: Any) -> CheckResult:
        """Validate the raw-row boundary before sample construction."""
        if not isinstance(sample, dict):
            return CheckResult(False, "raw.not_dict")
        reason = self.schema_handler.check_row(sample)
        if reason is not None:
            return CheckResult(False, reason)
        return CheckResult(True)

    def fingerprint(self) -> str:
        """Return a stable guard fingerprint."""
        return stable_fingerprint(
            {
                "kind": self.__class__.__name__,
                "mode": self.mode,
                "schema_handler": repr(self.schema_handler),
            }
        )


class LLMSampleGuard(LLMGuard):
    """Validate tokenized samples before packing."""

    def check(self, sample: Any) -> CheckResult:
        """Validate the tokenized sample boundary."""
        if not isinstance(sample, LLMSample):
            return CheckResult(False, "sample.invalid_type")
        sample.tokenize()
        if sample.token_length <= 0:
            return CheckResult(False, "sample.empty_tokens")
        if not any(label != sample.tokenization_handler.ignore_index for label in sample.labels):
            return CheckResult(False, "sample.no_supervised_tokens")
        return CheckResult(True)


class LLMModelInputGuard(LLMGuard):
    """Validate finalized packed model inputs before collation."""

    def __init__(
        self,
        assemble_context: Any | None = None,
        *,
        mode: Literal["skip", "failfast"],
        ignore_index: int = -100,
        source_count: int | None = None,
        verbose: bool = True,
    ) -> None:
        """Store model-input validation options."""
        super().__init__(assemble_context, mode=mode, verbose=verbose)
        self.ignore_index = int(ignore_index)
        if source_count is not None and source_count <= 0:
            raise ValueError("source_count must be positive when provided.")
        self.source_count = source_count

    def check(self, sample: Any) -> CheckResult:
        """Validate finalized tensor fields."""
        if not isinstance(sample, dict):
            return CheckResult(False, "model_input.not_dict")

        for key in ("input_ids", "attention_mask", "labels"):
            value = sample.get(key)
            if not isinstance(value, torch.Tensor) or value.ndim != 1 or value.numel() <= 0:
                return CheckResult(False, f"model_input.invalid_{key}")
        if sample["input_ids"].dtype != torch.long:
            return CheckResult(False, "model_input.invalid_input_ids_dtype")
        if bool(sample["input_ids"].lt(0).any().item()):
            return CheckResult(False, "model_input.invalid_input_ids_values")
        if sample["labels"].dtype != torch.long:
            return CheckResult(False, "model_input.invalid_labels_dtype")
        invalid_labels = sample["labels"].lt(0) & sample["labels"].ne(self.ignore_index)
        if bool(invalid_labels.any().item()):
            return CheckResult(False, "model_input.invalid_labels_values")
        attention_mask = sample["attention_mask"]
        if attention_mask.dtype not in {torch.bool, torch.long}:
            return CheckResult(False, "model_input.invalid_attention_mask_dtype")
        if attention_mask.dtype != torch.bool and not bool(
            attention_mask.eq(0).logical_or(attention_mask.eq(1)).all().item()
        ):
            return CheckResult(False, "model_input.invalid_attention_mask_values")

        if sample["input_ids"].shape != sample["attention_mask"].shape:
            return CheckResult(False, "model_input.attention_shape_mismatch")
        if sample["input_ids"].shape != sample["labels"].shape:
            return CheckResult(False, "model_input.label_shape_mismatch")
        metadata = sample.get("metadata")
        if not isinstance(metadata, dict):
            return CheckResult(False, "model_input.invalid_metadata")
        if metadata.get("schema_version") != LLM_METADATA_SCHEMA_VERSION:
            return CheckResult(False, "model_input.invalid_metadata_schema")
        attention_segment_ids = metadata.get("attention_segment_ids")
        if (
            not isinstance(attention_segment_ids, torch.Tensor)
            or attention_segment_ids.ndim != 1
            or attention_segment_ids.dtype != torch.long
        ):
            return CheckResult(False, "model_input.invalid_attention_segment_ids")
        if bool(attention_segment_ids.lt(0).any().item()):
            return CheckResult(False, "model_input.invalid_attention_segment_ids")
        if sample["input_ids"].shape != attention_segment_ids.shape:
            return CheckResult(False, "model_input.attention_segment_shape_mismatch")
        if not torch.equal(attention_segment_ids.ne(0), sample["attention_mask"].ne(0)):
            return CheckResult(False, "model_input.attention_segment_mask_mismatch")
        isolate_samples = metadata.get("isolate_samples")
        if not isinstance(isolate_samples, bool):
            return CheckResult(False, "model_input.invalid_isolate_samples")
        sample_count = metadata.get("sample_count")
        if not isinstance(sample_count, int) or isinstance(sample_count, bool) or sample_count <= 0:
            return CheckResult(False, "model_input.invalid_sample_count")
        active_segment_ids = attention_segment_ids[attention_segment_ids.ne(0)]
        segment_count = int(active_segment_ids.unique_consecutive().numel())
        expected_segment_count = sample_count if isolate_samples else 1
        if segment_count != expected_segment_count:
            return CheckResult(False, "model_input.invalid_attention_segment_count")
        position_ids = sample.get("position_ids")
        if isolate_samples:
            if not isinstance(position_ids, torch.Tensor) or position_ids.ndim != 1 or position_ids.dtype != torch.long:
                return CheckResult(False, "model_input.invalid_position_ids")
            if position_ids.shape != sample["input_ids"].shape:
                return CheckResult(False, "model_input.position_shape_mismatch")
            if bool(position_ids.lt(0).any().item()):
                return CheckResult(False, "model_input.invalid_position_ids")
        elif position_ids is not None:
            return CheckResult(False, "model_input.unexpected_position_ids")
        token_source_ids = metadata.get("token_source_ids")
        if token_source_ids is not None and (
            not isinstance(token_source_ids, torch.Tensor)
            or token_source_ids.ndim != 1
            or token_source_ids.dtype != torch.long
            or token_source_ids.shape != sample["input_ids"].shape
        ):
            return CheckResult(False, "model_input.invalid_token_source_ids")
        if self.source_count is not None:
            if token_source_ids is None:
                return CheckResult(False, "model_input.missing_token_source_ids")
            valid_tokens = sample["attention_mask"].ne(0)
            valid_source_ids = token_source_ids[valid_tokens]
            if bool(valid_source_ids.lt(0).any().item()) or bool(valid_source_ids.ge(self.source_count).any().item()):
                return CheckResult(False, "model_input.token_source_id_out_of_range")
            if bool(token_source_ids[~valid_tokens].ne(-1).any().item()):
                return CheckResult(False, "model_input.invalid_padding_source_id")
        effective_loss_tokens = (
            sample["labels"][1:].ne(self.ignore_index)
            & attention_segment_ids[1:].eq(attention_segment_ids[:-1])
            & attention_segment_ids[:-1].ne(0)
        )
        if not bool(effective_loss_tokens.any().item()):
            return CheckResult(False, "model_input.no_loss_tokens")
        return CheckResult(True)

    def fingerprint(self) -> str:
        """Return a stable guard fingerprint including label policy."""
        return stable_fingerprint(
            {
                "kind": self.__class__.__name__,
                "mode": self.mode,
                "ignore_index": self.ignore_index,
                "source_count": self.source_count,
            }
        )
