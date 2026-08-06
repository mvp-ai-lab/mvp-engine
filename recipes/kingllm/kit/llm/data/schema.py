"""Preserve raw-row provenance in KingLLM sample metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from mvp_engine.kit.llm.data import LLMPretrainTextSchemaHandler
from mvp_engine.kit.llm.data.types import LLMSegment

from .attribution import MIXED_SOURCE_NAME_KEY


@dataclass(frozen=True, slots=True)
class KingllmPretrainTextSchemaHandler(LLMPretrainTextSchemaHandler):
    """Normalize plain text while retaining stable raw-row identity fields."""

    source_id_fields: tuple[tuple[str, str], ...] = ()

    def normalize(self, row: Mapping[str, Any]) -> tuple[list[LLMSegment], dict[str, Any]]:
        """Return one supervised text segment and its raw-row provenance."""
        segments, metadata = LLMPretrainTextSchemaHandler.normalize(self, row)
        source_name = row[MIXED_SOURCE_NAME_KEY]
        id_field = dict(self.source_id_fields)[source_name]
        sample_id = _optional_text(row.get(id_field))
        sample_id_field = id_field
        if sample_id is None:
            sample_id = _optional_text(row.get("__key__"))
            if sample_id is not None:
                sample_id_field = "__key__"

        metadata.update(
            {
                "source_name": source_name,
                "sample_id": sample_id,
                "sample_id_field": sample_id_field,
                "source_row_index": _optional_int(row.get("__global_index__")),
                "source_local_index": _optional_int(row.get("__local_index__")),
                "source_file": _optional_text(row.get("__file__")),
                "source_key": _optional_text(row.get("__key__")),
            }
        )
        return segments, metadata


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text.strip() else None


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


__all__ = ["KingllmPretrainTextSchemaHandler"]
