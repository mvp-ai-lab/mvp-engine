"""Propagate mixed-source names into deterministic categorical source IDs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mvp_dataset.core import Assembler
from mvp_dataset.core.resume import stable_fingerprint

MIXED_SOURCE_NAME_KEY = "__source__"
TOKEN_SOURCE_ID_KEY = "__mvp_train_token_source_id__"


def build_source_name_to_id(
    source_names: tuple[str, ...] | list[str],
) -> dict[str, int]:
    """Build a deterministic name-to-ID map from config source order."""
    names = tuple(source_names)
    if not names:
        raise ValueError("source_names must not be empty.")
    if len(names) != len(set(names)):
        raise ValueError("source_names must be unique.")
    return {name: source_id for source_id, name in enumerate(names)}


class KingllmSourceIdAssembler(Assembler[dict[str, Any], dict[str, Any]]):
    """Attach a config-order source ID to each raw row before tokenization."""

    def __init__(
        self,
        source_names: tuple[str, ...] | list[str],
        assemble_context: Any | None = None,
        *,
        fallback_source_name: str | None = None,
    ) -> None:
        """Store the recoverable source-name mapping."""
        del assemble_context
        self.source_names = tuple(source_names)
        self.name_to_id = build_source_name_to_id(self.source_names)
        if fallback_source_name is not None and fallback_source_name not in self.name_to_id:
            raise ValueError(f"fallback_source_name {fallback_source_name!r} is not in source_names.")
        self.fallback_source_name = fallback_source_name

    def push(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        """Annotate one raw row with its integer source ID."""
        if not isinstance(row, Mapping):
            raise TypeError("KingllmSourceIdAssembler expects dict samples.")
        source_name = self.fallback_source_name
        if source_name is None:
            source_name = row.get(MIXED_SOURCE_NAME_KEY)
        if source_name is None:
            raise KeyError(
                "Token source attribution requires mixed-source __source__ metadata or a single-source fallback name."
            )
        if not isinstance(source_name, str):
            raise TypeError(f"Source name must be a string, got {type(source_name)!r}.")
        try:
            source_id = self.name_to_id[source_name]
        except KeyError as exc:
            raise KeyError(f"Unknown mixed source {source_name!r}; expected one of {self.source_names}.") from exc
        annotated = dict(row)
        annotated[MIXED_SOURCE_NAME_KEY] = source_name
        annotated[TOKEN_SOURCE_ID_KEY] = source_id
        return [annotated]

    def finish(self, *, drop_last: bool = False) -> list[dict[str, Any]]:
        """No buffered state to flush."""
        del drop_last
        return []

    def state_dict(self) -> dict[str, object]:
        """Return empty resumable state."""
        return {}

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Reject unexpected resumable state."""
        if state:
            raise ValueError("KingllmSourceIdAssembler does not have resumable state.")

    def fingerprint(self) -> str:
        """Return a stable attribution fingerprint."""
        return stable_fingerprint(
            {
                "kind": self.__class__.__name__,
                "source_names": list(self.source_names),
                "fallback_source_name": self.fallback_source_name,
                "token_source_schema_version": 2 if self.fallback_source_name is not None else 1,
            }
        )
