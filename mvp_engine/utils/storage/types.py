"""Shared types and errors for UniFS."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class ObjectStat:
    """Metadata for a storage object or directory prefix."""

    url: str
    type: Literal["file", "dir", "other"]
    size: int | None = None
    mtime: float | None = None
    etag: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class UniFSError(Exception):
    """Base error for UniFS operations."""


class NotFoundError(UniFSError, FileNotFoundError):
    """Raised when a required URL does not exist."""


class TransferError(UniFSError):
    """Raised when a copy/move/upload/download fails."""
