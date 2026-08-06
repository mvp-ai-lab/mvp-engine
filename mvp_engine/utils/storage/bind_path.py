"""BindPath: remote/local path pair with sync direction and rank mode."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from mvp_engine.utils.storage.urls import is_remote, local_path

SyncDirection = Literal["pull", "push", "both"]
SyncMode = Literal["global_rank0", "local_rank0", "all"]


class BindPath(BaseModel):
    """Bind a remote URL (e.g. S3) to a local path for coordinated sync.

    Attributes:
        remote: Remote source or destination URL (for example, ``s3://...``).
        local: Local filesystem path or cache root; optional for pull (cache).
        sync_direction: ``pull`` (remote→local), ``push`` (local→remote), or ``both``.
        sync_mode: Who performs the transfer:

            - ``global_rank0``: only global rank 0
            - ``local_rank0``: each node's local rank 0
            - ``all``: every rank

            Push and ``both`` currently require ``global_rank0``. Non-writer
            ranks wait for completion markers or distributed status.
    """

    model_config = ConfigDict(frozen=False, extra="forbid")

    remote: str | None = None
    local: str | None = None
    sync_direction: SyncDirection = "pull"
    sync_mode: SyncMode = "local_rank0"

    @field_validator("remote", "local", mode="before")
    @classmethod
    def _strip_path(cls, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise TypeError("Path fields must be strings or null.")
        text = value.strip()
        return text or None

    @field_validator("sync_direction", "sync_mode", mode="before")
    @classmethod
    def _lower_enum(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("local")
    @classmethod
    def _validate_local_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if is_remote(value):
            raise ValueError("`local` must be a local filesystem path, not a remote URL.")
        return str(local_path(value))

    @model_validator(mode="after")
    def _check(self) -> BindPath:
        if self.remote is None and self.local is None:
            raise ValueError("BindPath needs `remote` and/or `local`.")
        if self.sync_direction in {"pull", "both"} and self.remote is None:
            raise ValueError(f"sync_direction={self.sync_direction!r} requires `remote`.")
        if self.sync_direction in {"push", "both"}:
            if self.remote is None:
                raise ValueError(f"sync_direction={self.sync_direction!r} requires `remote`.")
            if self.local is None:
                raise ValueError(f"sync_direction={self.sync_direction!r} requires `local`.")
            if self.sync_mode != "global_rank0":
                raise ValueError("Push synchronization currently requires sync_mode='global_rank0'.")
        if self.sync_mode not in {"global_rank0", "local_rank0", "all"}:
            raise ValueError("`sync_mode` must be 'global_rank0', 'local_rank0', or 'all'.")
        return self

    @classmethod
    def parse(
        cls,
        value: object,
        *,
        allow_empty: bool = False,
        allow_none: bool = False,
    ) -> str | BindPath | None:
        """Parse a config value into ``str``, ``BindPath``, or ``None``."""
        if value is None:
            if allow_none:
                return None
            raise TypeError("Path must not be null.")
        if isinstance(value, BindPath):
            return value
        if isinstance(value, dict):
            return cls.model_validate(value)
        if isinstance(value, str):
            text = value.strip()
            if not text:
                if allow_empty:
                    return text
                raise ValueError("Path must not be empty.")
            return text
        raise TypeError(f"Expected str or BindPath mapping, got {type(value).__name__}.")

    def as_local_str(self) -> str:
        """Return the preferred local path string for runtime use after pull."""
        if self.local:
            return self.local
        if self.remote:
            return self.remote
        raise ValueError("BindPath has no local or remote path.")


PathConfig = str | BindPath


def is_sync_writer(sync_mode: SyncMode) -> bool:
    """Return whether this process should perform the transfer for ``sync_mode``."""
    from mvp_engine.distributed.utils import get_local_rank, get_rank

    if sync_mode == "all":
        return True
    if sync_mode == "global_rank0":
        try:
            import torch.distributed as dist
        except Exception:
            dist = None
        if dist is not None and dist.is_available() and dist.is_initialized():
            return get_rank() == 0
        return int(os.environ.get("RANK", "0")) == 0
    if sync_mode == "local_rank0":
        return get_local_rank() == 0
    raise ValueError(f"Unknown sync_mode: {sync_mode!r}")


def resolve_path_config(value: str | BindPath | None) -> str | None:
    """Resolve a path config to a local string (BindPath → local or remote)."""
    if value is None:
        return None
    if isinstance(value, BindPath):
        return value.as_local_str()
    return value


__all__ = [
    "BindPath",
    "PathConfig",
    "SyncDirection",
    "SyncMode",
    "is_sync_writer",
    "resolve_path_config",
]
