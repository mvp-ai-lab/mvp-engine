"""Unified storage facade (UniFS) and helpers."""

from typing import TYPE_CHECKING

from mvp_engine.utils.storage.bind_path import (
    BindPath,
    PathConfig,
    SyncDirection,
    SyncMode,
    is_sync_writer,
    resolve_path_config,
)
from mvp_engine.utils.storage.credentials import (
    S3Credentials,
    credentials_fingerprint,
    load_s3_credentials,
    s3_fsspec_kwargs,
)
from mvp_engine.utils.storage.types import (
    NotFoundError,
    ObjectStat,
    TransferError,
    UniFSError,
)
from mvp_engine.utils.storage.unifs import UniFS

if TYPE_CHECKING:
    from mvp_engine.utils.storage.sync import (
        HookDirection,
        StorageSyncHook,
        StorageSyncHookConfig,
        iter_bind_paths,
        sync_config_paths,
    )

__all__ = [
    "BindPath",
    "HookDirection",
    "NotFoundError",
    "ObjectStat",
    "PathConfig",
    "S3Credentials",
    "StorageSyncHook",
    "StorageSyncHookConfig",
    "SyncDirection",
    "SyncMode",
    "TransferError",
    "UniFS",
    "UniFSError",
    "credentials_fingerprint",
    "is_sync_writer",
    "iter_bind_paths",
    "load_s3_credentials",
    "resolve_path_config",
    "s3_fsspec_kwargs",
    "sync_config_paths",
]


def __getattr__(name: str):
    """Lazily export storage-sync helpers (they depend on Engine hooks)."""
    if name in {"StorageSyncHook", "StorageSyncHookConfig", "HookDirection", "iter_bind_paths", "sync_config_paths"}:
        from mvp_engine.utils.storage import sync as sync_mod

        return getattr(sync_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
