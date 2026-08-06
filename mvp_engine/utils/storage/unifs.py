"""UniFS: thin multi-protocol storage facade over fsspec."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, Iterator, TextIO
from urllib.parse import urlparse

from mvp_engine.utils.storage import urls as url_utils
from mvp_engine.utils.storage.bind_path import (
    BindPath,
    SyncDirection,
    SyncMode,
    is_sync_writer,
)
from mvp_engine.utils.storage.credentials import (
    load_s3_credentials,
    s3_fsspec_kwargs_from_credentials,
)
from mvp_engine.utils.storage.types import (
    NotFoundError,
    ObjectStat,
    TransferError,
    UniFSError,
)

Url = str | os.PathLike[str]

_COMPLETE_SUFFIX = ".unifs_complete"
_FAILED_SUFFIX = ".unifs_failed"
_IN_PROGRESS_SUFFIX = ".unifs_in_progress"
_LOCK_SUFFIX = ".unifs_lock"
_OLD_SUFFIX = ".unifs_old"
_TMP_SUFFIX = ".unifs_tmp"
_DEFAULT_WAIT_TIMEOUT_S = 3600.0
_DEFAULT_WAIT_POLL_S = 0.5


class UniFS:
    """Unified filesystem facade for local and remote (e.g. S3) URLs.

    Built on fsspec. Provides project conventions for credentials, cross-URL
    copy, and explicit local materialization via :meth:`ensure_local`.

    First-class schemes: ``file`` and ``s3``. Other fsspec protocols may work
    without project credentials.
    """

    def __init__(
        self,
        *,
        credentials_dir: str | os.PathLike[str] | None = None,
        default_cache_dir: str | os.PathLike[str] | None = None,
        wait_timeout_seconds: float = _DEFAULT_WAIT_TIMEOUT_S,
        wait_poll_seconds: float = _DEFAULT_WAIT_POLL_S,
    ) -> None:
        """Create a UniFS instance.

        Args:
            credentials_dir: Directory containing per-bucket S3 credentials.
            default_cache_dir: Default root for :meth:`ensure_local` materialization.
                Falls back to ``MVP_CACHE_DIR`` when unset.
            wait_timeout_seconds: Max wait for non-writer ranks during coordinated sync.
            wait_poll_seconds: Poll interval while waiting for a complete cache marker.
        """
        self.credentials_dir = Path(credentials_dir) if credentials_dir is not None else None
        if default_cache_dir is not None:
            self.default_cache_dir = Path(default_cache_dir)
        elif os.environ.get("MVP_CACHE_DIR"):
            self.default_cache_dir = Path(os.environ["MVP_CACHE_DIR"])
        else:
            self.default_cache_dir = None
        self.wait_timeout_seconds = float(wait_timeout_seconds)
        self.wait_poll_seconds = float(wait_poll_seconds)
        # cache_key -> (fs, fingerprint); S3 fingerprint changes after credential refresh.
        self._fs_cache: dict[tuple[Any, ...], tuple[Any, str | None]] = {}

    @classmethod
    def from_env(cls) -> UniFS:
        """Construct UniFS using environment defaults for credentials and cache."""
        credentials_dir = os.environ.get("MVP_CREDENTIALS_DIR")
        cache_dir = os.environ.get("MVP_CACHE_DIR")
        return cls(
            credentials_dir=credentials_dir,
            default_cache_dir=cache_dir,
        )

    def close(self) -> None:
        """Release cached filesystem clients."""
        self._fs_cache.clear()

    def __enter__(self) -> UniFS:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ URL utils

    def scheme(self, url: Url) -> str:
        """Return the storage scheme for ``url``."""
        return url_utils.scheme(url)

    def is_local(self, url: Url) -> bool:
        """Return whether ``url`` is on the local filesystem."""
        return url_utils.is_local(url)

    def is_remote(self, url: Url) -> bool:
        """Return whether ``url`` is remote."""
        return url_utils.is_remote(url)

    def join(self, base: Url, *parts: object) -> str:
        """Join ``base`` with additional path parts."""
        return url_utils.join(base, *parts)

    def normalize(self, url: Url) -> str:
        """Normalize a URL or local path."""
        return url_utils.normalize(url)

    def parent(self, url: Url) -> str:
        """Return the parent of ``url``."""
        return url_utils.parent(url)

    def name(self, url: Url) -> str:
        """Return the final path component of ``url``."""
        return url_utils.name(url)

    # ------------------------------------------------------------------ metadata

    def exists(self, url: Url) -> bool:
        """Return whether ``url`` exists."""
        text = self.normalize(url)
        if self.is_local(text):
            return url_utils.local_path(text).exists()
        fs = self.filesystem(text)
        return bool(fs.exists(url_utils.fs_path(text)))

    def isdir(self, url: Url) -> bool:
        """Return whether ``url`` is a directory or prefix."""
        text = self.normalize(url)
        if self.is_local(text):
            return url_utils.local_path(text).is_dir()
        fs = self.filesystem(text)
        path = url_utils.fs_path(text)
        try:
            return bool(fs.isdir(path))
        except FileNotFoundError:
            return False

    def isfile(self, url: Url) -> bool:
        """Return whether ``url`` is a regular file."""
        text = self.normalize(url)
        if self.is_local(text):
            return url_utils.local_path(text).is_file()
        fs = self.filesystem(text)
        path = url_utils.fs_path(text)
        try:
            return bool(fs.isfile(path))
        except FileNotFoundError:
            return False

    def stat(self, url: Url) -> ObjectStat:
        """Return metadata for ``url``. Raises :class:`NotFoundError` if missing."""
        text = self.normalize(url)
        if not self.exists(text):
            raise NotFoundError(f"Path does not exist: {text}")

        if self.is_local(text):
            path = url_utils.local_path(text)
            st = path.stat()
            return ObjectStat(
                url=text,
                type="dir" if path.is_dir() else "file",
                size=None if path.is_dir() else st.st_size,
                mtime=st.st_mtime,
            )

        fs = self.filesystem(text)
        info = fs.info(url_utils.fs_path(text))
        return self._stat_from_info(text, info)

    def stat_or_none(self, url: Url) -> ObjectStat | None:
        """Return metadata for ``url``, or ``None`` if it does not exist."""
        try:
            return self.stat(url)
        except NotFoundError:
            return None

    def list(
        self,
        url: Url,
        *,
        recursive: bool = False,
        detail: bool = False,
    ) -> list[str] | list[ObjectStat]:
        """List children under ``url``."""
        text = self.normalize(url)
        if not self.exists(text):
            raise NotFoundError(f"Path does not exist: {text}")

        if self.is_local(text):
            root = url_utils.local_path(text)
            if not root.is_dir():
                raise UniFSError(f"Not a directory: {text}")
            if recursive:
                children = sorted(p for p in root.rglob("*") if p.exists())
            else:
                children = sorted(root.iterdir())
            if detail:
                return [self.stat(str(p)) for p in children]
            return [str(p) for p in children]

        fs = self.filesystem(text)
        path = url_utils.fs_path(text)
        if recursive:
            entries = fs.find(path, detail=detail)
            if detail:
                if isinstance(entries, dict):
                    return [
                        self._stat_from_info(self._remote_url(text, p), info) for p, info in sorted(entries.items())
                    ]
                return [self.stat(self._remote_url(text, p)) for p in sorted(entries)]
            return [self._remote_url(text, p) for p in sorted(entries)]

        entries = fs.ls(path, detail=detail)
        if detail:
            result: list[ObjectStat] = []
            for entry in entries:
                if isinstance(entry, dict):
                    entry_name = entry.get("name") or entry.get("Key")
                    if not entry_name:
                        continue
                    result.append(self._stat_from_info(self._remote_url(text, str(entry_name)), entry))
                else:
                    result.append(self.stat(self._remote_url(text, str(entry))))
            return result
        return [self._remote_url(text, str(entry)) for entry in entries]

    def list_dirs(self, url: Url) -> list[str]:
        """List immediate child directories under ``url``."""
        entries = self.list(url, recursive=False, detail=True)
        assert all(isinstance(e, ObjectStat) for e in entries)
        return [e.url for e in entries if e.type == "dir"]  # type: ignore[union-attr]

    # ------------------------------------------------------------------ IO

    @contextmanager
    def open(self, url: Url, mode: str = "rb", **kwargs: Any) -> Iterator[BinaryIO | TextIO]:
        """Open ``url`` for reading or writing."""
        text = self.normalize(url)
        if self.is_local(text):
            path = url_utils.local_path(text)
            if "w" in mode or "a" in mode or "x" in mode:
                path.parent.mkdir(parents=True, exist_ok=True)
            with path.open(mode, **kwargs) as handle:
                yield handle
            return

        import fsspec

        storage_options = self.fsspec_kwargs(text)
        with fsspec.open(text, mode, **storage_options, **kwargs) as handle:
            yield handle

    def read_bytes(self, url: Url) -> bytes:
        """Read an entire file as bytes."""
        with self.open(url, "rb") as handle:
            return handle.read()

    def write_bytes(self, url: Url, data: bytes) -> None:
        """Write bytes to a file, creating parents when local."""
        with self.open(url, "wb") as handle:
            handle.write(data)

    def read_text(self, url: Url, encoding: str = "utf-8") -> str:
        """Read an entire file as text."""
        return self.read_bytes(url).decode(encoding)

    def write_text(self, url: Url, data: str, encoding: str = "utf-8") -> None:
        """Write text to a file."""
        self.write_bytes(url, data.encode(encoding))

    # ------------------------------------------------------------------ transfer

    def copy(
        self,
        src: Url,
        dst: Url,
        *,
        recursive: bool = False,
        overwrite: bool = True,
    ) -> str:
        """Copy between any two URLs. Returns the normalized destination URL.

        Directory sources require ``recursive=True``. When ``overwrite=True``, an
        existing destination is replaced (file or directory tree).
        """
        src_text = self.normalize(src)
        dst_text = self.normalize(dst)

        if not self.exists(src_text):
            raise NotFoundError(f"Source does not exist: {src_text}")

        if url_utils.paths_conflict(src_text, dst_text):
            raise UniFSError(f"Refusing to copy when source and destination conflict: {src_text} -> {dst_text}")

        src_is_dir = self.isdir(src_text)
        if src_is_dir and not recursive:
            raise UniFSError(f"Refusing to copy directory without recursive=True: {src_text}")

        if not overwrite and self.exists(dst_text):
            raise FileExistsError(f"Destination already exists: {dst_text}")

        try:
            if self.is_local(src_text) and self.is_local(dst_text):
                self._copy_local(
                    url_utils.local_path(src_text),
                    url_utils.local_path(dst_text),
                    recursive=recursive,
                    overwrite=overwrite,
                )
            elif self.is_local(src_text) and self.is_remote(dst_text):
                self._put(
                    url_utils.local_path(src_text),
                    dst_text,
                    recursive=recursive,
                    overwrite=overwrite,
                )
            elif self.is_remote(src_text) and self.is_local(dst_text):
                self._get(
                    src_text,
                    url_utils.local_path(dst_text),
                    recursive=recursive,
                    overwrite=overwrite,
                )
            else:
                self._copy_remote(src_text, dst_text, recursive=recursive, overwrite=overwrite)
        except UniFSError:
            raise
        except Exception as exc:
            raise TransferError(f"Failed to copy {src_text} -> {dst_text}: {exc}") from exc

        return dst_text

    def move(
        self,
        src: Url,
        dst: Url,
        *,
        recursive: bool = False,
        overwrite: bool = True,
    ) -> str:
        """Move ``src`` to ``dst`` via copy then delete. Not atomic on remote stores.

        Directory sources require ``recursive=True``. Rejects same-path and
        parent/child relationships to avoid data loss.
        """
        src_text = self.normalize(src)
        dst_text = self.normalize(dst)

        if not self.exists(src_text):
            raise NotFoundError(f"Source does not exist: {src_text}")

        if url_utils.paths_conflict(src_text, dst_text):
            raise UniFSError(f"Refusing to move when source and destination conflict: {src_text} -> {dst_text}")

        src_is_dir = self.isdir(src_text)
        if src_is_dir and not recursive:
            raise UniFSError(f"Refusing to move directory without recursive=True: {src_text}")

        result = self.copy(src_text, dst_text, recursive=recursive, overwrite=overwrite)
        self.delete(src_text, recursive=src_is_dir)
        return result

    def delete(self, url: Url, *, recursive: bool = False) -> None:
        """Delete a file or directory/prefix."""
        text = self.normalize(url)
        if not self.exists(text):
            raise NotFoundError(f"Path does not exist: {text}")

        if self.is_local(text):
            path = url_utils.local_path(text)
            if path.is_dir():
                if not recursive:
                    raise UniFSError(f"Refusing to delete directory without recursive=True: {text}")
                shutil.rmtree(path)
            else:
                path.unlink()
            return

        fs = self.filesystem(text)
        path = url_utils.fs_path(text)
        if self.isdir(text) and not recursive:
            raise UniFSError(f"Refusing to delete directory without recursive=True: {text}")
        fs.rm(path, recursive=recursive)

    def makedirs(self, url: Url, *, exist_ok: bool = True) -> None:
        """Create a directory or remote prefix."""
        text = self.normalize(url)
        if self.is_local(text):
            url_utils.local_path(text).mkdir(parents=True, exist_ok=exist_ok)
            return
        fs = self.filesystem(text)
        fs.makedirs(url_utils.fs_path(text), exist_ok=exist_ok)

    def download(self, remote: Url, local: Url, *, recursive: bool = False, overwrite: bool = True) -> str:
        """Alias for :meth:`copy` from remote/local source to a local destination."""
        return self.copy(remote, local, recursive=recursive, overwrite=overwrite)

    def upload(self, local: Url, remote: Url, *, recursive: bool = False, overwrite: bool = True) -> str:
        """Alias for :meth:`copy` from a local source to a remote destination."""
        return self.copy(local, remote, recursive=recursive, overwrite=overwrite)

    def sync(
        self,
        binding: BindPath,
        *,
        direction: SyncDirection | None = None,
        force: bool = False,
    ) -> str:
        """Execute a :class:`BindPath` transfer and return the resulting path.

        - ``pull``: download ``remote`` into ``local`` (or default cache); returns local path.
        - ``push``: upload ``local`` tree to ``remote``; returns the published URL
          (the concrete generation URL for remote remotes, directly resolvable
          via :meth:`exists` / :meth:`open` / :meth:`stat` / :meth:`download`).
        - ``both``: pull then push (requires both ends).

        Rank participation follows ``binding.sync_mode``. Pull publication uses a
        local staging path and completion marker. Initialized distributed ranks
        exchange transfer and verification status so failures propagate to all ranks.
        Remote push publishes an immutable generation and updates a small completion
        marker that later pulls resolve. Push and ``both`` currently require
        ``global_rank0``.
        """
        if not isinstance(binding, BindPath):
            raise TypeError(f"sync() expects BindPath, got {type(binding).__name__}.")

        effective = direction or binding.sync_direction
        if effective in {"pull", "both"} and binding.remote is None:
            raise ValueError(f"sync direction {effective!r} requires binding.remote.")
        if effective in {"push", "both"}:
            if binding.remote is None or binding.local is None:
                raise ValueError(f"sync direction {effective!r} requires binding.remote and binding.local.")
            if binding.sync_mode != "global_rank0":
                raise ValueError("Push synchronization currently requires sync_mode='global_rank0'.")
        if effective == "both":
            local = self.sync(binding, direction="pull", force=force)
            push_binding = binding.model_copy(
                update={"local": local, "sync_direction": "push"},
            )
            return self.sync(push_binding, direction="push", force=force)
        if effective == "pull":
            return self._sync_pull(binding, force=force)
        if effective == "push":
            return self._sync_push(binding)
        raise UniFSError(f"Unknown sync_direction: {effective!r}")

    # ------------------------------------------------------------------ materialize

    def local_cache_path(self, url: Url, *, cache_dir: str | os.PathLike[str] | None = None) -> Path:
        """Return the local cache path for ``url`` without downloading."""
        text = self.normalize(url)
        if self.is_local(text):
            return url_utils.local_path(text)

        root = self._resolve_cache_dir(cache_dir)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        return root / self.scheme(text) / digest / self.name(text)

    def is_local_complete(self, url: Url, *, cache_dir: str | os.PathLike[str] | None = None) -> bool:
        """Return whether a complete local materialization of ``url`` exists."""
        text = self.normalize(url)
        if self.is_local(text):
            return self.exists(text)

        target = self.local_cache_path(text, cache_dir=cache_dir)
        return self._is_path_complete(target, text)

    def invalidate_local(self, url: Url, *, cache_dir: str | os.PathLike[str] | None = None) -> None:
        """Remove the local cache for ``url`` if present.

        Acquires the same file lock as :meth:`ensure_local`. Does not delete the
        lock file itself (other waiters may still hold or acquire it).
        """
        text = self.normalize(url)
        if self.is_local(text):
            return

        target = self.local_cache_path(text, cache_dir=cache_dir)
        marker = self._complete_marker(target)
        failed = self._failure_marker(target)
        in_progress = self._in_progress_marker(target)
        lock = self._lock_file(target)
        tmp = self._tmp_path(target)
        old = self._old_path(target)
        staging = tmp.with_name(tmp.name + ".get_staging")

        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("a+", encoding="utf-8") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                for path in (tmp, old, staging, target):
                    if path.is_dir():
                        shutil.rmtree(path, ignore_errors=True)
                    elif path.is_file() or path.is_symlink():
                        path.unlink(missing_ok=True)
                marker.unlink(missing_ok=True)
                failed.unlink(missing_ok=True)
                in_progress.unlink(missing_ok=True)
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def ensure_local(
        self,
        url: Url,
        *,
        cache_dir: str | os.PathLike[str] | None = None,
        recursive: bool | None = None,
        force: bool = False,
        sync_mode: SyncMode = "all",
        wait_timeout_seconds: float | None = None,
        wait_poll_seconds: float | None = None,
    ) -> Path:
        """Return a local path for ``url``, materializing remote content if needed.

        Local URLs are validated and returned as-is. Remote URLs are downloaded
        into ``cache_dir`` (or ``default_cache_dir``) with a complete marker so
        concurrent callers can share the same cache entry.

        ``sync_mode`` controls who downloads:

        - ``all``: every rank may download (file lock serializes writers)
        - ``global_rank0`` / ``local_rank0``: only the writer rank downloads;
          others wait for the complete marker

        Prefer :meth:`open` / :meth:`copy` / :meth:`fsspec_kwargs` for large
        checkpoints that should stay remote.
        """
        text = self.normalize(url)
        if self.is_local(text):
            path = url_utils.local_path(text)
            if not path.exists():
                raise NotFoundError(f"Local path does not exist: {path}")
            return path

        target = self.local_cache_path(text, cache_dir=cache_dir)
        return self._materialize_to(
            text,
            target,
            sync_mode=sync_mode,
            force=force,
            recursive=recursive,
            wait_timeout_seconds=wait_timeout_seconds,
            wait_poll_seconds=wait_poll_seconds,
        )

    # ------------------------------------------------------------------ fsspec integration

    def filesystem(self, url: Url) -> Any:
        """Return an fsspec filesystem client for ``url``.

        S3 clients are cached by bucket and credential fingerprint. Each call
        reloads credentials (including refresh callables); when the fingerprint
        changes, the cached client is replaced so temporary tokens stay valid.
        """
        import fsspec

        text = self.normalize(url)
        scheme = self.scheme(text)

        if scheme == "file":
            cache_key: tuple[Any, ...] = ("file",)
            cached = self._fs_cache.get(cache_key)
            if cached is not None:
                return cached[0]
            fs = fsspec.filesystem("file")
            self._fs_cache[cache_key] = (fs, None)
            return fs

        if scheme == "s3":
            credentials = load_s3_credentials(text, credentials_dir=self.credentials_dir)
            kwargs = s3_fsspec_kwargs_from_credentials(credentials)
            fingerprint = str(kwargs.pop("_unifs_fingerprint", ""))
            bucket = urlparse(text).netloc
            cred_dir = str(self.credentials_dir) if self.credentials_dir is not None else None
            cache_key = ("s3", cred_dir, bucket)
            cached = self._fs_cache.get(cache_key)
            if cached is not None and cached[1] == fingerprint:
                return cached[0]
            fs = fsspec.filesystem("s3", **kwargs)
            self._fs_cache[cache_key] = (fs, fingerprint)
            return fs

        cache_key = (scheme,)
        cached = self._fs_cache.get(cache_key)
        if cached is not None:
            return cached[0]
        fs = fsspec.filesystem(scheme)
        self._fs_cache[cache_key] = (fs, None)
        return fs

    def fsspec_kwargs(self, url: Url) -> dict[str, Any]:
        """Return fsspec storage options for ``url`` (empty for local paths)."""
        text = self.normalize(url)
        if self.is_local(text):
            return {}
        if self.scheme(text) == "s3":
            credentials = load_s3_credentials(text, credentials_dir=self.credentials_dir)
            kwargs = s3_fsspec_kwargs_from_credentials(credentials)
            kwargs.pop("_unifs_fingerprint", None)
            return kwargs
        return {}

    def as_fsspec_url(self, url: Url) -> str:
        """Return a normalized URL suitable for fsspec / DCP."""
        return self.normalize(url)

    def load_credentials(self, url: Url) -> Any:
        """Load project credentials for ``url`` when applicable (S3 only today)."""
        text = self.normalize(url)
        if self.scheme(text) != "s3":
            raise UniFSError(f"No credential loader for scheme {self.scheme(text)!r}.")
        return load_s3_credentials(text, credentials_dir=self.credentials_dir)

    # ------------------------------------------------------------------ internals

    def _sync_pull(self, binding: BindPath, *, force: bool) -> str:
        remote = binding.remote
        if remote is None:
            raise ValueError("Pull synchronization requires binding.remote.")
        text = self.normalize(remote)

        if binding.local:
            target = Path(binding.local).expanduser()
            if self.is_local(text) and url_utils.local_path(text).resolve() == target.resolve():
                path = url_utils.local_path(text)
                error = None if path.exists() else NotFoundError(f"Local path does not exist: {path}")
                self._raise_sync_errors(error, phase="pull validation")
                return str(path)
            result = self._materialize_to(
                text,
                target,
                sync_mode=binding.sync_mode,
                force=force,
            )
        elif self.is_local(text):
            path = url_utils.local_path(text)
            error = None if path.exists() else NotFoundError(f"Local path does not exist: {path}")
            self._raise_sync_errors(error, phase="pull validation")
            return str(path)
        else:
            result = self.ensure_local(text, force=force, sync_mode=binding.sync_mode)
        return str(result)

    def _sync_push(self, binding: BindPath) -> str:
        local = binding.local
        remote = binding.remote
        if local is None or remote is None:
            raise ValueError("Push synchronization requires binding.local and binding.remote.")
        if binding.sync_mode != "global_rank0":
            raise ValueError("Push synchronization currently requires sync_mode='global_rank0'.")

        remote_root = self.normalize(remote)
        writer = is_sync_writer(binding.sync_mode)
        error: Exception | None = None
        published_url = remote_root
        if writer:
            try:
                local_root = url_utils.local_path(self.normalize(local))
                if not local_root.exists():
                    raise NotFoundError(f"Local path does not exist: {local_root}")
                if not local_root.is_dir() and not local_root.is_file():
                    raise UniFSError(f"push expects a local file or directory, got: {local_root}")
                published_url = self._publish_push(local_root, remote_root)
            except Exception as exc:
                error = exc
        self._raise_sync_errors(error, phase="push")
        return published_url

    def _materialize_to(
        self,
        source: str,
        target: Path,
        *,
        sync_mode: SyncMode,
        force: bool,
        recursive: bool | None = None,
        wait_timeout_seconds: float | None = None,
        wait_poll_seconds: float | None = None,
    ) -> Path:
        """Materialize ``source`` into an explicit local target and coordinate ranks."""
        source = self.normalize(source)
        distributed = self._distributed_sync_active()
        complete = self._is_path_complete(target, source)
        if not distributed and not force and complete:
            return target

        writer = is_sync_writer(sync_mode)
        if force and not distributed and not writer:
            raise UniFSError("force=True on a non-writer rank requires an initialized distributed process group.")
        error: Exception | None = None
        if writer and (force or not complete):
            try:
                self._materialize_writer(
                    source,
                    target,
                    sync_mode=sync_mode,
                    force=force,
                    recursive=recursive,
                )
            except Exception as exc:
                error = exc

        if distributed:
            self._raise_sync_errors(error, phase="pull transfer")
            verification_error = None
            if not self._is_path_complete(target, source):
                verification_error = TransferError(
                    f"Materialized path is unavailable on this rank; sync_mode={sync_mode!r} "
                    f"requires a shared target or a writer on each node: {target}"
                )
            self._raise_sync_errors(verification_error, phase="pull verification")
            return target

        if error is not None:
            raise error
        if not writer:
            self._wait_for_path_complete(
                target,
                source,
                wait_timeout_seconds=wait_timeout_seconds,
                wait_poll_seconds=wait_poll_seconds,
            )
        return target

    def _materialize_writer(
        self,
        source: str,
        target: Path,
        *,
        sync_mode: SyncMode,
        force: bool,
        recursive: bool | None,
    ) -> None:
        marker = self._complete_marker(target)
        failed = self._failure_marker(target)
        in_progress = self._in_progress_marker(target)
        lock = self._lock_file(target)
        tmp = self._tmp_path(target)
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("a+", encoding="utf-8") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                if not force and self._is_path_complete(target, source):
                    return
                self._write_json_marker(
                    in_progress,
                    {
                        "generation": uuid.uuid4().hex,
                        "source": source,
                    },
                )
                try:
                    marker.unlink(missing_ok=True)
                    failed.unlink(missing_ok=True)
                    read_source, source_generation = self._source_descriptor(source)
                    if not self.exists(read_source):
                        raise NotFoundError(f"Source path does not exist: {read_source}")

                    use_recursive = self.isdir(read_source) if recursive is None else recursive
                    self._remove_local_path(tmp)
                    self.copy(read_source, tmp, recursive=bool(use_recursive), overwrite=True)
                    self._verify_source_generation(source, source_generation)
                    self._publish_local_target(tmp, target)
                    self._write_path_marker(marker, source=source, sync_mode=sync_mode)
                except Exception as exc:
                    self._remove_local_path(tmp)
                    self._write_failure_marker(failed, source=source, error=exc)
                    raise
                finally:
                    in_progress.unlink(missing_ok=True)
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def _publish_push(self, local_root: Path, remote_root: str) -> str:
        """Publish ``local_root`` to ``remote_root`` and return the published URL.

        Local remotes are published in place and return the local path. Remote
        remotes are published as an immutable generation and return the concrete
        generation URL, which is the only resolvable path (the logical
        ``remote_root`` exists only as a marker).
        """
        generation = uuid.uuid4().hex
        recursive = local_root.is_dir()
        if self.is_local(remote_root):
            target = url_utils.local_path(remote_root)
            staging = target.with_name(f"{target.name}{_TMP_SUFFIX}_{generation}")
            marker = self._complete_marker(target)
            lock = self._lock_file(target)
            try:
                self.copy(local_root, staging, recursive=recursive, overwrite=True)
                lock.parent.mkdir(parents=True, exist_ok=True)
                with lock.open("a+", encoding="utf-8") as lock_handle:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                    try:
                        marker.unlink(missing_ok=True)
                        self._publish_local_target(staging, target)
                        self._write_path_marker(
                            marker,
                            source=str(local_root),
                            sync_mode="global_rank0",
                            generation=generation,
                        )
                    finally:
                        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            finally:
                self._remove_local_path(staging)
            return str(target)

        generation_url = url_utils.join(remote_root, f".unifs_generation_{generation}")
        marker = url_utils.join(remote_root, _COMPLETE_SUFFIX)
        published = False
        try:
            self.copy(local_root, generation_url, recursive=recursive, overwrite=True)
            self.write_text(
                marker,
                json.dumps(
                    {
                        "generation": generation,
                        "payload": generation_url,
                        "source": str(local_root),
                        "sync_mode": "global_rank0",
                    },
                    sort_keys=True,
                ),
            )
            published = True
            return generation_url
        finally:
            if not published:
                try:
                    if self.exists(generation_url):
                        self.delete(generation_url, recursive=recursive)
                except Exception:
                    pass

    def _wait_for_path_complete(
        self,
        target: Path,
        source: str,
        *,
        wait_timeout_seconds: float | None,
        wait_poll_seconds: float | None,
    ) -> None:
        timeout = float(wait_timeout_seconds if wait_timeout_seconds is not None else self.wait_timeout_seconds)
        poll = float(wait_poll_seconds if wait_poll_seconds is not None else self.wait_poll_seconds)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            active = self._read_json_marker(self._in_progress_marker(target))
            active_source = active.get("source") if active is not None else None
            failure = self._read_failure_marker(target, source)
            if failure is not None and active_source != self.normalize(source):
                raise TransferError(f"Materialization failed for {source}: {failure}")
            if self._is_path_complete(target, source):
                return
            time.sleep(poll)
        raise TimeoutError(f"Path materialization incomplete after wait: {source} -> {target}")

    @staticmethod
    def _distributed_sync_active() -> bool:
        try:
            import torch.distributed as dist
        except Exception:
            return False
        return bool(dist.is_available() and dist.is_initialized())

    def _raise_sync_errors(self, error: Exception | None, *, phase: str) -> None:
        if not self._distributed_sync_active():
            if error is not None:
                raise error
            return

        import torch.distributed as dist

        local_error = None if error is None else f"rank={dist.get_rank()}: {type(error).__name__}: {error}"
        gathered: list[str | None] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, local_error)
        failures = [message for message in gathered if message is not None]
        if not failures:
            return
        if error is not None:
            raise error
        raise TransferError(f"Distributed {phase} failed: {'; '.join(failures)}")

    def _publish_local_target(self, staging: Path, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        old = self._old_path(target)
        self._remove_local_path(old)
        moved_old = False
        try:
            if target.exists() or target.is_symlink():
                os.replace(target, old)
                moved_old = True
            os.replace(staging, target)
        except Exception:
            if moved_old and not target.exists() and old.exists():
                os.replace(old, target)
            raise
        else:
            self._remove_local_path(old)

    def _resolve_cache_dir(self, cache_dir: str | os.PathLike[str] | None) -> Path:
        if cache_dir is not None:
            return Path(cache_dir)
        if self.default_cache_dir is not None:
            return self.default_cache_dir
        raise UniFSError(
            "cache_dir is required for remote ensure_local when UniFS.default_cache_dir / MVP_CACHE_DIR is unset."
        )

    @staticmethod
    def _complete_marker(target: Path) -> Path:
        return target.with_name(target.name + _COMPLETE_SUFFIX)

    @staticmethod
    def _failure_marker(target: Path) -> Path:
        return target.with_name(target.name + _FAILED_SUFFIX)

    @staticmethod
    def _in_progress_marker(target: Path) -> Path:
        return target.with_name(target.name + _IN_PROGRESS_SUFFIX)

    @staticmethod
    def _lock_file(target: Path) -> Path:
        return target.with_name(target.name + _LOCK_SUFFIX)

    @staticmethod
    def _old_path(target: Path) -> Path:
        return target.with_name(target.name + _OLD_SUFFIX)

    @staticmethod
    def _tmp_path(target: Path) -> Path:
        return target.with_name(target.name + _TMP_SUFFIX)

    def _is_path_complete(self, target: Path, source: str) -> bool:
        data = self._read_json_marker(self._complete_marker(target))
        return bool(target.exists() and data is not None and data.get("source") == self.normalize(source))

    def _write_path_marker(
        self,
        marker: Path,
        *,
        source: str,
        sync_mode: SyncMode,
        generation: str | None = None,
    ) -> None:
        self._write_json_marker(
            marker,
            {
                "generation": generation or uuid.uuid4().hex,
                "source": self.normalize(source),
                "sync_mode": sync_mode,
            },
        )

    def _write_failure_marker(self, marker: Path, *, source: str, error: Exception) -> None:
        self._write_json_marker(
            marker,
            {
                "error": f"{type(error).__name__}: {error}",
                "source": self.normalize(source),
            },
        )

    def _read_failure_marker(self, target: Path, source: str) -> str | None:
        data = self._read_json_marker(self._failure_marker(target))
        if data is None or data.get("source") != self.normalize(source):
            return None
        error = data.get("error")
        return str(error) if error is not None else "unknown writer error"

    def _source_descriptor(self, source: str) -> tuple[str, str | None]:
        if self.is_local(source):
            marker: str | Path = self._complete_marker(url_utils.local_path(source))
            marker_exists = Path(marker).is_file()
        else:
            in_progress = url_utils.join(source, _IN_PROGRESS_SUFFIX)
            if self.exists(in_progress):
                raise TransferError(f"Remote source is being published: {source}")
            marker = url_utils.join(source, _COMPLETE_SUFFIX)
            marker_exists = self.exists(marker)
        if not marker_exists:
            return source, None
        try:
            text = Path(marker).read_text(encoding="utf-8") if isinstance(marker, Path) else self.read_text(marker)
            data = json.loads(text)
        except (OSError, ValueError, TypeError) as exc:
            raise TransferError(f"Invalid completion marker: {marker}") from exc
        generation = data.get("generation") if isinstance(data, dict) else None
        if not generation:
            raise TransferError(f"Invalid completion marker: {marker}")
        payload = data.get("payload", source)
        if not isinstance(payload, str) or not payload:
            raise TransferError(f"Invalid completion marker payload: {marker}")
        return self.normalize(payload), str(generation)

    def _verify_source_generation(self, source: str, expected: str | None) -> None:
        _, current = self._source_descriptor(source)
        if current != expected:
            raise TransferError(f"Source changed while being materialized: {source}")

    @staticmethod
    def _read_json_marker(marker: Path) -> dict[str, Any] | None:
        try:
            value = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        return value if isinstance(value, dict) else None

    @staticmethod
    def _write_json_marker(marker: Path, data: dict[str, Any]) -> None:
        marker.parent.mkdir(parents=True, exist_ok=True)
        staging = marker.with_name(marker.name + _TMP_SUFFIX)
        staging.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
        os.replace(staging, marker)

    @staticmethod
    def _remove_local_path(path: Path) -> None:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists() or path.is_symlink():
            path.unlink(missing_ok=True)

    def _remove_if_exists(self, url: str, *, recursive: bool) -> None:
        if self.exists(url):
            self.delete(url, recursive=recursive or self.isdir(url))

    def _copy_local(self, src: Path, dst: Path, *, recursive: bool, overwrite: bool) -> None:
        if src.is_dir():
            if not recursive:
                raise UniFSError(f"Refusing to copy directory without recursive=True: {src}")
            if dst.exists():
                if not overwrite:
                    raise FileExistsError(f"Destination already exists: {dst}")
                if dst.is_dir():
                    shutil.rmtree(dst)
                else:
                    dst.unlink()
            shutil.copytree(src, dst)
            return
        if dst.exists() and not overwrite:
            raise FileExistsError(f"Destination already exists: {dst}")
        if dst.is_dir():
            if not overwrite:
                raise FileExistsError(f"Destination is a directory: {dst}")
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    def _put(self, local: Path, remote: str, *, recursive: bool, overwrite: bool) -> None:
        fs = self.filesystem(remote)
        remote_path = url_utils.fs_path(remote)
        if local.is_dir():
            if not recursive:
                raise UniFSError(f"Refusing to upload directory without recursive=True: {local}")
            if self.exists(remote):
                if not overwrite:
                    raise FileExistsError(f"Destination already exists: {remote}")
                # Replace destination prefix so stale files are not retained.
                self.delete(remote, recursive=True)
            fs.put(str(local), remote_path, recursive=True)
            return

        if self.exists(remote):
            if not overwrite:
                raise FileExistsError(f"Destination already exists: {remote}")
            if self.isdir(remote):
                self.delete(remote, recursive=True)
            else:
                self.delete(remote, recursive=False)

        parent = str(Path(remote_path).parent).replace("\\", "/")
        if parent and parent not in {".", "/"}:
            try:
                fs.makedirs(parent, exist_ok=True)
            except Exception:
                pass
        fs.put(str(local), remote_path)

    def _get(self, remote: str, local: Path, *, recursive: bool, overwrite: bool = True) -> None:
        fs = self.filesystem(remote)
        remote_path = url_utils.fs_path(remote)
        local.parent.mkdir(parents=True, exist_ok=True)

        if local.exists():
            if not overwrite:
                raise FileExistsError(f"Destination already exists: {local}")
            if local.is_dir():
                shutil.rmtree(local)
            else:
                local.unlink()

        if recursive or self.isdir(remote):
            if not recursive and self.isdir(remote):
                raise UniFSError(f"Refusing to download directory without recursive=True: {remote}")
            staging = local.with_name(local.name + ".get_staging")
            if staging.exists():
                shutil.rmtree(staging)
            staging.mkdir(parents=True, exist_ok=True)
            try:
                fs.get(remote_path, str(staging), recursive=True)
                basename = remote_path.rstrip("/").rsplit("/", 1)[-1]
                nested = staging / basename
                source = nested if nested.exists() else staging
                if source.is_dir():
                    shutil.copytree(source, local)
                else:
                    shutil.copy2(source, local)
            finally:
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)
            return
        fs.get(remote_path, str(local))

    def _copy_remote(self, src: str, dst: str, *, recursive: bool, overwrite: bool) -> None:
        if self.isdir(src) and not recursive:
            raise UniFSError(f"Refusing to copy directory without recursive=True: {src}")

        if self.scheme(src) == "s3" and self.scheme(dst) == "s3" and self._s3_backends_compatible(src, dst):
            if self.exists(dst):
                if not overwrite:
                    raise FileExistsError(f"Destination already exists: {dst}")
                self.delete(dst, recursive=self.isdir(dst))
            fs = self.filesystem(src)
            src_path = url_utils.fs_path(src)
            dst_path = url_utils.fs_path(dst)
            try:
                try:
                    fs.copy(src_path, dst_path, recursive=recursive, on_error="raise")
                except TypeError:
                    # Older fsspec/s3fs without on_error.
                    fs.copy(src_path, dst_path, recursive=recursive)
                return
            except Exception:
                # Fall back to materialize-through-local when server-side copy fails.
                pass

        with tempfile.TemporaryDirectory(prefix="unifs_copy_") as tmp:
            tmp_path = Path(tmp) / "payload"
            self._get(src, tmp_path, recursive=recursive or self.isdir(src), overwrite=True)
            self._put(tmp_path, dst, recursive=tmp_path.is_dir(), overwrite=overwrite)

    def _s3_backends_compatible(self, src: str, dst: str) -> bool:
        """Return True when src/dst share the same S3 client configuration."""
        src_kwargs = self.fsspec_kwargs(src)
        dst_kwargs = self.fsspec_kwargs(dst)
        keys = ("key", "secret", "token", "use_ssl")
        if any(src_kwargs.get(k) != dst_kwargs.get(k) for k in keys):
            return False
        src_client = src_kwargs.get("client_kwargs") or {}
        dst_client = dst_kwargs.get("client_kwargs") or {}
        for key in ("endpoint_url", "region_name", "verify"):
            if src_client.get(key) != dst_client.get(key):
                return False
        src_config = src_kwargs.get("config_kwargs") or {}
        dst_config = dst_kwargs.get("config_kwargs") or {}
        return src_config == dst_config

    def _remote_url(self, base: str, entry: str) -> str:
        """Build a full remote URL from a base URL and an fs entry name."""
        entry = entry.replace("\\", "/")
        scheme = self.scheme(base)
        if entry.startswith(f"{scheme}://"):
            return entry
        if "://" not in entry:
            return f"{scheme}://{entry.lstrip('/')}"
        return entry

    def _stat_from_info(self, url: str, info: dict[str, Any]) -> ObjectStat:
        raw_type = str(info.get("type", "other")).lower()
        if raw_type in {"directory", "dir"}:
            obj_type: str = "dir"
        elif raw_type in {"file", "blob"}:
            obj_type = "file"
        else:
            obj_type = "other"
        size = info.get("size")
        mtime = info.get("mtime") or info.get("LastModified")
        if hasattr(mtime, "timestamp"):
            mtime = mtime.timestamp()
        etag = info.get("ETag") or info.get("etag")
        if isinstance(etag, str):
            etag = etag.strip('"')
        else:
            etag = None
        return ObjectStat(
            url=url,
            type=obj_type,  # type: ignore[arg-type]
            size=int(size) if size is not None else None,
            mtime=float(mtime) if mtime is not None else None,
            etag=etag,
            extra={k: v for k, v in info.items() if k not in {"name", "size", "type", "mtime", "ETag", "etag"}},
        )
