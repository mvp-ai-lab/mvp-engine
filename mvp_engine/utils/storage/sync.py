"""Sync BindPath fields from Engine config via UniFS."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from mvp_engine.distributed.utils import get_rank
from mvp_engine.engine.hooks import Hook, HookContext, on
from mvp_engine.observability import simple_info
from mvp_engine.utils.storage.bind_path import BindPath
from mvp_engine.utils.storage.unifs import UniFS
from mvp_engine.utils.storage.urls import normalize

HookDirection = Literal["pull", "push", "both"]


class StorageSyncHookConfig(BaseModel):
    """Storage synchronization Hook options."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    enabled: bool = True
    direction: HookDirection = "both"


def iter_bind_paths(config: BaseModel) -> list[tuple[Any, str | int, BindPath]]:
    """Collect ``(container, key, BindPath)`` triples under a pydantic config tree."""
    found: list[tuple[Any, str | int, BindPath]] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, BaseModel):
            for name in type(obj).model_fields:
                value = getattr(obj, name)
                if isinstance(value, BindPath):
                    found.append((obj, name, value))
                else:
                    walk(value)
            return
        if isinstance(obj, list):
            for i, item in enumerate(obj):
                if isinstance(item, BindPath):
                    found.append((obj, i, item))
                else:
                    walk(item)
            return
        if isinstance(obj, dict):
            for key, item in obj.items():
                if isinstance(item, BindPath):
                    found.append((obj, key, item))
                else:
                    walk(item)

    walk(config)
    return found


def _assign(container: Any, key: str | int, value: Any) -> None:
    if isinstance(container, BaseModel):
        setattr(container, str(key), value)
    else:
        container[key] = value


def _shorten_path(value: str | None, limit: int = 56) -> str:
    text = value or "?"
    if len(text) <= limit:
        return text
    return f"{text[:24]}…{text[-31:]}"


def _log_transfer(direction: Literal["pull", "push"], source: str | None, destination: str | None) -> None:
    if get_rank() == 0:
        simple_info(f"[storage] {direction} {_shorten_path(source)} -> {_shorten_path(destination)}")


def _all_ranks_finalized(context: HookContext) -> bool:
    local_error = None
    if context.exception is not None:
        local_error = f"{type(context.exception).__name__}: {context.exception}"

    try:
        import torch.distributed as dist
    except Exception:
        return local_error is None
    if not dist.is_available() or not dist.is_initialized():
        return local_error is None

    gathered: list[str | None] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local_error)
    return not any(error is not None for error in gathered)


def sync_config_paths(
    config: BaseModel,
    fs: UniFS,
    *,
    direction: Literal["pull", "push"],
    deferred_pushes: list[BindPath] | None = None,
) -> int:
    """Recursively sync every BindPath whose ``sync_direction`` matches ``direction``.

    On pull, each matched field is replaced with the resulting local path string.
    When ``deferred_pushes`` is provided, ``both`` bindings are copied into it
    with their materialized local path so a later push can retain the binding.

    Returns the number of BindPath values that were synchronized.
    """
    bindings = iter_bind_paths(config)
    if direction == "pull":
        targets: dict[Path, str] = {}
        for _, _, binding in bindings:
            if binding.sync_direction not in {"pull", "both"} or binding.local is None:
                continue
            target = Path(binding.local).expanduser().resolve()
            if binding.remote is None:
                raise ValueError("Pull BindPath requires a remote source.")
            remote = normalize(binding.remote)
            previous = targets.setdefault(target, remote)
            if previous != remote:
                raise ValueError(
                    f"Conflicting BindPath remotes target the same local path {target}: {previous!r} and {remote!r}."
                )

    count = 0
    for container, key, binding in bindings:
        if direction == "pull":
            if binding.sync_direction not in {"pull", "both"}:
                continue
            local = fs.sync(binding, direction="pull")
            _log_transfer("pull", binding.remote, local)
            if binding.sync_direction == "both" and deferred_pushes is not None:
                deferred_pushes.append(binding.model_copy(update={"local": local}))
            _assign(container, key, local)
            count += 1
        else:
            if binding.sync_direction not in {"push", "both"}:
                continue
            remote = fs.sync(binding, direction="push")
            _log_transfer("push", binding.local, remote)
            count += 1
    return count


class StorageSyncHook(Hook):
    """Sync BindPath entries found anywhere in Engine config.

    Recursively walks the config tree. Any value that is a :class:`BindPath` and
    whose ``sync_direction`` matches the requested transfer is synced via UniFS.

    - before logger initialization: pull (``sync_direction`` pull/both)
    - after successful training finalization: push (``sync_direction`` push/both)

    Args:
        direction: Limit which transfers this hook performs: ``pull``, ``push``,
            or ``both`` (default).
        unifs: Optional shared UniFS instance; defaults to :meth:`UniFS.from_env`.
    """

    ConfigSchema = StorageSyncHookConfig

    def __init__(
        self,
        *,
        direction: HookDirection = "both",
        unifs: UniFS | None = None,
    ) -> None:
        if direction not in {"pull", "push", "both"}:
            raise ValueError("direction must be 'pull', 'push', or 'both'.")
        self.direction: HookDirection = direction
        self._fs = unifs
        self._deferred_pushes: list[BindPath] = []

    @classmethod
    def from_config(cls, config: StorageSyncHookConfig, *, unifs: UniFS | None = None) -> "StorageSyncHook":
        """Build a storage synchronization Hook from its shared configuration schema."""
        return cls(direction=config.direction, unifs=unifs)

    def _fs_or_env(self) -> UniFS:
        if self._fs is None:
            self._fs = UniFS.from_env()
        return self._fs

    @on("prepare_logger.enter")
    def pull_inputs(self, context: HookContext) -> None:
        """Pull remote BindPath fields before output files and training inputs are opened."""
        if self.direction not in {"pull", "both"}:
            return
        self._deferred_pushes.clear()
        sync_config_paths(
            context.engine.config,
            self._fs_or_env(),
            direction="pull",
            deferred_pushes=self._deferred_pushes if self.direction == "both" else None,
        )

    @on("after_train.exit")
    def push_outputs(self, context: HookContext) -> None:
        """Push BindPath fields after successful training finalization."""
        if self.direction not in {"push", "both"}:
            return
        has_config_push = any(
            binding.sync_direction in {"push", "both"} for _, _, binding in iter_bind_paths(context.engine.config)
        )
        if not has_config_push and not self._deferred_pushes:
            return
        if not _all_ranks_finalized(context):
            if get_rank() == 0:
                simple_info("[storage] skipped push because training finalization failed on at least one rank")
            return
        fs = self._fs_or_env()
        sync_config_paths(context.engine.config, fs, direction="push")
        for binding in self._deferred_pushes:
            remote = fs.sync(binding, direction="push")
            _log_transfer("push", binding.local, remote)
        self._deferred_pushes.clear()


__all__ = [
    "HookDirection",
    "StorageSyncHook",
    "StorageSyncHookConfig",
    "iter_bind_paths",
    "sync_config_paths",
]
