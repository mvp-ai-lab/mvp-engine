"""Temporary recipe-local checkpoint lifecycle manager."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.api import CheckpointException

from mvp_engine.distributed.utils import (
    broadcast_from_main,
    get_rank,
    get_world_size,
    is_main_process,
)
from mvp_engine.engine import Hook, HookContext, on
from mvp_engine.observability import logger
from mvp_engine.utils.checkpointing.parallel_sl_util import write_latest_run_pointer
from mvp_engine.utils.storage import BindPath, UniFS

from .hf_export import export_hf_checkpoint, resolve_hf_export_objects
from .state import (
    LoadScope,
    apply_dcp_state,
    build_dcp_load_target,
    build_dcp_state,
    capture_rank_state,
    full_hf_state_dict,
    restore_rank_state,
    state_schema,
)

FORMAT = "kingllm-temp-checkpoint-v1"
METADATA_FILENAME = "metadata.json"
COMPLETE_FILENAME = "complete.json"
LATEST_FILENAME = "latest"
STATE_DIRNAME = "state"
HF_DIRNAME = "hf_model"
RANK_STATE_DIRNAME = "rank_state"
SHARED_STATE_FILENAME = "engine.pt"
REMOTE_COMPLETE_SUFFIX = ".unifs_complete"


class _ActiveIteratorHook(Hook):
    """Capture the active training iterator without entering Hook state."""

    checkpointable = False

    def __init__(self) -> None:
        self.iterator: Any | None = None

    @on("data_step.enter")
    def capture(self, context: HookContext) -> None:
        """Remember the iterator that owns resumable worker progress."""
        self.iterator = context.args[0]


@dataclass(slots=True)
class _PendingSave:
    name: str
    staging_path: Path
    final_path: Path
    future: Future | None
    metadata: dict[str, Any]
    local_published: bool = False
    remote_published: bool = False
    retention_applied: bool = False
    removed_names: list[str] | None = None
    remote_retention_applied: bool = False
    remote_previous_payload: str | None = None


class CheckpointManager:
    """Own KingLLM checkpoint save, load, publication, and retention."""

    def __init__(self, engine: Any) -> None:
        """Bind the temporary manager to one KingLLM engine."""
        self.engine = engine
        self.config = engine.config.checkpoint
        self.checkpoint_dir = engine.run_dir / "checkpoints"
        self.storage = UniFS()
        self.iterator_hook = _ActiveIteratorHook()
        self._dcp_group = self._create_gloo_group()
        self._control_group = self._create_gloo_group()
        self._pending: _PendingSave | None = None
        self._disposed = False

    def save(self, *, force: bool = False) -> None:
        """Start or complete one policy-controlled checkpoint save."""
        if self._disposed:
            raise RuntimeError("CheckpointManager is disposed.")
        self.wait()

        loop = self.engine.train_loop.state
        if (not force and loop.steps_completed % int(self.config.interval) != 0) or self.engine.config.dev_mode:
            return
        if loop.micro_step:
            logger.warning("Skipping checkpoint because an accumulation window is still open.")
            return

        progress = loop.epochs_completed if self.engine.loop_policy == "epoch" else loop.steps_completed
        name = f"{self.engine.loop_policy}_{progress}"
        staging_path = self._new_staging_path(name)
        final_path = self.checkpoint_dir / name
        self._prepare_staging(staging_path)

        def save_rank_state() -> None:
            data_state = self._capture_data_state()
            rank_state = capture_rank_state(self.engine, data_state)
            rank_path = staging_path / RANK_STATE_DIRNAME / f"rank_{get_rank()}.pt"
            rank_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(rank_state, rank_path)

        self._run_phase(
            save_rank_state,
            phase="rank-local checkpoint state write",
            main_only=False,
        )

        self._run_phase(
            lambda: torch.save(
                self._shared_engine_state(),
                staging_path / SHARED_STATE_FILENAME,
            ),
            phase="shared checkpoint state write",
            main_only=True,
        )
        self._barrier()

        payload = build_dcp_state(
            self.engine.parallel_plan,
            self.engine.model,
            self.engine.optimizer,
        )
        if bool(self.config.hf_enable):
            self._export_hf(staging_path)

        metadata = self._metadata(name, payload)
        state_path = staging_path / STATE_DIRNAME
        future = None
        error = None
        try:
            if bool(self.config.async_save):
                future = dcp.async_save(
                    payload,
                    checkpoint_id=str(state_path),
                    process_group=self._dcp_group,
                )
            else:
                dcp.save(
                    payload,
                    checkpoint_id=str(state_path),
                    process_group=self._dcp_group,
                )
        except (CheckpointException, Exception) as exc:
            error = f"{type(exc).__name__}: {exc}"
        try:
            self._raise_distributed_error(error, "checkpoint data save start")
        except RuntimeError:
            if future is not None:
                try:
                    future.result()
                except (CheckpointException, Exception):
                    pass
            raise

        self._pending = _PendingSave(
            name=name,
            staging_path=staging_path,
            final_path=final_path,
            future=future,
            metadata=metadata,
        )
        if future is None or force:
            self.wait()

    def wait(self) -> None:
        """Wait for and atomically publish the pending checkpoint."""
        pending = self._pending
        if pending is None:
            return

        local_error = None
        try:
            if pending.future is not None:
                pending.future.result()
        except (CheckpointException, Exception) as exc:
            local_error = f"{type(exc).__name__}: {exc}"
        self._raise_distributed_error(local_error, "checkpoint data write")
        self._barrier()

        if not pending.local_published:
            self._run_phase(
                lambda: self._publish_local(pending),
                phase="checkpoint local publication",
                main_only=True,
            )
            pending.local_published = True
        self._barrier()

        if self.config.storage_root and not pending.remote_published:
            self._publish_remote(pending)
            pending.remote_published = True
            self._barrier()

        if pending.removed_names is None:
            pending.removed_names = self._run_phase(
                lambda: self._retention_candidates(pending.name),
                phase="checkpoint retention planning",
                main_only=True,
            )
        if not pending.retention_applied:
            self._run_phase(
                lambda: self._remove_local_checkpoints(pending.removed_names or []),
                phase="checkpoint retention",
                main_only=True,
            )
            pending.retention_applied = True
        if self.config.storage_root and pending.removed_names and not pending.remote_retention_applied:
            self._run_phase(
                lambda: self._remove_remote_checkpoints(pending.removed_names or []),
                phase="remote checkpoint retention",
                main_only=True,
            )
            pending.remote_retention_applied = True
        self._barrier()
        self._pending = None

    def load(
        self,
        path: str | os.PathLike[str],
        *,
        scope: LoadScope | None = None,
    ) -> None:
        """Restore a complete or scoped checkpoint into the bound engine."""
        if self._disposed:
            raise RuntimeError("CheckpointManager is disposed.")
        self.wait()
        scope = scope or LoadScope.full()
        checkpoint_path = self._resolve_load_path(path)

        def validate() -> dict[str, Any]:
            metadata = self._validate_checkpoint(checkpoint_path)
            self._validate_topology(metadata, scope)
            return metadata

        metadata = self._run_phase(
            validate,
            phase="checkpoint load preflight",
            main_only=False,
        )

        rank_state = None
        resumed_loader = None
        if scope.data or scope.hooks or scope.rng:

            def load_rank_state() -> tuple[dict[str, Any], Any | None]:
                rank_state_path = checkpoint_path / RANK_STATE_DIRNAME / f"rank_{get_rank()}.pt"
                if not rank_state_path.is_file():
                    raise FileNotFoundError(f"Rank-local checkpoint state not found: {rank_state_path}")
                loaded = torch.load(
                    rank_state_path,
                    map_location="cpu",
                    weights_only=False,
                )
                return loaded, self._preflight_data_state(loaded, scope)

            rank_state, resumed_loader = self._run_phase(
                load_rank_state,
                phase="rank-local checkpoint load preflight",
                main_only=False,
            )

        target = build_dcp_load_target(
            self.engine.parallel_plan,
            self.engine.model,
            getattr(self.engine, "optimizer", None),
            scope,
        )
        if target:
            self._validate_state_schema(metadata, target)
            error = None
            try:
                dcp.load(
                    target,
                    checkpoint_id=str(checkpoint_path / STATE_DIRNAME),
                    process_group=self._dcp_group,
                )
            except (CheckpointException, Exception) as exc:
                error = f"{type(exc).__name__}: {exc}"
            self._raise_distributed_error(error, "distributed checkpoint load")
            self._run_phase(
                lambda: apply_dcp_state(
                    self.engine.parallel_plan,
                    self.engine.model,
                    getattr(self.engine, "optimizer", None),
                    target,
                    scope,
                ),
                phase="checkpoint state application",
                main_only=False,
            )

        if scope.scheduler or scope.train:
            self._run_phase(
                lambda: self._restore_shared_state(checkpoint_path, scope),
                phase="shared checkpoint state restoration",
                main_only=False,
            )
        if rank_state is not None:
            self._run_phase(
                lambda: restore_rank_state(
                    self.engine,
                    rank_state,
                    scope,
                    resumed_loader=resumed_loader,
                ),
                phase="rank-local checkpoint restoration",
                main_only=False,
            )
            if scope.data:
                self.iterator_hook.iterator = None
        if hasattr(self.engine, "timer") and scope.train:
            self.engine.timer.set_progress(
                self.engine.train_loop.state.steps_completed,
                self.engine.total_steps,
            )

    def dispose(self) -> None:
        """Drain pending checkpoint work exactly once."""
        if self._disposed:
            return
        try:
            self.wait()
        finally:
            self._disposed = True
            self.storage.close()
            for group in (self._control_group, self._dcp_group):
                if group is not None:
                    dist.destroy_process_group(group)

    def _capture_data_state(self) -> dict[str, Any] | None:
        iterator = self.iterator_hook.iterator
        state_dict = getattr(iterator, "state_dict", None)
        if callable(state_dict):
            return {"train": state_dict()}
        return self.engine.data_state_dict()

    def _preflight_data_state(
        self,
        rank_state: dict[str, Any],
        scope: LoadScope,
    ) -> Any | None:
        if not scope.data:
            return None
        data_state = rank_state.get("data")
        if not isinstance(data_state, dict) or "train" not in data_state:
            return None
        load_state_dict = getattr(self.engine.train_loader, "load_state_dict", None)
        if not callable(load_state_dict):
            raise TypeError("Training loader does not support checkpoint restoration.")
        resumed = load_state_dict(data_state["train"])
        return self.engine.train_loader if resumed is None else resumed

    def _shared_engine_state(self) -> dict[str, Any]:
        state = {
            "loop": self.engine.train_loop.state_dict(),
            "seed": int(self.engine.config.seed),
            "deterministic": bool(self.engine.config.deterministic),
        }
        if hasattr(self.engine, "scheduler") and self.engine.scheduler is not None:
            state["scheduler"] = self.engine.scheduler.state_dict()
        scaler = getattr(self.engine, "scaler", None)
        if scaler is not None:
            state["scaler"] = scaler.state_dict()
        return state

    def _restore_shared_state(
        self,
        checkpoint_path: Path,
        scope: LoadScope,
    ) -> None:
        state = torch.load(
            checkpoint_path / SHARED_STATE_FILENAME,
            map_location="cpu",
            weights_only=False,
        )
        if scope.scheduler and hasattr(self.engine, "scheduler"):
            scheduler_state = state.get("scheduler")
            if scheduler_state is not None:
                self.engine.scheduler.load_state_dict(scheduler_state)
        scaler = getattr(self.engine, "scaler", None)
        if scope.train and scaler is not None and state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        if scope.train:
            self.engine.train_loop.load_state_dict(state["loop"])

    def _export_hf(self, staging_path: Path) -> None:
        state_dict = {}
        if (
            self.engine.parallel_plan.data_parallel_backend == "fsdp2"
            or self.engine.parallel_plan.mesh.tp.world_size > 1
            or is_main_process()
        ):
            state_dict = full_hf_state_dict(
                self.engine.parallel_plan,
                self.engine.model,
            )
        error = None
        if is_main_process():
            try:
                export_hf_checkpoint(
                    staging_path / HF_DIRNAME,
                    state_dict,
                    resolve_hf_export_objects(
                        self.engine,
                        list(self.config.hf_export_objects),
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
        self._raise_distributed_error(error, "HF checkpoint export")

    def _metadata(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
        loop = self.engine.train_loop.state
        return {
            "schema_version": 1,
            "format": FORMAT,
            "name": name,
            "run_id": self.engine.run_id,
            "step": int(loop.steps_completed),
            "epoch": int(loop.epochs_completed),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "world_size": get_world_size(),
            "backend": self.engine.parallel_plan.data_parallel_backend,
            "topology": self._topology_metadata(),
            "sections": sorted(payload),
            "state_schema": state_schema(payload),
            "rank_state_count": get_world_size(),
            "hf_export": bool(self.config.hf_enable),
        }

    def _prepare_staging(self, staging_path: Path) -> None:
        def prepare() -> None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            for path in self.checkpoint_dir.glob(".*.tmp"):
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
            staging_path.mkdir(parents=True, exist_ok=False)

        self._run_phase(prepare, phase="checkpoint staging", main_only=True)
        self._barrier()

    def _new_staging_path(self, name: str) -> Path:
        token = uuid.uuid4().hex if is_main_process() else ""
        token = broadcast_from_main(token, self._control_group)
        return self.checkpoint_dir / f".{name}.{token}.tmp"

    def _publish_local(self, pending: _PendingSave) -> None:
        if pending.staging_path.exists():
            metadata_path = pending.staging_path / METADATA_FILENAME
            metadata_bytes = (json.dumps(pending.metadata, indent=2, sort_keys=True) + "\n").encode("utf-8")
            metadata_path.write_bytes(metadata_bytes)
            complete = {
                "format": FORMAT,
                "metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
            }
            (pending.staging_path / COMPLETE_FILENAME).write_text(
                json.dumps(complete, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

            old = pending.final_path.with_name(f".{pending.final_path.name}.old")
            shutil.rmtree(old, ignore_errors=True)
            moved_old = False
            try:
                if pending.final_path.exists():
                    os.replace(pending.final_path, old)
                    moved_old = True
                os.replace(pending.staging_path, pending.final_path)
            except Exception:
                if moved_old and not pending.final_path.exists() and old.exists():
                    os.replace(old, pending.final_path)
                raise
            finally:
                shutil.rmtree(old, ignore_errors=True)
        elif self._read_valid_metadata(pending.final_path) is None:
            raise FileNotFoundError(f"Checkpoint paths are unavailable for {pending.name}.")

        self._write_atomic_text(
            self.checkpoint_dir / LATEST_FILENAME,
            f"{pending.name}\n",
        )
        write_latest_run_pointer(
            self.engine.project_dir,
            self.engine.run_id,
        )

    def _publish_remote(self, pending: _PendingSave) -> None:
        remote = self._remote_checkpoint_url(pending.name)
        expected_hash = json.loads((pending.final_path / COMPLETE_FILENAME).read_text(encoding="utf-8"))[
            "metadata_sha256"
        ]
        previous = self._run_phase(
            lambda: self._read_remote_marker(remote),
            phase="remote checkpoint inspection",
            main_only=True,
        )
        if pending.remote_previous_payload is None and previous:
            pending.remote_previous_payload = str(previous.get("payload", remote))
        if not (
            previous
            and previous.get("checkpoint_metadata_sha256") == expected_hash
            and self._run_phase(
                lambda: self.storage.exists(str(previous.get("payload", remote))),
                phase="remote checkpoint payload inspection",
                main_only=True,
            )
        ):
            self.storage.sync(
                BindPath(
                    remote=remote,
                    local=str(pending.final_path),
                    sync_direction="push",
                    sync_mode="global_rank0",
                )
            )
            self._run_phase(
                lambda: self._annotate_remote_marker(
                    remote,
                    expected_hash,
                    previous_payload=pending.remote_previous_payload,
                ),
                phase="remote checkpoint marker annotation",
                main_only=True,
            )
        self._run_phase(
            lambda: self._cleanup_previous_remote_generation(remote),
            phase="remote checkpoint generation cleanup",
            main_only=True,
        )
        pending.remote_previous_payload = None
        self._run_phase(
            lambda: self._write_remote_latest(pending.name),
            phase="remote checkpoint latest pointer",
            main_only=True,
        )

    def _read_remote_marker(self, logical: str) -> dict[str, Any] | None:
        marker = f"{logical}{REMOTE_COMPLETE_SUFFIX}"
        if not self.storage.exists(marker):
            return None
        try:
            value = json.loads(self.storage.read_text(marker))
        except (OSError, ValueError, TypeError):
            return None
        if not isinstance(value, dict):
            return None
        value.setdefault("payload", logical)
        return value

    def _annotate_remote_marker(
        self,
        logical: str,
        metadata_hash: str,
        *,
        previous_payload: Any,
    ) -> None:
        marker = f"{logical}{REMOTE_COMPLETE_SUFFIX}"
        value = self._read_remote_marker(logical)
        if value is None:
            raise FileNotFoundError(f"Remote checkpoint marker not found: {marker}")
        value["checkpoint_metadata_sha256"] = metadata_hash
        current_payload = value.get("payload", logical)
        if previous_payload and previous_payload != current_payload:
            value["previous_payload"] = previous_payload
        self.storage.write_text(marker, json.dumps(value, sort_keys=True))

    def _cleanup_previous_remote_generation(self, logical: str) -> None:
        marker = f"{logical}{REMOTE_COMPLETE_SUFFIX}"
        value = self._read_remote_marker(logical)
        if value is None:
            raise FileNotFoundError(f"Remote checkpoint marker not found: {marker}")
        previous = value.get("previous_payload")
        current = value.get("payload", logical)
        if previous and previous != current and self.storage.exists(str(previous)):
            self.storage.delete(str(previous), recursive=True)
        if "previous_payload" in value:
            value.pop("previous_payload")
            self.storage.write_text(marker, json.dumps(value, sort_keys=True))

    def _write_remote_latest(self, name: str) -> None:
        root = self._remote_run_checkpoint_root()
        self.storage.write_text(self.storage.join(root, LATEST_FILENAME), f"{name}\n")
        experiment_root = self.storage.join(
            str(self.config.storage_root),
            self.engine.config.project.name,
        )
        self.storage.write_text(
            self.storage.join(experiment_root, LATEST_FILENAME),
            f"{self.engine.run_id}\n",
        )

    def _retention_candidates(self, protected_name: str) -> list[str]:
        keep_n = int(self.config.keep_n)
        if keep_n == -1:
            return []
        candidates = []
        for path in self.checkpoint_dir.iterdir():
            if not path.is_dir():
                continue
            metadata = self._read_valid_metadata(path)
            if metadata is not None:
                candidates.append((path, metadata))
        candidates.sort(
            key=lambda item: (
                int(item[1]["step"]),
                int(item[1]["epoch"]),
                item[0].name,
            ),
            reverse=True,
        )
        retained = {protected_name}
        for path, _ in candidates:
            if len(retained) >= keep_n:
                break
            if path.name != protected_name:
                retained.add(path.name)
        return [path.name for path, _ in candidates if path.name not in retained]

    def _remove_local_checkpoints(self, names: list[str]) -> None:
        for name in names:
            path = self.checkpoint_dir / name
            if path.exists():
                shutil.rmtree(path)

    def _remove_remote_checkpoints(self, names: list[str]) -> None:
        for name in names:
            logical = self._remote_checkpoint_url(name)
            marker = f"{logical}{REMOTE_COMPLETE_SUFFIX}"
            payload = logical
            if self.storage.exists(marker):
                marker_data = json.loads(self.storage.read_text(marker))
                payload = str(marker_data.get("payload", logical))
            if self.storage.exists(payload):
                self.storage.delete(payload, recursive=True)
            if self.storage.exists(marker):
                self.storage.delete(marker)

    def _resolve_load_path(self, path: str | os.PathLike[str]) -> Path:
        text = str(path)
        if text == "latest":
            latest = self.checkpoint_dir / LATEST_FILENAME
            if not latest.is_file():
                raise FileNotFoundError(f"Checkpoint latest pointer not found: {latest}")
            return self.checkpoint_dir / latest.read_text(encoding="utf-8").strip()
        if "://" not in text:
            local = Path(text)
            if local.is_absolute() or local.exists():
                return local
            return self.checkpoint_dir / local

        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        target = self.engine.run_dir / ".checkpoint_cache" / digest
        materialized = self.storage.sync(
            BindPath(
                remote=text,
                local=str(target),
                sync_direction="pull",
                sync_mode="global_rank0",
            )
        )
        return Path(materialized)

    def resolve_resume_path(self) -> str | None:
        """Resolve ``engine.config.resume`` to a concrete checkpoint path.

        - ``None``: do not resume
        - ``\"auto\"``: discover via latest pointers, metadata validation, and
          remote storage fallback
        - any other string: use as an explicit checkpoint path
        """
        resume = self.engine.config.resume
        if resume is None:
            return None
        if resume != "auto":
            return str(resume)
        return self._run_phase(
            self._resolve_auto_resume,
            phase="automatic checkpoint discovery",
            main_only=True,
        )

    def _resolve_auto_resume(self) -> str | None:
        local_latest = self.engine.project_dir / LATEST_FILENAME
        if local_latest.is_file():
            run_id = local_latest.read_text(encoding="utf-8").strip()
            checkpoint_root = self.engine.project_dir / run_id / "checkpoints"
            checkpoint_latest = checkpoint_root / LATEST_FILENAME
            if checkpoint_latest.is_file():
                name = checkpoint_latest.read_text(encoding="utf-8").strip()
                checkpoint_path = checkpoint_root / name
                if self._read_valid_metadata(checkpoint_path) is not None:
                    return str(checkpoint_path)
            candidates = []
            if checkpoint_root.is_dir():
                for candidate in checkpoint_root.iterdir():
                    if not candidate.is_dir():
                        continue
                    metadata = self._read_valid_metadata(candidate)
                    if metadata is not None:
                        candidates.append((candidate, metadata))
            if candidates:
                candidates.sort(
                    key=lambda item: (
                        int(item[1]["step"]),
                        int(item[1]["epoch"]),
                        item[0].name,
                    ),
                    reverse=True,
                )
                return str(candidates[0][0])

        if not self.config.storage_root:
            return None
        experiment_root = self.storage.join(
            str(self.config.storage_root),
            self.engine.config.project.name,
        )
        run_latest = self.storage.join(experiment_root, LATEST_FILENAME)
        if not self.storage.exists(run_latest):
            return None
        run_id = self.storage.read_text(run_latest).strip()
        checkpoint_root = self.storage.join(
            experiment_root,
            run_id,
            "checkpoints",
        )
        checkpoint_latest = self.storage.join(checkpoint_root, LATEST_FILENAME)
        if not self.storage.exists(checkpoint_latest):
            return None
        name = self.storage.read_text(checkpoint_latest).strip()
        logical_checkpoint = self.storage.join(checkpoint_root, name)
        marker = f"{logical_checkpoint}{REMOTE_COMPLETE_SUFFIX}"
        if not self.storage.exists(marker):
            return None
        try:
            marker_data = json.loads(self.storage.read_text(marker))
        except (OSError, ValueError, TypeError):
            return None
        payload = marker_data.get("payload", logical_checkpoint)
        if not isinstance(payload, str) or not self.storage.exists(payload):
            return None
        return logical_checkpoint

    def _validate_checkpoint(self, path: Path) -> dict[str, Any]:
        metadata_path = path / METADATA_FILENAME
        complete_path = path / COMPLETE_FILENAME
        if not metadata_path.is_file() or not complete_path.is_file():
            raise FileNotFoundError(f"Checkpoint is incomplete or unpublished: {path}")
        metadata_bytes = metadata_path.read_bytes()
        metadata = json.loads(metadata_bytes)
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if metadata.get("format") != FORMAT or metadata.get("schema_version") != 1:
            raise ValueError(f"Unsupported checkpoint format at {path}.")
        expected = complete.get("metadata_sha256")
        actual = hashlib.sha256(metadata_bytes).hexdigest()
        if complete.get("format") != FORMAT or expected != actual:
            raise ValueError(f"Checkpoint completion marker is invalid: {path}")
        return metadata

    def _validate_topology(
        self,
        metadata: dict[str, Any],
        scope: LoadScope,
    ) -> None:
        current = {
            "world_size": get_world_size(),
            "backend": self.engine.parallel_plan.data_parallel_backend,
            "topology": self._topology_metadata(),
        }
        saved_topology = metadata.get("topology")
        current_topology = current["topology"]
        if scope.train or scope.optimizer or scope.scheduler or scope.data or scope.hooks or scope.rng:
            if (
                metadata.get("world_size") != current["world_size"]
                or metadata.get("backend") != current["backend"]
                or saved_topology != current_topology
            ):
                raise ValueError("Full checkpoint resume requires the original world size, backend, and device mesh.")
            return
        if not scope.model:
            return
        if not isinstance(saved_topology, dict):
            raise ValueError("Checkpoint topology metadata is missing.")
        if saved_topology.get("tensor_size") != current_topology.get("tensor_size"):
            raise ValueError("Model-only checkpoint initialization does not support tensor-parallel size changes.")

    @staticmethod
    def _validate_state_schema(
        metadata: dict[str, Any],
        target: dict[str, Any],
    ) -> None:
        saved = metadata.get("state_schema")
        if not isinstance(saved, dict):
            raise ValueError("Checkpoint state schema is missing.")
        current = state_schema(target)
        mismatched = [section for section, schema in current.items() if saved.get(section) != schema]
        if mismatched:
            raise ValueError(
                f"Checkpoint state schema does not match the current runtime for sections: {', '.join(mismatched)}."
            )

    def _read_valid_metadata(self, path: Path) -> dict[str, Any] | None:
        try:
            return self._validate_checkpoint(path)
        except (OSError, ValueError, json.JSONDecodeError):
            return None

    def _remote_run_checkpoint_root(self) -> str:
        return self.storage.join(
            str(self.config.storage_root),
            self.engine.config.project.name,
            self.engine.run_id,
            "checkpoints",
        )

    def _remote_checkpoint_url(self, name: str) -> str:
        return self.storage.join(self._remote_run_checkpoint_root(), name)

    def _run_phase(
        self,
        fn: Callable[[], Any],
        *,
        phase: str,
        main_only: bool,
    ) -> Any:
        result = None
        error = None
        if not main_only or is_main_process():
            try:
                result = fn()
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
        self._raise_distributed_error(error, phase)
        return broadcast_from_main(result, self._control_group) if main_only else result

    def _topology_metadata(self) -> dict[str, Any]:
        mesh = self.engine.parallel_plan.mesh
        return {
            "dim_names": list(mesh.dim_names),
            "shape": [mesh.dim_size(name) for name in mesh.dim_names],
            "tensor_size": mesh.tp.world_size,
        }

    def _raise_distributed_error(self, error: str | None, phase: str) -> None:
        if not dist.is_available() or not dist.is_initialized():
            if error is not None:
                raise RuntimeError(f"{phase} failed: {error}")
            return
        errors: list[str | None] = [None] * dist.get_world_size(self._control_group)
        dist.all_gather_object(errors, error, group=self._control_group)
        failures = [item for item in errors if item is not None]
        if failures:
            raise RuntimeError(f"{phase} failed: {'; '.join(failures)}")

    def _barrier(self) -> None:
        if dist.is_available() and dist.is_initialized():
            dist.barrier(group=self._control_group)

    @staticmethod
    def _create_gloo_group():
        if not dist.is_available() or not dist.is_initialized():
            return None
        return dist.new_group(backend="gloo")

    @staticmethod
    def _write_atomic_text(path: Path, text: str) -> None:
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)


__all__ = [
    "COMPLETE_FILENAME",
    "FORMAT",
    "LATEST_FILENAME",
    "METADATA_FILENAME",
    "CheckpointManager",
]
