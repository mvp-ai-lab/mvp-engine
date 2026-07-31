"""Finite profiler capture windows and Engine lifecycle trace ranges."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol


class TraceMarker(Protocol):
    """Backend interface for one finite profiler capture and its phase ranges."""

    backend: str

    def begin_capture(self, *, profile_name: str, identity_name: str | None, capture_index: int) -> None:
        """Begin one capture and its enclosing semantic ranges."""

    def end_capture(
        self,
        *,
        identity_name: str | None,
        capture_index: int,
        export: bool,
        finalize: bool,
    ) -> str | None:
        """Finish one step and optionally finalize its profiler session."""

    def scope(self, name: str) -> Iterator[None]:
        """Create one phase range nested inside the active capture."""


class NvtxMarker:
    """Emit balanced NVTX ranges through injected CUDA range functions."""

    backend = "nsys"

    def __init__(self, push_range: Callable[[str], object], pop_range: Callable[[], object]) -> None:
        self._push_range = push_range
        self._pop_range = pop_range

    @classmethod
    def from_torch(cls) -> "NvtxMarker":
        """Build a marker from the active PyTorch CUDA runtime."""
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA NVTX capture requires an available CUDA device.")
        return cls(torch.cuda.nvtx.range_push, torch.cuda.nvtx.range_pop)

    @contextmanager
    def scope(self, name: str) -> Iterator[None]:
        self.push(name)
        try:
            yield
        finally:
            self.pop()

    def push(self, name: str) -> None:
        self._push_range(name)

    def pop(self) -> None:
        self._pop_range()

    def begin_capture(self, *, profile_name: str, identity_name: str | None, capture_index: int) -> None:
        del capture_index
        if identity_name is not None:
            self.push(identity_name)
        self.push(profile_name)

    def end_capture(
        self,
        *,
        identity_name: str | None,
        capture_index: int,
        export: bool,
        finalize: bool,
    ) -> str | None:
        del capture_index, export, finalize
        self.pop()
        if identity_name is not None:
            self.pop()
        return None


class MstxMarker:
    """Emit balanced Ascend MSTX ranges through injected range ID functions."""

    backend = "msprof"

    def __init__(self, range_start: Callable[[str], object], range_end: Callable[[object], object]) -> None:
        self._range_start = range_start
        self._range_end = range_end
        self._range_ids: list[object] = []

    @classmethod
    def from_torch_npu(cls) -> "MstxMarker":
        """Build an MSTX marker from the active torch_npu runtime."""
        import torch
        import torch_npu

        if not hasattr(torch, "npu") or not torch.npu.is_available():
            raise RuntimeError("Ascend MSTX capture requires an available NPU device.")
        mstx = torch_npu.npu.mstx
        return cls(lambda name: mstx.range_start(name, torch.npu.current_stream()), mstx.range_end)

    @contextmanager
    def scope(self, name: str) -> Iterator[None]:
        self.push(name)
        try:
            yield
        finally:
            self.pop()

    def push(self, name: str) -> None:
        self._range_ids.append(self._range_start(name))

    def pop(self) -> None:
        if not self._range_ids:
            raise RuntimeError("MSTX marker has no managed range to close.")
        self._range_end(self._range_ids.pop())

    def begin_capture(self, *, profile_name: str, identity_name: str | None, capture_index: int) -> None:
        del capture_index
        if identity_name is not None:
            self.push(identity_name)
        self.push(profile_name)

    def end_capture(
        self,
        *,
        identity_name: str | None,
        capture_index: int,
        export: bool,
        finalize: bool,
    ) -> str | None:
        del capture_index, export, finalize
        self.pop()
        if identity_name is not None:
            self.pop()
        return None


class PytorchProfilerMarker:
    """Export one rank-local Chrome trace for a finite consecutive capture window."""

    backend = "torch_gpu"

    def __init__(
        self,
        *,
        profile_factory: Callable[..., Any],
        schedule_factory: Callable[..., Any],
        record_function: Callable[[str], Any],
        activities: list[Any],
        output_dir: Path,
        rank: int,
        capture_steps: int,
        record_shapes: bool,
        profile_memory: bool,
        with_stack: bool,
        with_flops: bool,
    ) -> None:
        self._profile_factory = profile_factory
        self._schedule_factory = schedule_factory
        self._record_function = record_function
        self._activities = activities
        self._output_dir = output_dir
        self._rank = rank
        self._capture_steps = capture_steps
        self._record_shapes = record_shapes
        self._profile_memory = profile_memory
        self._with_stack = with_stack
        self._with_flops = with_flops
        self._profiler: Any | None = None
        self._managed_ranges: list[Any] = []
        self._session_start_index: int | None = None

    @classmethod
    def from_torch(cls, **kwargs: Any) -> "PytorchProfilerMarker":
        """Create a CUDA and CPU Kineto marker from the active PyTorch runtime."""
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch profiler capture requires an available CUDA device.")
        return cls(
            profile_factory=torch.profiler.profile,
            schedule_factory=torch.profiler.schedule,
            record_function=torch.profiler.record_function,
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            **kwargs,
        )

    def begin_capture(self, *, profile_name: str, identity_name: str | None, capture_index: int) -> None:
        if self._managed_ranges:
            raise RuntimeError("PyTorch profiler capture has unclosed managed ranges.")
        profiler = self._profiler
        if profiler is None:
            profiler = self._profile_factory(
                activities=self._activities,
                record_shapes=self._record_shapes,
                profile_memory=self._profile_memory,
                with_stack=self._with_stack,
                with_flops=self._with_flops,
                schedule=self._schedule_factory(
                    wait=0,
                    warmup=0,
                    active=self._capture_steps - capture_index,
                    repeat=1,
                ),
            )
            profiler.__enter__()
            self._profiler = profiler
            self._session_start_index = capture_index
        try:
            if identity_name is not None:
                self.push(identity_name)
            self.push(profile_name)
        except BaseException:
            while self._managed_ranges:
                self.pop()
            if self._session_start_index == capture_index:
                self._profiler = None
                self._session_start_index = None
                profiler.__exit__(None, None, None)
            raise

    def end_capture(
        self,
        *,
        identity_name: str | None,
        capture_index: int,
        export: bool,
        finalize: bool,
    ) -> str | None:
        if self._profiler is None:
            raise RuntimeError("No PyTorch profiler session is active.")
        expected_ranges = 2 if identity_name is not None else 1
        if len(self._managed_ranges) != expected_ranges:
            raise RuntimeError("PyTorch profiler capture has unclosed managed ranges.")
        self.pop()
        if identity_name is not None:
            self.pop()
        profiler = self._profiler
        profiler.step()
        if not finalize:
            return None
        self._profiler = None
        session_start_index = self._session_start_index
        self._session_start_index = None
        profiler.__exit__(None, None, None)
        if not export:
            return None
        suffix = "" if session_start_index == 0 else f"_capture_{session_start_index}"
        artifact_path = self._output_dir / f"rank_{self._rank}{suffix}.json"
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        profiler.export_chrome_trace(str(artifact_path))
        return str(artifact_path)

    @contextmanager
    def scope(self, name: str) -> Iterator[None]:
        with self._record_function(name):
            yield

    def push(self, name: str) -> None:
        record = self._record_function(name)
        record.__enter__()
        self._managed_ranges.append(record)

    def pop(self) -> None:
        if not self._managed_ranges:
            raise RuntimeError("PyTorch profiler marker has no managed range to close.")
        self._managed_ranges.pop().__exit__(None, None, None)


class TorchNpuProfilerMarker(PytorchProfilerMarker):
    """Export one rank-local Ascend PyTorch profiler trace for each selected capture."""

    backend = "torch_npu"

    @classmethod
    def from_torch_npu(cls, **kwargs: Any) -> "TorchNpuProfilerMarker":
        """Create a CPU and NPU profiler marker from the active torch_npu runtime."""
        import torch
        import torch_npu

        if not hasattr(torch, "npu") or not torch.npu.is_available():
            raise RuntimeError("torch_npu profiler capture requires an available NPU device.")
        profiler = torch_npu.profiler
        return cls(
            profile_factory=profiler.profile,
            schedule_factory=profiler.schedule,
            record_function=getattr(profiler, "record_function", torch.profiler.record_function),
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            **kwargs,
        )


@dataclass(frozen=True, slots=True)
class TraceCaptureConfig:
    """Resolved finite capture configuration for one rank-local trace emitter."""

    start_step: int
    capture_steps: int
    discard_initial_capture_steps: int
    capture_id: str | None = None
    backend: Literal["nsys", "torch_gpu", "msprof", "torch_npu"] = "nsys"


@dataclass(slots=True)
class _ActiveCapture:
    capture_index: int
    train_step: int


class TraceCapture:
    """Emit one configured profiler backend over finite selected optimizer steps."""

    _SCHEMA = "mvp.trace_manifest.v1"

    def __init__(
        self,
        *,
        marker: TraceMarker | None,
        rank: int,
        selected: bool,
        config: TraceCaptureConfig,
        manifest_path: Path,
    ) -> None:
        if marker is not None and marker.backend != config.backend:
            raise ValueError(
                f"Trace marker backend {marker.backend!r} does not match config backend {config.backend!r}."
            )
        self._marker = marker
        self._rank = rank
        self._selected = selected
        self._config = config
        self._manifest_path = manifest_path
        self._active_capture: _ActiveCapture | None = None
        self._captures: list[dict[str, object]] = []
        self._finished_capture_indices: set[int] = set()
        self._session_capture_indices: list[int] = []
        self._closed = False

    @property
    def enabled(self) -> bool:
        return self._selected and self._marker is not None

    def begin_step(self, train_step: int) -> bool:
        if self._closed:
            raise RuntimeError("Trace capture is already closed.")
        if not self.enabled or self._active_capture is not None:
            return False
        capture_index = train_step - self._config.start_step
        if (
            capture_index < 0
            or capture_index >= self._config.capture_steps
            or capture_index in self._finished_capture_indices
        ):
            return False
        self._marker.begin_capture(
            profile_name=f"MVP::profile_step_{capture_index}",
            identity_name=self._identity_name(capture_index),
            capture_index=capture_index,
        )
        self._active_capture = _ActiveCapture(capture_index=capture_index, train_step=train_step)
        return True

    def phase_scope(self, phase: str) -> AbstractContextManager[None]:
        if self._active_capture is None or self._marker is None:
            return nullcontext()
        return self._marker.scope(f"MVP::{phase}")

    def end_step(self, *, status: Literal["completed", "failed", "aborted"]) -> None:
        if self._active_capture is None:
            return
        active_capture = self._active_capture
        self._active_capture = None
        assert self._marker is not None
        finalize = status != "completed" or active_capture.capture_index == self._config.capture_steps - 1
        artifact = self._marker.end_capture(
            identity_name=self._identity_name(active_capture.capture_index),
            capture_index=active_capture.capture_index,
            export=True,
            finalize=finalize,
        )
        self._finished_capture_indices.add(active_capture.capture_index)
        capture: dict[str, object] = {
            "capture_index": active_capture.capture_index,
            "train_step": active_capture.train_step,
            "status": status,
            "include_in_analysis": status == "completed"
            and active_capture.capture_index >= self._config.discard_initial_capture_steps,
        }
        self._captures.append(capture)
        self._session_capture_indices.append(active_capture.capture_index)
        if artifact is not None:
            for previous_capture in self._captures:
                if previous_capture["capture_index"] in self._session_capture_indices:
                    previous_capture["artifact"] = artifact
        if finalize:
            self._session_capture_indices.clear()

    def cancel_step(self) -> None:
        if self._active_capture is None:
            return
        active_capture = self._active_capture
        self._active_capture = None
        assert self._marker is not None
        self._marker.end_capture(
            identity_name=self._identity_name(active_capture.capture_index),
            capture_index=active_capture.capture_index,
            export=False,
            finalize=True,
        )
        self._session_capture_indices.clear()

    def mark_step_failed(self, train_step: int | None) -> None:
        if self._active_capture is not None:
            if train_step is None or self._active_capture.train_step == train_step:
                self.end_step(status="failed")
            return
        for capture in reversed(self._captures):
            if train_step is not None and capture["train_step"] != train_step:
                continue
            if capture["status"] == "completed":
                capture["status"] = "failed"
                capture["include_in_analysis"] = False
            return

    def close(self) -> None:
        if self._closed:
            return
        self.end_step(status="aborted")
        self._manifest_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self._manifest_path.with_suffix(f"{self._manifest_path.suffix}.tmp")
        temporary_path.write_text(json.dumps(self.manifest(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary_path.replace(self._manifest_path)
        self._closed = True

    def manifest(self) -> dict[str, object]:
        return {
            "schema": self._SCHEMA,
            "backend": self._config.backend,
            "capture_id": self._config.capture_id,
            "rank": self._rank,
            "selected": self._selected,
            "capture": {
                "start_step": self._config.start_step,
                "capture_steps": self._config.capture_steps,
                "discard_initial_capture_steps": self._config.discard_initial_capture_steps,
            },
            "labels": {
                "capture_identity": "MVP::capture_id=<id>::rank=<rank>::capture_index=<capture_index>",
                "profile_step": "MVP::profile_step_<capture_index>",
                "phase_prefix": "MVP::",
            },
            "captures": list(self._captures),
            "analysis_capture_indices": [
                capture["capture_index"] for capture in self._captures if capture["include_in_analysis"]
            ],
        }

    def _identity_name(self, capture_index: int) -> str | None:
        if self._config.capture_id is None:
            return None
        return f"MVP::capture_id={self._config.capture_id}::rank={self._rank}::capture_index={capture_index}"
