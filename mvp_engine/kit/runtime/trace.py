"""Runtime Hook for finite profiler capture windows."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mvp_engine.distributed.utils import get_rank, get_world_size
from mvp_engine.engine.hooks import Hook, HookContext, on
from mvp_engine.observability.trace import (
    MstxMarker,
    NvtxMarker,
    PytorchProfilerMarker,
    TorchNpuProfilerMarker,
    TraceCapture,
    TraceCaptureConfig,
)


class TraceProfilerConfig(BaseModel):
    """Optional collection features for PyTorch-compatible profiler backends."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    record_shapes: bool = False
    profile_memory: bool = False
    with_stack: bool = False
    with_flops: bool = False


class TraceHookConfig(BaseModel):
    """Finite rank-local profiler capture options."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    enabled: bool = False
    backend: Literal["nsys", "torch_gpu", "msprof", "torch_npu"] = "nsys"
    ranks: list[int] | None = None
    capture_id: str | None = None
    start_step: int = Field(0, ge=0)
    capture_steps: int = Field(0, ge=0)
    discard_initial_capture_steps: int = Field(0, ge=0)
    torch_profiler_args: TraceProfilerConfig = Field(default_factory=TraceProfilerConfig)

    @field_validator("ranks")
    @classmethod
    def validate_ranks(cls, ranks: list[int] | None) -> list[int] | None:
        """Require unique non-negative ranks when capture is not global."""
        if ranks is None:
            return None
        if not ranks:
            raise ValueError("hooks.trace.ranks must be null or contain at least one rank.")
        if any(rank < 0 for rank in ranks):
            raise ValueError("hooks.trace.ranks must contain non-negative ranks.")
        if len(set(ranks)) != len(ranks):
            raise ValueError("hooks.trace.ranks must not contain duplicates.")
        return ranks

    @model_validator(mode="after")
    def validate_capture_window(self) -> "TraceHookConfig":
        """Validate the selected finite capture window when enabled."""
        if self.capture_id is not None and not self.capture_id.strip():
            raise ValueError("hooks.trace.capture_id must be a non-empty string or null.")
        if not self.enabled:
            return self
        if self.capture_steps <= 0:
            raise ValueError("hooks.trace.capture_steps must be positive when trace is enabled.")
        if self.discard_initial_capture_steps >= self.capture_steps:
            raise ValueError("discard_initial_capture_steps must be smaller than capture_steps.")
        return self


class TraceHook(Hook):
    """Map Engine lifecycle stages onto a configured profiler capture window."""

    ConfigSchema = TraceHookConfig
    checkpointable = False
    requires_exit_on_enter_error = True
    _STAGE_PHASES = {
        "data_step": "data",
        "train_pre_step": "preprocess",
        "forward_step": "forward",
        "backward_step": "backward",
        "optimizer_step": "optimizer",
        "evaluate": "evaluate",
        "save": "checkpoint",
    }

    def __init__(self, config: TraceHookConfig) -> None:
        """Initialize an inactive trace Hook from validated configuration."""
        self.config = config
        self._capture: TraceCapture | None = None
        self._active_scopes: dict[int, AbstractContextManager[None]] = {}
        self._started_trace_steps: set[int] = set()

    @classmethod
    def from_config(cls, config: TraceHookConfig) -> "TraceHook":
        """Build a trace Hook from its shared configuration schema."""
        return cls(config)

    @on("prepare_runtime_info.complete")
    def initialize_trace(self, context: HookContext) -> None:
        """Initialize the selected profiler backend after runtime metadata exists."""
        self.config = context.engine.config.hooks.trace
        if self.config.enabled:
            self._capture = _build_trace_capture(context.engine, self.config)

    @on("data_step.enter")
    @on("train_pre_step.enter")
    @on("forward_step.enter")
    @on("backward_step.enter")
    @on("optimizer_step.enter")
    @on("evaluate.enter")
    @on("save.enter")
    def enter_stage(self, context: HookContext) -> None:
        """Open a semantic phase range and selected optimizer-step capture."""
        capture = self._capture
        if capture is None:
            return
        stage_name = context.name.removesuffix(".enter")
        if stage_name == "data_step":
            train_loop = context.engine.train_loop
            if train_loop.state.micro_step == 0 and capture.begin_step(train_loop.state.steps_completed):
                self._started_trace_steps.add(id(context))
        scope = capture.phase_scope(self._STAGE_PHASES[stage_name])
        scope.__enter__()
        self._active_scopes[id(context)] = scope

    @on("train_exec_step.enter")
    def enter_train_exec_step(self, context: HookContext) -> None:
        """Ensure direct train execution overrides emit failure cleanup events."""
        del context

    @on("data_step.exit")
    @on("train_pre_step.exit")
    @on("forward_step.exit")
    @on("backward_step.exit")
    @on("optimizer_step.exit")
    @on("evaluate.exit")
    @on("save.exit")
    def exit_stage(self, context: HookContext) -> None:
        """Close a phase range and handle failed stages or empty data captures."""
        capture = self._capture
        if capture is None:
            return
        self._finish_scope(context)
        stage_name = context.name.removesuffix(".exit")
        if stage_name == "data_step" and isinstance(context.exception, StopIteration):
            if id(context) in self._started_trace_steps:
                capture.cancel_step()
        elif context.exception is not None:
            capture.end_step(status="failed")
        self._started_trace_steps.discard(id(context))

    @on("optimizer_step.complete")
    def complete_optimizer_step(self, context: HookContext) -> None:
        """Finalize a capture after the optimizer exits successfully."""
        del context
        if self._capture is not None:
            self._capture.end_step(status="completed")

    @on("train_exec_step.exit")
    def exit_train_exec_step(self, context: HookContext) -> None:
        """Close an active capture when direct train execution raises."""
        if self._capture is not None and context.exception is not None:
            self._capture.end_step(status="failed")

    @on("data_step.error")
    @on("train_pre_step.error")
    @on("train_exec_step.error")
    @on("forward_step.error")
    @on("backward_step.error")
    @on("optimizer_step.error")
    @on("evaluate.error")
    @on("save.error")
    def stage_error(self, context: HookContext) -> None:
        """Mark active or tentatively completed capture ranges as failed."""
        capture = self._capture
        if capture is None:
            return
        self._finish_scope(context)
        self._started_trace_steps.discard(id(context))
        if context.name.removesuffix(".error") in {"optimizer_step", "train_exec_step"}:
            ctx = context.args[0] if context.args else context.kwargs.get("ctx")
            capture.mark_step_failed(getattr(ctx, "step_before", None))
        else:
            capture.end_step(status="failed")

    def _finish_scope(self, context: HookContext) -> None:
        scope = self._active_scopes.pop(id(context), None)
        if scope is not None:
            exception = context.exception
            scope.__exit__(
                type(exception) if exception is not None else None,
                exception,
                exception.__traceback__ if exception is not None else None,
            )

    def dispose(self) -> None:
        """Close unfinished ranges and persist the rank-local trace manifest."""
        for scope in reversed(tuple(self._active_scopes.values())):
            scope.__exit__(None, None, None)
        self._active_scopes.clear()
        self._started_trace_steps.clear()
        if self._capture is not None:
            self._capture.close()


def _build_trace_capture(engine: Any, config: TraceHookConfig) -> TraceCapture:
    rank = get_rank()
    world_size = get_world_size()
    if config.ranks is not None and any(trace_rank >= world_size for trace_rank in config.ranks):
        raise ValueError(f"hooks.trace.ranks must be smaller than world_size={world_size}.")
    selected = config.ranks is None or rank in config.ranks
    marker = None
    if selected:
        marker = _build_trace_marker(engine, config, rank)

    return TraceCapture(
        marker=marker,
        rank=rank,
        selected=selected,
        config=TraceCaptureConfig(
            start_step=config.start_step,
            capture_steps=config.capture_steps,
            discard_initial_capture_steps=config.discard_initial_capture_steps,
            capture_id=config.capture_id,
            backend=config.backend,
        ),
        manifest_path=engine.run_dir / "traces" / f"manifest_rank_{rank}.json",
    )


def _build_trace_marker(engine: Any, config: TraceHookConfig, rank: int) -> Any:
    if config.backend == "nsys":
        if engine.device.type != "cuda":
            raise RuntimeError("Nsight Systems capture requires a CUDA device on every selected rank.")
        return NvtxMarker.from_torch()
    if config.backend == "torch_gpu":
        if engine.device.type != "cuda":
            raise RuntimeError("PyTorch profiler capture requires a CUDA device on every selected rank.")
        return PytorchProfilerMarker.from_torch(
            output_dir=engine.run_dir / "traces" / "pytorch_profiler",
            rank=rank,
            capture_steps=config.capture_steps,
            **config.torch_profiler_args.model_dump(),
        )
    if config.backend == "msprof":
        if engine.device.type != "npu":
            raise RuntimeError("msprof capture requires an NPU device on every selected rank.")
        return MstxMarker.from_torch_npu()
    if engine.device.type != "npu":
        raise RuntimeError("torch_npu profiler capture requires an NPU device on every selected rank.")
    return TorchNpuProfilerMarker.from_torch_npu(
        output_dir=engine.run_dir / "traces" / "torch_npu_profiler",
        rank=rank,
        capture_steps=config.capture_steps,
        **config.torch_profiler_args.model_dump(),
    )


__all__ = ["TraceHook", "TraceHookConfig", "TraceProfilerConfig"]
