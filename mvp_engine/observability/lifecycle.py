"""Engine lifecycle integration for finite profiler capture windows."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any

from mvp_engine.distributed.utils import get_rank, get_world_size
from mvp_engine.engine.hooks import Hook, HookContext, on

from .trace import (
    MstxMarker,
    NvtxMarker,
    PytorchProfilerMarker,
    TorchNpuProfilerMarker,
    TraceCapture,
    TraceCaptureConfig,
)


class TraceHook(Hook):
    """Map Engine lifecycle stages onto finite profiler capture ranges."""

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

    def __init__(self, capture: TraceCapture) -> None:
        self._capture = capture
        self._active_scopes: dict[int, AbstractContextManager[None]] = {}
        self._started_trace_steps: set[int] = set()

    @on("data_step.enter")
    @on("train_pre_step.enter")
    @on("forward_step.enter")
    @on("backward_step.enter")
    @on("optimizer_step.enter")
    @on("evaluate.enter")
    @on("save.enter")
    def enter_stage(self, context: HookContext) -> None:
        """Open a semantic phase range and selected optimizer-step capture."""
        stage_name = context.name.removesuffix(".enter")
        if stage_name == "data_step":
            train_loop = context.engine.train_loop
            if train_loop.state.micro_step == 0 and self._capture.begin_step(train_loop.state.steps_completed):
                self._started_trace_steps.add(id(context))
        scope = self._capture.phase_scope(self._STAGE_PHASES[stage_name])
        scope.__enter__()
        self._active_scopes[id(context)] = scope

    @on("train_exec_step.enter")
    def enter_train_exec_step(self, context: HookContext) -> None:
        """Ensure direct train execution overrides still emit failure cleanup events."""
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
        self._finish_scope(context)
        stage_name = context.name.removesuffix(".exit")
        if stage_name == "data_step" and isinstance(context.exception, StopIteration):
            if id(context) in self._started_trace_steps:
                self._capture.cancel_step()
        elif context.exception is not None:
            self._capture.end_step(status="failed")
        self._started_trace_steps.discard(id(context))

    @on("optimizer_step.complete")
    def complete_optimizer_step(self, context: HookContext) -> None:
        """Finalize a capture only after the optimizer stage exits successfully."""
        del context
        self._capture.end_step(status="completed")

    @on("train_exec_step.exit")
    def exit_train_exec_step(self, context: HookContext) -> None:
        """Close an active capture when a direct train execution override raises."""
        if context.exception is not None:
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
        self._finish_scope(context)
        self._started_trace_steps.discard(id(context))
        if context.name.removesuffix(".error") in {"optimizer_step", "train_exec_step"}:
            ctx = context.args[0] if context.args else context.kwargs.get("ctx")
            self._capture.mark_step_failed(getattr(ctx, "step_before", None))
        else:
            self._capture.end_step(status="failed")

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
        self._capture.close()


class TraceSetupHook(Hook):
    """Initialize finite trace capture after runtime metadata is available."""

    checkpointable = False

    @on("prepare_runtime_info.complete")
    def initialize_trace(self, context: HookContext) -> None:
        """Register tracing only when it is enabled in the finalized runtime config."""
        if context.engine.config.observability.trace.enabled:
            register_trace_hook(context.engine)


def register_trace_hook(engine: Any) -> None:
    """Build and register finite trace capture when observability.trace is enabled."""
    trace_config = engine.config.observability.trace
    if not trace_config.enabled:
        return

    rank = get_rank()
    world_size = get_world_size()
    if trace_config.ranks is not None and any(trace_rank >= world_size for trace_rank in trace_config.ranks):
        raise ValueError(f"observability.trace.ranks must be smaller than world_size={world_size}.")
    selected = trace_config.ranks is None or rank in trace_config.ranks
    marker = None
    if selected:
        if trace_config.backend == "nsys":
            if engine.device.type != "cuda":
                raise RuntimeError("Nsight Systems capture requires a CUDA device on every selected rank.")
            marker = NvtxMarker.from_torch()
        elif trace_config.backend == "torch_gpu":
            if engine.device.type != "cuda":
                raise RuntimeError("PyTorch profiler capture requires a CUDA device on every selected rank.")
            marker = PytorchProfilerMarker.from_torch(
                output_dir=engine.project_dir / "traces" / "pytorch_profiler",
                rank=rank,
                capture_steps=trace_config.capture_steps,
                **trace_config.torch_profiler_args.model_dump(),
            )
        elif trace_config.backend == "msprof":
            if engine.device.type != "npu":
                raise RuntimeError("msprof capture requires an NPU device on every selected rank.")
            marker = MstxMarker.from_torch_npu()
        else:
            if engine.device.type != "npu":
                raise RuntimeError("torch_npu profiler capture requires an NPU device on every selected rank.")
            marker = TorchNpuProfilerMarker.from_torch_npu(
                output_dir=engine.project_dir / "traces" / "torch_npu_profiler",
                rank=rank,
                capture_steps=trace_config.capture_steps,
                **trace_config.torch_profiler_args.model_dump(),
            )

    capture = TraceCapture(
        marker=marker,
        rank=rank,
        selected=selected,
        config=TraceCaptureConfig(
            start_step=trace_config.start_step,
            capture_steps=trace_config.capture_steps,
            discard_initial_capture_steps=trace_config.discard_initial_capture_steps,
            capture_id=trace_config.capture_id,
            backend=trace_config.backend,
        ),
        manifest_path=engine.project_dir / "traces" / f"manifest_rank_{rank}.json",
    )
    engine.hooks.register(TraceHook(capture), priority=-(2**31))
