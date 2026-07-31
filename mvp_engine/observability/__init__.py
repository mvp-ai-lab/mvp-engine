"""Runtime trace and profiler primitives."""

from .lifecycle import TraceHook, TraceSetupHook, register_trace_hook
from .trace import (
    MstxMarker,
    NvtxMarker,
    PytorchProfilerMarker,
    TorchNpuProfilerMarker,
    TraceCapture,
    TraceCaptureConfig,
)

__all__ = [
    "MstxMarker",
    "NvtxMarker",
    "PytorchProfilerMarker",
    "TorchNpuProfilerMarker",
    "TraceCapture",
    "TraceCaptureConfig",
    "TraceHook",
    "TraceSetupHook",
    "register_trace_hook",
]
