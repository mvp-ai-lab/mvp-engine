"""Accelerator memory monitoring Hook."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, Field

from mvp_engine.engine.hooks import Hook, HookContext, on

_GIB = 1024**3


class AcceleratorMemoryHookConfig(BaseModel):
    """Accelerator memory monitoring options."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    enabled: bool = False
    interval_steps: int = Field(20, ge=1)
    include_reserved: bool = False
    reset_peak_on_start: bool = True


class AcceleratorMemoryHook(Hook):
    """Log cross-rank maximum accelerator allocator memory usage."""

    ConfigSchema = AcceleratorMemoryHookConfig
    checkpointable = False

    def __init__(
        self,
        interval_steps: int = 20,
        *,
        include_reserved: bool = False,
        reset_peak_on_start: bool = True,
    ) -> None:
        """Initialize memory sampling options."""
        if isinstance(interval_steps, bool) or not isinstance(interval_steps, int):
            raise TypeError("interval_steps must be an integer.")
        if interval_steps <= 0:
            raise ValueError("interval_steps must be positive.")

        self.interval_steps = interval_steps
        self.include_reserved = include_reserved
        self.reset_peak_on_start = reset_peak_on_start

    @classmethod
    def from_config(cls, config: AcceleratorMemoryHookConfig) -> AcceleratorMemoryHook:
        """Build an accelerator memory Hook from its shared configuration schema."""
        return cls(
            interval_steps=config.interval_steps,
            include_reserved=config.include_reserved,
            reset_peak_on_start=config.reset_peak_on_start,
        )

    @on("prepare_logger.exit")
    def register_metrics(self, context: HookContext) -> None:
        """Register local memory values for global-max aggregation."""
        names = ["mem/cur_gib", "mem/peak_gib"]
        if self.include_reserved:
            names.extend(("mem/rsv_gib", "mem/rsv_peak_gib"))
        context.engine.metrics.register(
            names,
            accumulate="last",
            reduce="max",
        )

    @on("before_train.exit")
    def reset_peak(self, context: HookContext) -> None:
        """Reset allocator peaks after model and optimizer initialization."""
        backend = _memory_backend(context.engine.device)
        _require_memory_api(
            backend,
            include_reserved=self.include_reserved,
            require_reset=self.reset_peak_on_start,
        )
        if self.reset_peak_on_start:
            backend.reset_peak_memory_stats(context.engine.device)

    @on("train_post_step.enter")
    def log_memory(self, context: HookContext) -> None:
        """Inject sampled global-max memory metrics into the current step log.

        Peak stats are reset after each sample, so peak values cover only the
        interval since the previous sample instead of the whole training run.
        """
        engine = context.engine
        step = engine.train_loop.state.steps_completed
        if step <= 0 or step % self.interval_steps != 0:
            return

        microbatch = _microbatch_context(context)
        if not isinstance(microbatch.outputs, Mapping):
            raise TypeError("forward_step must set mapping outputs before memory logging.")
        output_logs = microbatch.outputs.get("logs")
        if not isinstance(output_logs, dict):
            raise TypeError("forward_step outputs must contain a mutable logs dict.")

        backend = _memory_backend(engine.device)
        _require_memory_api(backend, include_reserved=self.include_reserved, require_reset=True)
        output_logs.update(self._build_log(backend, engine.device))
        backend.reset_peak_memory_stats(engine.device)

    def _build_log(self, backend: Any, device: torch.device) -> dict[str, float]:
        """Return rank-local memory values for MetricHub aggregation."""
        values = [
            float(backend.memory_allocated(device)) / _GIB,
            float(backend.max_memory_allocated(device)) / _GIB,
        ]
        if self.include_reserved:
            values.extend(
                (
                    float(backend.memory_reserved(device)) / _GIB,
                    float(backend.max_memory_reserved(device)) / _GIB,
                )
            )

        logs = {
            "mem/cur_gib": values[0],
            "mem/peak_gib": values[1],
        }
        if self.include_reserved:
            logs.update(
                {
                    "mem/rsv_gib": values[2],
                    "mem/rsv_peak_gib": values[3],
                }
            )
        return logs


def _memory_backend(device: torch.device) -> Any:
    backend = getattr(torch, device.type, None)
    is_available = getattr(backend, "is_available", None)
    if backend is None or not callable(is_available) or not is_available():
        raise RuntimeError(f"Accelerator memory monitoring is unavailable for device type {device.type!r}.")
    return backend


def _require_memory_api(backend: Any, *, include_reserved: bool, require_reset: bool) -> None:
    required = ["memory_allocated", "max_memory_allocated"]
    if include_reserved:
        required.extend(("memory_reserved", "max_memory_reserved"))
    if require_reset:
        required.append("reset_peak_memory_stats")
    missing = [name for name in required if not callable(getattr(backend, name, None))]
    if missing:
        raise RuntimeError(f"Accelerator memory backend is missing required APIs: {', '.join(missing)}.")


def _microbatch_context(context: HookContext) -> Any:
    if not context.args:
        raise ValueError(f"{context.name} must receive a MicrobatchContext argument.")
    return context.args[0]


__all__ = ["AcceleratorMemoryHook", "AcceleratorMemoryHookConfig"]
