"""Periodic runtime memory cleanup."""

import gc
from collections.abc import Callable
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, Field

from mvp_engine.engine.hooks import Hook, HookContext, on


class PeriodicMemoryCleanupHookConfig(BaseModel):
    """Periodic garbage collection options."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    enabled: bool = True
    steps: int = Field(1000, gt=0)


def collect_unused_memory(device_type: str | None = None) -> None:
    """Run Python GC and release the active accelerator's cached memory."""
    gc.collect()
    if device_type is None and torch.accelerator.is_available():
        device_type = torch.accelerator.current_accelerator().type
    if device_type == "npu" and hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.empty_cache()
    elif device_type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()
    elif (
        device_type == "mps"
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "empty_cache")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        torch.mps.empty_cache()
    elif device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


class PeriodicMemoryCleanupHook(Hook):
    """Release unused memory after every configured number of optimizer steps."""

    ConfigSchema = PeriodicMemoryCleanupHookConfig
    checkpointable = False

    def __init__(
        self,
        interval_steps: int,
        *,
        collector: Callable[[], Any] | None = None,
    ) -> None:
        """Initialize the collection interval and optional collection function."""
        if isinstance(interval_steps, bool) or not isinstance(interval_steps, int):
            raise TypeError("interval_steps must be an integer.")
        if interval_steps <= 0:
            raise ValueError("interval_steps must be positive.")
        if collector is not None and not callable(collector):
            raise TypeError("collector must be callable.")

        self.interval_steps = interval_steps
        self.collector = collector

    @classmethod
    def from_config(cls, config: PeriodicMemoryCleanupHookConfig) -> "PeriodicMemoryCleanupHook":
        """Build a cleanup Hook from its shared configuration schema."""
        return cls(config.steps)

    @on("train_post_step.exit")
    def collect(self, ctx: HookContext) -> None:
        """Collect after successful optimizer steps aligned to the interval."""
        if ctx.exception is not None:
            return

        step = ctx.engine.train_loop.state.steps_completed
        if step > 0 and step % self.interval_steps == 0:
            if self.collector is None:
                collect_unused_memory(ctx.engine.device.type)
            else:
                self.collector()


__all__ = ["PeriodicMemoryCleanupHook", "PeriodicMemoryCleanupHookConfig", "collect_unused_memory"]
