"""Workflow progress and micro-batch boundary tracking."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


@dataclass
class LoopState:
    """Committed progress for one engine workflow."""

    steps_completed: int = 0
    epochs_completed: int = 0
    micro_step: int = 0
    microbatches_completed: int = 0
    samples_completed: int = 0


@dataclass
class MicrobatchContext:
    """Control and execution state for one workflow micro-batch."""

    step_before: int
    target_step: int
    epoch: int
    micro_step: int
    window_size: int
    is_step_end: bool
    data: Any = None
    outputs: Any = None
    loss: Any = None
    sample_count: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)


class EngineLoop:
    """Own progress, accumulation boundaries, and stopping for one workflow."""

    _CONTROL_FIELDS = (
        "step_before",
        "target_step",
        "epoch",
        "micro_step",
        "window_size",
        "is_step_end",
    )

    def __init__(
        self,
        *,
        policy: Literal["iter", "epoch"],
        total_steps: int | None = None,
        total_epochs: int | None = None,
        window_size: int = 1,
    ) -> None:
        """Initialize one independent workflow loop."""
        if policy not in {"iter", "epoch"}:
            raise ValueError("policy must be 'iter' or 'epoch'.")
        if window_size <= 0:
            raise ValueError("window_size must be positive.")
        if policy == "iter" and (total_steps is None or total_steps <= 0):
            raise ValueError("An iter loop requires positive total_steps.")
        if policy == "epoch" and (total_epochs is None or total_epochs <= 0):
            raise ValueError("An epoch loop requires positive total_epochs.")

        self.policy = policy
        self.total_steps = total_steps
        self.total_epochs = total_epochs
        self.window_size = int(window_size)
        self.state = LoopState()
        self._active_context: MicrobatchContext | None = None
        self._active_control: tuple[Any, ...] | None = None
        self._stopped = False

    @contextmanager
    def microbatch(self) -> Iterator[MicrobatchContext]:
        """Yield the next context and commit it after successful execution."""
        if self._active_context is not None:
            raise RuntimeError("A micro-batch context is already active.")
        if self.should_stop:
            raise RuntimeError("The loop has already reached its stopping condition.")

        micro_step = self.state.micro_step + 1
        ctx = MicrobatchContext(
            step_before=self.state.steps_completed,
            target_step=self.state.steps_completed + 1,
            epoch=self.state.epochs_completed,
            micro_step=micro_step,
            window_size=self.window_size,
            is_step_end=micro_step == self.window_size,
        )
        self._active_context = ctx
        self._active_control = self._control_values(ctx)
        try:
            yield ctx
            if self._control_values(ctx) != self._active_control:
                raise ValueError("EngineLoop-owned context fields were modified.")
            if not isinstance(ctx.sample_count, int) or ctx.sample_count < 0:
                raise ValueError("sample_count must be a non-negative integer.")

            self.state.microbatches_completed += 1
            self.state.samples_completed += ctx.sample_count
            if ctx.is_step_end:
                self.state.steps_completed += 1
                self.state.micro_step = 0
            else:
                self.state.micro_step = ctx.micro_step
        finally:
            self._active_context = None
            self._active_control = None

    def complete_epoch(self) -> None:
        """Commit one completed dataloader pass without closing its active window."""
        if self._active_context is not None:
            raise RuntimeError("Cannot complete an epoch while a micro-batch context is active.")
        self.state.epochs_completed += 1

    def stop(self) -> None:
        """Force this loop to satisfy its stopping condition."""
        self._stopped = True

    @property
    def progress(self) -> float:
        """Return completed progress as a ratio of the configured limit."""
        if self.policy == "iter":
            return self.state.steps_completed / int(self.total_steps)
        return self.state.epochs_completed / int(self.total_epochs)

    @property
    def should_stop(self) -> bool:
        """Return whether the configured workflow limit has been reached."""
        if self._stopped:
            return True
        if self.policy == "iter":
            return self.state.steps_completed >= int(self.total_steps)
        return self.state.epochs_completed >= int(self.total_epochs) and self.state.micro_step == 0

    def state_dict(self) -> dict[str, Any]:
        """Serialize committed loop progress."""
        return asdict(self.state)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore committed loop state."""
        if self._active_context is not None:
            raise RuntimeError("Cannot restore state while a micro-batch context is active.")
        if not isinstance(state, dict):
            raise TypeError("Loop state must be a dictionary.")

        expected_fields = set(LoopState.__dataclass_fields__)
        if set(state) != expected_fields:
            raise ValueError(f"Loop state fields must be exactly {sorted(expected_fields)}.")
        values = dict(state)

        for name, value in values.items():
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if values["micro_step"] >= self.window_size:
            raise ValueError("micro_step must be smaller than window_size.")

        self.state = LoopState(**values)

    @classmethod
    def _control_values(cls, ctx: MicrobatchContext) -> tuple[Any, ...]:
        return tuple(getattr(ctx, name) for name in cls._CONTROL_FIELDS)
