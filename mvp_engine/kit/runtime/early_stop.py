"""Step-based runtime early stopping."""

from pydantic import BaseModel, ConfigDict, Field

from mvp_engine.engine.hooks import Hook, HookContext, on


class StepEarlyStopHookConfig(BaseModel):
    """Step-based early-stop options."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    stop_steps: int | None = Field(default=None, ge=0)


class StepEarlyStopHook(Hook):
    """Stop the training loop once its completed optimizer step reaches a limit."""

    ConfigSchema = StepEarlyStopHookConfig
    checkpointable = False

    def __init__(self, stop_steps: int) -> None:
        """Initialize the completed-step threshold without changing the loop horizon."""
        if isinstance(stop_steps, bool) or not isinstance(stop_steps, int):
            raise TypeError("stop_steps must be an integer.")
        if stop_steps < 0:
            raise ValueError("stop_steps must be non-negative.")

        self.stop_steps = stop_steps

    @classmethod
    def from_config(cls, config: StepEarlyStopHookConfig) -> "StepEarlyStopHook":
        """Build an early-stop Hook from its shared configuration schema."""
        if config.stop_steps is None:
            raise ValueError("stop_steps must be configured before building StepEarlyStopHook.")
        return cls(config.stop_steps)

    @on("before_train.exit")
    def stop_before_train(self, ctx: HookContext) -> None:
        """Keep resumed runs at or beyond the threshold from executing another step."""
        self._stop_if_due(ctx)

    @on("train_post_step.exit")
    def stop_after_step(self, ctx: HookContext) -> None:
        """Request a normal loop exit after the configured optimizer step."""
        self._stop_if_due(ctx)

    def _stop_if_due(self, ctx: HookContext) -> None:
        if ctx.exception is not None:
            return
        if ctx.engine.train_loop.state.steps_completed >= self.stop_steps:
            ctx.engine.train_loop.stop()


__all__ = ["StepEarlyStopHook", "StepEarlyStopHookConfig"]
