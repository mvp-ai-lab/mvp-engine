"""KingLLM evaluation scheduling Hook."""

from __future__ import annotations

from mvp_engine.engine import Hook, HookContext, on

from ..configs.schema import KingllmEvaluationConfig


class KingllmEvaluationScheduleHook(Hook):
    """Run initial, periodic, and final evaluation during training."""

    checkpointable = False

    def __init__(
        self,
        *,
        interval_steps: int,
        run_at_start: bool,
        run_at_end: bool,
    ) -> None:
        """Initialize evaluation cadence."""
        self.interval_steps = interval_steps
        self.run_at_start = run_at_start
        self.run_at_end = run_at_end
        self.last_evaluation_step: int | None = None
        self._pending_evaluation_step: int | None = None

    @classmethod
    def from_config(cls, config: KingllmEvaluationConfig) -> KingllmEvaluationScheduleHook:
        """Build an evaluation schedule Hook from recipe configuration."""
        return cls(
            interval_steps=config.interval_steps,
            run_at_start=config.run_at_start,
            run_at_end=config.run_at_end,
        )

    @on("before_train.exit")
    def evaluate_at_start(self, context: HookContext) -> None:
        """Run evaluation after training resources and checkpoints are ready."""
        if context.exception is None and self.run_at_start:
            self._evaluate_once(context)

    @on("train_post_step.exit")
    def evaluate_periodically(self, context: HookContext) -> None:
        """Schedule evaluation after each configured optimizer-step interval."""
        if context.exception is not None:
            return
        step = self._completed_step(context)
        if step > 0 and step % self.interval_steps == 0:
            self._pending_evaluation_step = step

    @on("after_train.enter")
    def schedule_final_evaluation(self, context: HookContext) -> None:
        """Schedule final evaluation after the final checkpoint call."""
        if self.run_at_end:
            self._pending_evaluation_step = self._completed_step(context)

    @on("save.exit")
    def evaluate_after_save(self, context: HookContext) -> None:
        """Run due evaluation only after the current step's save path completes."""
        if context.exception is not None or self._pending_evaluation_step is None:
            return
        step = self._pending_evaluation_step
        self._evaluate_once(context, step=step)
        self._pending_evaluation_step = None

    def _evaluate_once(self, context: HookContext, *, step: int | None = None) -> None:
        step = self._completed_step(context) if step is None else step
        if self.last_evaluation_step == step:
            return
        try:
            context.engine.evaluate()
        finally:
            timer = getattr(context.engine, "timer", None)
            if timer is not None:
                timer.tick(progress_increment=0)
        self.last_evaluation_step = step

    @staticmethod
    def _completed_step(context: HookContext) -> int:
        return int(context.engine.train_loop.state.steps_completed)


__all__ = ["KingllmEvaluationScheduleHook"]
