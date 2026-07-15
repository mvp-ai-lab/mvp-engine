"""Runtime gradient-sync smoke assertions.

Test metadata:
- id: cp.smoke.gradient_sync
- layer: smoke
- applies_when:
  - CP gradient synchronization is enabled
- resources:
  gpu: true when the model is initialized only in the real train path
- installs_to:
  copy to recipes/<recipe>/tests/skills/context-parallel/smoke/gradient_sync.py
"""

from __future__ import annotations

from common import apply_recipe_config, assert_cp_grad_sync_executed, instrument_cp_grad_sync
from mvp_engine.testing.smoke import smoke_assertion


@smoke_assertion(
    id="cp.smoke.gradient_sync.install",
    phase="before_train_end",
    checks="Verifies and instruments runtime CP grad-sync when context parallel grad sync is enabled.",
    failure_means="Optimizer-order contracts may pass while runtime CP gradients are never synchronized.",
    repair="Call the CP grad-sync kit during model setup and keep sync_cp_grads(...) in optimizer_step.",
)
def assert_before_train_end(engine) -> None:
    """Assert runtime CP grad sync is attached and wrap its real sync method."""
    cp_config = engine.config.parallel.backend_kwargs.cp
    if hasattr(engine, "parallel_mesh"):
        context_size = engine.parallel_mesh.cp.world_size
    else:
        context_size = engine.config.parallel.mesh.context
    if context_size <= 1 or not bool(cp_config.grad_sync):
        return
    instrument_cp_grad_sync(engine)


@smoke_assertion(
    id="cp.smoke.gradient_sync.snapshot",
    phase="optimizer_step_start",
    checks="Snapshots the CP synchronizer call count at the start of every optimizer-step invocation.",
    failure_means="A prior successful synchronization could hide a later optimizer step that skipped CP sync.",
    repair="Keep the gradient-sync smoke hook installed across the complete optimizer-step invocation.",
)
def assert_optimizer_step_start(engine, ctx) -> None:
    """Record the per-step baseline needed to reject cumulative false passes."""
    del ctx
    cp_config = engine.config.parallel.backend_kwargs.cp
    context_size = engine.parallel_mesh.cp.world_size
    if context_size <= 1 or not bool(cp_config.grad_sync):
        return
    engine._cp_smoke_grad_sync_calls_before_step = int(getattr(engine, "_cp_smoke_grad_sync_calls", 0))


@smoke_assertion(
    id="cp.smoke.gradient_sync.executed",
    phase="optimizer_step_end",
    checks="Verifies an active synchronized optimizer step reduced non-empty gradients across the CP group.",
    failure_means="CP grad sync may be attached but absent, misplaced, or a no-op on the real optimizer path.",
    repair="Run sync_cp_grads(model) after rescaling and before clipping/step on every synchronized CP step.",
)
def assert_optimizer_step_end(engine, ctx) -> None:
    """Require the attached synchronizer to execute on each completed sync step."""
    cp_config = engine.config.parallel.backend_kwargs.cp
    context_size = engine.parallel_mesh.cp.world_size
    if context_size <= 1 or not bool(cp_config.grad_sync):
        return

    before = getattr(engine, "_cp_smoke_grad_sync_calls_before_step", None)
    assert isinstance(before, int), "The CP gradient-sync per-step baseline was not recorded."
    after = int(getattr(engine, "_cp_smoke_grad_sync_calls", 0))
    if not bool(ctx.should_sync):
        assert after == before, "CP gradient sync ran on an optimizer step that should not synchronize."
        return

    assert bool(ctx.optimizer_step_completed), "The synchronized optimizer step did not complete."
    assert after == before + 1, (
        f"The synchronized optimizer step must execute CP grad sync exactly once; calls changed {before} -> {after}."
    )
    assert_cp_grad_sync_executed(engine)


apply_recipe_config(globals())
