"""Runtime gradient-SUM smoke assertions.

Test metadata:
- id: cp.smoke.gradient_sync
- layer: smoke
- applies_when:
  - CP parameter-gradient SUM is enabled on the bound plan
- resources:
  gpu: true when the model is initialized only in the real train path
- installs_to:
  copy to recipes/<recipe>/tests/skills/context-parallel/smoke/gradient_sync.py
"""

from __future__ import annotations

from common import (
    apply_recipe_config,
    assert_cp_parameter_grad_sum_executed,
    instrument_cp_parameter_grad_sum,
)

from mvp_engine.testing.smoke import smoke_assertion


@smoke_assertion(
    id="cp.smoke.gradient_sync.install",
    phase="before_train_end",
    checks="Verifies and instruments plan-owned CP parameter-grad SUM when context parallel is active.",
    failure_means="Optimizer-order contracts may pass while runtime CP gradients are never reduced.",
    repair=(
        "Declare CPPlanSpec.parameter_grad_sums and keep Engine.train_exec_step "
        "(grad_accumulation_scope → reduce_cp_tp_parameter_grads)."
    ),
)
def assert_before_train_end(engine) -> None:
    """Assert bound CP plan has SUM rules and wrap reduce_cp_tp_parameter_grads."""
    if hasattr(engine, "parallel_mesh"):
        context_size = engine.parallel_mesh.cp.world_size
    else:
        context_size = engine.config.parallel.mesh.context
    if context_size <= 1:
        return
    instrument_cp_parameter_grad_sum(engine)


@smoke_assertion(
    id="cp.smoke.gradient_sync.snapshot",
    phase="optimizer_step_start",
    checks="Requires CP/TP SUM to have run when the accumulation window closed before optimizer_step.",
    failure_means="A prior successful reduction could hide a later window that skipped CP SUM.",
    repair="Keep grad_accumulation_scope around forward/backward so reduce runs on window close.",
)
def assert_optimizer_step_start(engine, ctx) -> None:
    """CP SUM runs at scope exit before optimizer_step hooks fire."""
    context_size = engine.parallel_mesh.cp.world_size
    if context_size <= 1:
        return
    assert bool(ctx.is_step_end), "Optimizer step must run at an accumulation boundary."
    before = int(getattr(engine, "_cp_smoke_grad_sum_calls_at_last_step_end", 0))
    after = int(getattr(engine, "_cp_smoke_grad_sum_calls", 0))
    assert after == before + 1, (
        f"Window close must execute reduce_cp_tp_parameter_grads exactly once; calls changed {before} -> {after}."
    )
    engine._cp_smoke_grad_sum_calls_before_step = after


@smoke_assertion(
    id="cp.smoke.gradient_sync.executed",
    phase="optimizer_step_end",
    checks="Verifies non-empty CP-scheduled gradients were reduced and optimizer_step did not re-run SUM.",
    failure_means="CP grad SUM may be missing, empty, or duplicated on the real train path.",
    repair="Keep plan-owned reduce_cp_tp_parameter_grads via grad_accumulation_scope on the train path.",
)
def assert_optimizer_step_end(engine, ctx) -> None:
    """Require the instrumented reduce to have non-empty CP stats for this step."""
    context_size = engine.parallel_mesh.cp.world_size
    if context_size <= 1:
        return

    before = getattr(engine, "_cp_smoke_grad_sum_calls_before_step", None)
    assert isinstance(before, int), "The CP gradient-SUM per-step baseline was not recorded."
    after = int(getattr(engine, "_cp_smoke_grad_sum_calls", 0))
    assert bool(ctx.is_step_end), "Optimizer step must run at an accumulation boundary."
    assert after == before, (
        f"optimizer_step must not re-run CP/TP SUM; calls changed {before} -> {after}."
    )
    assert_cp_parameter_grad_sum_executed(engine)
    engine._cp_smoke_grad_sum_calls_at_last_step_end = after


apply_recipe_config(globals())
