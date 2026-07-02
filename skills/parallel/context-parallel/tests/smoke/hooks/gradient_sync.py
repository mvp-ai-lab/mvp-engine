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

from mvp_engine.testing.smoke import smoke_assertion


@smoke_assertion(
    id="cp.smoke.gradient_sync.attached",
    phase="before_train_end",
    checks="Verifies runtime CP grad-sync state is attached when context parallel grad sync is enabled.",
    failure_means="Optimizer-order contracts may pass while runtime CP gradients are never synchronized.",
    repair="Call the CP grad-sync kit during model setup and keep sync_cp_grads(...) in optimizer_step.",
)
def assert_before_train_end(engine) -> None:
    """Assert runtime CP grad sync is attached when enabled."""
    cp_config = engine.config.parallel.backend_kwargs.cp
    if hasattr(engine, "parallel_mesh"):
        context_size = engine.parallel_mesh.cp.world_size
    else:
        context_size = engine.config.parallel.mesh.context
    if context_size <= 1 or not bool(cp_config.grad_sync):
        return
    assert getattr(engine.model, "_cp_grad_sync", None) is not None, "CP grad sync was not attached to the model."
