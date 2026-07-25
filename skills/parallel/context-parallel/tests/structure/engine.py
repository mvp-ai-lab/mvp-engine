"""Context-parallel engine structure assertions.

Test metadata:
- id: cp.structure.engine
- layer: structure
- applies_when:
  - every context-parallel task
- resources:
  gpu: false
- installs_to:
  recipes/<recipe>/tests/skills/context-parallel/structure/engine.py

What this checks:
- The configured engine class exposes hook points where CP batch slicing and
  gradient sync can be installed.

Failure means:
- The recipe engine has no visible surface for CP wiring. It does not prove
  optimizer order, sequence specs, or runtime behavior.

Repair direction:
- Implement or inherit the standard recipe engine methods used by CP wiring.
"""

from mvp_engine.testing.structure import structure_assertion


@structure_assertion(
    id="cp.structure.engine_hooks",
    checks="Configured engine class exposes hook points where CP wiring can be installed.",
    failure_means="The recipe engine has no visible surface for CP batch slicing or gradient synchronization.",
    repair="Implement or inherit train_pre_step, train_exec_step, and optimizer_step engine methods.",
)
def test_engine_structure(engine_class: type) -> None:
    """Assert CP-relevant engine methods are visible on the engine class."""
    for method_name in ("train_pre_step", "train_exec_step", "optimizer_step"):
        method = getattr(engine_class, method_name, None)
        assert callable(method), f"Engine class must expose callable `{method_name}`."
