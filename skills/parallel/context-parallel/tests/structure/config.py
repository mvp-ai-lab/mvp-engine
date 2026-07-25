"""Context-parallel config structure assertions.

Test metadata:
- id: cp.structure.config
- layer: structure
- applies_when:
  - every context-parallel task
- resources:
  gpu: false
- installs_to:
  recipes/<recipe>/tests/skills/context-parallel/structure/config.py

What this checks:
- The parsed recipe config exposes CP mesh/backend fields.

Failure means:
- The config cannot be inspected by CP tests or launch overrides. It does not
  prove the selected values are semantically valid.

Repair direction:
- Add readable `parallel.mesh` and `parallel.backend_kwargs.cp` fields to the
  recipe config schema/defaults.
"""

from mvp_engine.testing.structure import structure_assertion


@structure_assertion(
    id="cp.structure.config_fields",
    checks="Parsed recipe config exposes CP mesh and backend fields.",
    failure_means="CP tests and launch overrides cannot inspect CP settings from the recipe config.",
    repair="Add readable parallel.mesh and parallel.backend_kwargs.cp fields to the config schema/defaults.",
)
def test_config_structure(config) -> None:
    """Assert CP config fields exist and are inspectable."""
    assert hasattr(config, "parallel"), "Config must expose `parallel`."
    assert hasattr(config.parallel, "mesh"), "Config must expose `parallel.mesh`."
    assert hasattr(config.parallel, "backend_kwargs"), "Config must expose `parallel.backend_kwargs`."
    assert hasattr(config.parallel.backend_kwargs, "cp"), "Config must expose `parallel.backend_kwargs.cp`."

    mesh = config.parallel.mesh
    for field_name in ("context", "shard", "tensor"):
        assert hasattr(mesh, field_name), f"parallel.mesh must expose `{field_name}`."

    cp_config = config.parallel.backend_kwargs.cp
    # Maps into parallelize_model context_parallel {implementation, attn_implementation}.
    for field_name in ("implementation", "attn_implementation"):
        assert hasattr(cp_config, field_name), f"parallel.backend_kwargs.cp must expose `{field_name}`."
