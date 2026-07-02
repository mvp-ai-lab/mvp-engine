"""Context-parallel file structure assertions.

Test metadata:
- id: cp.structure.file
- layer: structure
- applies_when:
  - every context-parallel task
- resources:
  gpu: false
- installs_to:
  recipes/<recipe>/tests/skills/context-parallel/structure/file.py

What this checks:
- The recipe has the file surfaces where CP config, engine wiring, model patch,
  and skill tests can live.

Failure means:
- The test runner cannot reliably locate the recipe surfaces needed by the CP
  skill. It does not mean CP semantics are correct or incorrect.

Repair direction:
- Add or point the test at the recipe config, engine, model, and
  `tests/skills/context-parallel` locations.
"""

from pathlib import Path

from mvp_engine.testing.structure import structure_assertion


@structure_assertion(
    id="cp.structure.file_surfaces",
    checks="Recipe has CP-relevant config, engine, model, and skill-test surfaces.",
    failure_means="The test runner cannot locate the recipe surfaces needed to install or validate CP wiring.",
    repair="Add or point the test at the recipe config, engine, model, and tests/skills/context-parallel paths.",
)
def test_file_structure(recipe_root: Path) -> None:
    """Assert CP-relevant recipe file surfaces exist."""
    expected_paths = (
        "configs",
        "engine",
        "model",
        "tests",
        "tests/skills/context-parallel",
    )
    for relative_path in expected_paths:
        assert (recipe_root / relative_path).exists(), f"Missing CP structure path: {relative_path}"

