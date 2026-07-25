"""Recipe-local assertions for the sequence-parallel skill.

Copy this file to:
recipes/<recipe>/tests/skills/sequence-parallel/asserts.py
"""

import ast
import inspect
import textwrap
from pathlib import Path

ALLOWED_TP_MODES = {"col", "row"}
ALLOWED_SP_MODES = {"sequence"}


def _recipe_python_sources(recipe_root: Path) -> str:
    roots = [recipe_root / "model", recipe_root / "engine", recipe_root]
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file() and root.suffix == ".py":
            files.append(root)
            continue
        files.extend(sorted(root.rglob("*.py")))
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in files:
        resolved = path.resolve()
        if resolved in seen or "tests" in path.parts:
            continue
        seen.add(resolved)
        unique.append(path)
    return "\n".join(path.read_text(encoding="utf-8") for path in unique)


def test_file_structure(recipe_root: Path) -> None:
    """Verify model/engine SP plan wiring can be discovered by the runtime."""
    asserts_path = recipe_root / "tests" / "skills" / "sequence-parallel" / "asserts.py"
    assert asserts_path.exists(), f"Missing recipe-local skill assertions: {asserts_path}"

    recipe_source = _recipe_python_sources(recipe_root)
    assert recipe_source.strip(), "Recipe must have model/ or engine/*.py files, or this assertion should be adapted."

    config_source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((recipe_root / "configs").glob("*"))
        if path.suffix in {".py", ".yaml", ".yml"}
    )

    assert "build_tp_plan_spec" in recipe_source or "TPPlanSpec" in recipe_source, (
        "Sequence parallel requires ParallelPlanProvider.build_tp_plan_spec / TPPlanSpec."
    )
    assert '"sequence"' in recipe_source or "'sequence'" in recipe_source, (
        "TPPlanSpec must include at least one sequence placement."
    )
    assert "sequence_parallel" in recipe_source, (
        "Recipe must enable tensor_parallel.sequence_parallel in the plan config passed to parallelize_model."
    )
    assert "mesh.sequence" not in config_source, (
        "SP reuses parallel.mesh.tensor; configs should not define parallel.mesh.sequence."
    )
    assert "TPPlacement" in recipe_source or "TPAction" in recipe_source, (
        "Recipe SP plan must use TPPlacement / TPAction sequence styles in build_tp_plan_spec."
    )


def test_config_structure(config) -> None:
    """Verify mesh config can activate SP safely with an active tensor mesh."""
    assert isinstance(config.parallel.mesh.tensor, int), "parallel.mesh.tensor must be an int."
    assert isinstance(config.parallel.mesh.shard, int), "parallel.mesh.shard must be an int."
    # sequence_parallel lives on the plan config dict, not mesh YAML. When smoke enables SP,
    # mesh must still satisfy TP/SP + FSDP co-requirements.
    if config.parallel.mesh.tensor > 1 or config.parallel.mesh.tensor == -1:
        assert config.parallel.mesh.shard != 1, (
            "This repo requires FSDP2 shard > 1 when tensor mesh is active for SP."
        )


def test_engine_structure(engine_class: type) -> None:
    """Verify the engine reaches the shared TP/SP runtime path with a plan provider."""
    source = textwrap.dedent(inspect.getsource(engine_class.prepare_model))
    tree = ast.parse(source)
    calls = [ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]

    assert any(name.endswith("parallelize_model") for name in calls), (
        "prepare_model must call parallelize_model(...) so the runtime can apply TP/SP plans."
    )
    assert "provider" in source, "prepare_model must pass provider=... into parallelize_model(...)."
    assert "sequence_parallel" in source or "tensor_parallel" in source or "provider" in source, (
        "prepare_model must wire tensor_parallel.sequence_parallel plan config (or equivalent provider path)."
    )


def assert_before_train_end(engine) -> None:
    """After setup, verify an SP-active smoke run produced TP/SP-compatible state."""
    plan = getattr(engine, "parallel_plan", None)
    tp_plan = getattr(plan, "tp", None) if plan is not None else None
    if tp_plan is None or not getattr(tp_plan.parallel_args, "sequence_parallel", False):
        return

    if hasattr(engine, "parallel_mesh"):
        tp_size = engine.parallel_mesh.tp.world_size
        shard_size = engine.parallel_mesh.dim_size("shard")
    else:
        tp_size = engine.config.parallel.mesh.tensor
        shard_size = engine.config.parallel.mesh.shard

    assert tp_size > 1, "SP-active smoke run must use tensor mesh size > 1."
    assert shard_size != 1, "SP-active smoke run must use FSDP2 shard > 1."
    assert tp_plan.rules, "SP-active smoke run must use a non-empty TPPlan."

    has_sequence = False
    for rule in tp_plan.rules:
        placements = getattr(rule.action, "placements", ())
        assert placements, f"TP rule {getattr(rule, 'name', '<unnamed>')} must have placements."
        styles = {placement.style for placement in placements}
        assert styles <= (ALLOWED_TP_MODES | ALLOWED_SP_MODES), (
            f"TP/SP rule {getattr(rule, 'name', '<unnamed>')} must use only "
            f"{sorted(ALLOWED_TP_MODES | ALLOWED_SP_MODES)} unless this assertion is adapted."
        )
        if "sequence" in styles:
            has_sequence = True
    assert has_sequence, "tensor_parallel.sequence_parallel requires at least one sequence placement."

    model = engine.unwrapped_model if hasattr(engine, "unwrapped_model") else engine.model
    has_dtensor_param = any(hasattr(param, "to_local") for param in model.parameters())
    assert has_dtensor_param, "SP-active smoke run did not produce any DTensor parameters."
