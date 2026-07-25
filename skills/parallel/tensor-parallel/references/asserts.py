"""Recipe-local assertions for the tensor-parallel skill.

Copy this file to:
recipes/<recipe>/tests/skills/tensor-parallel/asserts.py
"""

import ast
import inspect
import textwrap
from pathlib import Path

ALLOWED_TP_MODES = {"col", "row"}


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
    # De-dupe while preserving order.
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
    """Verify recipe-local TP plan wiring exists via ParallelPlanProvider."""
    asserts_path = recipe_root / "tests" / "skills" / "tensor-parallel" / "asserts.py"
    assert asserts_path.exists(), f"Missing recipe-local skill assertions: {asserts_path}"

    recipe_source = _recipe_python_sources(recipe_root)
    assert recipe_source.strip(), "Recipe must have model/ or engine/*.py files, or this assertion should be adapted."

    config_source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((recipe_root / "configs").glob("*"))
        if path.suffix in {".py", ".yaml", ".yml"}
    )

    assert "build_tp_plan_spec" in recipe_source or "TPPlanSpec" in recipe_source, (
        "Recipe must implement ParallelPlanProvider.build_tp_plan_spec / TPPlanSpec."
    )
    assert "TPPlacement" in recipe_source or "TPAction" in recipe_source, (
        "Recipe TP plan must use TPPlacement / TPAction in build_tp_plan_spec."
    )
    assert '"col"' in recipe_source or "'col'" in recipe_source, "TP plan must include at least one col-sharded linear."
    assert '"row"' in recipe_source or "'row'" in recipe_source, "TP plan must include at least one row-sharded linear."
    assert "tensor:" in config_source or "tensor =" in config_source, "Config must expose parallel.mesh.tensor."


def test_config_structure(config) -> None:
    """Verify mesh config can activate TP safely."""
    assert isinstance(config.parallel.mesh.tensor, int), "parallel.mesh.tensor must be an int."
    assert config.parallel.mesh.tensor >= 1 or config.parallel.mesh.tensor == -1, (
        "parallel.mesh.tensor must be >= 1 or -1."
    )
    assert isinstance(config.parallel.mesh.shard, int), "parallel.mesh.shard must be an int."
    assert config.parallel.mesh.shard >= 1 or config.parallel.mesh.shard == -1, (
        "parallel.mesh.shard must be >= 1 or -1."
    )

    if config.parallel.mesh.tensor > 1 or config.parallel.mesh.tensor == -1:
        assert config.parallel.mesh.shard != 1, "This repo requires FSDP2 shard > 1 when tensor > 1."


def test_engine_structure(engine_class: type) -> None:
    """Verify the engine reaches the shared TP runtime path with a plan provider."""
    source = textwrap.dedent(inspect.getsource(engine_class.prepare_model))
    tree = ast.parse(source)
    calls = [ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]

    assert any(name.endswith("parallelize_model") for name in calls), (
        "prepare_model must call parallelize_model(...) so the TP runtime can apply TPPlanSpec."
    )
    assert "provider" in source, "prepare_model must pass provider=... into parallelize_model(...)."
    assert "tensor_parallel" in source or "ParallelPlan" in source or "provider" in source, (
        "prepare_model must wire tensor_parallel plan config and/or return (model, ParallelPlan)."
    )


def assert_before_train_end(engine) -> None:
    """After setup, verify a TP-active smoke run produced a bound TP plan and DTensors."""
    if hasattr(engine, "parallel_mesh"):
        tp_size = engine.parallel_mesh.tp.world_size
    else:
        tp_size = engine.config.parallel.mesh.tensor
    if tp_size == 1:
        return

    plan = getattr(engine, "parallel_plan", None)
    assert plan is not None and getattr(plan, "tp", None) is not None, (
        "TP-active smoke run must expose engine.parallel_plan.tp from parallelize_model."
    )
    tp_plan = plan.tp
    assert tp_plan.rules, "TP-active smoke run must use a non-empty TPPlan."

    for rule in tp_plan.rules:
        placements = getattr(rule.action, "placements", ())
        assert placements, f"TP rule {getattr(rule, 'name', '<unnamed>')} must have placements."
        styles = {placement.style for placement in placements}
        # sequence placements are owned by the sequence-parallel skill; allow them if present.
        assert styles <= (ALLOWED_TP_MODES | {"sequence"}), (
            f"TP rule {getattr(rule, 'name', '<unnamed>')} must use only "
            f"{sorted(ALLOWED_TP_MODES | {'sequence'})} unless this assertion is adapted."
        )
        assert styles & ALLOWED_TP_MODES, (
            f"TP rule {getattr(rule, 'name', '<unnamed>')} should include at least one col/row placement "
            "unless this assertion is adapted for a sequence-only rule."
        )

    model = engine.unwrapped_model if hasattr(engine, "unwrapped_model") else engine.model
    has_dtensor_param = any(hasattr(param, "to_local") for param in model.parameters())
    assert has_dtensor_param, "TP-active smoke run did not produce any DTensor parameters."
