"""Recipe-local assertions for the fsdp2-prefetching skill.

Copy this file to:
recipes/<recipe>/tests/skills/fsdp2-prefetching/asserts.py
"""

import ast
import inspect
import textwrap
from pathlib import Path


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
    """Verify recipe-local FSDP2 prefetch wiring exists via ParallelPlanProvider."""
    asserts_path = recipe_root / "tests" / "skills" / "fsdp2-prefetching" / "asserts.py"
    assert asserts_path.exists(), f"Missing recipe-local skill assertions: {asserts_path}"

    recipe_source = _recipe_python_sources(recipe_root)
    assert recipe_source.strip(), "Recipe must have model/ or engine/*.py files, or this assertion should be adapted."

    assert "build_fsdp_prefetch_plan" in recipe_source or "FSDPPrefetchPlan" in recipe_source, (
        "Recipe must implement ParallelPlanProvider.build_fsdp_prefetch_plan / FSDPPrefetchPlan."
    )
    assert "set_modules_to_forward_prefetch" in recipe_source or "set_modules_to_backward_prefetch" in recipe_source, (
        "FSDPPrefetchPlan.apply must install forward or backward prefetch edges."
    )
    assert "_fsdp2_prefetching_configured" in recipe_source, (
        "FSDPPrefetchPlan.apply must be idempotent (for example via _fsdp2_prefetching_configured)."
    )
    assert "fsdp_prefetch" in recipe_source, (
        "Recipe must enable data_parallel.fsdp_prefetch in the plan config passed to parallelize_model."
    )


def test_config_structure(config) -> None:
    """Verify configs expose a mesh that can activate FSDP2."""
    assert hasattr(config.parallel, "mesh"), "config.parallel.mesh is required."
    assert isinstance(config.parallel.mesh.shard, int), "parallel.mesh.shard must be an int."
    assert config.parallel.mesh.shard >= 1 or config.parallel.mesh.shard == -1, (
        "parallel.mesh.shard must be >= 1 or -1."
    )


def test_engine_structure(engine_class: type) -> None:
    """Verify the engine reaches the shared FSDP2 runtime path with a plan provider."""
    source = textwrap.dedent(inspect.getsource(engine_class.prepare_model))
    tree = ast.parse(source)
    calls = [ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]

    assert any(name.endswith("parallelize_model") for name in calls), (
        "prepare_model must call parallelize_model(...) so the FSDP2 runtime can apply the prefetch plan."
    )
    assert "provider" in source, "prepare_model must pass provider=... into parallelize_model(...)."
    assert "fsdp_prefetch" in source or "data_parallel" in source or "provider" in source, (
        "prepare_model must wire data_parallel.fsdp_prefetch plan config (or equivalent provider path)."
    )


def assert_before_train_end(engine) -> None:
    """After setup, verify an FSDP2 smoke run applied the custom prefetch plan."""
    if getattr(engine.config.parallel.mesh, "shard", 1) == 1:
        return

    plan = getattr(engine, "parallel_plan", None)
    dp_plan = getattr(plan, "dp", None) if plan is not None else None
    prefetch = getattr(dp_plan, "prefetch", None) if dp_plan is not None else None

    model = engine.unwrapped_model if hasattr(engine, "unwrapped_model") else engine.model
    if prefetch is not None:
        assert callable(getattr(prefetch, "apply", None)), (
            "FSDP2-active smoke run must expose a callable FSDPPrefetchPlan.apply on parallel_plan.dp.prefetch."
        )
        assert getattr(model, "_fsdp2_prefetching_configured", False), (
            "FSDP2 prefetch apply callable did not mark the wrapped model as configured."
        )
        return

    # Fallback when recipes install edges without storing prefetch on the plan object.
    assert getattr(model, "_fsdp2_prefetching_configured", False), (
        "FSDP2 prefetch was enabled for smoke but neither parallel_plan.dp.prefetch nor "
        "_fsdp2_prefetching_configured was observed; adapt this assertion if the recipe uses a custom marker."
    )
