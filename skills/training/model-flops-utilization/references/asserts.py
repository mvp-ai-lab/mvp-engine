"""Recipe-local assertions for the kit-aware model-flops-utilization skill.

Copy this file to:
recipes/<recipe>/tests/skills/model-flops-utilization/asserts.py
"""

import ast
import inspect
import math
import textwrap
from typing import Any


def test_config_structure(config: Any) -> None:
    """Verify the config exposes fields needed to interpret MFU scope."""
    optim = config.get("optim") if isinstance(config, dict) else getattr(config, "optim", None)
    parallel = config.get("parallel") if isinstance(config, dict) else getattr(config, "parallel", None)
    hooks = config.get("hooks") if isinstance(config, dict) else getattr(config, "hooks", None)

    assert optim is not None, "Config must expose optim for precision lookup."
    assert getattr(optim, "mixed_precision", None) is not None, "Config must expose optim.mixed_precision."
    assert parallel is not None, "Config must expose parallel for distributed MFU scope."
    assert getattr(parallel, "mesh", None) is not None, "Config must expose parallel.mesh."
    assert hooks is not None, "Config must expose hooks for MFU registration."
    assert getattr(hooks, "mfu", None) is not None, "Config must expose hooks.mfu."


def test_engine_structure(engine_class: type) -> None:
    """Verify the engine routes MFU through MFUHook."""
    source = "\n".join(
        textwrap.dedent(inspect.getsource(method))
        for name in ("prepare_hooks",)
        if (method := getattr(engine_class, name, None)) is not None
    )
    tree = ast.parse(source or "pass")
    call_names = {
        node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute | ast.Name)
    }

    assert "MFUHook" in source, "prepare_hooks must register MFUHook."
    assert "from_config" in call_names, "prepare_hooks must build MFUHook from shared config."
    assert "model_flops_provider" in source, "MFUHook must receive a recipe/model FLOPs provider."


def assert_train_post_step_end(engine: Any, ctx: Any) -> None:
    """Verify a real training step produced a valid MFU log entry when peak is known."""
    outputs = getattr(ctx, "outputs", None)
    assert isinstance(outputs, dict), "MicrobatchContext outputs must be a dict after train_post_step."
    logs = outputs.get("logs")
    assert isinstance(logs, dict), "MicrobatchContext outputs must contain a logs dict."

    if "perf/mfu" not in logs:
        return
    mfu = logs["perf/mfu"]
    assert isinstance(mfu, float), "logs['perf/mfu'] must be a float."
    assert math.isfinite(mfu), "logs['perf/mfu'] must be finite."
    assert mfu >= 0.0, "logs['perf/mfu'] must be non-negative."
