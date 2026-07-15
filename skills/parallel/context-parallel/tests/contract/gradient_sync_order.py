"""Gradient synchronization order contract assertions."""

from __future__ import annotations

import ast
from pathlib import Path

from common import apply_recipe_config, call_events
from mvp_engine.testing.contract import ContractContext, contract_assertion


OPTIMIZER_STEP_CALL_NAMES = ("optimizer.step", "scaler.step")


@contract_assertion(
    id="cp.gradient_sync.optimizer_order",
    checks="sync_cp_grads(model) runs after unscale/rescale and before clipping/optimizer.step().",
    failure_means="CP ranks may compute correct loss but leave replicated parameter gradients scaled or incomplete.",
    repair=(
        "Call sync_cp_grads(...) in optimizer_step after AMP unscale and token/global rescale, before clipping/step."
    ),
)
def assert_optimizer_order_contract(ctx: ContractContext) -> None:
    """Assert optimizer_step orders CP gradient sync correctly."""
    engine_files = ctx.files(*ctx.setting("ENGINE_FILE_GLOBS", ("engine/**/*.py",)))
    optimizer_step_call_names = tuple(
        ctx.setting("OPTIMIZER_STEP_CALL_NAMES", OPTIMIZER_STEP_CALL_NAMES)
    )
    assert optimizer_step_call_names, "OPTIMIZER_STEP_CALL_NAMES must declare the real update call."
    checked = False
    for path in engine_files:
        tree = ctx.python_ast(path)
        for function in ast.walk(tree):
            if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) and function.name == "optimizer_step":
                checked = True
                _assert_optimizer_step_function_order(path, function, optimizer_step_call_names)
    assert checked, "Engine must define optimizer_step so CP gradient sync order can be validated."


def _assert_optimizer_step_function_order(
    path: Path,
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    optimizer_step_call_names: tuple[str, ...],
) -> None:
    calls = call_events(function)
    sync_positions = _positions(calls, ("sync_cp_grads",))
    assert sync_positions, f"{path}: optimizer_step must call sync_cp_grads(...)."
    unscale_positions = _positions(calls, ("unscale", "unscale_"))
    rescale_positions = _positions(calls, ("rescale_grads",))
    clip_positions = _positions(calls, ("clip_grad", "clip_grad_norm", "clip_grad_norm_"))
    step_positions = _positions(calls, optimizer_step_call_names)
    assert unscale_positions, f"{path}: optimizer_step must unscale gradients before CP sync."
    assert rescale_positions, f"{path}: optimizer_step must apply token/global gradient rescaling."
    assert clip_positions, f"{path}: optimizer_step must clip gradients after CP sync."
    assert step_positions, f"{path}: optimizer_step must execute the configured optimizer update call."

    assert max(unscale_positions) < min(rescale_positions), (
        f"{path}: every AMP unscale call must precede token/global gradient rescaling."
    )
    assert max(rescale_positions) < min(sync_positions), (
        f"{path}: every token/global gradient rescale call must precede sync_cp_grads."
    )
    assert max(sync_positions) < min(clip_positions), (
        f"{path}: every sync_cp_grads call must precede gradient clipping."
    )
    assert max(clip_positions) < min(step_positions), (
        f"{path}: required optimizer order is unscale, rescale, sync_cp_grads, clip, optimizer step."
    )


def _positions(
    calls: list[tuple[tuple[int, int], str]],
    names: tuple[str, ...],
) -> list[tuple[int, int]]:
    return [
        position
        for position, call in calls
        if any(call == name or call.endswith(f".{name}") for name in names)
    ]


apply_recipe_config(globals())
