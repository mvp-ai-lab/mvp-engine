"""Gradient synchronization order contract assertions."""

from __future__ import annotations

import ast
from pathlib import Path

from common import call_events
from mvp_engine.testing.contract import ContractContext, contract_assertion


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
    checked = False
    for path in engine_files:
        tree = ctx.python_ast(path)
        for function in ast.walk(tree):
            if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) and function.name == "optimizer_step":
                checked = True
                _assert_optimizer_step_function_order(path, function)
    assert checked, "Engine must define optimizer_step so CP gradient sync order can be validated."


def _assert_optimizer_step_function_order(path: Path, function: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
    calls = call_events(function)
    sync_positions = [pos for pos, name in calls if name == "sync_cp_grads"]
    assert sync_positions, f"{path}: optimizer_step must call sync_cp_grads(...)."
    sync_pos = min(sync_positions)
    unscale_positions = [pos for pos, name in calls if name in {"unscale", "unscale_"}]

    for pos, name in calls:
        if name in {"rescale_grads", "reduce_window"}:
            assert pos < sync_pos, f"{path}: token/global gradient rescale must run before sync_cp_grads(...)."
            for unscale_pos in unscale_positions:
                assert unscale_pos < pos, f"{path}: AMP unscale must run before token/global gradient rescale."
        if name in {"clip_grad", "clip_grad_norm", "clip_grad_norm_"}:
            assert sync_pos < pos, f"{path}: sync_cp_grads(...) must run before gradient clipping."
        if name in {"optimizer.step", "step"}:
            assert sync_pos < pos, f"{path}: sync_cp_grads(...) must run before optimizer.step()."
    for unscale_pos in unscale_positions:
        assert unscale_pos < sync_pos, f"{path}: AMP unscale must run before sync_cp_grads(...)."
