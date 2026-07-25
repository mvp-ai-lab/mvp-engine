"""Gradient SUM order contract assertions."""

from __future__ import annotations

import ast
from pathlib import Path

from common import apply_recipe_config, call_events

from mvp_engine.testing.contract import ContractContext, contract_assertion

OPTIMIZER_STEP_CALL_NAMES = ("optimizer.step", "scaler.step")
SCOPE_OR_REDUCE_NAMES = ("grad_accumulation_scope", "reduce_cp_tp_parameter_grads")


@contract_assertion(
    id="cp.gradient_sync.optimizer_order",
    checks=(
        "grad_accumulation_scope / reduce_cp_tp_parameter_grads run on the train path; "
        "clip precedes optimizer step."
    ),
    failure_means="CP ranks may compute correct loss but leave replicated parameter gradients incomplete.",
    repair=(
        "Keep base Engine.train_exec_step (grad_accumulation_scope around forward/backward) and declare "
        "CPPlanSpec.parameter_grad_sums. Optional unscale/rescale belong after the closed scope and before "
        "clip/step."
    ),
)
def assert_optimizer_order_contract(ctx: ContractContext) -> None:
    """Assert plan-owned CP grad SUM wiring and optimizer ordering."""
    engine_files = ctx.files(*ctx.setting("ENGINE_FILE_GLOBS", ("engine/**/*.py",)))
    optimizer_step_call_names = tuple(ctx.setting("OPTIMIZER_STEP_CALL_NAMES", OPTIMIZER_STEP_CALL_NAMES))
    assert optimizer_step_call_names, "OPTIMIZER_STEP_CALL_NAMES must declare the real update call."
    saw_train_exec = False
    saw_optimizer = False
    for path in engine_files:
        tree = ctx.python_ast(path)
        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if function.name == "train_exec_step":
                saw_train_exec = True
                _assert_train_exec_owns_cp_sum(path, function)
            if function.name == "optimizer_step":
                saw_optimizer = True
                _assert_optimizer_step_function_order(path, function, optimizer_step_call_names)
    # Recipe may inherit Engine.train_exec_step; still require an optimizer_step surface.
    assert saw_optimizer, "Engine must define optimizer_step so clip/step order can be validated."
    if not saw_train_exec:
        # Inherited Engine.train_exec_step already wraps forward/backward in grad_accumulation_scope.
        pass


def _assert_train_exec_owns_cp_sum(
    path: Path,
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> None:
    calls = call_events(function)
    names = [name for _, name in calls]
    short = {name.rsplit(".", 1)[-1] for name in names}
    assert short & set(SCOPE_OR_REDUCE_NAMES), (
        f"{path}: train_exec_step must use grad_accumulation_scope or reduce_cp_tp_parameter_grads "
        "so CP parameter-grad SUM runs on window close."
    )


def _assert_optimizer_step_function_order(
    path: Path,
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    optimizer_step_call_names: tuple[str, ...],
) -> None:
    calls = call_events(function)
    unscale_positions = _positions(calls, ("unscale", "unscale_"))
    rescale_positions = _positions(calls, ("rescale_grads",))
    clip_positions = _positions(calls, ("clip_grad", "clip_grad_norm", "clip_grad_norm_"))
    step_positions = _positions(calls, optimizer_step_call_names)
    assert step_positions, f"{path}: optimizer_step must execute the configured optimizer update call."

    if unscale_positions and rescale_positions:
        assert max(unscale_positions) < min(rescale_positions), (
            f"{path}: every AMP unscale call must precede token/global gradient rescaling."
        )
    if rescale_positions and clip_positions:
        assert max(rescale_positions) < min(clip_positions), (
            f"{path}: token/global gradient rescale must precede gradient clipping."
        )
    if unscale_positions and clip_positions and not rescale_positions:
        assert max(unscale_positions) < min(clip_positions), (
            f"{path}: AMP unscale must precede gradient clipping."
        )
    if clip_positions:
        assert max(clip_positions) < min(step_positions), (
            f"{path}: gradient clipping must precede optimizer step "
            "(CP/TP SUM already ran in grad_accumulation_scope)."
        )


def _positions(
    calls: list[tuple[tuple[int, int], str]],
    names: tuple[str, ...],
) -> list[tuple[int, int]]:
    return [position for position, call in calls if any(call == name or call.endswith(f".{name}") for name in names)]


apply_recipe_config(globals())
