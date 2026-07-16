"""Model-family dense field ownership contract assertions."""

from __future__ import annotations

import ast

from common import (
    CP_HELPER_NAMES,
    apply_recipe_config,
    attach_parents,
    cp_sequence_spec_fields,
    has_meaningful_helper_use,
    is_model_family_field,
    loads_after,
    parse_file,
    target_names,
)

from mvp_engine.testing.contract import ContractContext, contract_assertion


@contract_assertion(
    id="cp.model_family.local_dataflow",
    checks="CP-sliced model-family fields feed model-side CP dataflow or a proven native-local forward.",
    failure_means="The recipe may slice media/model-family rows while the model still consumes global or fake CP data.",
    repair=(
        "Route local rows and CP helper outputs into the real media encoder, placeholder merge, attention, "
        "or enable tests/smoke/hooks/model_family_ownership.py for runtime native-local proof."
    ),
)
def assert_model_family_dataflow_contract(ctx: ContractContext) -> None:
    """Assert CP-sliced model-family fields are consumed by model-side CP dataflow."""
    engine_files = ctx.files(*ctx.setting("ENGINE_FILE_GLOBS", ("engine/**/*.py",)))
    model_files = ctx.files(*ctx.setting("MODEL_FILE_GLOBS", ("model/**/*.py",)))
    fields = cp_sequence_spec_fields(engine_files)
    inferred = {field for field in fields if is_model_family_field(field)}
    model_family_fields = inferred | set(ctx.setting("MODEL_FAMILY_SEQUENCE_FIELDS", ()))
    if not model_family_fields:
        return
    if bool(ctx.setting("MODEL_FAMILY_NATIVE_LOCAL_FORWARD", False)):
        return

    check_cp_helper_outputs_drive_dataflow_for_paths(model_files + engine_files)


@contract_assertion(
    id="cp.model_family.helper_outputs_used",
    checks="CP helper outputs are assigned and used in downstream model-family dataflow.",
    failure_means="The implementation may contain CP-looking helper calls that do not affect execution.",
    repair="Assign helper outputs and feed them into media, placeholder, attention, forward, or LLM inputs.",
)
def assert_cp_helper_outputs_drive_dataflow(ctx: ContractContext) -> None:
    """Assert CP helper outputs are used downstream instead of appearing as markers."""
    paths = ctx.files(*ctx.setting("MODEL_FILE_GLOBS", ("model/**/*.py",)))
    paths.extend(ctx.files(*ctx.setting("ENGINE_FILE_GLOBS", ("engine/**/*.py",))))
    check_cp_helper_outputs_drive_dataflow_for_paths(paths)


def check_cp_helper_outputs_drive_dataflow_for_paths(paths) -> None:
    """Assert CP helper outputs are used downstream for a set of source paths."""
    for path in paths:
        tree = parse_file(path)
        attach_parents(tree)
        for target_name, lineno, call_name in _assigned_cp_helpers(tree):
            loads = loads_after(tree, target_name, lineno)
            assert any(has_meaningful_helper_use(load) for load in loads), (
                f"{path}: CP helper {call_name} output {target_name!r} is assigned but not used downstream."
            )

        for node in ast.walk(tree):
            if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
                continue
            call_name = _short_call_name(node.value)
            assert call_name not in CP_HELPER_NAMES, (
                f"{path}: CP helper {call_name} is called as a marker. Assign and use its output."
            )


def _assigned_cp_helpers(tree: ast.AST) -> list[tuple[str, int, str]]:
    assignments: list[tuple[str, int, str]] = []
    for node in ast.walk(tree):
        value = None
        targets: list[ast.AST] = []
        if isinstance(node, ast.Assign):
            value = node.value
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            value = node.value
            targets = [node.target]
        if not isinstance(value, ast.Call):
            continue
        call_name = _short_call_name(value)
        if call_name not in CP_HELPER_NAMES:
            continue
        for target in targets:
            assignments.extend((name, node.lineno, call_name) for name in target_names(target))
    return assignments


def _short_call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


apply_recipe_config(globals())
