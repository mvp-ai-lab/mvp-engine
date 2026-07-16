"""CPSequenceSpec contract assertions."""

from __future__ import annotations

import ast

from common import (
    apply_recipe_config,
    cp_sequence_spec_calls,
    cp_sequence_spec_fields,
    literal_string,
)

from mvp_engine.testing.contract import ContractContext, contract_assertion


@contract_assertion(
    id="cp.sequence_specs.required_token_fields",
    checks="Dense token fields have explicit CPSequenceSpec ownership before context slicing.",
    failure_means="Context ranks may receive inconsistent token, mask, label, packing, or position ownership.",
    repair="Build one CPSequenceSpec list for dense token fields and feed it into the real pad/slice path.",
)
def assert_sequence_specs_contract(ctx: ContractContext) -> None:
    """Assert token sequence fields have explicit CP ownership specs."""
    engine_files = ctx.files(*ctx.setting("ENGINE_FILE_GLOBS", ("engine/**/*.py",)))
    fields = cp_sequence_spec_fields(engine_files)
    assert "input_ids" in fields, "CPSequenceSpec must include input_ids."
    assert "attention_mask" in fields, "CPSequenceSpec should include attention_mask when the recipe has masks."
    assert fields & {"labels", "shift_labels"}, "CPSequenceSpec should include labels or shift_labels."


@contract_assertion(
    id="cp.sequence_specs.safe_pad_values",
    checks="CPSequenceSpec pad values are concrete scalars before padding.",
    failure_means="Padding may fail at runtime or use None-derived tokenizer/config values.",
    repair="Resolve tokenizer/config pad ids with a concrete fallback before passing pad_value to CPSequenceSpec.",
)
def assert_cp_pad_values_are_safe(ctx: ContractContext) -> None:
    """Assert `pad_value` does not directly cast nullable tokenizer/config ids."""
    engine_files = ctx.files(*ctx.setting("ENGINE_FILE_GLOBS", ("engine/**/*.py",)))
    for call in cp_sequence_spec_calls(engine_files):
        for keyword in call.keywords:
            if keyword.arg != "pad_value":
                continue
            value = keyword.value
            assert not _is_direct_int_of_nullable_pad_id(value), (
                "CPSequenceSpec pad_value uses int(...pad_token_id) directly. Resolve tokenizer/config pad ids "
                "with a concrete fallback before padding."
            )


@contract_assertion(
    id="cp.sequence_specs.model_family_fields",
    checks="Configured model-family fields have explicit CPSequenceSpec ownership.",
    failure_means="Dense media/model-family rows may be sliced without an explicit ownership contract.",
    repair="Add CPSequenceSpec entries for each configured model-family field with the correct dim and pad_scale.",
)
def assert_model_family_specs_are_explicit(ctx: ContractContext) -> None:
    """Assert selected model-family fields appear in CP specs when the recipe slices them."""
    model_family_fields = tuple(ctx.setting("MODEL_FAMILY_SEQUENCE_FIELDS", ()))
    if not model_family_fields:
        return
    engine_files = ctx.files(*ctx.setting("ENGINE_FILE_GLOBS", ("engine/**/*.py",)))
    fields = cp_sequence_spec_fields(engine_files)
    missing = sorted(set(model_family_fields) - fields)
    assert not missing, f"Model-family fields need explicit CPSequenceSpec ownership: {missing}."


def _is_direct_int_of_nullable_pad_id(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if not isinstance(node.func, ast.Name) or node.func.id != "int" or len(node.args) != 1:
        return False
    arg = node.args[0]
    if isinstance(arg, (ast.BoolOp, ast.IfExp, ast.Constant)):
        return False
    source = ast.unparse(arg)
    return "pad_token_id" in source and literal_string(arg) is None


apply_recipe_config(globals())
