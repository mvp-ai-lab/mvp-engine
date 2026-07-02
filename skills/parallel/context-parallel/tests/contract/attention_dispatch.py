"""Attention dispatch contract assertions."""

from __future__ import annotations

from common import cp_module_config_names
from mvp_engine.testing.contract import ContractContext, contract_assertion


@contract_assertion(
    id="cp.attention.metadata",
    checks="CP attention runtime classes are statically inspectable or backed by explicit runtime proof.",
    failure_means=(
        "Static contract checks could not prove the intended attention modules are visible to CP routing. "
        "This may be a valid dynamic patch, but it needs smoke-hook proof."
    ),
    repair=(
        "Either bind CP_MODULE_CONFIG as inspectable metadata before parallelize_model(...), or enable "
        "tests/smoke/hooks/attention_dispatch.py with recipe-local class names."
    ),
)
def assert_attention_metadata_contract(ctx: ContractContext) -> None:
    """Assert configured attention classes are present in inspectable CP metadata."""
    model_files = ctx.files(*ctx.setting("MODEL_FILE_GLOBS", ("model/**/*.py",)))
    config_names = cp_module_config_names(model_files)
    assert config_names, (
        "CP_MODULE_CONFIG is not statically inspectable in model files. If the recipe patches it dynamically, "
        "enable tests/smoke/hooks/attention_dispatch.py for runtime proof."
    )
    required_class_names = tuple(ctx.setting("CP_ATTENTION_CLASS_NAMES", ()))
    if required_class_names:
        missing = sorted(set(required_class_names) - config_names)
        assert not missing, (
            f"CP_MODULE_CONFIG does not statically expose configured attention classes: {missing}. "
            "If these classes are added dynamically, add smoke-hook runtime proof."
        )
