"""Attention dispatch contract assertions."""

from __future__ import annotations

import inspect
from pathlib import Path

import torch
from common import (
    apply_recipe_config,
    attention_interface_backends,
    attention_mask_interface_backends,
    cp_plan_attention_class_names,
)
from transformers.masking_utils import AttentionMaskInterface

from mvp_engine.distributed import cp as cp_runtime
from mvp_engine.testing.contract import ContractContext, contract_assertion


@contract_assertion(
    id="cp.attention.metadata",
    checks="CP attention runtime classes are statically inspectable or backed by explicit runtime proof.",
    failure_means=(
        "Static contract checks could not prove the intended attention modules are visible to CP routing. "
        "This may be a valid dynamic patch, but it needs smoke-hook proof."
    ),
    repair=(
        "Declare inspectable CPPlanSpec ModuleSelector(module_type=...) rules in build_cp_plan_spec, "
        "or enable tests/smoke/hooks/attention_dispatch.py with recipe-local class names."
    ),
)
def assert_attention_metadata_contract(ctx: ContractContext) -> None:
    """Assert configured attention classes are present in inspectable CP plan metadata."""
    model_files = ctx.files(*ctx.setting("MODEL_FILE_GLOBS", ("model/**/*.py",)))
    engine_files = ctx.files(*ctx.setting("ENGINE_FILE_GLOBS", ("engine/**/*.py",)))
    config_names = cp_plan_attention_class_names([*model_files, *engine_files])
    assert config_names, (
        "No inspectable CPPlanSpec ModuleSelector(module_type=...) rules found in model/engine sources. "
        "If attention binding is dynamic, enable tests/smoke/hooks/attention_dispatch.py."
    )
    required_class_names = tuple(ctx.setting("CP_ATTENTION_CLASS_NAMES", ()))
    if required_class_names:
        missing = sorted(set(required_class_names) - config_names)
        assert not missing, (
            f"CPPlanSpec selectors do not statically expose configured attention classes: {missing}. "
            "If these classes are selected dynamically, add smoke-hook runtime proof."
        )


@contract_assertion(
    id="cp.attention.mask_interface",
    checks="Dense CP attention backends register the matching Transformers attention-mask interface.",
    failure_means=(
        "Transformers may discard a local padding mask before CP attention, or different context ranks may take "
        "different collective paths."
    ),
    repair=(
        "Register the configured backend on AttentionMaskInterface as well as AttentionInterface, preserving the "
        "2D mask on every context rank. Leave CP_ATTENTION_MASK_BACKEND unset only for a proven mask-free packed path."
    ),
)
def assert_attention_mask_interface_contract(ctx: ContractContext) -> None:
    """Require a statically inspectable mask-interface registration when configured."""
    backend = ctx.setting("CP_ATTENTION_MASK_BACKEND", None)
    if backend is None:
        return
    assert isinstance(backend, str) and backend.strip(), "CP_ATTENTION_MASK_BACKEND must be a non-empty string."

    paths = ctx.files(*ctx.setting("MODEL_FILE_GLOBS", ("model/**/*.py",)))
    paths.extend(ctx.files(*ctx.setting("ENGINE_FILE_GLOBS", ("engine/**/*.py",))))
    runtime_path = inspect.getsourcefile(cp_runtime)
    if runtime_path is not None:
        paths.append(Path(runtime_path))
    attention_backends = attention_interface_backends(paths)
    assert backend in attention_backends, (
        f"Attention-mask backend {backend!r} is not the backend registered by the actual CP attention runtime: "
        f"{sorted(attention_backends)}."
    )
    mask_backends = attention_mask_interface_backends(paths)
    assert backend in mask_backends, (
        f"Attention backend {backend!r} has no inspectable AttentionMaskInterface registration. "
        "Register a mask function that keeps local 2D padding masks on every context rank."
    )
    installer = ctx.setting("CP_ATTENTION_MASK_INSTALLER", None)
    assert callable(installer), (
        "Set CP_ATTENTION_MASK_INSTALLER to the production registration function so the contract can exercise the "
        "actual registered mask backend."
    )
    source_path = inspect.getsourcefile(installer)
    assert source_path is not None and not Path(source_path).resolve().is_relative_to(
        (ctx.recipe_root / "tests").resolve()
    ), "CP_ATTENTION_MASK_INSTALLER must come from production recipe or shared runtime code, not test settings."
    installer()
    mask_function = AttentionMaskInterface._global_mapping.get(backend)
    assert callable(mask_function), f"CP_ATTENTION_MASK_INSTALLER did not register {backend!r}."
    mask_source = inspect.getsourcefile(mask_function)
    assert mask_source is not None and not Path(mask_source).resolve().is_relative_to(
        (ctx.recipe_root / "tests").resolve()
    ), "The registered attention-mask function must come from production recipe or shared runtime code."
    _assert_local_2d_masks_preserved(mask_function)


def _assert_local_2d_masks_preserved(mask_function) -> None:
    """Exercise all-one and padded local masks through the production mask function."""
    cache_position = torch.arange(4)
    for attention_mask in (
        torch.ones((1, 4), dtype=torch.long),
        torch.tensor([[1, 1, 0, 0]], dtype=torch.long),
    ):
        result = mask_function(
            batch_size=1,
            cache_position=cache_position,
            kv_length=4,
            attention_mask=attention_mask,
        )
        assert isinstance(result, torch.Tensor), (
            "The CP mask interface must not drop an all-one or padded local mask on any context rank."
        )
        assert result.shape == attention_mask.shape and torch.equal(result, attention_mask), (
            "The CP mask interface must preserve the local 2D padding mask consumed by Ulysses."
        )


apply_recipe_config(globals())
