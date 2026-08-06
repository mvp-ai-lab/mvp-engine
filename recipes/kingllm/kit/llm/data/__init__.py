"""Recipe-local KingLLM data-kit components."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .attribution import (
        MIXED_SOURCE_NAME_KEY,
        TOKEN_SOURCE_ID_KEY,
        KingllmSourceIdAssembler,
        build_source_name_to_id,
    )
    from .balance import build_kingllm_eval_balance_group
    from .builder import build_kingllm_data_spec
    from .collator import KingllmBatchCollator
    from .data import KingllmDataKit
    from .packing import KingllmPack, KingllmSequentialPackingAssembler
    from .spec import (
        KingllmDataSpec,
        KingllmLoaderSpec,
        KingllmMixedRawSourceSpec,
        KingllmRawSourceSpec,
    )

__all__ = [
    "MIXED_SOURCE_NAME_KEY",
    "TOKEN_SOURCE_ID_KEY",
    "KingllmBatchCollator",
    "KingllmDataKit",
    "KingllmDataSpec",
    "KingllmLoaderSpec",
    "KingllmMixedRawSourceSpec",
    "KingllmPack",
    "KingllmRawSourceSpec",
    "KingllmSequentialPackingAssembler",
    "KingllmSourceIdAssembler",
    "build_kingllm_data_spec",
    "build_kingllm_eval_balance_group",
    "build_source_name_to_id",
]

_EXPORT_MODULES = {
    "MIXED_SOURCE_NAME_KEY": ".attribution",
    "TOKEN_SOURCE_ID_KEY": ".attribution",
    "KingllmBatchCollator": ".collator",
    "KingllmDataKit": ".data",
    "KingllmDataSpec": ".spec",
    "KingllmLoaderSpec": ".spec",
    "KingllmMixedRawSourceSpec": ".spec",
    "KingllmPack": ".packing",
    "KingllmRawSourceSpec": ".spec",
    "KingllmSequentialPackingAssembler": ".packing",
    "KingllmSourceIdAssembler": ".attribution",
    "build_kingllm_eval_balance_group": ".balance",
    "build_kingllm_data_spec": ".builder",
    "build_source_name_to_id": ".attribution",
}


def __getattr__(name: str):
    """Lazily resolve recipe-local data-kit exports."""
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
    globals()[name] = value
    return value
