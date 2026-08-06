"""Recipe-local KingLLM model-family kits."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .data import (
        KingllmDataKit,
        KingllmDataSpec,
        KingllmMixedRawSourceSpec,
        KingllmRawSourceSpec,
        build_kingllm_data_spec,
        build_kingllm_eval_balance_group,
    )

__all__ = [
    "KingllmDataKit",
    "KingllmDataSpec",
    "KingllmMixedRawSourceSpec",
    "KingllmRawSourceSpec",
    "build_kingllm_data_spec",
    "build_kingllm_eval_balance_group",
]

_EXPORT_MODULES = {name: ".data" for name in __all__}


def __getattr__(name: str):
    """Lazily resolve recipe-local LLM kit exports."""
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    value = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
    globals()[name] = value
    return value
