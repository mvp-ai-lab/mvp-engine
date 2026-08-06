"""Packed-attention helpers for the Qwen3-VL recipe."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .prepare import prepare_packed_model_inputs

__all__ = [
    "prepare_packed_model_inputs",
]


def __getattr__(name: str):
    """Lazily resolve Qwen3-VL packing helper exports."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from . import prepare

    return getattr(prepare, name)
