"""Engine exports for the kingllm recipe."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .kingllm_engine import KingllmEngine

__all__ = ["KingllmEngine"]


def __getattr__(name: str):
    """Lazily resolve the kingllm pretraining engine export."""
    if name != "KingllmEngine":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from .kingllm_engine import KingllmEngine

    return KingllmEngine
