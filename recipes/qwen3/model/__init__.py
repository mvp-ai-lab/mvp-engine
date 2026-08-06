"""Model helpers for the Qwen3 pretrain stage."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .parallel import Qwen3ParallelPlanProvider
    from .qwen3 import (
        calculate_model_flops,
        calculate_qwen3_batch_flops,
        patch_qwen3_model_flops,
    )

__all__ = [
    "Qwen3ParallelPlanProvider",
    "calculate_model_flops",
    "calculate_qwen3_batch_flops",
    "patch_qwen3_model_flops",
]


def __getattr__(name: str):
    """Lazily resolve Qwen3 model helper exports."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    if name == "Qwen3ParallelPlanProvider":
        from .parallel import Qwen3ParallelPlanProvider

        return Qwen3ParallelPlanProvider

    from . import qwen3

    return getattr(qwen3, name)
