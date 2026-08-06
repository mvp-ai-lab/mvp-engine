"""Model helpers for the kingllm pretrain stage."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .kingllm import (
        calculate_kingllm_batch_flops,
        calculate_model_flops,
        patch_kingllm_model_flops,
    )
    from .parallel import KingllmParallelPlanProvider

__all__ = [
    "KingllmParallelPlanProvider",
    "calculate_kingllm_batch_flops",
    "calculate_model_flops",
    "patch_kingllm_model_flops",
]


def __getattr__(name: str):
    """Lazily resolve kingllm model helper exports."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    if name == "KingllmParallelPlanProvider":
        from .parallel import KingllmParallelPlanProvider

        return KingllmParallelPlanProvider

    from . import kingllm

    return getattr(kingllm, name)
