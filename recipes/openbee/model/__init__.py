"""Model helpers for the openbee recipe."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .parallel import OpenBeeParallelPlanProvider
    from .qwen3_vl import (
        calculate_model_flops,
        calculate_openbee_batch_flops,
        patch_qwen3vl_conv3d,
        patch_qwen3vl_model_flops,
    )

__all__ = [
    "OpenBeeParallelPlanProvider",
    "calculate_model_flops",
    "calculate_openbee_batch_flops",
    "patch_qwen3vl_conv3d",
    "patch_qwen3vl_model_flops",
]


def __getattr__(name: str):
    """Lazily resolve OpenBee model helper exports."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    if name == "OpenBeeParallelPlanProvider":
        from .parallel import OpenBeeParallelPlanProvider

        return OpenBeeParallelPlanProvider

    from . import qwen3_vl

    return getattr(qwen3_vl, name)
