"""Shared data-parallel communication dtype validation."""

from __future__ import annotations

import warnings

import torch


SUPPORTED_REDUCE_DTYPES = frozenset({torch.float16, torch.bfloat16, torch.float32, torch.float64})


def resolve_reduce_dtype(
    value: torch.dtype | str | None,
    *,
    allow_none: bool = True,
    invalid_message: str = "Unsupported data-parallel gradient communication dtype",
    warning_message: str = "Non-FP32 data-parallel communication dtype",
) -> torch.dtype:
    """Resolve and validate a data-parallel gradient communication dtype."""
    if value is None and allow_none:
        return torch.float32
    if isinstance(value, str):
        value = getattr(torch, value.removeprefix("torch."), None)
    if not isinstance(value, torch.dtype) or value not in SUPPORTED_REDUCE_DTYPES:
        raise ValueError(f"{invalid_message} {value!r}.")
    if value is not torch.float32:
        warnings.warn(
            f"{warning_message} {value} is experimental; backend support is required.",
            RuntimeWarning,
            stacklevel=3,
        )
    return value


__all__ = ["SUPPORTED_REDUCE_DTYPES", "resolve_reduce_dtype"]
