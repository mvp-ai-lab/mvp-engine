"""Resolve global / micro batch size and gradient accumulation steps.

``global_batch_size = data_parallel_world_size * micro_batch_size * gradient_accumulation_steps``

Only the data-parallel world size multiplies batch size (replicate/shard). Tensor and
context parallel dimensions must not be included.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BatchingResolution:
    """Resolved batching fields after exact inference or validation."""

    micro_batch_size: int
    gradient_accumulation_steps: int
    global_batch_size: int
    data_parallel_world_size: int


def resolve_batching(
    *,
    data_parallel_world_size: int,
    micro_batch_size: int,
    gradient_accumulation_steps: int,
    global_batch_size: int | None,
) -> BatchingResolution:
    """Infer or validate batching fields against the data-parallel world size.

    Args:
        data_parallel_world_size: ``parallel_mesh.dp.world_size`` (not global world size).
        micro_batch_size: Per-rank micro batch size, or ``-1`` to infer from global batch.
        gradient_accumulation_steps: Accumulation window size, or ``-1`` to infer.
        global_batch_size: Target global batch size, or ``None`` to skip inference/check.

    Returns:
        Fully positive resolved batching triple plus the DP size used.

    Raises:
        ValueError: On invalid inputs, non-exact inference, or GBS mismatch.
    """
    dp = int(data_parallel_world_size)
    micro = int(micro_batch_size)
    accum = int(gradient_accumulation_steps)
    target = None if global_batch_size is None else int(global_batch_size)

    if dp < 1:
        raise ValueError("`data_parallel_world_size` must be >= 1.")
    if micro == 0 or micro < -1:
        raise ValueError("`data.batch_size` must be positive or exactly -1.")
    if accum == 0 or accum < -1:
        raise ValueError("`optim.gradient_accumulation_steps` must be positive or exactly -1.")
    if target is not None and target < 1:
        raise ValueError("`optim.global_batch_size` must be >= 1 when set.")

    if target is None:
        if accum == -1:
            raise ValueError("`optim.gradient_accumulation_steps=-1` requires `optim.global_batch_size`.")
        if micro == -1:
            raise ValueError("`data.batch_size=-1` requires `optim.global_batch_size`.")
        return BatchingResolution(
            micro_batch_size=micro,
            gradient_accumulation_steps=accum,
            global_batch_size=dp * micro * accum,
            data_parallel_world_size=dp,
        )

    if micro == -1 and accum == -1:
        raise ValueError(
            "`optim.global_batch_size` cannot infer both `data.batch_size` and "
            "`optim.gradient_accumulation_steps` at the same time."
        )

    if micro == -1:
        divisor = dp * accum
        if divisor <= 0 or target % divisor != 0:
            raise ValueError(
                "`data.batch_size` cannot be inferred exactly: "
                "`optim.global_batch_size` must be divisible by "
                "`data_parallel_world_size * optim.gradient_accumulation_steps`."
            )
        micro = target // divisor
    elif accum == -1:
        divisor = dp * micro
        if divisor <= 0 or target % divisor != 0:
            raise ValueError(
                "`optim.gradient_accumulation_steps` cannot be inferred exactly: "
                "`optim.global_batch_size` must be divisible by "
                "`data_parallel_world_size * data.batch_size`."
            )
        accum = target // divisor

    effective = dp * micro * accum
    if effective != target:
        raise ValueError(
            "`optim.global_batch_size` does not match the configured batching: "
            f"expected {effective} from "
            "`data_parallel_world_size * data.batch_size * optim.gradient_accumulation_steps`."
        )

    return BatchingResolution(
        micro_batch_size=micro,
        gradient_accumulation_steps=accum,
        global_batch_size=target,
        data_parallel_world_size=dp,
    )


def resolve_batching_config(config: object, *, data_parallel_world_size: int) -> BatchingResolution | None:
    """Resolve batching fields on a typed engine config and write them back in place.

    Expects optional ``config.data.batch_size`` and ``config.optim`` with
    ``gradient_accumulation_steps`` / optional ``global_batch_size``. No-ops when no
    micro-batch field exists unless the optimizer requests batching resolution.
    """
    data = getattr(config, "data", None)
    optim = getattr(config, "optim", None)
    if optim is None:
        return None

    global_batch_size = getattr(optim, "global_batch_size", None)
    accumulation_steps = getattr(optim, "gradient_accumulation_steps", None)
    if data is None or not hasattr(data, "batch_size"):
        if global_batch_size is not None or accumulation_steps == -1:
            raise ValueError(
                "Batching resolution requires `data.batch_size` when "
                "`optim.global_batch_size` is set or `optim.gradient_accumulation_steps=-1`."
            )
        return None

    resolved = resolve_batching(
        data_parallel_world_size=int(data_parallel_world_size),
        micro_batch_size=int(data.batch_size),
        gradient_accumulation_steps=int(optim.gradient_accumulation_steps),
        global_batch_size=global_batch_size,
    )
    data.batch_size = resolved.micro_batch_size
    optim.gradient_accumulation_steps = resolved.gradient_accumulation_steps
    if getattr(optim, "global_batch_size", None) is not None:
        optim.global_batch_size = resolved.global_batch_size
    return resolved
