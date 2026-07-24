"""DDP runtime application and backend behavior."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn


def apply_ddp_plan(model: nn.Module, ddp_mesh: Any, ddp_group: Any, ddp_world_size: int, plan: Any) -> nn.Module:
    """Apply DDP and its runtime-owned reduction hook."""
    if ddp_world_size == 1:
        return model
    from torch.nn.parallel import DistributedDataParallel

    kwargs = dict(plan.additional_args)
    kwargs["device_mesh"] = ddp_mesh
    if plan.gradient_reduction == "mean":
        from torch.nn.parallel.distributed import _MixedPrecision
        kwargs["mixed_precision"] = _MixedPrecision(reduce_dtype=plan.reduce_dtype)
    wrapped = DistributedDataParallel(model, **kwargs)
    if plan.gradient_reduction == "sum":
        register_ddp_sum_hook(wrapped, ddp_group, plan.reduce_dtype)
    return wrapped


def register_ddp_sum_hook(model: nn.Module, group: Any, reduce_dtype: torch.dtype = torch.float32) -> None:
    """Register the sole framework-owned asynchronous DDP SUM hook."""

    def hook(_state: object, bucket: Any) -> torch.futures.Future[torch.Tensor]:
        buffer = bucket.buffer()
        reduced = buffer.to(dtype=reduce_dtype)
        work = dist.all_reduce(reduced, op=dist.ReduceOp.SUM, group=group, async_op=True)

        def complete(future: torch.futures.Future[Any]) -> torch.Tensor:
            future.value()
            return reduced.to(dtype=buffer.dtype)

        return work.get_future().then(complete)
    model.register_comm_hook(state=None, hook=hook)




__all__ = ["apply_ddp_plan", "register_ddp_sum_hook"]
