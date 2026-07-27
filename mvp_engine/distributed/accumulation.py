"""Gradient accumulation boundary: DP cadence application and CP/TP SUM."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Generator

import torch.nn as nn

from .dp.cadence import DPReductionCompletion, reduction_completion
from .grad.sum import reduce_cp_tp_parameter_grads

if TYPE_CHECKING:
    from .core.plan import ParallelPlan


@contextmanager
def grad_accumulation_scope(
    model: nn.Module,
    plan: "ParallelPlan",
    micro_step_in_window: int,
    *,
    window_size: int,
) -> Generator[None, None, None]:
    """Apply plan-owned gradient communication for one complete micro-batch.

    Must wrap forward, loss construction, and backward. On the closing micro-batch
    (``micro_step_in_window == window_size``), runs CP then TP parameter-gradient SUM
    after a successful exit.
    """
    if isinstance(micro_step_in_window, bool) or not isinstance(micro_step_in_window, int):
        raise TypeError("micro_step_in_window must be a positive integer.")
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
        raise TypeError("window_size must be a positive integer.")
    if not 1 <= micro_step_in_window <= window_size:
        raise ValueError("micro_step_in_window must satisfy 1 <= micro_step_in_window <= window_size.")

    interval = plan.dp.gradient_reduction_interval
    if isinstance(interval, int) and not 1 <= interval <= window_size:
        raise ValueError("Integer gradient_reduction_interval must satisfy 1 <= N <= window_size.")

    closes_window = micro_step_in_window == window_size
    completion = reduction_completion(
        plan.dp,
        plan.mesh,
        completed_microbatches=micro_step_in_window,
        window_closed=closes_window,
    )
    if completion.backend == "ddp":
        with _ddp_grad_sync_scope(model, completion):
            yield
    else:
        with _fsdp_grad_sync_scope(model, completion, closes_window):
            yield

    if closes_window:
        reduce_cp_tp_parameter_grads(model=model, plan=plan)


@contextmanager
def _ddp_grad_sync_scope(model: nn.Module, completion: DPReductionCompletion) -> Generator[None, None, None]:
    if completion.ddp_all_reduce or not callable(getattr(model, "no_sync", None)):
        yield
        return
    with model.no_sync():
        yield


@contextmanager
def _fsdp_grad_sync_scope(
    model: nn.Module,
    completion: DPReductionCompletion,
    closes_window: bool,
) -> Generator[None, None, None]:
    set_gradient_sync = getattr(model, "set_requires_gradient_sync", None)
    set_last_backward = getattr(model, "set_is_last_backward", None)
    if not callable(set_gradient_sync) or not callable(set_last_backward):
        raise TypeError("An FSDP reduction plan requires FSDP2 gradient-sync controls.")

    set_all_reduce = None
    if completion.backend == "hsdp":
        set_all_reduce = getattr(model, "set_requires_all_reduce", None)
        if not callable(set_all_reduce):
            raise TypeError("An HSDP reduction plan requires set_requires_all_reduce().")

    set_gradient_sync(completion.reduce_scatter)
    set_last_backward(closes_window)
    if set_all_reduce is not None:
        set_all_reduce(completion.replica_all_reduce)
    try:
        yield
    finally:
        set_gradient_sync(True)
        set_last_backward(False)
        if set_all_reduce is not None:
            set_all_reduce(True)


__all__ = ["grad_accumulation_scope"]
