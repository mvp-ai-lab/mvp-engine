"""Tensor-parallel runtime application and backend behavior."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from torch.distributed.tensor import Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    SequenceParallel,
    parallelize_module,
)

from mvp_engine.observability import logger


def apply_tp_plan(model: nn.Module, tp_mesh: Any, plan: Any) -> nn.Module:
    """Apply only the already-bound TP actions from ``plan``."""
    applications: list[tuple[str, nn.Module, Any]] = []
    for rule in plan.rules:
        applications.extend(
            zip(rule.module_paths, rule.selector.modules, (rule.action,) * len(rule.module_paths), strict=True)
        )
    postprocesses: list[tuple[nn.Module, Any]] = []
    summaries: dict[tuple[str, tuple[tuple[str, str], ...]], int] = {}
    for _path, module, action in sorted(applications, key=lambda item: item[0].count("."), reverse=True):
        parallelize_module(module, tp_mesh, _build_tp_action(action, plan.parallel_args.sequence_parallel))
        summary_key = (
            module.__class__.__name__,
            tuple((placement.name, placement.style) for placement in action.placements),
        )
        summaries[summary_key] = summaries.get(summary_key, 0) + 1
        if action.postprocess is not None:
            postprocesses.append((module, action.postprocess))
    for module, postprocess in postprocesses:
        postprocess(module, tp_mesh)
    logger.info("Tensor Parallel Sharding:")
    for (class_name, placements), count in summaries.items():
        placement_summary = ", ".join(f"{name}:{style}" for name, style in placements)
        logger.info(f"  - ✓ {class_name} x{count} ({placement_summary})")
    logger.info(f"  - ✓ {model.__class__.__name__} ({len(applications)} modules)")
    return model


def _build_tp_action(action: Any, sequence_parallel: bool) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for placement in action.placements:
        if placement.style == "sequence":
            result[placement.name] = SequenceParallel(sequence_dim=1, use_local_output=True)
        elif placement.style == "col" and sequence_parallel:
            result[placement.name] = ColwiseParallel(input_layouts=Shard(1))
        elif placement.style == "row" and sequence_parallel:
            result[placement.name] = RowwiseParallel(output_layouts=Shard(1))
        elif placement.style == "col":
            result[placement.name] = ColwiseParallel()
        else:
            result[placement.name] = RowwiseParallel()
    return result


__all__ = ["apply_tp_plan"]
