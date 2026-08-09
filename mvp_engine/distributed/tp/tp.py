"""Tensor-parallel runtime application and backend behavior."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from torch.distributed.tensor import Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    PrepareModuleInput,
    PrepareModuleInputOutput,
    PrepareModuleOutput,
    RowwiseParallel,
    SequenceParallel,
    parallelize_module,
)

from mvp_engine.observability import logger


def apply_tp_plan(model: nn.Module, tp_mesh: Any, plan: Any) -> nn.Module:
    """Apply the prevalidated TP plan without resolving selectors again.

    Runtime order is significant: shard child modules first, run metadata
    postprocessors after all parameter sharding, then install module-boundary
    input/output layout hooks.
    """
    # Step 1: Flatten bound sharding rules into concrete module applications.
    # Selectors were resolved during plan construction, so this stage performs
    # no model discovery and applies exactly the modules approved by preflight.
    sharding_applications: list[tuple[str, nn.Module, Any]] = []
    for rule in plan.rules:
        sharding_applications.extend(
            zip(rule.module_paths, rule.selector.modules, (rule.action,) * len(rule.module_paths), strict=True)
        )

    # Step 2: Apply Colwise, Rowwise, and SequenceParallel styles deepest-first.
    # Child modules must be transformed before a containing module can install
    # any action that depends on their final DTensor parameter layouts.
    postprocesses: list[tuple[nn.Module, Any]] = []
    sharding_summaries: dict[tuple[str, tuple[tuple[str, str], ...]], int] = {}
    for _path, module, action in sorted(
        sharding_applications,
        key=lambda item: item[0].count("."),
        reverse=True,
    ):
        parallelize_module(module, tp_mesh, _build_tp_action(action, plan.parallel_args.sequence_parallel))
        summary_key = (
            module.__class__.__name__,
            tuple((placement.name, placement.style) for placement in action.placements),
        )
        sharding_summaries[summary_key] = sharding_summaries.get(summary_key, 0) + 1
        if action.postprocess is not None:
            postprocesses.append((module, action.postprocess))

    # Step 3: Run recipe-owned metadata updates only after every TP placement is
    # installed. Postprocessors may inspect local head counts or sharded shapes,
    # so running them during the placement loop would expose a partial TP state.
    for module, postprocess in postprocesses:
        postprocess(module, tp_mesh)

    # Step 4: Install official PrepareModule input/output hooks last. These
    # actions redistribute activations at module boundaries but do not shard
    # parameters, so they should observe the completed TP module structure.
    prepare_applications: list[tuple[str, nn.Module, Any]] = []
    for rule in plan.prepare_rules:
        prepare_applications.extend(
            zip(rule.module_paths, rule.selector.modules, (rule.action,) * len(rule.module_paths), strict=True)
        )
    prepare_summaries: dict[tuple[str, str], int] = {}
    for _path, module, action in sorted(
        prepare_applications,
        key=lambda item: (item[0].count("."), item[0]),
        reverse=True,
    ):
        parallelize_module(module, tp_mesh, _build_prepare_action(action))
        if action.has_input and action.has_output:
            kind = "input/output"
        elif action.has_input:
            kind = "input"
        else:
            kind = "output"
        summary_key = (module.__class__.__name__, kind)
        prepare_summaries[summary_key] = prepare_summaries.get(summary_key, 0) + 1

    # Step 5: Report parameter sharding and activation-boundary preparation
    # separately. Keeping the summaries distinct makes it clear which actions
    # mutate parameters and which only install runtime layout transitions.
    logger.info("Tensor Parallel Sharding:")
    for (class_name, placements), count in sharding_summaries.items():
        placement_summary = ", ".join(f"{name}:{style}" for name, style in placements)
        logger.info(f"  - ✓ {class_name} x{count} ({placement_summary})")
    logger.info(f"  - ✓ {model.__class__.__name__} ({len(sharding_applications)} modules)")
    if prepare_summaries:
        logger.info("Tensor Parallel Prepare Boundaries:")
        for (class_name, kind), count in prepare_summaries.items():
            logger.info(f"  - ✓ {class_name} x{count} ({kind})")
        logger.info(f"  - ✓ {model.__class__.__name__} ({len(prepare_applications)} modules)")
    return model


def _build_tp_action(action: Any, sequence_parallel: bool) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for placement in action.placements:
        if placement.style == "sequence":
            result[placement.name] = SequenceParallel(sequence_dim=action.sequence_dim)
        elif placement.style == "col" and sequence_parallel:
            result[placement.name] = ColwiseParallel(input_layouts=Shard(action.sequence_dim))
        elif placement.style == "row" and sequence_parallel:
            result[placement.name] = RowwiseParallel(output_layouts=Shard(action.sequence_dim))
        elif placement.style == "col":
            result[placement.name] = ColwiseParallel()
        else:
            result[placement.name] = RowwiseParallel()
    return result


def _build_prepare_action(action: Any) -> Any:
    input_kwargs = {
        "input_layouts": action.input_layouts,
        "desired_input_layouts": action.desired_input_layouts,
        "input_kwarg_layouts": dict(action.input_kwarg_layouts) or None,
        "desired_input_kwarg_layouts": dict(action.desired_input_kwarg_layouts) or None,
    }
    if action.has_input and action.has_output:
        return PrepareModuleInputOutput(
            **input_kwargs,
            use_local_input=action.use_local_input,
            output_layouts=action.output_layouts,
            desired_output_layouts=action.desired_output_layouts,
            use_local_output=action.use_local_output,
        )
    if action.has_input:
        return PrepareModuleInput(
            **input_kwargs,
            use_local_output=action.use_local_input,
        )
    return PrepareModuleOutput(
        output_layouts=action.output_layouts,
        desired_output_layouts=action.desired_output_layouts,
        use_local_output=action.use_local_output,
    )


__all__ = ["apply_tp_plan"]
