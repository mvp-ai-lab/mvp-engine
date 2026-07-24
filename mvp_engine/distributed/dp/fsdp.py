"""FSDP2 runtime application and backend behavior."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard

from mvp_engine.utils.log import logger

from . import _fsdp_plan as fsdp_plan


def apply_fsdp_plan(model: nn.Module, fsdp_mesh: Any, plan: Any) -> nn.Module:
    """Apply bound FSDP child/root actions and configure resulting parameter groups."""
    kwargs = dict(plan.additional_args)
    kwargs["mesh"] = fsdp_mesh
    kwargs.setdefault("reshard_after_forward", True)
    root_policy = fsdp_plan._build_policy(kwargs.get("mp_policy"), plan.reduce_dtype)
    kwargs["mp_policy"] = root_policy
    effective_reduce_dtype = root_policy.reduce_dtype
    ignored_params: set[nn.Parameter] = set()
    wrap_plan: list[tuple[str, nn.Module, dict[str, Any]]] = []
    wrapped_summaries: dict[tuple[str, bool], int] = {}
    ignored_summaries: list[tuple[str, str]] = []
    for rule in plan.rules:
        for path, module in zip(rule.module_paths, rule.selector.modules, strict=True):
            if rule.action.wrap:
                child_kwargs = dict(kwargs)
                if rule.action.precision == "full":
                    child_kwargs["mp_policy"] = MixedPrecisionPolicy(
                        param_dtype=None,
                        reduce_dtype=effective_reduce_dtype,
                        output_dtype=None,
                    )
                wrap_plan.append((path, module, child_kwargs))
                summary_key = (module.__class__.__name__, rule.action.precision == "full")
                wrapped_summaries[summary_key] = wrapped_summaries.get(summary_key, 0) + 1
            else:
                ignored_params.update(module.parameters(recurse=True))
                ignored_summaries.append((module.__class__.__name__, path))
    for path, module, child_kwargs in sorted(wrap_plan, key=lambda item: item[0].count("."), reverse=True):
        fully_shard(module, **child_kwargs)
    fully_shard(model, **kwargs, ignored_params=ignored_params)
    modules = [module for module in model.modules() if isinstance(module, FSDPModule)]
    if not modules:
        raise RuntimeError("FSDP2 did not apply FSDPModule parameter groups.")
    if plan.gradient_reduction == "sum":
        for module in modules:
            module.set_force_sum_reduction_for_comms(True)
            module.set_gradient_divide_factor(1.0)
    if plan.prefetch is not None:
        plan.prefetch.apply(model)
    logger.info("FSDP2 Sharding:")
    for (class_name, high_precision), count in wrapped_summaries.items():
        if high_precision:
            logger.info(f"  - ◎ {class_name} x{count} (high_precision)")
        else:
            logger.info(f"  - ✓ {class_name} x{count}")
    for class_name, path in ignored_summaries:
        logger.info(f"  - ✗ {class_name} ({path})")
    logger.info(f"  - ✓ {model.__class__.__name__} (entire model)")
    return model




__all__ = ["apply_fsdp_plan"]
