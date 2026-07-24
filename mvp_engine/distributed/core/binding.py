"""Verified model-to-aggregate-plan binding."""

from __future__ import annotations

import uuid
import weakref

import torch.nn as nn

from .plan import ParallelPlan

_BINDING_ATTRIBUTE = "_mvp_parallel_binding_id"
_BOUND_PLANS: weakref.WeakKeyDictionary[nn.Module, ParallelPlan] = weakref.WeakKeyDictionary()


def get_bound_parallel_plan(model: nn.Module) -> ParallelPlan:
    """Return the immutable plan only when it is the model's verified binding."""
    plan = _BOUND_PLANS.get(model)
    if plan is None or not plan.binding_id or getattr(model, _BINDING_ATTRIBUTE, None) != plan.binding_id:
        raise ValueError("Model has no valid parallel plan binding.")
    plan.validate()
    return plan


def is_model_bound(model: nn.Module) -> bool:
    """Return whether ``model`` has a valid recorded parallel-plan binding."""
    plan = _BOUND_PLANS.get(model)
    return plan is not None and bool(plan.binding_id) and getattr(model, _BINDING_ATTRIBUTE, None) == plan.binding_id


def verify_model_plan_binding(model: nn.Module, plan: ParallelPlan) -> None:
    """Verify that ``model`` and ``plan`` are the returned parallelization pair."""
    if get_bound_parallel_plan(model) is not plan:
        raise ValueError("Model and ParallelPlan do not form the returned parallelization pair.")


def establish_model_plan_binding(model: nn.Module, plan: ParallelPlan) -> None:
    """Record the only valid model-to-plan pairing after application succeeds."""
    binding_id = uuid.uuid4().hex
    object.__setattr__(plan, "binding_id", binding_id)
    setattr(model, _BINDING_ATTRIBUTE, binding_id)
    _BOUND_PLANS[model] = plan
    get_bound_parallel_plan(model)


__all__ = [
    "establish_model_plan_binding",
    "get_bound_parallel_plan",
    "is_model_bound",
    "verify_model_plan_binding",
]
