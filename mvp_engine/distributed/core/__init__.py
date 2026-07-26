"""Shared mesh, rule, aggregate-plan, builder, and binding contracts."""

from .binding import (
    establish_model_plan_binding,
    get_bound_parallel_plan,
    is_model_bound,
    verify_model_plan_binding,
)
from .builder import build_parallel_plan
from .mesh import MeshRole, ParallelMesh
from .plan import ParallelPlan
from .provider import ParallelPlanProvider
from .rules import (
    BoundModuleSelector,
    ModuleRule,
    ModuleRuleSpec,
    ModuleSelector,
    bind_module_rules,
    freeze_additional_args,
    validate_bound_rules,
)

__all__ = [
    "BoundModuleSelector",
    "MeshRole",
    "ModuleRule",
    "ModuleRuleSpec",
    "ModuleSelector",
    "ParallelMesh",
    "ParallelPlan",
    "ParallelPlanProvider",
    "bind_module_rules",
    "build_parallel_plan",
    "establish_model_plan_binding",
    "freeze_additional_args",
    "get_bound_parallel_plan",
    "is_model_bound",
    "validate_bound_rules",
    "verify_model_plan_binding",
]
