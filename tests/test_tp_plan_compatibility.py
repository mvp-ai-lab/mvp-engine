from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch.nn as nn

from mvp_engine.distributed.core.plan import _validate_cp_tp_composition
from mvp_engine.distributed.core.rules import ModuleRuleSpec
from mvp_engine.distributed.cp.plan import CPAction
from mvp_engine.distributed.grad.plan import ParameterGradSumAction
from mvp_engine.distributed.tp.plan import TPAction, TPArgs, TPPlacement, TPPlan, TPPlanSpec


def test_new_tp_fields_preserve_existing_positional_parameters() -> None:
    assert tuple(field.name for field in fields(TPAction)) == ("placements", "postprocess", "sequence_dim")
    assert tuple(field.name for field in fields(TPPlanSpec)) == ("rules", "parameter_grad_sums", "prepare_rules")
    assert tuple(field.name for field in fields(TPPlan)) == (
        "parallel_args",
        "rules",
        "additional_args",
        "parameter_grad_sums",
        "prepare_rules",
    )

    def postprocess(_module: nn.Module, _mesh: object) -> None:
        pass

    action = TPAction((TPPlacement("norm", "sequence"),), postprocess)
    grad_rule = ModuleRuleSpec("grad", "layer", ParameterGradSumAction(("weight",)))
    spec = TPPlanSpec((), (grad_rule,))
    plan = TPPlan(TPArgs(), (SimpleNamespace(action=action),), {"legacy": True}, ())

    assert action.postprocess is postprocess
    assert spec.parameter_grad_sums == (grad_rule,)
    assert plan.additional_args == {"legacy": True}


def _composition_plans(qkv_layout: str, sequence_dim: int) -> tuple[SimpleNamespace, SimpleNamespace]:
    module = nn.Module()
    context_selector = SimpleNamespace(modules=(module,))
    tensor_selector = SimpleNamespace(modules=(module,))
    context_plan = SimpleNamespace(rules=(SimpleNamespace(selector=context_selector, action=CPAction(qkv_layout)),))
    tensor_plan = SimpleNamespace(
        rules=(
            SimpleNamespace(
                selector=tensor_selector,
                action=TPAction((TPPlacement("norm", "sequence"),), sequence_dim=sequence_dim),
            ),
        )
    )
    return context_plan, tensor_plan


@pytest.mark.parametrize("sequence_dim", [1, -3])
def test_cp_tp_composition_accepts_bshd_sequence_dimension(sequence_dim: int) -> None:
    _validate_cp_tp_composition(*_composition_plans("BSHD", sequence_dim))


def test_cp_tp_composition_rejects_wrong_bshd_sequence_dimension() -> None:
    with pytest.raises(ValueError, match="requires TP sequence placement on dimension 1"):
        _validate_cp_tp_composition(*_composition_plans("BSHD", 2))


@pytest.mark.parametrize("sequence_dim", [5, -7])
def test_cp_tp_composition_rejects_out_of_range_sequence_dimension(sequence_dim: int) -> None:
    with pytest.raises(ValueError, match="dimension must be between -4 and 3"):
        _validate_cp_tp_composition(*_composition_plans("BSHD", sequence_dim))


def test_cp_tp_composition_ignores_unrelated_tp_sequence_dimensions() -> None:
    context_plan, tensor_plan = _composition_plans("BSHD", 5)
    tensor_plan.rules[0].selector.modules = (nn.Module(),)

    _validate_cp_tp_composition(context_plan, tensor_plan)


def test_cp_tp_composition_rejects_unsupported_bhsd_layout() -> None:
    with pytest.raises(ValueError, match="CP BHSD output cannot feed TP sequence placement"):
        _validate_cp_tp_composition(*_composition_plans("BHSD", 1))
