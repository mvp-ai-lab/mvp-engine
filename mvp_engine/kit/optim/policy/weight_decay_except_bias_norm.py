"""``weight_decay_except_bias_norm`` parameter-group policy."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


def build_weight_decay_except_bias_norm_parameter_groups(model: torch.nn.Module) -> list[dict[str, Any]]:
    """Apply weight decay to trainable parameters except biases and norm-like parameters.

    No-decay (wins on tied-parameter conflicts):

    - bias parameters
    - 0-d / 1-d parameters (norms, scalars)

    Embedding weights are matrices and remain in the decay group.
    """
    no_decay_ids: set[int] = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim <= 1 or name == "bias" or name.endswith(".bias"):
            no_decay_ids.add(id(parameter))

    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        parameter_id = id(parameter)
        if parameter_id in seen:
            continue
        seen.add(parameter_id)
        if parameter_id in no_decay_ids:
            no_decay_params.append(parameter)
        else:
            decay_params.append(parameter)

    return [
        {"params": decay_params},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
