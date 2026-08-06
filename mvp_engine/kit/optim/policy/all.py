"""``all`` parameter-group policy: one group over every trainable parameter."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


def build_all_parameter_groups(model: torch.nn.Module) -> list[dict[str, Any]]:
    """Return a single group with every trainable parameter (identity-deduped)."""
    params: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        parameter_id = id(parameter)
        if parameter_id in seen:
            continue
        seen.add(parameter_id)
        params.append(parameter)
    return [{"params": params}]
