"""Reusable optimizer and scheduler utilities."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from .policy import (
    build_all_parameter_groups,
    build_weight_decay_except_bias_norm_parameter_groups,
)

if TYPE_CHECKING:
    import torch

ParameterGroupPolicy = str | Callable[["torch.nn.Module"], list[dict[str, Any]]]
OptimizerFactory = str | Callable[..., "torch.optim.Optimizer"]

__all__ = [
    "OptimKit",
    "build_all_parameter_groups",
    "build_weight_decay_except_bias_norm_parameter_groups",
]


class OptimKit:
    """Group reusable optimizer and scheduler construction utilities."""

    def build_parameter_groups(
        self,
        model: torch.nn.Module,
        *,
        policy: ParameterGroupPolicy = "all",
    ) -> list[dict[str, Any]]:
        """Build optimizer parameter groups for trainable model parameters.

        Args:
            model: Module whose trainable parameters should be grouped.
            policy: Built-in policy name (``"all"`` or ``"weight_decay_except_bias_norm"``) or a
                callable ``(model) -> list[dict]`` that returns raw parameter groups.

        Returns:
            Non-empty parameter groups covering every trainable parameter exactly once.

        Raises:
            ValueError: If there are no trainable parameters, the policy is unknown, or
                the resulting groups are incomplete, overlapping, or include foreign/frozen
                parameters.
        """
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not trainable:
            raise ValueError("No trainable parameters found.")

        if callable(policy):
            groups = policy(model)
        elif policy == "all":
            groups = build_all_parameter_groups(model)
        elif policy == "weight_decay_except_bias_norm":
            groups = build_weight_decay_except_bias_norm_parameter_groups(model)
        else:
            raise ValueError(
                "Unknown parameter-group policy "
                f"{policy!r}. Expected 'all', 'weight_decay_except_bias_norm', or a callable policy."
            )

        if not isinstance(groups, list):
            raise ValueError("Parameter-group policy must return a list of dict groups.")

        groups = [group for group in groups if group.get("params")]
        self._validate_parameter_groups(model, groups)
        return groups

    def build_optimizer(
        self,
        parameter_groups: Sequence[dict[str, Any]],
        optimizer: OptimizerFactory,
        lr: float,
        weight_decay: float | None,
        **kwargs,
    ) -> torch.optim.Optimizer:
        """Build a torch optimizer from pre-built parameter groups.

        Args:
            parameter_groups: Groups produced by :meth:`build_parameter_groups`.
            optimizer: ``torch.optim`` class name or a callable factory
                ``(parameter_groups, **kwargs) -> Optimizer``.
            lr: Learning rate.
            weight_decay: Global weight decay. When ``None``, the key is omitted so
                group-level or optimizer defaults apply.
            **kwargs: Optimizer-specific keyword arguments.

        Returns:
            A configured ``torch.optim.Optimizer``.

        Raises:
            ValueError: If groups are empty or the optimizer name/factory is invalid.
        """
        import torch

        if not parameter_groups:
            raise ValueError("No parameter groups provided.")

        optim_kwargs: dict[str, Any] = {"lr": lr, **kwargs}
        if weight_decay is not None:
            optim_kwargs["weight_decay"] = weight_decay

        if isinstance(optimizer, str):
            if not hasattr(torch.optim, optimizer):
                raise ValueError(f"Optimizer '{optimizer}' not found in torch.optim.")
            optimizer_cls = getattr(torch.optim, optimizer)
            return optimizer_cls(parameter_groups, **optim_kwargs)

        if callable(optimizer):
            return optimizer(parameter_groups, **optim_kwargs)

        raise ValueError(f"Optimizer must be a torch.optim name or callable factory, got {type(optimizer)!r}.")

    def build_lr_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: str,
        **kwargs,
    ) -> torch.optim.lr_scheduler.LRScheduler:
        """Build a Transformers learning-rate scheduler for the optimizer."""
        from transformers import get_scheduler

        return get_scheduler(
            name=lr_scheduler,
            optimizer=optimizer,
            **kwargs,
        )

    def _validate_parameter_groups(
        self,
        model: torch.nn.Module,
        groups: list[dict[str, Any]],
    ) -> None:
        """Ensure groups cover trainable parameters exactly once and nothing else."""
        trainable_ids = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
        model_param_ids = {id(parameter) for parameter in model.parameters()}

        if not groups:
            raise ValueError("No trainable parameters found.")

        seen: set[int] = set()
        for group in groups:
            if "params" not in group:
                raise ValueError("Each parameter group must contain a 'params' key.")
            params = list(group["params"])
            group["params"] = params
            for parameter in params:
                parameter_id = id(parameter)
                if parameter_id in seen:
                    raise ValueError("Duplicate parameter found across optimizer parameter groups.")
                if parameter_id not in trainable_ids:
                    if parameter_id in model_param_ids:
                        raise ValueError("Parameter group contains a frozen parameter (requires_grad=False).")
                    raise ValueError("Parameter group contains a foreign parameter not owned by the model.")
                seen.add(parameter_id)

        missing = trainable_ids - seen
        if missing:
            raise ValueError(f"Parameter groups omit {len(missing)} trainable parameter(s).")
