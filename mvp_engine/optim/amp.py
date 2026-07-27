"""Mixed-precision loss scaling."""

from __future__ import annotations

import torch


class GradientScaler:
    """Unified gradient scaler that works with fp16, bf16, and fp32.

    For fp16 on CUDA, uses torch.amp.GradScaler for loss scaling.
    For bf16 and fp32, acts as a pass-through (no scaling needed).

    Args:
        enabled: Whether mixed precision is enabled.
        dtype: The dtype for mixed precision (fp16, bf16, or fp32).
        device: The device type string (cuda, cpu, npu).
        init_scale: Initial scale factor for fp16.
        growth_factor: Factor to grow scale on successful steps.
        backoff_factor: Factor to reduce scale on overflow.
        growth_interval: Steps between scale growth attempts.
    """

    def __init__(
        self,
        enabled: bool = True,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
        init_scale: float = 65536.0,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
    ) -> None:
        self._enabled = enabled
        self._dtype = dtype
        self._device = device

        # Only use actual scaling for fp16 on CUDA
        self._use_scaler = enabled and dtype == torch.float16 and device == "cuda" and torch.cuda.is_available()

        if self._use_scaler:
            self._scaler = torch.amp.GradScaler(
                device=device,
                init_scale=init_scale,
                growth_factor=growth_factor,
                backoff_factor=backoff_factor,
                growth_interval=growth_interval,
                enabled=True,
            )
        else:
            self._scaler = None

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        """Scale loss for backward pass.

        Args:
            loss: The loss tensor to scale.

        Returns:
            Scaled loss if using fp16, otherwise unchanged loss.
        """
        if self._scaler is not None:
            return self._scaler.scale(loss)
        return loss

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        """Unscale gradients before clipping.

        Args:
            optimizer: The optimizer whose gradients to unscale.
        """
        if self._scaler is not None:
            self._scaler.unscale_(optimizer)

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        """Step optimizer with optional overflow checking.

        Args:
            optimizer: The optimizer to step.
        """
        if self._scaler is not None:
            self._scaler.step(optimizer)
        else:
            optimizer.step()

    def update(self) -> None:
        """Update scale factor after optimizer step."""
        if self._scaler is not None:
            self._scaler.update()

    def get_scale(self) -> float:
        """Return current scale factor.

        Returns:
            Current scale factor, or 1.0 if scaling is disabled.
        """
        if self._scaler is not None:
            return self._scaler.get_scale()
        return 1.0

    def state_dict(self) -> dict:
        """Return scaler state for checkpointing.

        Returns:
            State dict of the underlying scaler, or empty dict.
        """
        if self._scaler is not None:
            return self._scaler.state_dict()
        return {}

    def load_state_dict(self, state_dict: dict) -> None:
        """Load scaler state from checkpoint.

        Args:
            state_dict: State dict to load.
        """
        if self._scaler is not None and state_dict:
            self._scaler.load_state_dict(state_dict)


__all__ = ["GradientScaler"]
