from typing import Mapping, Optional

import torch

LogMetricValue = int | float | str | torch.Tensor


class Backend:
    """Abstract backend interface for logging and metrics.

    Implementations should override the public methods below. Metrics
    values may be numeric, strings, or fixed-shape tensors.
    """

    def log_config(self, config: dict) -> None:
        """Persist or print configuration dictionary.

        Args:
            config: Configuration mapping (usually from Hydra/OmegaConf).
        """
        raise NotImplementedError

    def log_metrics(
        self,
        metrics: Mapping[str, LogMetricValue],
        step: int,
        epoch: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> None:
        """Log aggregated metric values.

        Args:
            metrics: Mapping from metric name to an aggregated value.
            step: Training step associated with the metrics.
            epoch: Optional epoch number.
            total_steps: Optional total number of training steps for progress display.
        """
        raise NotImplementedError

    def destroy(self) -> None:
        """Optional cleanup when the backend is no longer needed."""

    def info(self, message: str) -> None:
        """Log an informational message (backend-specific)."""

    def debug(self, message: str) -> None:
        """Log a debug message (backend-specific)."""

    def warning(self, message: str) -> None:
        """Log a warning message (backend-specific)."""

    def error(self, message: str) -> None:
        """Log an error message (backend-specific)."""
