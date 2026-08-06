"""Lightweight logging wrapper for messages and aggregated metrics."""

from collections.abc import Mapping
from enum import IntEnum

from mvp_engine.observability.backend.backend import Backend, LogMetricValue


class LogLevel(IntEnum):
    """Severity order for logger message filtering."""

    DEBUG = 10
    INFO = 20
    WARNING = 30
    ERROR = 40


LOG_LEVEL_ALIASES = {
    "debug": LogLevel.DEBUG,
    "info": LogLevel.INFO,
    "warn": LogLevel.WARNING,
    "warning": LogLevel.WARNING,
    "error": LogLevel.ERROR,
}


def parse_log_level(level: str) -> LogLevel:
    """Convert a string log level to ``LogLevel``."""
    normalized_level = level.strip().lower()
    if normalized_level not in LOG_LEVEL_ALIASES:
        raise ValueError(f"Invalid log level '{level}'. Supported levels: {', '.join(LOG_LEVEL_ALIASES.keys())}.")
    return LOG_LEVEL_ALIASES[normalized_level]


class Logger:
    """Forward messages and pre-aggregated metrics to logging backends.

    Args:
        backends: List of `Backend` instances that receive logs/metrics.
        interval: Number of steps between metric writes.
    """

    def __init__(
        self,
        backends: list[Backend],
        interval: int = 20,
        level: LogLevel = LogLevel.INFO,
    ) -> None:
        if interval < 1:
            raise ValueError("Logging interval must be greater than zero.")
        self.interval = interval
        self.step: int = 0
        self.total_steps: int | None = None
        self.backends: list[Backend] = backends
        self.level: LogLevel = level

    def log_config(self, config: dict) -> None:
        """Forward configuration dict to all backends.

        Args:
            config: Configuration mapping (usually from OmegaConf).
        """
        for backend in self.backends:
            backend.log_config(config)

    def should_log(self, step: int) -> bool:
        """Return whether metrics should be written for ``step``."""
        return step % self.interval == 0

    def log_metrics(
        self,
        metrics: Mapping[str, LogMetricValue],
        step: int,
        epoch: int | None = None,
        total_steps: int | None = None,
        *,
        force: bool = False,
    ) -> None:
        """Forward pre-aggregated metric values at the configured interval.

        Args:
            metrics: Mapping of metric names to aggregated values.
            step: Current training step.
            epoch: Optional epoch index.
            total_steps: Optional total number of training steps for progress display.
            force: Write metrics even when ``step`` is outside the logging interval.
        """
        self.step = step
        effective_total_steps = total_steps if total_steps is not None else self.total_steps
        self.total_steps = effective_total_steps

        if not metrics or (not force and not self.should_log(step)):
            return

        for backend in self.backends:
            backend.log_metrics(metrics, step, epoch, effective_total_steps)

    def destroy(self) -> None:
        """Call `destroy()` on all registered backends and clear the global instance."""
        for backend in self.backends:
            backend.destroy()

        # Avoid leaving a destroyed logger registered as the global instance.
        from mvp_engine import observability

        if observability.logger._instance is self:
            observability.logger._instance = None

    def debug(self, message: str) -> None:
        """Log a debug message via backends."""
        if self.level > LogLevel.DEBUG:
            return
        for backend in self.backends:
            backend.debug(message)

    def info(self, message: str) -> None:
        """Log an informational message via backends."""
        if self.level > LogLevel.INFO:
            return
        for backend in self.backends:
            backend.info(message)

    def warning(self, message: str) -> None:
        """Log a warning message via backends."""
        if self.level > LogLevel.WARNING:
            return
        for backend in self.backends:
            backend.warning(message)

    def error(self, message: str) -> None:
        """Log an error message via backends."""
        if self.level > LogLevel.ERROR:
            return
        for backend in self.backends:
            backend.error(message)
