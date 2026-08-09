"""Top-level logging, metrics, and timing observability APIs."""

from __future__ import annotations

import os
import sys
from datetime import datetime
from types import ModuleType
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .backend.backend import Backend
    from .logger import Logger, LogLevel
    from .logger import parse_log_level as parse_log_level
    from .metrics import MetricHub
    from .timer import Timer

from .trace import (
    MstxMarker,
    NvtxMarker,
    PytorchProfilerMarker,
    TorchNpuProfilerMarker,
    TraceCapture,
    TraceCaptureConfig,
)

__all__ = [
    "Backend",
    "Logger",
    "LoggerProxy",
    "LogLevel",
    "MetricHub",
    "MstxMarker",
    "NvtxMarker",
    "PytorchProfilerMarker",
    "Timer",
    "TorchNpuProfilerMarker",
    "TraceCapture",
    "TraceCaptureConfig",
    "get_logger",
    "init_logger",
    "logger",
    "parse_log_level",
]


class LoggerProxy:
    """Global logger entrypoint that works before and after ``init_logger``.

    Message APIs (``debug``/``info``/``warning``/``error``) fall back to console
    output when the logger is not initialized yet. Other methods still require
    ``init_logger()`` first.
    """

    _instance: Optional["Logger"] = None

    def debug(self, message: object, *, main_only: bool = False) -> None:
        """Log a debug message, with console fallback before init."""
        self._log("debug", message, main_only=main_only)

    def info(self, message: object, *, main_only: bool = False) -> None:
        """Log an informational message, with console fallback before init."""
        self._log("info", message, main_only=main_only)

    def warning(self, message: object, *, main_only: bool = False) -> None:
        """Log a warning message, with console fallback before init."""
        self._log("warning", message, main_only=main_only)

    def error(self, message: object, *, main_only: bool = False) -> None:
        """Log an error message, with console fallback before init."""
        self._log("error", message, main_only=main_only)

    def __getattr__(self, name):
        """Forward non-message APIs to the initialized logger instance."""
        if self._instance is None:
            raise RuntimeError("Logger not initialized. Call init_logger() first.")
        return getattr(self._instance, name)

    def __bool__(self):
        """Return whether the global logger has been initialized."""
        return self._instance is not None

    def _log(self, level: str, message: object, *, main_only: bool) -> None:
        """Dispatch a message to the real logger or console fallback."""
        if main_only and int(os.getenv("RANK", "0")) != 0:
            return

        text = message if isinstance(message, str) else str(message)
        if self._instance is not None:
            getattr(self._instance, level)(text)
            return
        self._fallback_print(text, level)

    def _fallback_print(self, message: str, level: str) -> None:
        """Print to console when the global logger is not initialized."""
        from rich.console import Console

        _, LogLevel, parse_log_level = _load_logger_symbols()
        parsed_level = parse_log_level(level)
        configured_level = _parse_env_log_level()
        if parsed_level < configured_level:
            return

        level_name = "WARN" if parsed_level == LogLevel.WARNING else level.upper()
        level_color = {
            LogLevel.DEBUG: "dim",
            LogLevel.INFO: "cyan",
            LogLevel.WARNING: "yellow",
            LogLevel.ERROR: "red",
        }[parsed_level]

        console = Console(color_system="auto")
        date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        console.print(
            f"[bold]{date_str}[/bold] | [{level_color}]{level_name}[/{level_color}] | {message}",
            soft_wrap=True,
        )


_LOGGER_PROXY = LoggerProxy()
logger = _LOGGER_PROXY


class _ObservabilityPackage(ModuleType):
    """Module wrapper that keeps the exported logger proxy stable."""

    def __getattribute__(self, name: str):
        """Return the stable logger proxy for module-level logger reads."""
        if name == "logger":
            return ModuleType.__getattribute__(self, "_LOGGER_PROXY")
        return ModuleType.__getattribute__(self, name)


sys.modules[__name__].__class__ = _ObservabilityPackage


def get_logger() -> Optional["Logger"]:
    """Get the current logger instance, or None if not initialized."""
    return _LOGGER_PROXY._instance


def _load_logger_symbols():
    """Import logger implementation symbols on demand."""
    from .logger import Logger, LogLevel, parse_log_level

    globals()["logger"] = _LOGGER_PROXY
    return Logger, LogLevel, parse_log_level


def _warn_invalid_log_level(invalid_level: str) -> None:
    """Warn and fallback to info when ``LOG_LEVEL`` is invalid."""
    from rich.console import Console

    console = Console(color_system="auto")
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    console.print(
        f"[bold]{date_str}[/bold] | [yellow]WARN[/yellow] | Invalid LOG_LEVEL '{invalid_level}', fallback to 'info'.",
        soft_wrap=True,
    )


def _parse_env_log_level() -> LogLevel:
    """Parse LOG_LEVEL from env with safe fallback to ``info``."""
    _, LogLevel, parse_log_level = _load_logger_symbols()

    raw_level = os.getenv("LOG_LEVEL", "info")
    try:
        return parse_log_level(raw_level)
    except ValueError:
        _warn_invalid_log_level(raw_level)
        return LogLevel.INFO


def init_logger(
    backends: list["Backend"],
    interval: int = 20,
) -> "Logger":
    """Initialize the global logger with the given backends.

    Args:
        backends: List of logging backends to use.
        interval: Logging interval in iterations.

    Returns:
        The initialized Logger instance.
    """
    Logger, _, _ = _load_logger_symbols()

    parsed_level = _parse_env_log_level()

    if _LOGGER_PROXY._instance is not None:
        _LOGGER_PROXY._instance.destroy()

    _LOGGER_PROXY._instance = Logger(
        backends=backends,
        interval=interval,
        level=parsed_level,
    )
    globals()["logger"] = _LOGGER_PROXY
    return _LOGGER_PROXY._instance


def __getattr__(name: str):
    """Lazily resolve observability exports."""
    if name in {"Logger", "LogLevel", "parse_log_level"}:
        Logger, LogLevel, parse_log_level = _load_logger_symbols()
        exports = {
            "Logger": Logger,
            "LogLevel": LogLevel,
            "parse_log_level": parse_log_level,
        }
        return exports[name]
    if name == "Backend":
        from .backend.backend import Backend

        return Backend
    if name == "MetricHub":
        from .metrics import MetricHub

        return MetricHub
    if name == "Timer":
        from .timer import Timer

        return Timer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
