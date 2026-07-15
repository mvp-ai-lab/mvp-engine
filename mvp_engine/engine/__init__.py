"""Engine registry and lazy engine exports."""

from typing import TYPE_CHECKING

from mvp_engine.utils.registry import Registry

if TYPE_CHECKING:
    from .engine import Engine
    from .loop import EngineLoop, LoopState, MicrobatchContext

ENGINE_REGISTRY = Registry()


__all__ = ["Engine", "ENGINE_REGISTRY", "EngineLoop", "LoopState", "MicrobatchContext"]


def __getattr__(name: str):
    """Lazily resolve engine exports without importing the engine module eagerly."""
    if name == "Engine":
        from .engine import Engine

        return Engine
    if name in {"EngineLoop", "LoopState", "MicrobatchContext"}:
        from .loop import EngineLoop, LoopState, MicrobatchContext

        exports = {
            "EngineLoop": EngineLoop,
            "LoopState": LoopState,
            "MicrobatchContext": MicrobatchContext,
        }
        return exports[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
