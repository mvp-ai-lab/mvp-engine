"""Engine registry and lazy engine exports."""

from typing import TYPE_CHECKING

from mvp_engine.utils.registry import Registry

if TYPE_CHECKING:
    from .engine import Engine
    from .hooks import EngineStage, Hook, HookContext, HookManager, hook, on
    from .llm_engine import LLMEngine
    from .loop import EngineLoop, LoopState, MicrobatchContext

ENGINE_REGISTRY = Registry()


__all__ = [
    "Engine",
    "LLMEngine",
    "ENGINE_REGISTRY",
    "EngineLoop",
    "EngineStage",
    "Hook",
    "HookContext",
    "HookManager",
    "LoopState",
    "MicrobatchContext",
    "hook",
    "on",
]


def __getattr__(name: str):
    """Lazily resolve engine exports without importing the engine module eagerly."""
    if name == "Engine":
        from .engine import Engine

        return Engine
    if name == "LLMEngine":
        from .llm_engine import LLMEngine

        return LLMEngine
    if name in {"EngineLoop", "LoopState", "MicrobatchContext"}:
        from .loop import EngineLoop, LoopState, MicrobatchContext

        exports = {
            "EngineLoop": EngineLoop,
            "LoopState": LoopState,
            "MicrobatchContext": MicrobatchContext,
        }
        return exports[name]
    if name in {
        "EngineStage",
        "Hook",
        "HookContext",
        "HookManager",
        "hook",
        "on",
    }:
        from .hooks import EngineStage, Hook, HookContext, HookManager, hook, on

        exports = {
            "EngineStage": EngineStage,
            "Hook": Hook,
            "HookContext": HookContext,
            "HookManager": HookManager,
            "hook": hook,
            "on": on,
        }
        return exports[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
