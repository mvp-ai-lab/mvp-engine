"""Named Engine hooks and stage wrapping."""

import functools
import inspect
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, TypeVar, cast

from mvp_engine.observability import logger

if TYPE_CHECKING:
    from .engine import Engine


_HOOK_STAGE_ATTRIBUTE = "__hook_stage__"
_HOOK_EVENT_ATTRIBUTE = "__hook_events__"
_Function = TypeVar("_Function", bound=Callable[..., Any])


class EngineStage(StrEnum):
    """Built-in Engine stage names."""

    PREPARE_PARALLEL = "prepare_parallel"
    PREPARE_RUNTIME_INFO = "prepare_runtime_info"
    PREPARE_LOGGER = "prepare_logger"
    PREPARE_MODEL = "prepare_model"
    PREPARE_OPTIMIZER = "prepare_optimizer"
    PREPARE_SCHEDULER = "prepare_scheduler"
    PREPARE_DATALOADER = "prepare_dataloader"
    TRAIN = "train"
    BEFORE_TRAIN = "before_train"
    DO_TRAIN = "do_train"
    DATA_STEP = "data_step"
    TRAIN_PRE_STEP = "train_pre_step"
    TRAIN_EXEC_STEP = "train_exec_step"
    FORWARD_STEP = "forward_step"
    LOSS_STEP = "loss_step"
    BACKWARD_STEP = "backward_step"
    OPTIMIZER_STEP = "optimizer_step"
    TRAIN_POST_STEP = "train_post_step"
    AFTER_TRAIN = "after_train"
    EVALUATE = "evaluate"
    SAVE = "save"
    LOAD = "load"


@dataclass
class HookContext:
    """Mutable values for one named Hook dispatch."""

    engine: "Engine"
    name: str
    args: list[Any]
    kwargs: dict[str, Any]
    result: Any = None
    exception: BaseException | None = None


def on(event_name: str) -> Callable[[_Function], _Function]:
    """Mark a Hook method as a handler for an exact event name."""
    if not isinstance(event_name, str) or not event_name:
        raise ValueError("event_name must be a non-empty string.")

    def decorate(function: _Function) -> _Function:
        event_names = getattr(function, _HOOK_EVENT_ATTRIBUTE, ())
        if event_name not in event_names:
            setattr(function, _HOOK_EVENT_ATTRIBUTE, (event_name, *event_names))
        return function

    return decorate


class Hook:
    """Base class for Engine Hooks."""

    checkpointable = True
    requires_exit_on_enter_error = False

    def state_dict(self) -> dict[str, Any]:
        """Return rank-local persistent state."""
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore rank-local persistent state."""

    def dispose(self) -> None:
        """Release resources owned by this Hook."""


HookSelector = Hook | type[Hook]


@dataclass(frozen=True, slots=True)
class _HookSuspension:
    stages: frozenset[str]
    hooks: tuple[HookSelector, ...]
    all_handlers: bool


class HookManager:
    """Register, dispatch, and persist Hooks for one Engine."""

    def __init__(self, engine: "Engine") -> None:
        self.engine = engine
        self._handlers: dict[
            str,
            list[tuple[int, int, Hook, Callable[[HookContext], None]]],
        ] = {}
        self._hooks: list[Hook] = []
        self._suspensions: list[_HookSuspension] = []
        self._exit_on_enter_error_events: set[str] = set()
        self._disposed = False

    def register(self, hook: Hook, *, priority: int = 0) -> None:
        """Register all decorated methods from one Hook at the given priority."""
        self._ensure_active()
        if not isinstance(hook, Hook):
            raise TypeError("hook must be a Hook instance.")
        if not isinstance(priority, int):
            raise TypeError("priority must be an integer.")
        if any(registered_hook is hook for registered_hook in self._hooks):
            raise ValueError(f"{hook.__class__.__name__} is already registered.")

        handlers = self._collect_handlers(hook)
        registration_order = len(self._hooks)
        handler_lines = "\n".join(f"  - {event_name} → {method_name}" for event_name, method_name, _ in handlers)
        logger.info(
            f"✓ Hook registered: {hook.__class__.__name__} (priority={priority})\n{handler_lines}",
            main_only=True,
        )

        self._hooks.append(hook)
        for event_name, _, handler in handlers:
            registered_handlers = self._handlers.setdefault(event_name, [])
            registered_handlers.append((priority, registration_order, hook, handler))
            registered_handlers.sort(key=lambda item: (item[0], item[1]))
            if hook.requires_exit_on_enter_error and event_name.endswith(".exit"):
                self._exit_on_enter_error_events.add(event_name)

    def run(self, event_name: str, *args: Any, **kwargs: Any) -> HookContext:
        """Run Hooks by ascending priority, preserving registration order for ties."""
        context = HookContext(
            engine=self.engine,
            name=event_name,
            args=list(args),
            kwargs=dict(kwargs),
        )
        return self._run_context(context)

    def _run_context(self, context: HookContext) -> HookContext:
        self._ensure_active()
        registered_handlers = self._handlers.get(context.name, ())
        stage_name = context.name.partition(".")[0]
        for _, _, hook_instance, handler in registered_handlers:
            if self._is_suspended(stage_name, hook_instance):
                continue
            handler(context)
        return context

    @contextmanager
    def suspend(
        self,
        stages: str | EngineStage | Iterable[str | EngineStage] | None = None,
        hooks: HookSelector | Iterable[HookSelector] | None = None,
    ) -> Iterator[None]:
        """Temporarily suspend matching stages or Hooks; empty means all."""
        self._ensure_active()
        normalized_stages = self._normalize_stages(stages)
        normalized_hooks = self._normalize_hooks(hooks)
        suspension = _HookSuspension(
            stages=normalized_stages,
            hooks=normalized_hooks,
            all_handlers=not normalized_stages and not normalized_hooks,
        )
        self._suspensions.append(suspension)
        try:
            yield
        finally:
            popped = self._suspensions.pop()
            if popped is not suspension:
                raise RuntimeError("Hook suspension scopes must exit in LIFO order.")

    def state_dict(self) -> list[dict[str, Any]]:
        """Return Hook state in registration order."""
        self._ensure_active()
        return [hook.state_dict() for hook in self._hooks if hook.checkpointable]

    def load_state_dict(self, state: list[dict[str, Any]]) -> None:
        """Restore Hook state using registration order."""
        self._ensure_active()
        if not isinstance(state, list):
            raise TypeError("Hook state must be a list.")
        checkpointable_hooks = [hook for hook in self._hooks if hook.checkpointable]
        if len(state) != len(checkpointable_hooks):
            raise ValueError("Hook count does not match the checkpoint.")
        for hook, hook_state in zip(checkpointable_hooks, state, strict=True):
            hook.load_state_dict(hook_state)

    def dispose(self) -> None:
        """Dispose each Hook once in reverse first-registration order."""
        if self._disposed:
            return
        self._disposed = True

        first_exception = None
        for hook in reversed(self._hooks):
            try:
                hook.dispose()
            except BaseException as exc:  # noqa: BLE001
                if first_exception is None:
                    first_exception = exc

        if first_exception is not None:
            raise first_exception

    def _ensure_active(self) -> None:
        if self._disposed:
            raise RuntimeError("HookManager has been disposed.")

    def _is_suspended(self, stage_name: str, hook_instance: Hook) -> bool:
        for suspension in reversed(self._suspensions):
            if suspension.all_handlers or stage_name in suspension.stages:
                return True
            for selector in suspension.hooks:
                if isinstance(selector, Hook):
                    if selector is hook_instance:
                        return True
                elif isinstance(hook_instance, selector):
                    return True
        return False

    @staticmethod
    def _normalize_stages(
        stages: str | EngineStage | Iterable[str | EngineStage] | None,
    ) -> frozenset[str]:
        if stages is None:
            return frozenset()
        values = (stages,) if isinstance(stages, (str, EngineStage)) else tuple(stages)
        normalized = set()
        for stage in values:
            if isinstance(stage, EngineStage):
                normalized.add(stage.value)
            elif isinstance(stage, str) and stage:
                normalized.add(stage)
            else:
                raise TypeError("stages must contain non-empty strings or EngineStage values.")
        return frozenset(normalized)

    @staticmethod
    def _normalize_hooks(
        hooks: HookSelector | Iterable[HookSelector] | None,
    ) -> tuple[HookSelector, ...]:
        if hooks is None:
            return ()
        if isinstance(hooks, Hook) or (isinstance(hooks, type) and issubclass(hooks, Hook)):
            values = (hooks,)
        else:
            values = tuple(hooks)
        for selector in values:
            if isinstance(selector, Hook):
                continue
            if not isinstance(selector, type) or not issubclass(selector, Hook):
                raise TypeError("hooks must contain Hook instances or Hook subclasses.")
        return values

    @staticmethod
    def _collect_handlers(
        hook: Hook,
    ) -> list[tuple[str, str, Callable[[HookContext], None]]]:
        handlers = []
        event_methods = {}
        seen_methods = set()

        for cls in hook.__class__.__mro__:
            for method_name, function in cls.__dict__.items():
                if method_name in seen_methods:
                    continue
                seen_methods.add(method_name)

                event_names = getattr(function, _HOOK_EVENT_ATTRIBUTE, ())
                if isinstance(function, (staticmethod, classmethod)):
                    wrapped_event_names = getattr(function.__func__, _HOOK_EVENT_ATTRIBUTE, ())
                    event_names = tuple(dict.fromkeys((*event_names, *wrapped_event_names)))
                if not event_names:
                    continue

                handler = getattr(hook, method_name)
                if inspect.iscoroutinefunction(handler) or inspect.isasyncgenfunction(handler):
                    raise TypeError(f"{hook.__class__.__name__}.{method_name} must be synchronous.")
                if inspect.isgeneratorfunction(handler):
                    raise TypeError(f"{hook.__class__.__name__}.{method_name} must not be a generator.")
                try:
                    inspect.signature(handler).bind(object())
                except TypeError as exc:
                    raise TypeError(f"{hook.__class__.__name__}.{method_name} must accept one HookContext.") from exc

                for event_name in event_names:
                    previous_method = event_methods.get(event_name)
                    if previous_method is not None:
                        raise ValueError(
                            f"{hook.__class__.__name__} defines multiple handlers "
                            f"for {event_name!r}: {previous_method!r} and {method_name!r}."
                        )
                    event_methods[event_name] = method_name
                    handlers.append((event_name, method_name, handler))

        if not handlers:
            raise ValueError(f"{hook.__class__.__name__} does not define any @on handlers.")
        return handlers


def hook(name: str | EngineStage) -> Callable[[_Function], _Function]:
    """Decorate a synchronous Engine method with enter and exit Hook events."""
    stage_name = name.value if isinstance(name, EngineStage) else name

    def decorate(function: _Function) -> _Function:
        if getattr(function, _HOOK_STAGE_ATTRIBUTE, None) == stage_name:
            return function

        @functools.wraps(function)
        def wrapped(engine: "Engine", *args: Any, **kwargs: Any) -> Any:
            manager = engine.__dict__.get("hooks")
            enter_name = f"{stage_name}.enter"
            exit_name = f"{stage_name}.exit"
            complete_name = f"{stage_name}.complete"
            if manager is None or (
                enter_name not in manager._handlers
                and exit_name not in manager._handlers
                and complete_name not in manager._handlers
            ):
                return function(engine, *args, **kwargs)

            active_stages = engine.__dict__.setdefault("_active_engine_stages", set())
            if stage_name in active_stages:
                return function(engine, *args, **kwargs)

            active_stages.add(stage_name)
            try:
                context = HookContext(
                    engine=engine,
                    name=enter_name,
                    args=list(args),
                    kwargs=dict(kwargs),
                )

                def notify_stage_error(exc: BaseException) -> None:
                    context.exception = exc
                    error_name = f"{stage_name}.error"
                    if error_name in manager._handlers:
                        context.name = error_name
                        manager._run_context(context)

                try:
                    manager._run_context(context)
                except BaseException as exc:
                    context.exception = exc
                    if exit_name in manager._exit_on_enter_error_events:
                        context.name = exit_name
                        try:
                            manager._run_context(context)
                        except BaseException as exit_exc:
                            notify_stage_error(exit_exc)
                            raise
                    raise
                try:
                    context.result = function(engine, *context.args, **context.kwargs)
                except BaseException as exc:
                    context.exception = exc
                    context.name = exit_name
                    try:
                        manager._run_context(context)
                    except BaseException as exit_exc:
                        notify_stage_error(exit_exc)
                        raise
                    raise

                context.name = exit_name
                try:
                    manager._run_context(context)
                except BaseException as exc:
                    notify_stage_error(exc)
                    raise
                if complete_name in manager._handlers:
                    context.name = complete_name
                    try:
                        manager._run_context(context)
                    except BaseException as exc:
                        notify_stage_error(exc)
                        raise
                return context.result
            finally:
                active_stages.remove(stage_name)

        setattr(wrapped, _HOOK_STAGE_ATTRIBUTE, stage_name)
        return cast(_Function, wrapped)

    return decorate


def wrap_engine_hook_stages(cls: type["Engine"]) -> None:
    """Wrap direct synchronous overrides of inherited Engine stages."""
    for method_name, method in tuple(cls.__dict__.items()):
        if not inspect.isfunction(method):
            continue
        for base in cls.__mro__[1:]:
            inherited_method = base.__dict__.get(method_name)
            stage_name = getattr(inherited_method, _HOOK_STAGE_ATTRIBUTE, None)
            if stage_name is not None:
                setattr(cls, method_name, hook(stage_name)(method))
                break
