from __future__ import annotations

import importlib.util
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import SimpleNamespace

import pytest


TESTS_ROOT = Path(__file__).resolve().parents[1]


def _load_hook():
    sys.path.insert(0, str(TESTS_ROOT))
    try:
        path = TESTS_ROOT / "smoke" / "hooks" / "gradient_sync.py"
        loader = SourceFileLoader("cp_gradient_sync_step_receipt", str(path))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def _engine(calls: int = 0):
    return SimpleNamespace(
        config=SimpleNamespace(
            parallel=SimpleNamespace(backend_kwargs=SimpleNamespace(cp=SimpleNamespace(grad_sync=True)))
        ),
        parallel_mesh=SimpleNamespace(cp=SimpleNamespace(world_size=2)),
        _cp_smoke_grad_sync_calls=calls,
        _cp_smoke_grad_sync_stats=[{"buckets": 1, "tensors": 2, "bytes": 8}] if calls else [],
    )


def test_prior_sync_does_not_hide_missing_current_sync() -> None:
    hook = _load_hook()
    engine = _engine(calls=1)
    ctx = SimpleNamespace(should_sync=True, optimizer_step_completed=True)
    hook.assert_optimizer_step_start(engine, ctx)
    with pytest.raises(AssertionError, match="exactly once"):
        hook.assert_optimizer_step_end(engine, ctx)


def test_current_sync_increment_passes() -> None:
    hook = _load_hook()
    engine = _engine(calls=1)
    ctx = SimpleNamespace(should_sync=True, optimizer_step_completed=True)
    hook.assert_optimizer_step_start(engine, ctx)
    engine._cp_smoke_grad_sync_calls += 1
    engine._cp_smoke_grad_sync_stats.append({"buckets": 1, "tensors": 2, "bytes": 8})
    hook.assert_optimizer_step_end(engine, ctx)


def test_non_sync_step_rejects_unexpected_sync() -> None:
    hook = _load_hook()
    engine = _engine(calls=0)
    ctx = SimpleNamespace(should_sync=False, optimizer_step_completed=False)
    hook.assert_optimizer_step_start(engine, ctx)
    engine._cp_smoke_grad_sync_calls += 1
    with pytest.raises(AssertionError, match="should not synchronize"):
        hook.assert_optimizer_step_end(engine, ctx)
