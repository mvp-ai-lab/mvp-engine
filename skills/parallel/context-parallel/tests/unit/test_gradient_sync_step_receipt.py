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


def _engine(calls: int = 0, last_end: int = 0):
    return SimpleNamespace(
        config=SimpleNamespace(parallel=SimpleNamespace(mesh=SimpleNamespace(context=2))),
        parallel_mesh=SimpleNamespace(cp=SimpleNamespace(world_size=2)),
        parallel_plan=SimpleNamespace(
            cp=SimpleNamespace(parameter_grad_sums=(object(),)),
        ),
        _cp_smoke_grad_sum_calls=calls,
        _cp_smoke_grad_sum_calls_at_last_step_end=last_end,
        _cp_smoke_grad_sum_stats=[{"buckets": 1, "tensors": 2, "bytes": 8}] if calls else [],
    )


def test_missing_window_close_reduce_is_rejected() -> None:
    hook = _load_hook()
    engine = _engine(calls=0, last_end=0)
    ctx = SimpleNamespace(is_step_end=True)
    with pytest.raises(AssertionError, match="exactly once"):
        hook.assert_optimizer_step_start(engine, ctx)


def test_window_close_reduce_then_stable_optimizer_step_passes() -> None:
    hook = _load_hook()
    engine = _engine(calls=1, last_end=0)
    ctx = SimpleNamespace(is_step_end=True)
    hook.assert_optimizer_step_start(engine, ctx)
    hook.assert_optimizer_step_end(engine, ctx)


def test_extra_reduce_during_optimizer_step_is_rejected() -> None:
    hook = _load_hook()
    engine = _engine(calls=1, last_end=0)
    ctx = SimpleNamespace(is_step_end=True)
    hook.assert_optimizer_step_start(engine, ctx)
    engine._cp_smoke_grad_sum_calls += 1
    with pytest.raises(AssertionError, match="must not re-run"):
        hook.assert_optimizer_step_end(engine, ctx)


def test_non_boundary_optimizer_step_is_rejected() -> None:
    hook = _load_hook()
    engine = _engine(calls=0)
    ctx = SimpleNamespace(is_step_end=False)
    with pytest.raises(AssertionError, match="accumulation boundary"):
        hook.assert_optimizer_step_start(engine, ctx)
