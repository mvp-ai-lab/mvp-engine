from __future__ import annotations

import hashlib
import importlib.util
import json
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from mvp_engine.testing.smoke import smoke_assertion


TESTS_ROOT = Path(__file__).resolve().parents[1]
WRITE_ASSERTION_ID = "cp.smoke.runtime_evidence.write"


def _load_smoke_runner():
    runner_path = TESTS_ROOT / "test_smoke.py.template"
    loader = SourceFileLoader("cp_test_smoke_template", str(runner_path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    runner = importlib.util.module_from_spec(spec)
    loader.exec_module(runner)
    return runner


def _assertion_module() -> ModuleType:
    module = ModuleType("receipt_assertions")

    @smoke_assertion(
        id="cp.smoke.test.executed",
        phase="before_train_end",
        checks="test",
        failure_means="test",
        repair="test",
    )
    def assert_before_train_end(engine) -> None:
        engine.before_calls += 1

    @smoke_assertion(
        id=WRITE_ASSERTION_ID,
        phase="after_train_end",
        checks="test",
        failure_means="test",
        repair="test",
    )
    def assert_after_train_end(engine) -> None:
        engine.after_calls += 1

    module.assert_before_train_end = assert_before_train_end
    module.assert_after_train_end = assert_after_train_end
    return module


def _later_after_train_module() -> ModuleType:
    module = ModuleType("later_after_train_assertion")

    @smoke_assertion(
        id="cp.smoke.zzz_after_runtime_evidence",
        phase="after_train_end",
        checks="test",
        failure_means="test",
        repair="test",
    )
    def assert_after_train_end(engine) -> None:
        engine.later_calls += 1

    module.assert_after_train_end = assert_after_train_end
    return module


def _failing_assertion_module() -> ModuleType:
    module = ModuleType("failing_assertion")

    @smoke_assertion(
        id="cp.smoke.test.fails",
        phase="forward_step_end",
        checks="test",
        failure_means="test",
        repair="test",
    )
    def assert_forward_step_end(engine) -> None:
        raise AssertionError("expected failure")

    module.assert_forward_step_end = assert_forward_step_end
    return module


def _write_runtime_evidence(output_dir: Path, *, rank: int = 0, world_size: int = 1) -> bytes:
    runtime_bytes = json.dumps(
        {"schema_version": 1, "status": "completed", "rank": rank, "world_size": world_size},
        sort_keys=True,
    ).encode()
    (output_dir / f"rank_{rank}.json").write_bytes(runtime_bytes)
    return runtime_bytes


def test_receipt_records_every_installed_pass_and_binds_runtime_evidence(monkeypatch, tmp_path: Path) -> None:
    runner = _load_smoke_runner()
    module = _assertion_module()
    later_module = _later_after_train_module()
    engine = SimpleNamespace(before_calls=0, after_calls=0, later_calls=0)
    runtime_bytes = _write_runtime_evidence(tmp_path)
    monkeypatch.setenv("MVP_CP_RUNTIME_EVIDENCE_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "_recipe_root", lambda: tmp_path / "recipe")

    tracker = runner._instrument_smoke_assertion_receipt([module, later_module])
    module.assert_before_train_end(engine=engine)
    module.assert_after_train_end(engine=engine)
    later_module.assert_after_train_end(engine=engine)
    runner._write_smoke_assertion_receipt(tracker, rank=0, world_size=1)

    receipt = json.loads((tmp_path / "assertion_receipt_rank_0.json").read_text())
    assert engine.before_calls == 1 and engine.after_calls == 1 and engine.later_calls == 1
    assert receipt["schema"] == "mvp.cp.smoke.assertion_receipt.v1"
    assert receipt["status"] == "completed"
    assert receipt["rank"] == 0
    assert receipt["world_size"] == 1
    assert receipt["runtime_evidence"] == {
        "file": "rank_0.json",
        "sha256": hashlib.sha256(runtime_bytes).hexdigest(),
    }
    assert receipt["assertions"] == [
        {"id": WRITE_ASSERTION_ID, "phase": "after_train_end", "outcome": "passed", "pass_count": 1},
        {
            "id": "cp.smoke.test.executed",
            "phase": "before_train_end",
            "outcome": "passed",
            "pass_count": 1,
        },
        {
            "id": "cp.smoke.zzz_after_runtime_evidence",
            "phase": "after_train_end",
            "outcome": "passed",
            "pass_count": 1,
        },
    ]


def test_receipt_fails_before_creation_when_installed_assertion_did_not_execute(
    monkeypatch,
    tmp_path: Path,
) -> None:
    runner = _load_smoke_runner()
    module = _assertion_module()
    engine = SimpleNamespace(before_calls=0, after_calls=0)
    _write_runtime_evidence(tmp_path)
    monkeypatch.setenv("MVP_CP_RUNTIME_EVIDENCE_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "_recipe_root", lambda: tmp_path / "recipe")

    tracker = runner._instrument_smoke_assertion_receipt([module])
    module.assert_after_train_end(engine=engine)
    with pytest.raises(AssertionError, match="did not execute: cp.smoke.test.executed"):
        runner._write_smoke_assertion_receipt(tracker, rank=0, world_size=1)

    assert not (tmp_path / "assertion_receipt_rank_0.json").exists()


def test_receipt_rejects_duplicate_canonical_ids() -> None:
    runner = _load_smoke_runner()
    first = _assertion_module()
    second = _assertion_module()

    with pytest.raises(AssertionError, match="must be unique"):
        runner._instrument_smoke_assertion_receipt([first, second])


def test_receipt_rejects_metadata_phase_mismatch() -> None:
    runner = _load_smoke_runner()
    module = ModuleType("phase_mismatch")

    @smoke_assertion(
        id="cp.smoke.test.phase_mismatch",
        phase="forward_step_end",
        checks="test",
        failure_means="test",
        repair="test",
    )
    def assert_after_train_end(engine) -> None:
        return None

    module.assert_after_train_end = assert_after_train_end
    with pytest.raises(AssertionError, match="does not match installed phase"):
        runner._instrument_smoke_assertion_receipt([module])


def test_receipt_rejects_injectable_callback_without_metadata() -> None:
    runner = _load_smoke_runner()
    module = ModuleType("missing_metadata")

    def assert_before_train_end(engine) -> None:
        return None

    module.assert_before_train_end = assert_before_train_end
    with pytest.raises(AssertionError, match="must have canonical smoke metadata"):
        runner._instrument_smoke_assertion_receipt([module])


@pytest.mark.parametrize("function_name", ["verify_before_train_end", "assert_not_an_engine_phase_end"])
def test_receipt_rejects_uninjectable_callback_name(function_name: str) -> None:
    runner = _load_smoke_runner()
    module = ModuleType("invalid_callback_name")

    @smoke_assertion(
        id="cp.smoke.test.invalid_callback",
        phase="before_train_end",
        checks="test",
        failure_means="test",
        repair="test",
    )
    def callback(engine) -> None:
        return None

    callback.__name__ = function_name
    setattr(module, function_name, callback)
    with pytest.raises(AssertionError, match="injectable|invalid engine phase"):
        runner._instrument_smoke_assertion_receipt([module])


def test_failed_callback_is_not_recorded_and_cannot_create_receipt(monkeypatch, tmp_path: Path) -> None:
    runner = _load_smoke_runner()
    module = _failing_assertion_module()
    engine = SimpleNamespace()
    _write_runtime_evidence(tmp_path)
    monkeypatch.setenv("MVP_CP_RUNTIME_EVIDENCE_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "_recipe_root", lambda: tmp_path / "recipe")

    tracker = runner._instrument_smoke_assertion_receipt([module])
    with pytest.raises(AssertionError, match="expected failure"):
        module.assert_forward_step_end(engine=engine)
    assert tracker["records"] == []
    with pytest.raises(AssertionError, match="did not execute: cp.smoke.test.fails"):
        runner._write_smoke_assertion_receipt(tracker, rank=0, world_size=1)
    assert not (tmp_path / "assertion_receipt_rank_0.json").exists()


def test_receipt_creation_is_exclusive(monkeypatch, tmp_path: Path) -> None:
    runner = _load_smoke_runner()
    module = _assertion_module()
    engine = SimpleNamespace(before_calls=0, after_calls=0)
    _write_runtime_evidence(tmp_path)
    receipt_path = tmp_path / "assertion_receipt_rank_0.json"
    receipt_path.write_text("pre-existing", encoding="utf-8")
    monkeypatch.setenv("MVP_CP_RUNTIME_EVIDENCE_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "_recipe_root", lambda: tmp_path / "recipe")

    tracker = runner._instrument_smoke_assertion_receipt([module])
    module.assert_before_train_end(engine=engine)
    module.assert_after_train_end(engine=engine)
    with pytest.raises(FileExistsError):
        runner._write_smoke_assertion_receipt(tracker, rank=0, world_size=1)
    assert receipt_path.read_text(encoding="utf-8") == "pre-existing"
