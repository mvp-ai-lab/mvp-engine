from __future__ import annotations

import importlib.util
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import SimpleNamespace

import pytest


TESTS_ROOT = Path(__file__).resolve().parents[1]
PROBE_ID = "cp.parity.parity_probe"


def _load_probe():
    sys.path.insert(0, str(TESTS_ROOT))
    try:
        path = TESTS_ROOT / "parity" / "parity_probe.py"
        loader = SourceFileLoader("cp_parity_payload_consumption", str(path))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def _payload(rank: int, *, loss: float = 1.0):
    return {
        "runtime": {"rank": rank},
        "recipe": {
            "effective_tokens": 8,
            "loss": loss,
            "gradient_norm": 2.0,
            "ownership": {"rank": rank},
        },
    }


def _wrapped(rank: int, *, loss: float = 1.0):
    return {PROBE_ID: _payload(rank, loss=loss)}


def test_core_parity_consumes_every_rank() -> None:
    probe = _load_probe()
    cp_off = [_wrapped(0), _wrapped(1, loss=4.0)]
    cp_on = [_wrapped(0), _wrapped(1)]
    with pytest.raises(AssertionError, match="CP-off rank 1 loss"):
        probe._assert_core_parity(cp_off, cp_on)


def test_static_comparator_rejected_for_each_rank_payload() -> None:
    probe = _load_probe()
    cp_off = tuple(_payload(rank) for rank in range(2))
    cp_on = tuple(_payload(rank) for rank in range(2))

    def static_comparator(**kwargs):
        del kwargs
        return {"ownership": True}

    with pytest.raises(AssertionError, match="mutated cp_off rank 0"):
        probe._assert_comparator_consumes_every_semantic_payload(
            static_comparator,
            SimpleNamespace(),
            cp_off,
            cp_on,
            ("ownership",),
        )


def test_comparator_that_reads_all_payloads_rejects_mutations() -> None:
    probe = _load_probe()
    cp_off = tuple(_payload(rank) for rank in range(2))
    cp_on = tuple(_payload(rank) for rank in range(2))

    def comparator(*, ctx, cp_off, cp_on):
        del ctx
        assert [item["recipe"]["ownership"]["rank"] for item in cp_off] == [0, 1]
        assert [item["recipe"]["ownership"]["rank"] for item in cp_on] == [0, 1]
        return {"ownership": True}

    probe._assert_comparator_consumes_every_semantic_payload(
        comparator,
        SimpleNamespace(),
        cp_off,
        cp_on,
        ("ownership",),
    )
