from __future__ import annotations

import importlib.util
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pytest
import torch


TESTS_ROOT = Path(__file__).resolve().parents[1]


def _load_hook():
    sys.path.insert(0, str(TESTS_ROOT))
    try:
        path = TESTS_ROOT / "smoke" / "hooks" / "auxiliary_hidden_layout.py"
        loader = SourceFileLoader("cp_auxiliary_hidden_layout", str(path))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def test_dense_auxiliary_layout_matches_local_sequence() -> None:
    hook = _load_hook()
    inputs = torch.zeros(2, 4, 8)
    hook.assert_auxiliary_hidden_layout(inputs, {"dense": torch.zeros(2, 4, 8)})


def test_dense_auxiliary_layout_rejects_global_sequence() -> None:
    hook = _load_hook()
    with pytest.raises(AssertionError, match="sequence length"):
        hook.assert_auxiliary_hidden_layout(torch.zeros(2, 4, 8), {"dense": torch.zeros(2, 8, 8)})


def test_sparse_auxiliary_layout_accepts_masked_ordered_rows() -> None:
    hook = _load_hook()
    hook.assert_auxiliary_hidden_layout(
        torch.zeros(1, 5, 8),
        {
            "deepstack": {
                "tensor": torch.zeros(3, 8),
                "token_mask": torch.tensor([[False, True, True, False, True]]),
                "token_ordinal_map": torch.tensor([[-1, 4, 5, -1, 9]]),
                "token_ordinals": torch.tensor([4, 5, 9]),
            }
        },
    )


@pytest.mark.parametrize(
    ("rows", "ordinals", "message"),
    [
        (2, [4, 5, 9], "row count"),
        (3, [4, 4, 9], "unique"),
        (3, [5, 4, 9], "local token order"),
        (3, [-1, 4, 9], "non-negative"),
    ],
)
def test_sparse_auxiliary_layout_rejects_invalid_mapping(rows, ordinals, message) -> None:
    hook = _load_hook()
    with pytest.raises(AssertionError, match=message):
        hook.assert_auxiliary_hidden_layout(
            torch.zeros(1, 5, 8),
            {
                "deepstack": {
                    "tensor": torch.zeros(rows, 8),
                    "token_mask": torch.tensor([[False, True, True, False, True]]),
                    "token_ordinal_map": torch.tensor([[-1, ordinals[0], ordinals[1], -1, ordinals[2]]]),
                    "token_ordinals": torch.tensor(ordinals),
                }
            },
        )


def test_sparse_auxiliary_layout_rejects_ordinals_unbound_from_mask() -> None:
    hook = _load_hook()
    with pytest.raises(AssertionError, match="actual masked local token positions"):
        hook.assert_auxiliary_hidden_layout(
            torch.zeros(1, 5, 8),
            {
                "deepstack": {
                    "tensor": torch.zeros(3, 8),
                    "token_mask": torch.tensor([[False, True, True, False, True]]),
                    "token_ordinal_map": torch.tensor([[-1, 4, 6, -1, 9]]),
                    "token_ordinals": torch.tensor([4, 5, 9]),
                }
            },
        )
