from __future__ import annotations

import importlib.util
from importlib.machinery import SourceFileLoader
from pathlib import Path


TESTS_ROOT = Path(__file__).resolve().parents[1]


def _load_common():
    path = TESTS_ROOT / "common.py"
    loader = SourceFileLoader("cp_common_mask_contract", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def test_attention_mask_interface_backends_finds_register_and_mapping(tmp_path: Path) -> None:
    source = tmp_path / "mask_registration.py"
    source.write_text(
        "AttentionMaskInterface.register('ulysses_sp', keep_mask)\n"
        "AttentionMaskInterface._global_mapping['other_cp'] = other_mask\n",
        encoding="utf-8",
    )
    assert _load_common().attention_mask_interface_backends([source]) == {"ulysses_sp", "other_cp"}


def test_attention_mask_interface_backends_rejects_marker_strings(tmp_path: Path) -> None:
    source = tmp_path / "marker.py"
    source.write_text("MARKER = 'AttentionMaskInterface.register(ulysses_sp)'\n", encoding="utf-8")
    assert _load_common().attention_mask_interface_backends([source]) == set()


def test_attention_interface_backends_is_bound_to_attention_registration(tmp_path: Path) -> None:
    source = tmp_path / "attention_registration.py"
    source.write_text("AttentionInterface._global_mapping['ulysses_sp'] = attention\n", encoding="utf-8")
    common = _load_common()
    assert common.attention_interface_backends([source]) == {"ulysses_sp"}
    assert common.attention_mask_interface_backends([source]) == set()
