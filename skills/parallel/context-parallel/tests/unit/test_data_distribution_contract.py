from __future__ import annotations

import ast
import importlib.util
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path

TESTS_ROOT = Path(__file__).resolve().parents[1]


def _load_contract():
    sys.path.insert(0, str(TESTS_ROOT))
    try:
        path = TESTS_ROOT / "contract" / "data_distribution.py"
        loader = SourceFileLoader("cp_data_distribution_contract", str(path))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def _method(source: str):
    tree = ast.parse(source)
    return tree.body[0].body[0]


def test_distribution_spec_reaches_dataset_and_loader() -> None:
    contract = _load_contract()
    method = _method(
        """
class Engine:
    def prepare_dataloader(self):
        distribution = self.kit.build_distribution_spec(parallel_mesh=self.parallel_mesh)
        spec = DataSpec(distribution=distribution)
        dataset = self.kit.build_dataset(spec, guard_mode="skip")
        return self.kit.build_dataloader(dataset, spec)
"""
    )
    assert contract._method_routes_mesh_distribution(method, {"build_dataset"}, {"build_dataloader"})


def test_distribution_only_reaching_loader_is_rejected() -> None:
    contract = _load_contract()
    method = _method(
        """
class Engine:
    def prepare_dataloader(self):
        distribution = self.kit.build_distribution_spec(parallel_mesh=self.parallel_mesh)
        correct_spec = DataSpec(distribution=distribution)
        wrong_spec = DataSpec(distribution=None)
        dataset = self.kit.build_dataset(wrong_spec, guard_mode="skip")
        return self.kit.build_dataloader(dataset, correct_spec)
"""
    )
    assert not contract._method_routes_mesh_distribution(method, {"build_dataset"}, {"build_dataloader"})


def test_dataset_and_loader_must_share_distribution_spec() -> None:
    contract = _load_contract()
    method = _method(
        """
class Engine:
    def prepare_dataloader(self):
        distribution = self.kit.build_distribution_spec(parallel_mesh=self.parallel_mesh)
        first_spec = DataSpec(distribution=distribution)
        second_spec = DataSpec(distribution=distribution)
        dataset = self.kit.build_dataset(first_spec, guard_mode="skip")
        return self.kit.build_dataloader(dataset, second_spec)
"""
    )
    assert not contract._method_routes_mesh_distribution(method, {"build_dataset"}, {"build_dataloader"})
