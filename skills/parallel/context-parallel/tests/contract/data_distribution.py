"""Context-parallel data-distribution contract assertions.

Test metadata:
- id: cp.data_distribution.parallel_mesh
- layer: contract
- applies_when:
  - every context-parallel recipe with a distributed dataloader
- resources:
  gpu: false
- installs_to:
  copy to recipes/<recipe>/tests/skills/context-parallel/contract/data_distribution.py

What this checks:
- Recipe dataloader construction derives its distribution from the complete
  parallel mesh rather than treating context ranks as data-parallel ranks.

Failure means:
- Context ranks may receive different logical samples, making CP attention and
  gradients semantically invalid even when tensor shapes happen to work.

Repair direction:
- Build the data distribution with
  ``build_distribution_spec(parallel_mesh=self.parallel_mesh)`` and feed it to
  the real dataloader data spec.
"""

from __future__ import annotations

import ast

from common import apply_recipe_config

from mvp_engine.testing.contract import ContractContext, contract_assertion

DATALOADER_METHOD_NAMES = ("prepare_dataloader",)
DATALOADER_SINK_NAMES = ("build_dataloader",)
DATASET_SINK_NAMES = ("build_dataset",)


@contract_assertion(
    id="cp.data_distribution.parallel_mesh",
    checks="Dataloader distribution is derived from the complete parallel mesh.",
    failure_means="Context ranks may be sharded as independent data-parallel workers.",
    repair=(
        "Call build_distribution_spec(parallel_mesh=self.parallel_mesh) in the real dataloader path, "
        "then pass that distribution to the dataset/dataloader spec."
    ),
)
def assert_data_distribution_uses_parallel_mesh(ctx: ContractContext) -> None:
    """Require mesh-derived distribution dataflow into a real dataloader sink."""
    engine_files = ctx.files(*ctx.setting("ENGINE_FILE_GLOBS", ("engine/**/*.py",)))
    method_names = set(ctx.setting("DATALOADER_METHOD_NAMES", DATALOADER_METHOD_NAMES))
    dataloader_sink_names = set(ctx.setting("DATALOADER_SINK_NAMES", DATALOADER_SINK_NAMES))
    dataset_sink_names = set(ctx.setting("DATASET_SINK_NAMES", DATASET_SINK_NAMES))
    matches = []
    for path in engine_files:
        tree = ctx.python_ast(path)
        for owner in tree.body:
            if not isinstance(owner, ast.ClassDef):
                continue
            for method in owner.body:
                if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if method.name in method_names and _method_routes_mesh_distribution(
                    method,
                    dataset_sink_names,
                    dataloader_sink_names,
                ):
                    matches.append((path, owner.name, method.name))
    assert matches, (
        "No configured dataloader method routes build_distribution_spec(parallel_mesh=...) through a data spec "
        "into build_dataset, then routes that dataset and the same spec into build_dataloader. "
        "Use the complete ParallelMesh so sharding excludes context/tensor roles."
    )


def _method_routes_mesh_distribution(
    method: ast.FunctionDef | ast.AsyncFunctionDef,
    dataset_sink_names: set[str],
    dataloader_sink_names: set[str],
) -> bool:
    distribution_values: set[str] = set()
    data_spec_values: set[str] = set()
    dataset_specs: dict[str, set[str]] = {}
    for node in ast.walk(method):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = ast.unparse(node.targets[0])
        value = node.value
        if _is_mesh_distribution_call(value):
            distribution_values.add(target)
        elif isinstance(value, ast.Call) and _call_uses_distribution(value, distribution_values):
            data_spec_values.add(target)
        elif isinstance(value, ast.Call) and _short_call_name(value) in dataset_sink_names:
            used_specs = _call_value_names(value) & data_spec_values
            if used_specs:
                dataset_specs[target] = used_specs

    return any(
        _is_dataloader_sink(node, data_spec_values, dataset_specs, dataloader_sink_names)
        for node in ast.walk(method)
        if isinstance(node, ast.Call)
    )


def _is_mesh_distribution_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or _short_call_name(node) != "build_distribution_spec":
        return False
    keyword = next((item for item in node.keywords if item.arg == "parallel_mesh"), None)
    return keyword is not None and "parallel_mesh" in ast.unparse(keyword.value)


def _call_uses_distribution(call: ast.Call, distribution_values: set[str]) -> bool:
    for keyword in call.keywords:
        if keyword.arg != "distribution":
            continue
        if _is_mesh_distribution_call(keyword.value) or ast.unparse(keyword.value) in distribution_values:
            return True
    return False


def _is_dataloader_sink(
    node: ast.Call,
    data_spec_values: set[str],
    dataset_specs: dict[str, set[str]],
    sink_names: set[str],
) -> bool:
    if _short_call_name(node) not in sink_names:
        return False
    value_names = _call_value_names(node)
    for dataset_name, spec_names in dataset_specs.items():
        if dataset_name in value_names and value_names & spec_names:
            return True
    return False


def _call_value_names(call: ast.Call) -> set[str]:
    values = [*call.args, *(keyword.value for keyword in call.keywords)]
    return {ast.unparse(value) for value in values}


def _short_call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


apply_recipe_config(globals())
