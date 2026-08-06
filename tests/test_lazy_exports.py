import ast
from importlib.util import resolve_name
from pathlib import Path

from mvp_engine.kit.llm.packed_attention import (
    build_packed_block_causal_mask as canonical_mask_builder,
)

ROOT = Path(__file__).parents[1]


def _assignment(tree: ast.Module, name: str) -> ast.expr | None:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return node.value
    return None


def _string_list(node: ast.expr | None, *, required: bool = False) -> list[str]:
    if node is None:
        if required:
            raise AssertionError("Expected a literal string sequence.")
        return []
    try:
        value = ast.literal_eval(node)
    except ValueError:
        if required:
            raise AssertionError("Expected a literal string sequence.") from None
        return []
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
        raise AssertionError("Expected a literal string sequence.")
    return list(value)


def _export_modules(tree: ast.Module) -> dict[str, str]:
    node = _assignment(tree, "_EXPORT_MODULES")
    if node is None:
        return {}
    if isinstance(node, ast.Dict):
        return {
            ast.literal_eval(key): ast.literal_eval(value) for key, value in zip(node.keys, node.values, strict=True)
        }
    if isinstance(node, ast.DictComp) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
        return {name: node.value.value for name in _string_list(_assignment(tree, "__all__"), required=True)}
    raise AssertionError("Unsupported _EXPORT_MODULES declaration.")


def _bound_names(tree: ast.Module) -> set[str]:
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            targets = node.targets
            names.update(target.id for target in targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.AnnAssign) and node.value is not None and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Import):
            names.update(alias.asname or alias.name.split(".", 1)[0] for alias in node.names)
    return names


def _module_file(module_name: str) -> Path | None:
    module_path = ROOT.joinpath(*module_name.split("."))
    file_path = module_path.with_suffix(".py")
    if file_path.is_file():
        return file_path
    package_path = module_path / "__init__.py"
    return package_path if package_path.is_file() else None


def _resolves_export(module_name: str, module_file: Path, export_name: str, seen: set[tuple[str, str]]) -> bool:
    key = (module_name, export_name)
    if key in seen:
        return False
    seen.add(key)

    tree = ast.parse(module_file.read_text(), filename=str(module_file))
    if export_name in _bound_names(tree):
        return True
    package_name = module_name if module_file.name == "__init__.py" else module_name.rpartition(".")[0]
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom):
            continue
        for alias in node.names:
            if (alias.asname or alias.name) != export_name:
                continue
            module_ref = "." * node.level + (node.module or "")
            target_name = resolve_name(module_ref, package_name)
            target_file = _module_file(target_name)
            return target_file is not None and _resolves_export(target_name, target_file, alias.name, seen)
    export_modules = _export_modules(tree)
    if export_name not in export_modules:
        return False

    target_name = resolve_name(export_modules[export_name], module_name)
    target_file = _module_file(target_name)
    return target_file is not None and _resolves_export(target_name, target_file, export_name, seen)


def test_lazy_export_targets_exist() -> None:
    failures = []
    init_files = sorted((ROOT / "mvp_engine").rglob("__init__.py"))
    init_files.extend(sorted((ROOT / "recipes").rglob("__init__.py")))
    for init_file in init_files:
        tree = ast.parse(init_file.read_text(), filename=str(init_file))
        package_name = ".".join(init_file.parent.relative_to(ROOT).parts)
        for export_name, module_ref in _export_modules(tree).items():
            target_name = resolve_name(module_ref, package_name)
            target_file = _module_file(target_name)
            if target_file is None:
                failures.append(f"{init_file.relative_to(ROOT)}: {export_name} -> missing {target_name}")
                continue
            if not _resolves_export(target_name, target_file, export_name, set()):
                failures.append(f"{init_file.relative_to(ROOT)}: {export_name} not declared by {target_name}")

    assert not failures, "\n".join(failures)


def test_data_kits_export_shared_packed_mask_builder() -> None:
    from mvp_engine.kit import build_packed_block_causal_mask as kit_mask_builder
    from mvp_engine.kit.llm import (
        build_packed_block_causal_mask as llm_kit_mask_builder,
    )
    from mvp_engine.kit.llm.data import (
        build_packed_block_causal_mask as llm_mask_builder,
    )
    from mvp_engine.kit.mllm.data import (
        build_packed_block_causal_mask as mllm_mask_builder,
    )

    assert kit_mask_builder is canonical_mask_builder
    assert llm_kit_mask_builder is canonical_mask_builder
    assert llm_mask_builder is canonical_mask_builder
    assert mllm_mask_builder is canonical_mask_builder
