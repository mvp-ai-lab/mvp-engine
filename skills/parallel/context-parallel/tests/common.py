"""Shared helpers for context-parallel catalog tests.

Test metadata:
- id: cp.common.helpers
- layer: support
- applies_when: imported by selected CP catalog tests
- resources: none

These helpers are intentionally small. Catalog tests should keep their
invariant, activation rules, and repair guidance in their own docstrings.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Iterable


TOKEN_SEQUENCE_FIELDS = {
    "input_ids",
    "attention_mask",
    "labels",
    "shift_labels",
    "pack_segment_ids",
    "position_ids",
}

MODEL_FAMILY_FIELD_MARKERS = ("pixel", "image", "video", "audio", "vision", "visual", "media", "retrieval")
CP_HELPER_NAMES = {
    "gather_sequence",
    "gather_seq_scatter_hidden",
    "scatter_seq_gather_hidden",
    "local_visual_patch_indices",
}
DOWNSTREAM_CALL_MARKERS = (
    "attention",
    "append",
    "embed",
    "extend",
    "forward",
    "language",
    "media",
    "merge",
    "model",
    "placeholder",
    "select",
    "vision",
    "visual",
)


def files(root: Path, patterns: Iterable[str]) -> list[Path]:
    matched: list[Path] = []
    for pattern in patterns:
        matched.extend(path for path in root.glob(pattern) if path.is_file())
    return sorted(set(matched))


def source_for(paths: Iterable[Path]) -> str:
    return "\n".join(path.read_text(encoding="utf-8") for path in paths)


def parse_file(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def call_name(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        prefix = call_name(func.value)
        return f"{prefix}.{func.attr}" if prefix else func.attr
    return ""


def literal_string(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    try:
        value = ast.literal_eval(node)
    except (ValueError, SyntaxError):
        return None
    return value if isinstance(value, str) else None


def attach_parents(tree: ast.AST) -> None:
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            child._parent = parent


def cp_sequence_spec_fields(paths: Iterable[Path]) -> set[str]:
    fields: set[str] = set()
    for path in paths:
        for node in ast.walk(parse_file(path)):
            if not isinstance(node, ast.Call) or call_name(node.func).rsplit(".", 1)[-1] != "CPSequenceSpec":
                continue
            value = node.args[0] if node.args else None
            for keyword in node.keywords:
                if keyword.arg in {"key", "field"}:
                    value = keyword.value
                    break
            field = literal_string(value)
            if field is not None:
                fields.add(field)
    return fields


def cp_sequence_spec_calls(paths: Iterable[Path]) -> list[ast.Call]:
    calls: list[ast.Call] = []
    for path in paths:
        for node in ast.walk(parse_file(path)):
            if isinstance(node, ast.Call) and call_name(node.func).rsplit(".", 1)[-1] == "CPSequenceSpec":
                calls.append(node)
    return calls


def cp_module_config_names(paths: Iterable[Path]) -> set[str]:
    names: set[str] = set()
    for path in paths:
        tree = parse_file(path)
        dict_assignments = _dict_assignments(tree)
        for node in ast.walk(tree):
            value = _cp_module_config_value(node, dict_assignments)
            if isinstance(value, ast.Dict):
                for key in value.keys:
                    literal = literal_string(key)
                    if literal is not None:
                        names.add(literal)
            names.update(_cp_module_update_names(node))
    return names


def interface_backends(paths: Iterable[Path], interface_name: str) -> set[str]:
    """Return literal backends registered on a Transformers interface class."""
    backends: set[str] = set()
    register_name = f"{interface_name}.register"
    mapping_name = f"{interface_name}._global_mapping"
    for path in paths:
        for node in ast.walk(parse_file(path)):
            if isinstance(node, ast.Call) and call_name(node.func).endswith(register_name):
                backend = literal_string(node.args[0] if node.args else None)
                if backend is not None:
                    backends.add(backend)
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if not isinstance(target, ast.Subscript):
                    continue
                if not call_name(target.value).endswith(mapping_name):
                    continue
                backend = literal_string(target.slice)
                if backend is not None:
                    backends.add(backend)
    return backends


def attention_mask_interface_backends(paths: Iterable[Path]) -> set[str]:
    """Return literal backends registered on Transformers AttentionMaskInterface."""
    return interface_backends(paths, "AttentionMaskInterface")


def attention_interface_backends(paths: Iterable[Path]) -> set[str]:
    """Return literal backends registered on Transformers AttentionInterface."""
    return interface_backends(paths, "AttentionInterface")


def source_uses_name_like(paths: Iterable[Path], markers: Iterable[str]) -> bool:
    lowered_markers = tuple(marker.lower() for marker in markers)
    for path in paths:
        lowered_source = path.read_text(encoding="utf-8").lower()
        if any(marker in lowered_source for marker in lowered_markers):
            return True
    return False


def files_call_function(paths: Iterable[Path], function_name: str) -> bool:
    for path in paths:
        for node in ast.walk(parse_file(path)):
            if isinstance(node, ast.Call) and call_name(node.func).rsplit(".", 1)[-1] == function_name:
                return True
    return False


def call_events(function: ast.AST) -> list[tuple[tuple[int, int], str]]:
    """Return source positions and qualified names for calls in one function."""
    events: list[tuple[tuple[int, int], str]] = []
    for child in ast.walk(function):
        if not isinstance(child, ast.Call):
            continue
        name = call_name(child.func)
        events.append(((getattr(child, "lineno", 0), getattr(child, "col_offset", 0)), name))
    return sorted(events)


def is_model_family_field(field: str) -> bool:
    lower = field.lower()
    return any(marker in lower for marker in MODEL_FAMILY_FIELD_MARKERS) and field not in TOKEN_SEQUENCE_FIELDS


def target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for element in target.elts:
            names.extend(target_names(element))
        return names
    return []


def loads_after(tree: ast.AST, name: str, lineno: int) -> list[ast.Name]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id == name and node.lineno > lineno
    ]


def has_meaningful_helper_use(load: ast.Name) -> bool:
    parent = getattr(load, "_parent", None)
    while parent is not None:
        if isinstance(parent, (ast.Assert, ast.Compare, ast.Expr)):
            return False
        if isinstance(parent, ast.Call):
            called = call_name(parent.func).rsplit(".", 1)[-1].lower()
            return any(marker in called for marker in DOWNSTREAM_CALL_MARKERS)
        if isinstance(parent, ast.Subscript):
            parent = getattr(parent, "_parent", None)
            continue
        if isinstance(parent, ast.Return):
            return True
        if isinstance(parent, (ast.Assign, ast.AnnAssign)):
            return False
        parent = getattr(parent, "_parent", None)
    return False


def as_int_list(values) -> list[int]:
    if hasattr(values, "detach"):
        values = values.detach().cpu().tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()
    return [int(value) for value in values]


def call_argument(
    args: tuple,
    kwargs: dict,
    name: str,
    *,
    position: int | None = None,
    default=None,
):
    """Resolve one wrapped-call argument from keyword or positional form."""
    if name in kwargs:
        return kwargs[name]
    if position is not None and -len(args) <= position < len(args):
        return args[position]
    return default


def apply_recipe_config(namespace: dict) -> object | None:
    """Overlay uppercase settings from the sibling recipe-owned config file."""
    source = Path(str(namespace.get("__file__", ""))).resolve()
    config_path = _find_recipe_config(source)
    if config_path is None:
        return None

    config_digest = hashlib.sha256(str(config_path).encode()).hexdigest()[:16]
    module_name = f"_context_parallel_recipe_config_{config_digest}"
    module = sys.modules.get(module_name)
    if module is None:
        spec = importlib.util.spec_from_file_location(module_name, config_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load context-parallel recipe config: {config_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

    namespace.update(
        {
            name: value
            for name, value in vars(module).items()
            if name.isupper() and not name.startswith("_")
        }
    )
    return module


def _find_recipe_config(source: Path) -> Path | None:
    for parent in source.parents:
        candidate = parent / "recipe_config.py"
        if candidate.is_file():
            return candidate
        if parent.name == "context-parallel":
            break
    return None


def instrument_cp_grad_sync(engine):
    """Instrument the attached CP synchronizer once on one engine instance."""
    sync = getattr(engine.model, "_cp_grad_sync", None)
    assert sync is not None, "CP grad sync was not attached to the model."
    assert callable(getattr(sync, "sync", None)), "Attached CP grad-sync object has no callable sync method."

    if not hasattr(engine, "_cp_smoke_grad_sync_calls"):
        setattr(engine, "_cp_smoke_grad_sync_calls", 0)
    if not hasattr(engine, "_cp_smoke_grad_sync_stats"):
        setattr(engine, "_cp_smoke_grad_sync_stats", [])
    if getattr(sync, "_cp_smoke_grad_sync_wrapped", False):
        return sync

    original_sync = sync.sync

    def wrapped_sync():
        stats = original_sync()
        engine._cp_smoke_grad_sync_calls += 1
        engine._cp_smoke_grad_sync_stats.append(
            {
                "buckets": int(getattr(stats, "buckets", 0)),
                "tensors": int(getattr(stats, "tensors", 0)),
                "bytes": int(getattr(stats, "bytes", 0)),
            }
        )
        return stats

    sync.sync = wrapped_sync
    setattr(sync, "_cp_smoke_grad_sync_wrapped", True)
    return sync


def assert_cp_grad_sync_executed(engine) -> None:
    """Require at least one real non-empty CP gradient reduction."""
    calls = int(getattr(engine, "_cp_smoke_grad_sync_calls", 0))
    stats = list(getattr(engine, "_cp_smoke_grad_sync_stats", ()))
    assert calls >= 1 and stats, "The attached CP gradient synchronizer did not execute."
    latest = stats[-1]
    assert latest["buckets"] > 0 and latest["tensors"] > 0 and latest["bytes"] > 0, (
        "CP gradient sync executed without reducing any gradient tensor."
    )


def _dict_assignments(tree: ast.AST) -> dict[str, ast.Dict]:
    assignments: dict[str, ast.Dict] = {}
    for node in ast.walk(tree):
        value = None
        targets: list[ast.AST] = []
        if isinstance(node, ast.Assign):
            value = node.value
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            value = node.value
            targets = [node.target]
        if not isinstance(value, ast.Dict):
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                assignments[target.id] = value
    return assignments


def _cp_module_config_value(node: ast.AST, dict_assignments: dict[str, ast.Dict]) -> ast.Dict | None:
    value = None
    if isinstance(node, ast.Assign) and any(_is_cp_module_config_target(target) for target in node.targets):
        value = node.value
    elif isinstance(node, ast.AnnAssign) and _is_cp_module_config_target(node.target):
        value = node.value
    if isinstance(value, ast.Dict):
        return value
    if isinstance(value, ast.Name):
        return dict_assignments.get(value.id)
    return None


def _is_cp_module_config_target(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and node.id == "CP_MODULE_CONFIG":
        return True
    return isinstance(node, ast.Attribute) and node.attr == "CP_MODULE_CONFIG"


def _cp_module_update_names(node: ast.AST) -> set[str]:
    if not isinstance(node, ast.Call):
        return set()
    if not isinstance(node.func, ast.Attribute) or node.func.attr != "update":
        return set()
    owner = node.func.value
    if not isinstance(owner, ast.Name) or "cp_module_config" not in owner.id.lower():
        return set()
    names: set[str] = set()
    for arg in node.args:
        if not isinstance(arg, ast.Dict):
            continue
        for key in arg.keys:
            literal = literal_string(key)
            if literal is not None:
                names.add(literal)
    return names
