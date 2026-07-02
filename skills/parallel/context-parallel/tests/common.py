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
    events: list[tuple[tuple[int, int], str]] = []
    for child in ast.walk(function):
        if not isinstance(child, ast.Call):
            continue
        name = call_name(child.func)
        short_name = name.rsplit(".", 1)[-1]
        events.append(((getattr(child, "lineno", 0), getattr(child, "col_offset", 0)), short_name))
        if name.endswith(".step"):
            events.append(((getattr(child, "lineno", 0), getattr(child, "col_offset", 0)), "optimizer.step"))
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
