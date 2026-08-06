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
from collections.abc import Iterable
from pathlib import Path

TOKEN_SEQUENCE_FIELDS = {
    "input_ids",
    "attention_mask",
    "labels",
    "shift_labels",
    "attention_segment_ids",
    "position_ids",
}

MODEL_FAMILY_FIELD_MARKERS = (
    "pixel",
    "image",
    "video",
    "audio",
    "vision",
    "visual",
    "media",
    "retrieval",
)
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


def cp_plan_attention_class_names(paths: Iterable[Path]) -> set[str]:
    """Attention class names from CPPlanSpec ModuleSelector(module_type=...) rules."""
    names: set[str] = set()
    for path in paths:
        tree = parse_file(path)
        has_cp_plan = False
        for node in ast.walk(tree):
            short = call_name(node.func).rsplit(".", 1)[-1] if isinstance(node, ast.Call) else ""
            if short in {"CPPlanSpec", "CPAction", "build_cp_plan_spec"}:
                has_cp_plan = True
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "build_cp_plan_spec":
                has_cp_plan = True
        if has_cp_plan:
            names.update(_cp_plan_selector_module_types(tree))
    return names


def _cp_plan_selector_module_types(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if call_name(node.func).rsplit(".", 1)[-1] != "ModuleSelector":
            continue
        module_type = None
        for keyword in node.keywords:
            if keyword.arg == "module_type":
                module_type = keyword.value
                break
        if module_type is None:
            # ModuleSelector(path=...) only; skip pure path selectors.
            continue
        literal = literal_string(module_type)
        if literal is not None:
            names.add(literal)
            continue
        if isinstance(module_type, ast.Name):
            names.add(module_type.id)
        elif isinstance(module_type, ast.Attribute):
            names.add(module_type.attr)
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
        {name: value for name, value in vars(module).items() if name.isupper() and not name.startswith("_")}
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


def instrument_cp_parameter_grad_sum(engine):
    """Instrument plan-owned CP/TP parameter-grad SUM once on one engine instance."""
    import mvp_engine.distributed.grad.sum as grad_sum
    from mvp_engine.distributed import accumulation

    plan = getattr(engine, "parallel_plan", None)
    assert plan is not None, "Engine must expose parallel_plan for CP gradient SUM instrumentation."
    cp_plan = getattr(plan, "cp", None)
    assert cp_plan is not None, "Active CP requires a bound CPPlan on parallel_plan."
    assert tuple(getattr(cp_plan, "parameter_grad_sums", ()) or ()), (
        "CPPlan.parameter_grad_sums must declare parameters for explicit CP gradient SUM."
    )

    if not hasattr(engine, "_cp_smoke_grad_sum_calls"):
        engine._cp_smoke_grad_sum_calls = 0
    if not hasattr(engine, "_cp_smoke_grad_sum_stats"):
        engine._cp_smoke_grad_sum_stats = []
    if getattr(grad_sum.reduce_cp_tp_parameter_grads, "_cp_smoke_grad_sum_wrapped", False):
        return grad_sum.reduce_cp_tp_parameter_grads

    original = grad_sum.reduce_cp_tp_parameter_grads

    def wrapped_reduce(*, model, plan):
        context_params, tensor_params = grad_sum._resolve_schedules(model=model, plan=plan)
        original(model=model, plan=plan)
        tensors = len(context_params)
        nbytes = 0
        for parameter in context_params:
            grad = parameter.grad
            if grad is None:
                continue
            local = grad.to_local() if hasattr(grad, "to_local") else grad
            nbytes += int(local.numel() * local.element_size())
        engine._cp_smoke_grad_sum_calls += 1
        engine._cp_smoke_grad_sum_stats.append(
            {
                "buckets": 1 if tensors else 0,
                "tensors": tensors,
                "bytes": nbytes,
                "tp_tensors": len(tensor_params),
            }
        )

    wrapped_reduce._cp_smoke_grad_sum_wrapped = True  # type: ignore[attr-defined]
    grad_sum.reduce_cp_tp_parameter_grads = wrapped_reduce  # type: ignore[assignment]
    accumulation.reduce_cp_tp_parameter_grads = wrapped_reduce  # type: ignore[assignment]
    return wrapped_reduce


def assert_cp_parameter_grad_sum_executed(engine) -> None:
    """Require at least one real non-empty CP parameter-gradient SUM."""
    calls = int(getattr(engine, "_cp_smoke_grad_sum_calls", 0))
    stats = list(getattr(engine, "_cp_smoke_grad_sum_stats", ()))
    assert calls >= 1 and stats, "reduce_cp_tp_parameter_grads did not execute for CP gradient SUM."
    latest = stats[-1]
    assert latest["buckets"] > 0 and latest["tensors"] > 0 and latest["bytes"] > 0, (
        "CP gradient SUM executed without reducing any CP-scheduled gradient tensor."
    )
