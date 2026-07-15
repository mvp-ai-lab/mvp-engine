"""Runtime-test resource portability contract assertions.

Test metadata:
- id: cp.runtime_tests.portable_resources
- layer: contract
- applies_when:
  - CP smoke or parity runners are installed
- resources:
  gpu: false
- installs_to:
  copy to recipes/<recipe>/tests/skills/context-parallel/contract/runtime_resources.py

What this checks:
- Recipe test runners and runtime probe configuration do not commit
  invocation-specific absolute paths.
- Per-rank runtime result payloads are not left inside the recipe, including
  when an ignore rule hides them from normal status.
"""

from __future__ import annotations

import ast
import re
import shlex

from common import apply_recipe_config
from mvp_engine.testing.contract import ContractContext, contract_assertion


RUNTIME_RUNNER_GLOBS = (
    "tests/conftest.py",
    "tests/test_smoke.py",
    "tests/test_parity.py",
    "tests/skills/*/recipe_config.py",
    "tests/skills/*/smoke/*.py",
    "tests/skills/*/parity/*.py",
)


@contract_assertion(
    id="cp.runtime_tests.portable_resources",
    checks="Runtime test runners contain no committed absolute resource or artifact paths.",
    failure_means="Smoke/parity validation is tied to one user, checkout, cache, dataset, or invocation directory.",
    repair=(
        "Keep portable relative defaults and inject shared output, model, and data locations through the command "
        "environment or pytest options. Do not commit current execution-context paths."
    ),
)
def assert_runtime_resources_are_injected(ctx: ContractContext) -> None:
    """Reject non-docstring absolute path literals in smoke/parity runner surfaces."""
    violations = []
    runner_files = ctx.files(*ctx.setting("RUNTIME_RUNNER_GLOBS", RUNTIME_RUNNER_GLOBS))
    for path in runner_files:
        if path.name == "runtime_resources.py":
            continue
        tree = ctx.python_ast(path)
        docstrings = _docstring_nodes(tree)
        for node in ast.walk(tree):
            if node in docstrings or not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                continue
            tokens = _absolute_path_tokens(node.value)
            if tokens:
                violations.append(f"{path.relative_to(ctx.recipe_root)}:{node.lineno}: {tokens!r}")
    assert not violations, "Runtime tests embed absolute paths:\n" + "\n".join(violations)


@contract_assertion(
    id="cp.runtime_tests.clean_results",
    checks="Invocation-created per-rank runtime results are absent from the recipe tree.",
    failure_means="Generated validation evidence may be captured as recipe implementation files, even if ignored.",
    repair=(
        "Copy required evidence to the invocation artifact directory, remove only results created by that "
        "invocation, and rerun contract tests. Do not rely on .gitignore to exclude runtime files."
    ),
)
def assert_runtime_results_are_externalized(ctx: ContractContext) -> None:
    """Reject generated per-rank result payloads left under the recipe."""
    result_files = ctx.files("**/rank_*.json", "**/assertion_receipt_rank_*.json")
    relative = [str(path.relative_to(ctx.recipe_root)) for path in result_files]
    assert not relative, "Runtime result files remain in the recipe tree:\n" + "\n".join(relative)


def _docstring_nodes(tree: ast.AST) -> set[ast.Constant]:
    nodes: set[ast.Constant] = set()
    for owner in ast.walk(tree):
        body = getattr(owner, "body", None)
        if not body or not isinstance(body, list):
            continue
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
            if isinstance(first.value.value, str):
                nodes.add(first.value)
    return nodes


def _absolute_path_tokens(value: str) -> list[str]:
    try:
        tokens = shlex.split(value)
    except ValueError:
        tokens = [value.strip()]
    candidates = []
    for token in tokens or [value.strip()]:
        candidates.append(token)
        if "=" in token:
            candidates.append(token.split("=", 1)[1].strip())
    return [candidate for candidate in candidates if _is_absolute_path_token(candidate)]


def _is_absolute_path_token(value: str) -> bool:
    candidate = value.strip().strip("'\"()[]{}<>,;")
    return (
        (len(candidate) > 1 and candidate.startswith(("/", "~/")))
        or candidate.startswith("file://")
        or re.match(r"^[A-Za-z]:[\\/]", candidate) is not None
    )


apply_recipe_config(globals())
