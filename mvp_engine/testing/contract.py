"""Contract-test helpers for recipe-local skill assertions."""

from __future__ import annotations

import ast
import inspect
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Callable

from omegaconf import OmegaConf


@dataclass(frozen=True)
class ContractMetadata:
    """Human-readable context attached to one contract assertion."""

    id: str
    checks: str
    failure_means: str
    repair: str
    applies_when: str | None = None


@dataclass(frozen=True)
class ContractContext:
    """Shared context passed to every contract assertion."""

    recipe_root: Path
    skill_id: str
    asserts_module: ModuleType
    config_class: type | None = None

    def setting(self, name: str, default=None):
        """Return a recipe-local test setting from the assertion module."""
        return getattr(self.asserts_module, name, default)

    def files(self, *patterns: str) -> list[Path]:
        """Return files under the recipe root matching one or more glob patterns."""
        matched: list[Path] = []
        for pattern in patterns:
            matched.extend(path for path in self.recipe_root.glob(pattern) if path.is_file())
        return sorted(set(matched))

    def source(self, *patterns: str) -> str:
        """Return concatenated text for files matching one or more patterns."""
        return "\n".join(path.read_text(encoding="utf-8") for path in self.files(*patterns))

    def config_paths(self) -> list[Path]:
        """Return recipe YAML config paths."""
        return sorted((self.recipe_root / "configs").glob("*.yaml"))

    def configs(self):
        """Yield parsed recipe configs, using the recipe config class when supplied."""
        for config_path in self.config_paths():
            config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
            yield self.config_class.model_validate(config) if self.config_class is not None else config

    def python_ast(self, path: Path) -> ast.AST:
        """Parse one Python file."""
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def contract_assertion(
    *,
    id: str,
    checks: str,
    failure_means: str,
    repair: str,
    applies_when: str | None = None,
):
    """Attach contract metadata to an assertion function."""

    def decorate(func: Callable[[ContractContext], None]):
        func.__contract_metadata__ = ContractMetadata(
            id=id,
            checks=checks,
            failure_means=failure_means,
            repair=repair,
            applies_when=applies_when,
        )
        return func

    return decorate


def run_contract_assertion(assertion: Callable[[ContractContext], None], ctx: ContractContext) -> None:
    """Run one assertion and rewrite assertion failures with contract context."""
    try:
        assertion(ctx)
    except AssertionError as exc:
        raise AssertionError(format_contract_failure(assertion, exc)) from exc


def contract_assertions_from_module(module: ModuleType) -> list[Callable[[ContractContext], None]]:
    """Return contract assertion functions defined directly in a module."""
    assertions = []
    for name, value in sorted(vars(module).items()):
        if not name.startswith("assert_"):
            continue
        if not inspect.isfunction(value):
            continue
        if value.__module__ != module.__name__:
            continue
        assertions.append(value)
    return assertions


def format_contract_failure(assertion: Callable[[ContractContext], None], error: AssertionError) -> str:
    """Return a self-explaining contract failure message."""
    metadata = getattr(assertion, "__contract_metadata__", None)
    assertion_name = getattr(assertion, "__name__", repr(assertion))
    if metadata is None:
        return _format_contract_card(
            title="Contract assertion failed",
            fields=(
                ("Assertion", assertion_name),
                ("Specific failure", str(error)),
            ),
        )

    fields = [
        ("Assertion", metadata.id),
        ("Checks", metadata.checks),
        ("Failure means", metadata.failure_means),
        ("Repair direction", metadata.repair),
    ]
    if metadata.applies_when:
        fields.append(("Applies when", metadata.applies_when))
    fields.append(("Specific failure", str(error)))
    return _format_contract_card(title="Contract assertion failed", fields=fields)


def _format_contract_card(*, title: str, fields) -> str:
    border = "=" * 78
    lines = [border, title, border]
    for index, (label, value) in enumerate(fields):
        if index:
            lines.append("")
        lines.append(f"{label}:")
        lines.extend(f"  {line}" if line else "  " for line in str(value).splitlines())
    lines.append(border)
    return "\n".join(lines)
