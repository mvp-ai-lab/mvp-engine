"""Structure-test helpers for recipe-local skill assertions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class StructureMetadata:
    """Human-readable context attached to one structure assertion."""

    id: str
    checks: str
    failure_means: str
    repair: str
    applies_when: str | None = None


def structure_assertion(
    *,
    id: str,
    checks: str,
    failure_means: str,
    repair: str,
    applies_when: str | None = None,
):
    """Attach structure metadata to an assertion function."""

    def decorate(func: Callable):
        func.__structure_metadata__ = StructureMetadata(
            id=id,
            checks=checks,
            failure_means=failure_means,
            repair=repair,
            applies_when=applies_when,
        )
        return func

    return decorate


def run_structure_assertion(assertion: Callable, section: str, *args, **kwargs) -> None:
    """Run one structure assertion and rewrite failures with structure context."""
    try:
        assertion(*args, **kwargs)
    except AssertionError as exc:
        raise AssertionError(format_structure_failure(assertion, section, exc)) from exc


def format_structure_failure(assertion: Callable, section: str, error: AssertionError) -> str:
    """Return a self-explaining structure failure message."""
    metadata = getattr(assertion, "__structure_metadata__", None)
    assertion_name = getattr(assertion, "__name__", repr(assertion))
    if metadata is None:
        return _format_structure_card(
            title="Structure assertion failed",
            fields=(
                ("Section", section),
                ("Assertion", assertion_name),
                ("Specific failure", str(error)),
            ),
        )

    fields = [
        ("Section", section),
        ("Assertion", metadata.id),
        ("Checks", metadata.checks),
        ("Failure means", metadata.failure_means),
        ("Repair direction", metadata.repair),
    ]
    if metadata.applies_when:
        fields.append(("Applies when", metadata.applies_when))
    fields.append(("Specific failure", str(error)))
    return _format_structure_card(title="Structure assertion failed", fields=fields)


def _format_structure_card(*, title: str, fields) -> str:
    border = "=" * 78
    lines = [border, title, border]
    for index, (label, value) in enumerate(fields):
        if index:
            lines.append("")
        lines.append(f"{label}:")
        lines.extend(f"  {line}" if line else "  " for line in str(value).splitlines())
    lines.append(border)
    return "\n".join(lines)
