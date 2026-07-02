"""Smoke-test helpers for recipe-local skill assertions."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class SmokeMetadata:
    """Human-readable context attached to one smoke assertion."""

    id: str
    checks: str
    failure_means: str
    repair: str
    phase: str | None = None
    applies_when: str | None = None


def smoke_assertion(
    *,
    id: str,
    checks: str,
    failure_means: str,
    repair: str,
    phase: str | None = None,
    applies_when: str | None = None,
):
    """Attach smoke metadata to an engine-phase assertion function."""

    def decorate(func: Callable):
        func.__smoke_metadata__ = SmokeMetadata(
            id=id,
            checks=checks,
            failure_means=failure_means,
            repair=repair,
            phase=phase,
            applies_when=applies_when,
        )
        return func

    return decorate


def run_smoke_assertion(assertion: Callable, phase: str, **payload) -> None:
    """Run one smoke assertion and rewrite assertion failures with smoke context."""
    signature = inspect.signature(assertion)
    try:
        if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()):
            assertion(**payload)
        else:
            assertion(**{name: payload[name] for name in signature.parameters if name in payload})
    except AssertionError as exc:
        raise AssertionError(format_smoke_failure(assertion, phase, exc)) from exc


def format_smoke_failure(assertion: Callable, phase: str, error: AssertionError) -> str:
    """Return a self-explaining smoke failure message."""
    metadata = getattr(assertion, "__smoke_metadata__", None)
    assertion_name = getattr(assertion, "__name__", repr(assertion))
    if metadata is None:
        return _format_smoke_card(
            title="Smoke assertion failed",
            fields=(
                ("Engine phase", phase),
                ("Assertion", assertion_name),
                ("Specific failure", str(error)),
            ),
        )

    fields = [
        ("Engine phase", metadata.phase or phase),
        ("Assertion", metadata.id),
        ("Checks", metadata.checks),
        ("Failure means", metadata.failure_means),
        ("Repair direction", metadata.repair),
    ]
    if metadata.applies_when:
        fields.append(("Applies when", metadata.applies_when))
    fields.append(("Specific failure", str(error)))
    return _format_smoke_card(title="Smoke assertion failed", fields=fields)


def _format_smoke_card(*, title: str, fields) -> str:
    border = "=" * 78
    lines = [border, title, border]
    for index, (label, value) in enumerate(fields):
        if index:
            lines.append("")
        lines.append(f"{label}:")
        lines.extend(f"  {line}" if line else "  " for line in str(value).splitlines())
    lines.append(border)
    return "\n".join(lines)
