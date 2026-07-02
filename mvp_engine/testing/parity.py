"""Parity/impact helpers for recipe-local skill assertions.

Parity tests validate expected relationships between two or more real run
variants. Each run can return any JSON-serializable evidence object: scalars,
text, token lists, topology dictionaries, trace snippets, file manifests, or
nested combinations of those. The parity runner executes the variants, writes
per-rank evidence to shared test output, and leaves relationship interpretation
to skill-specific assertions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType


@dataclass(frozen=True)
class ParityMetadata:
    """Human-readable context attached to one parity assertion."""

    id: str
    compares: str
    failure_means: str
    repair: str
    resources: str | None = None
    applies_when: str | None = None


@dataclass(frozen=True)
class ParityVariant:
    """One real run variant used by a parity/impact test."""

    name: str
    config_name: str = "train"
    world_size: int = 1
    config_overrides: tuple[str, ...] = ()
    extra_override: dict | None = None


@dataclass(frozen=True)
class ParityContext:
    """Shared context passed to every parity assertion."""

    recipe_root: Path
    skill_id: str
    parity_module: ModuleType
    output_dir: Path | None = None
    variant_results: dict[str, list[dict]] | None = None

    def setting(self, name: str, default=None):
        """Return a recipe-local parity setting from the parity module."""
        return getattr(self.parity_module, name, default)

    def shared_path(self, relative_path: str | Path) -> Path:
        """Return a path under the parity output directory."""
        assert self.output_dir is not None, "ParityContext.output_dir is not configured."
        path = Path(relative_path)
        return path if path.is_absolute() else self.output_dir / path

    def results_for(self, variant_name: str) -> list[dict]:
        """Return worker result records for one variant."""
        return list((self.variant_results or {}).get(variant_name, ()))

    def probe_evidence(self, probe_id: str, variant_name: str, *, rank: int = 0):
        """Return one probe's evidence for a variant/rank."""
        evidence = variant_evidence(self, variant_name, rank=rank)
        assert isinstance(evidence, dict), f"Variant {variant_name!r} rank {rank} evidence must be a dict."
        assert probe_id in evidence, f"Variant {variant_name!r} rank {rank} is missing probe {probe_id!r} evidence."
        return evidence[probe_id]


class ParityProbe:
    """Base class for run-based parity probes.

    Subclasses may install runtime observers in ``inject()``, return any
    JSON-serializable evidence from ``collect()``, and compare all collected
    evidence in ``assert_expected()``.
    """

    @property
    def id(self) -> str:
        """Return the stable probe id used in result files."""
        metadata = getattr(self, "__parity_metadata__", None)
        return metadata.id if metadata is not None else self.__class__.__name__

    def inject(self, *, engine, ctx: ParityContext, variant: ParityVariant, rank: int) -> None:
        """Install observers before one variant run."""

    def collect(self, *, engine, ctx: ParityContext, variant: ParityVariant, rank: int):
        """Collect JSON-serializable evidence after one variant run."""
        return {}

    def assert_expected(self, ctx: ParityContext) -> None:
        """Assert the expected relationship across collected evidence."""
        raise AssertionError(f"{self.id} must implement assert_expected(ctx).")


def parity_probe(
    *,
    id: str,
    compares: str,
    failure_means: str,
    repair: str,
    resources: str | None = None,
    applies_when: str | None = None,
):
    """Attach expected-relationship metadata to a ParityProbe class."""

    def decorate(cls):
        cls.__parity_metadata__ = ParityMetadata(
            id=id,
            compares=compares,
            failure_means=failure_means,
            repair=repair,
            resources=resources,
            applies_when=applies_when,
        )
        return cls

    return decorate


def run_parity_probe_assertion(probe: ParityProbe, ctx: ParityContext) -> None:
    """Run one probe assertion and rewrite failures with parity context."""
    try:
        probe.assert_expected(ctx)
    except AssertionError as exc:
        raise AssertionError(format_parity_failure(probe, exc)) from exc


def format_parity_failure(probe: ParityProbe, error: AssertionError) -> str:
    """Return a self-explaining parity failure message."""
    metadata = getattr(probe, "__parity_metadata__", None)
    probe_name = probe.__class__.__name__
    if metadata is None:
        return _format_parity_card(
            title="Parity assertion failed",
            fields=(
                ("Probe", probe_name),
                ("Specific failure", str(error)),
            ),
        )

    fields = [
        ("Probe", metadata.id),
        ("Compares", metadata.compares),
        ("Failure means", metadata.failure_means),
        ("Repair direction", metadata.repair),
    ]
    if metadata.resources:
        fields.append(("Resources", metadata.resources))
    if metadata.applies_when:
        fields.append(("Applies when", metadata.applies_when))
    fields.append(("Specific failure", str(error)))
    return _format_parity_card(title="Parity assertion failed", fields=fields)


def variant_evidence(ctx: ParityContext, variant_name: str, *, rank: int = 0):
    """Return collected evidence for one variant/rank from a run-based parity test."""
    matches = [item for item in ctx.results_for(variant_name) if int(item.get("rank", -1)) == int(rank)]
    assert matches, f"No parity result for variant {variant_name!r} rank {rank}."
    return matches[0].get("evidence")


def all_variant_evidence(ctx: ParityContext, variant_name: str) -> list:
    """Return evidence from every rank for one variant."""
    return [item.get("evidence") for item in ctx.results_for(variant_name)]


def assert_json_serializable_evidence(evidence, *, variant_name: str, rank: int) -> None:
    """Assert evidence can be written to the shared JSON result file."""
    try:
        json.dumps(evidence)
    except TypeError as exc:
        raise AssertionError(
            f"Parity evidence for variant {variant_name!r} rank {rank} must be JSON-serializable."
        ) from exc


def _format_parity_card(*, title: str, fields) -> str:
    border = "=" * 78
    lines = [border, title, border]
    for index, (label, value) in enumerate(fields):
        if index:
            lines.append("")
        lines.append(f"{label}:")
        lines.extend(f"  {line}" if line else "  " for line in str(value).splitlines())
    lines.append(border)
    return "\n".join(lines)
