"""CP-off/CP-on run-based parity or impact evidence assertions.

Test metadata:
- id: cp.parity.parity_probe
- layer: parity
- applies_when:
  - task claims CP preserves loss, gradients, token ownership, checkpointing,
    generated outputs, topology traces, or declares memory/throughput impact
- resources:
  gpu: true when evidence requires the real training/runtime path
- installs_to:
  copy to recipes/<recipe>/tests/skills/context-parallel/parity/parity_probe.py

What this checks:
- The parity runner executes real CP-off and CP-on variants.
- Each run records arbitrary JSON-serializable evidence from the actual recipe
  path.
- The recipe-local comparator interprets that evidence and checks the expected
  relationship. Evidence can be numeric values, tokens, text, topology dicts,
  event traces, file manifests, or nested combinations of those.

Failure means:
- Either parity was not measured, evidence is missing, or CP behavior violates
  the recipe's declared relationship.

Repair direction:
- Configure CP_OFF_* and CP_ON_* variants for the recipe.
- Fill CPOffOnEvidenceProbe.collect(...) with smoke hooks, method wrappers,
  runtime observers, or generic observation surfaces.
- Fill CPOffOnEvidenceProbe.assert_expected(...) or
  CP_OFF_ON_EVIDENCE_COMPARATOR to compare the evidence according to the task's
  expected relationship.

Anti-gaming:
- Do not write static/synthetic evidence. The runner calls each probe's
  collect(...) method after each real variant run.
"""

from __future__ import annotations

from mvp_engine.testing.parity import (
    ParityContext,
    ParityProbe,
    ParityVariant,
    parity_probe,
)

CP_OFF_CONFIG_NAME = "train"
CP_ON_CONFIG_NAME = "train"
CP_OFF_WORLD_SIZE = 1
CP_ON_WORLD_SIZE = 1
CP_OFF_CONFIG_OVERRIDES: tuple[str, ...] = ()
CP_ON_CONFIG_OVERRIDES: tuple[str, ...] = ()
CP_OFF_EXTRA_OVERRIDE: dict | None = None
CP_ON_EXTRA_OVERRIDE: dict | None = None

# Optional recipe-local callable used by CPOffOnEvidenceProbe.collect(...). It
# receives (engine=..., ctx=..., variant=..., rank=...) and returns any
# JSON-serializable evidence object. Examples:
# - {"loss": 1.23, "grad": {"max_norm": 0.4}}
# - {"generated_tokens": [1, 2, 3], "text": "hello"}
# - {"attention_events": [{"qkv_len": 128, "cu_seqlens": [0, 128]}]}
# - {"checkpoint_files": ["checkpoint/step_1/model.safetensors"]}
PARITY_EVIDENCE_COLLECTOR = None

# Optional recipe-local callable used by CPOffOnEvidenceProbe.assert_expected(...).
# It receives (ctx=..., cp_off=..., cp_on=...) and raises AssertionError on
# mismatch.
CP_OFF_ON_EVIDENCE_COMPARATOR = None


def parity_variants(ctx: ParityContext) -> tuple[ParityVariant, ParityVariant]:
    """Return the CP-off and CP-on variants that the parity runner must execute."""
    return (
        ParityVariant(
            name="cp_off",
            config_name=ctx.setting("CP_OFF_CONFIG_NAME", CP_OFF_CONFIG_NAME),
            world_size=int(ctx.setting("CP_OFF_WORLD_SIZE", CP_OFF_WORLD_SIZE)),
            config_overrides=tuple(ctx.setting("CP_OFF_CONFIG_OVERRIDES", CP_OFF_CONFIG_OVERRIDES)),
            extra_override=ctx.setting("CP_OFF_EXTRA_OVERRIDE", CP_OFF_EXTRA_OVERRIDE),
        ),
        ParityVariant(
            name="cp_on",
            config_name=ctx.setting("CP_ON_CONFIG_NAME", CP_ON_CONFIG_NAME),
            world_size=int(ctx.setting("CP_ON_WORLD_SIZE", CP_ON_WORLD_SIZE)),
            config_overrides=tuple(ctx.setting("CP_ON_CONFIG_OVERRIDES", CP_ON_CONFIG_OVERRIDES)),
            extra_override=ctx.setting("CP_ON_EXTRA_OVERRIDE", CP_ON_EXTRA_OVERRIDE),
        ),
    )


def parity_probes(ctx: ParityContext) -> tuple[ParityProbe, ...]:
    """Return CP parity probes selected for this recipe."""
    return (CPOffOnEvidenceProbe(),)


@parity_probe(
    id="cp.parity.parity_probe",
    compares=(
        "Real CP-off and CP-on runs. The recipe-local comparator decides what should stay equivalent "
        "and what may change directionally based on collected evidence."
    ),
    failure_means=(
        "CP may run but change training semantics, lose ownership coverage, change generated outputs, "
        "or fail to substantiate the declared impact relationship."
    ),
    repair=(
        "Collect real evidence from the executed recipe path, then fix CP slicing, topology, loss scaling, "
        "gradient sync, or model-family layout until the comparator accepts the relationship."
    ),
    resources="GPU/distributed resources when evidence generation requires the real training path.",
)
class CPOffOnEvidenceProbe(ParityProbe):
    """Collect and compare arbitrary CP-off/CP-on evidence."""

    def inject(self, *, engine, ctx: ParityContext, variant: ParityVariant, rank: int) -> None:
        """Install recipe-local observers before one variant run."""

    def collect(self, *, engine, ctx: ParityContext, variant: ParityVariant, rank: int):
        """Collect arbitrary JSON evidence after one real variant run."""
        collector = ctx.setting("PARITY_EVIDENCE_COLLECTOR", PARITY_EVIDENCE_COLLECTOR)
        assert callable(collector), (
            "Fill PARITY_EVIDENCE_COLLECTOR in the recipe-local parity file or override "
            "CPOffOnEvidenceProbe.collect(...). It must return JSON-serializable evidence from the executed "
            "recipe path, not static or synthetic values."
        )
        return collector(engine=engine, ctx=ctx, variant=variant, rank=rank)

    def assert_expected(self, ctx: ParityContext) -> None:
        """Verify CP-off/CP-on evidence satisfies the recipe-local comparator."""
        assert ctx.results_for("cp_off"), "CP-off variant did not produce parity evidence."
        assert ctx.results_for("cp_on"), "CP-on variant did not produce parity evidence."

        comparator = ctx.setting("CP_OFF_ON_EVIDENCE_COMPARATOR", CP_OFF_ON_EVIDENCE_COMPARATOR)
        assert callable(comparator), (
            "Fill CP_OFF_ON_EVIDENCE_COMPARATOR or override CPOffOnEvidenceProbe.assert_expected(...). "
            "It must compare arbitrary evidence from cp_off and cp_on and raise AssertionError when the "
            "expected relationship does not hold."
        )
        comparator(
            ctx=ctx,
            cp_off=ctx.probe_evidence(self.id, "cp_off"),
            cp_on=ctx.probe_evidence(self.id, "cp_on"),
        )
