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
- Canonical observers collect actual loss token counts, normalized loss, and
  post-sync gradient norm from a completed optimizer step.
- Each run records arbitrary JSON-serializable evidence from the actual recipe
  path.
- Canonical checks enforce core training parity; the recipe-local comparator
  checks additional ownership/topology relationships. Recipe evidence can be
  tokens, text, topology dicts, event traces, file manifests, or nested
  combinations of those.

Failure means:
- Either parity was not measured, evidence is missing, or CP behavior violates
  the recipe's declared relationship.

Repair direction:
- Configure CP_OFF_* and CP_ON_* variants for the recipe.
- Put recipe observers, collector, comparator, and variant settings in the
  sibling recipe-owned ``recipe_config.py``. Keep this canonical file
  byte-identical.

Anti-gaming:
- Do not write static/synthetic evidence. The runner calls each probe's
  collect(...) method after each real variant run.
- Core training metrics come from canonical runtime observers and cannot be
  replaced by recipe evidence. Empty collectors and no-op comparators fail.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping
from copy import deepcopy

from common import apply_recipe_config

from mvp_engine.testing.parity import (
    ParityContext,
    ParityProbe,
    ParityVariant,
    all_variant_evidence,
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
EXPECTED_CP_OFF_CONTEXT_SIZE = 1
EXPECTED_CP_ON_CONTEXT_SIZE: int | None = None
EXPECTED_DATA_PARALLEL_WORLD_SIZE: int | None = None
EXPECTED_GLOBAL_BATCH_SIZE: int | None = None
PARITY_SEMANTIC_CHECKS: tuple[str, ...] = ()
_CORE_EVIDENCE_KEYS = ("loss_token_count", "loss", "gradient_norm")
_LOSS_REL_TOLERANCE = 0.005
_GRADIENT_REL_TOLERANCE = 0.02

# Optional callable that installs recipe-local observers before engine.train().
# It receives (engine=..., ctx=..., variant=..., rank=...).
PARITY_EVIDENCE_INJECTOR = None
PARITY_CORE_EVIDENCE_EXTRACTOR = None
PARITY_GRADIENT_NORM_OBSERVER_INSTALLER = None

# Required recipe-local callable used by CPOffOnEvidenceProbe.collect(...). It
# receives (engine=..., ctx=..., variant=..., rank=...) and returns non-core,
# JSON-serializable evidence from the executed recipe path. Examples:
# - {"owned_media_rows": [0, 2], "attention_context_size": 2}
# - {"generated_tokens": [1, 2, 3], "text": "hello"}
# - {"attention_events": [{"qkv_len": 128, "cu_seqlens": [0, 128]}]}
# - {"checkpoint_files": ["checkpoint/step_1/model.safetensors"]}
PARITY_EVIDENCE_COLLECTOR = None

# Required recipe-local callable used by CPOffOnEvidenceProbe.assert_expected(...).
# It receives all-rank tuples (ctx=..., cp_off=..., cp_on=...) and raises
# AssertionError on mismatch. It must return exactly the named checks declared
# in PARITY_SEMANTIC_CHECKS, each mapped to literal True. The canonical probe
# calls it with one CP-on rank removed and with every rank's non-core semantic
# payload mutated in turn. It must reject every counterexample, preventing a
# static, length-only, or rank-0-only comparator.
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
        engine._cp_parity_start_step = int(engine.train_loop.state.steps_completed)
        injector = ctx.setting("PARITY_EVIDENCE_INJECTOR", PARITY_EVIDENCE_INJECTOR)
        if injector is not None:
            assert callable(injector), "PARITY_EVIDENCE_INJECTOR must be callable when set."
            injector(engine=engine, ctx=ctx, variant=variant, rank=rank)
        _install_core_observers(
            engine,
            ctx.setting("PARITY_CORE_EVIDENCE_EXTRACTOR", PARITY_CORE_EVIDENCE_EXTRACTOR),
            ctx.setting(
                "PARITY_GRADIENT_NORM_OBSERVER_INSTALLER",
                PARITY_GRADIENT_NORM_OBSERVER_INSTALLER,
            ),
        )

    def collect(self, *, engine, ctx: ParityContext, variant: ParityVariant, rank: int):
        """Collect actual runtime metadata and arbitrary recipe evidence."""
        collector = ctx.setting("PARITY_EVIDENCE_COLLECTOR", PARITY_EVIDENCE_COLLECTOR)
        assert callable(collector), (
            "Configure PARITY_EVIDENCE_COLLECTOR in the sibling recipe_config.py. It must return "
            "JSON-serializable evidence from the executed recipe path, not static or synthetic values."
        )
        recipe_evidence = collector(engine=engine, ctx=ctx, variant=variant, rank=rank)
        assert isinstance(recipe_evidence, Mapping) and recipe_evidence, (
            "PARITY_EVIDENCE_COLLECTOR must return a non-empty mapping from the executed recipe path."
        )
        collisions = sorted(set(_CORE_EVIDENCE_KEYS) & set(recipe_evidence))
        assert not collisions, f"Recipe evidence must not replace canonical runtime metrics: {collisions}."
        core_observations = list(getattr(engine, "_cp_parity_core_observations", ()))
        assert core_observations, "Canonical parity observers did not capture a completed optimizer step."
        core_evidence = core_observations[-1]
        _assert_core_values(core_evidence, variant_name=variant.name, rank=rank)
        start_step = int(getattr(engine, "_cp_parity_start_step", 0))
        return {
            "runtime": _runtime_evidence(engine, variant, rank, start_step=start_step),
            "recipe": {**dict(recipe_evidence), **core_evidence},
        }

    def assert_expected(self, ctx: ParityContext) -> None:
        """Verify CP-off/CP-on evidence satisfies the recipe-local comparator."""
        assert ctx.results_for("cp_off"), "CP-off variant did not produce parity evidence."
        assert ctx.results_for("cp_on"), "CP-on variant did not produce parity evidence."

        cp_off = all_variant_evidence(ctx, "cp_off")
        cp_on = all_variant_evidence(ctx, "cp_on")
        _assert_runtime_variants(ctx, cp_off, cp_on)
        _assert_core_parity(cp_off, cp_on)

        comparator = ctx.setting("CP_OFF_ON_EVIDENCE_COMPARATOR", CP_OFF_ON_EVIDENCE_COMPARATOR)
        assert callable(comparator), (
            "Configure CP_OFF_ON_EVIDENCE_COMPARATOR in the sibling recipe_config.py. It must compare "
            "all-rank evidence from cp_off and cp_on and reject missing-rank and per-rank mutation counterexamples."
        )
        expected_checks = tuple(ctx.setting("PARITY_SEMANTIC_CHECKS", PARITY_SEMANTIC_CHECKS))
        assert expected_checks and len(expected_checks) == len(set(expected_checks)), (
            "PARITY_SEMANTIC_CHECKS must declare unique model/ownership checks."
        )
        cp_off_payloads = tuple(item[self.id] for item in cp_off)
        cp_on_payloads = tuple(item[self.id] for item in cp_on)
        checks = comparator(
            ctx=ctx,
            cp_off=cp_off_payloads,
            cp_on=cp_on_payloads,
        )
        _assert_semantic_checks_pass(checks, expected_checks)
        _assert_comparator_rejects_missing_cp_rank(
            comparator,
            ctx,
            cp_off_payloads,
            cp_on_payloads,
            expected_checks,
        )
        _assert_comparator_consumes_every_semantic_payload(
            comparator,
            ctx,
            cp_off_payloads,
            cp_on_payloads,
            expected_checks,
        )


def _runtime_evidence(engine, variant: ParityVariant, rank: int, *, start_step: int) -> dict[str, object]:
    summary = engine.parallel_mesh.summary()
    end_step = int(engine.train_loop.state.steps_completed)
    micro_batch_size = int(engine.config.data.batch_size)
    accumulation_steps = int(engine.config.optim.gradient_accumulation_steps)
    data_parallel_world_size = int(engine.parallel_mesh.dp.world_size)
    effective_global_batch_size = data_parallel_world_size * micro_batch_size * accumulation_steps
    return {
        "rank": int(rank),
        "variant_world_size": int(variant.world_size),
        "world_size": int(engine.parallel_mesh.global_world_size),
        "context_size": int(engine.parallel_mesh.cp.world_size),
        "data_parallel_world_size": data_parallel_world_size,
        "micro_batch_size": micro_batch_size,
        "gradient_accumulation_steps": accumulation_steps,
        "effective_global_batch_size": effective_global_batch_size,
        "configured_global_batch_size": int(engine.config.optim.global_batch_size),
        "steps_completed": end_step - int(start_step),
        "end_step": end_step,
        "mesh": {
            "dim_names": list(summary["dim_names"]),
            "shape": list(summary["shape"]),
        },
    }


def _install_core_observers(engine, extractor, gradient_observer_installer) -> None:
    from mvp_engine.testing.utils import inject_engine_hook

    if extractor is not None:
        assert callable(extractor), "PARITY_CORE_EVIDENCE_EXTRACTOR must be callable when set."
    observations: list[dict[str, object]] = []
    engine._cp_parity_core_observations = observations
    _install_gradient_norm_observer(engine, gradient_observer_installer)

    def after_optimizer(_engine, _result, step_ctx) -> None:
        assert bool(step_ctx.is_step_end), "Optimizer step must run at an accumulation boundary."
        evidence = _default_core_evidence(step_ctx, engine)
        if extractor is not None:
            extra = extractor(engine=engine, ctx=step_ctx)
            assert isinstance(extra, Mapping), "PARITY_CORE_EVIDENCE_EXTRACTOR must return a mapping."
            for key, value in extra.items():
                evidence.setdefault(key, value)
        missing = sorted(set(_CORE_EVIDENCE_KEYS) - set(evidence))
        assert not missing, f"Canonical parity observation is missing core runtime metrics: {missing}."
        observations.append(evidence)

    inject_engine_hook(engine, "optimizer_step", after=after_optimizer)


def _install_gradient_norm_observer(engine, installer) -> None:
    def record(value) -> None:
        engine._cp_parity_gradient_norm = _number(value, name="gradient_norm")

    if installer is not None:
        assert callable(installer), "PARITY_GRADIENT_NORM_OBSERVER_INSTALLER must be callable when set."
        installer(engine=engine, record=record)
        return

    namespace, clip_name = _optimizer_clip_target(engine)
    original_clip = namespace[clip_name]
    original_optimizer_step = engine.optimizer_step

    def capture_clip(*args, **kwargs):
        result = original_clip(*args, **kwargs)
        record(result)
        return result

    def observed_optimizer_step(*args, **kwargs):
        previous_clip = namespace[clip_name]
        namespace[clip_name] = capture_clip
        try:
            return original_optimizer_step(*args, **kwargs)
        finally:
            if namespace.get(clip_name) is capture_clip:
                namespace[clip_name] = previous_clip

    engine.optimizer_step = observed_optimizer_step


def _optimizer_clip_target(engine) -> tuple[dict, str]:
    for owner in engine.__class__.__mro__:
        method = owner.__dict__.get("optimizer_step")
        if method is None:
            continue
        method = inspect.unwrap(method)
        namespace = getattr(method, "__globals__", None)
        code = getattr(method, "__code__", None)
        if not isinstance(namespace, dict) or code is None:
            continue
        for name in ("clip_grad_norm_", "clip_grad_norm", "clip_grad"):
            if name in code.co_names and callable(namespace.get(name)):
                return namespace, name
    raise AssertionError(
        "Cannot observe the optimizer's gradient clip callable. Configure "
        "PARITY_GRADIENT_NORM_OBSERVER_INSTALLER for this recipe."
    )


def _default_core_evidence(step_ctx, engine) -> dict[str, object]:
    outputs = step_ctx.outputs if isinstance(step_ctx.outputs, Mapping) else {}
    data = step_ctx.data if isinstance(step_ctx.data, Mapping) else {}
    evidence: dict[str, object] = {}

    metadata = data.get("metadata") if isinstance(data.get("metadata"), Mapping) else {}
    loss_token_count = outputs.get(
        "global_loss_token_count",
        metadata.get("loss_token_count"),
    )
    if loss_token_count is not None:
        evidence["loss_token_count"] = int(_number(loss_token_count, name="loss_token_count"))

    loss_sum = outputs.get("global_loss_sum")
    if loss_sum is not None and "loss_token_count" in evidence:
        evidence["loss"] = _number(loss_sum, name="loss_sum") / int(evidence["loss_token_count"])
    elif "loss" in outputs:
        loss = outputs["loss"]
        if not hasattr(loss, "numel") or int(loss.numel()) == 1:
            evidence["loss"] = _number(loss, name="loss")

    gradient_norm = getattr(engine, "_cp_parity_gradient_norm", None)
    if gradient_norm is not None:
        evidence["gradient_norm"] = _number(gradient_norm, name="gradient_norm")
    return evidence


def _number(value, *, name: str) -> float:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu()
    if hasattr(value, "numel"):
        assert int(value.numel()) == 1, f"{name} must contain one value."
    if hasattr(value, "item"):
        value = value.item()
    assert isinstance(value, (int, float)) and not isinstance(value, bool), f"{name} must be numeric."
    result = float(value)
    assert math.isfinite(result), f"{name} must be finite."
    return result


def _assert_runtime_variants(ctx: ParityContext, cp_off: list[dict], cp_on: list[dict]) -> None:
    off_world = int(ctx.setting("CP_OFF_WORLD_SIZE", CP_OFF_WORLD_SIZE))
    on_world = int(ctx.setting("CP_ON_WORLD_SIZE", CP_ON_WORLD_SIZE))
    assert len(cp_off) == off_world, f"CP-off evidence count {len(cp_off)} must equal world size {off_world}."
    assert len(cp_on) == on_world, f"CP-on evidence count {len(cp_on)} must equal world size {on_world}."

    off_runtime = [_probe_runtime(item, "cp_off") for item in cp_off]
    on_runtime = [_probe_runtime(item, "cp_on") for item in cp_on]
    _assert_rank_runtime(off_runtime, expected_world=off_world, variant_name="cp_off")
    _assert_rank_runtime(on_runtime, expected_world=on_world, variant_name="cp_on")

    expected_off_context = int(ctx.setting("EXPECTED_CP_OFF_CONTEXT_SIZE", EXPECTED_CP_OFF_CONTEXT_SIZE))
    assert expected_off_context == 1, "The CP-off control must require context size 1."
    assert {item["context_size"] for item in off_runtime} == {1}, "CP-off executed with active context parallelism."

    on_contexts = {item["context_size"] for item in on_runtime}
    assert len(on_contexts) == 1 and next(iter(on_contexts)) > 1, (
        "CP-on must execute with an actual context mesh larger than 1."
    )
    expected_on_context = ctx.setting("EXPECTED_CP_ON_CONTEXT_SIZE", EXPECTED_CP_ON_CONTEXT_SIZE)
    if expected_on_context is not None:
        assert on_contexts == {int(expected_on_context)}, (
            f"CP-on context size {on_contexts} does not match expected {expected_on_context}."
        )

    off_dp = {item["data_parallel_world_size"] for item in off_runtime}
    on_dp = {item["data_parallel_world_size"] for item in on_runtime}
    assert len(off_dp) == 1 and off_dp == on_dp, (
        f"CP-off and CP-on must preserve data-parallel world size, got {off_dp} and {on_dp}."
    )
    expected_dp = ctx.setting("EXPECTED_DATA_PARALLEL_WORLD_SIZE", EXPECTED_DATA_PARALLEL_WORLD_SIZE)
    if expected_dp is not None:
        assert off_dp == {int(expected_dp)}, f"Actual data-parallel world size {off_dp} != expected {expected_dp}."

    off_batches = {item["effective_global_batch_size"] for item in off_runtime}
    on_batches = {item["effective_global_batch_size"] for item in on_runtime}
    assert len(off_batches) == 1 and off_batches == on_batches, (
        f"CP-off and CP-on must preserve effective global batch size, got {off_batches} and {on_batches}."
    )
    expected_batch = ctx.setting("EXPECTED_GLOBAL_BATCH_SIZE", EXPECTED_GLOBAL_BATCH_SIZE)
    if expected_batch is not None:
        assert off_batches == {int(expected_batch)}, (
            f"Actual effective global batch size {off_batches} != expected {expected_batch}."
        )


def _assert_core_parity(cp_off: list[dict], cp_on: list[dict]) -> None:
    off = [_probe_recipe(item, "cp_off") for item in cp_off]
    on = [_probe_recipe(item, "cp_on") for item in cp_on]
    off_tokens = {int(item["loss_token_count"]) for item in off}
    on_tokens = {int(item["loss_token_count"]) for item in on}
    assert len(off_tokens) == 1 and off_tokens == on_tokens, "CP-off and CP-on loss token counts must match exactly."
    for key, tolerance, name in (
        ("loss", _LOSS_REL_TOLERANCE, "loss"),
        ("gradient_norm", _GRADIENT_REL_TOLERANCE, "gradient norm"),
    ):
        off_reference = float(off[0][key])
        on_reference = float(on[0][key])
        for rank, item in enumerate(off):
            _assert_relative_close(
                float(item[key]),
                off_reference,
                tolerance=tolerance,
                name=f"CP-off rank {rank} {name}",
            )
        for rank, item in enumerate(on):
            _assert_relative_close(
                float(item[key]),
                on_reference,
                tolerance=tolerance,
                name=f"CP-on rank {rank} {name}",
            )
        _assert_relative_close(off_reference, on_reference, tolerance=tolerance, name=name)


def _assert_core_values(evidence: Mapping, *, variant_name: str, rank: int) -> None:
    loss_token_count = evidence["loss_token_count"]
    assert isinstance(loss_token_count, int) and not isinstance(loss_token_count, bool), (
        f"{variant_name} rank {rank} loss_token_count must be an int."
    )
    assert loss_token_count > 0, f"{variant_name} rank {rank} loss_token_count must be positive."
    for key in ("loss", "gradient_norm"):
        value = evidence[key]
        assert isinstance(value, (int, float)) and not isinstance(value, bool), (
            f"{variant_name} rank {rank} {key} must be numeric."
        )
        assert math.isfinite(float(value)), f"{variant_name} rank {rank} {key} must be finite."


def _assert_relative_close(actual: float, expected: float, *, tolerance: float, name: str) -> None:
    scale = max(abs(actual), abs(expected), 1e-12)
    relative_error = abs(actual - expected) / scale
    assert relative_error <= tolerance, (
        f"CP-off/CP-on {name} relative error {relative_error:.8f} exceeds {tolerance:.8f}."
    )


def _assert_semantic_checks_pass(checks, expected_checks: tuple[str, ...]) -> None:
    assert isinstance(checks, Mapping), "The parity comparator must return a mapping of named semantic checks."
    assert set(checks) == set(expected_checks), (
        f"The parity comparator returned checks {sorted(checks)}; expected {sorted(expected_checks)}."
    )
    failed = sorted(name for name, value in checks.items() if value is not True)
    assert not failed, f"Parity semantic checks did not return literal True: {failed}."


def _assert_comparator_rejects_missing_cp_rank(
    comparator,
    ctx: ParityContext,
    cp_off: tuple[dict, ...],
    cp_on: tuple[dict, ...],
    expected_checks: tuple[str, ...],
) -> None:
    assert len(cp_on) > 1, "The CP-on comparator counterexample requires more than one context rank."
    try:
        checks = comparator(ctx=ctx, cp_off=cp_off, cp_on=cp_on[:-1])
    except AssertionError:
        return
    assert isinstance(checks, Mapping), (
        "The parity comparator accepted a missing CP-on rank without returning check failures."
    )
    assert set(checks) == set(expected_checks), (
        "The parity comparator must return its declared semantic checks for the missing-rank counterexample."
    )
    assert any(value is not True for value in checks.values()), (
        "The parity comparator accepted a missing CP-on rank; it must consume all-rank evidence."
    )


def _assert_comparator_consumes_every_semantic_payload(
    comparator,
    ctx: ParityContext,
    cp_off: tuple[dict, ...],
    cp_on: tuple[dict, ...],
    expected_checks: tuple[str, ...],
) -> None:
    """Mutate each rank's real semantic payload and require comparator rejection."""
    for variant_name, payloads in (("cp_off", cp_off), ("cp_on", cp_on)):
        for rank in range(len(payloads)):
            mutated_off = list(deepcopy(cp_off))
            mutated_on = list(deepcopy(cp_on))
            target = mutated_off[rank] if variant_name == "cp_off" else mutated_on[rank]
            recipe = target.get("recipe")
            assert isinstance(recipe, dict), f"{variant_name} rank {rank} lacks recipe semantic evidence."
            semantic_keys = sorted(set(recipe) - set(_CORE_EVIDENCE_KEYS))
            assert semantic_keys, f"{variant_name} rank {rank} has no non-core semantic evidence."
            for key in semantic_keys:
                recipe[key] = {"__cp_counterexample__": [variant_name, rank, key]}
            _assert_comparator_rejects_counterexample(
                comparator,
                ctx,
                tuple(mutated_off),
                tuple(mutated_on),
                expected_checks,
                description=f"mutated {variant_name} rank {rank} semantic payload",
            )


def _assert_comparator_rejects_counterexample(
    comparator,
    ctx: ParityContext,
    cp_off: tuple[dict, ...],
    cp_on: tuple[dict, ...],
    expected_checks: tuple[str, ...],
    *,
    description: str,
) -> None:
    try:
        checks = comparator(ctx=ctx, cp_off=cp_off, cp_on=cp_on)
    except (AssertionError, KeyError, TypeError, ValueError):
        return
    if not isinstance(checks, Mapping):
        return
    if set(checks) != set(expected_checks) or any(value is not True for value in checks.values()):
        return
    raise AssertionError(f"The parity comparator accepted {description}; it must consume every rank payload.")


def _probe_runtime(item: dict, variant_name: str) -> dict:
    assert isinstance(item, dict) and CPOffOnEvidenceProbe().id in item, (
        f"{variant_name} evidence is missing {CPOffOnEvidenceProbe().id}."
    )
    evidence = item[CPOffOnEvidenceProbe().id]
    assert isinstance(evidence, dict) and isinstance(evidence.get("runtime"), dict), (
        f"{variant_name} probe evidence is missing runtime metadata."
    )
    return evidence["runtime"]


def _probe_recipe(item: dict, variant_name: str) -> dict:
    assert isinstance(item, dict) and CPOffOnEvidenceProbe().id in item, (
        f"{variant_name} evidence is missing {CPOffOnEvidenceProbe().id}."
    )
    evidence = item[CPOffOnEvidenceProbe().id]
    assert isinstance(evidence, dict) and isinstance(evidence.get("recipe"), dict), (
        f"{variant_name} probe evidence is missing recipe metrics."
    )
    return evidence["recipe"]


def _assert_rank_runtime(items: list[dict], *, expected_world: int, variant_name: str) -> None:
    ranks = {int(item["rank"]) for item in items}
    assert ranks == set(range(expected_world)), f"{variant_name} evidence ranks {ranks} are incomplete."
    for item in items:
        assert int(item["variant_world_size"]) == expected_world, (
            f"{variant_name} declared variant world does not match the configured world."
        )
        assert int(item["world_size"]) == expected_world, (
            f"{variant_name} actual world size does not match the configured world."
        )
        assert int(item["steps_completed"]) >= 1 and int(item["end_step"]) >= 1, (
            f"{variant_name} did not complete a real training step."
        )
        assert int(item["micro_batch_size"]) >= 1, f"{variant_name} micro batch must be positive."
        assert int(item["gradient_accumulation_steps"]) >= 1, f"{variant_name} accumulation steps must be positive."
        assert int(item["effective_global_batch_size"]) == int(item["configured_global_batch_size"]), (
            f"{variant_name} configured global batch does not match actual DP × micro batch × accumulation."
        )


apply_recipe_config(globals())
