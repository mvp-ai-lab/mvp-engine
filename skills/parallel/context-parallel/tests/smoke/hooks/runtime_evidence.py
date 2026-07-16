"""Invocation-scoped structured evidence for a real CP smoke step.

Test metadata:
- id: cp.smoke.runtime_evidence
- layer: smoke
- applies_when:
  - every hard CP-on smoke validation used as correctness evidence
- resources:
  gpu: true
- installs_to:
  copy to recipes/<recipe>/tests/skills/context-parallel/smoke/runtime_evidence.py

The caller must create a unique shared directory and pass its absolute path in
``MVP_CP_RUNTIME_EVIDENCE_DIR``. Each worker creates one result file
exclusively, so stale evidence cannot be silently reused. After training
returns, the canonical smoke runner writes a separate assertion receipt bound
to this file's SHA-256 digest.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

import torch
import torch.distributed as dist
from common import (
    apply_recipe_config,
    assert_cp_grad_sync_executed,
    instrument_cp_grad_sync,
)

from mvp_engine.testing.smoke import smoke_assertion

RUNTIME_EVIDENCE_EXTRACTOR = None
RUNTIME_EVIDENCE_REQUIRED_KEYS: tuple[str, ...] = ()
_OBS_ATTR = "_cp_smoke_runtime_evidence"
_CORE_STEP_KEYS = ("effective_tokens", "loss")


@smoke_assertion(
    id="cp.smoke.runtime_evidence.install",
    phase="before_train_end",
    checks="Requires active CP gradient sync and instruments its real reduction path.",
    failure_means="Hard evidence could otherwise report a step without proving CP gradient semantics.",
    repair="Enable CP grad sync and attach it during model parallelization before the smoke train step.",
)
def assert_before_train_end(engine) -> None:
    """Instrument CP sync independently of any optional companion smoke hook."""
    assert engine.parallel_mesh.cp.world_size > 1, "Hard CP smoke evidence requires actual context size > 1."
    cp_config = engine.config.parallel.backend_kwargs.cp
    assert bool(cp_config.grad_sync), "Hard CP smoke evidence requires CP gradient sync to be enabled."
    instrument_cp_grad_sync(engine)


@smoke_assertion(
    id="cp.smoke.runtime_evidence.step",
    phase="optimizer_step_end",
    checks="Captures structured evidence from the completed real optimizer step.",
    failure_means="A passing process exit alone does not prove which step, tokens, loss, or runtime path executed.",
    repair="Expose recipe metrics through RUNTIME_EVIDENCE_EXTRACTOR without changing production code.",
)
def assert_optimizer_step_end(engine, ctx) -> None:
    """Capture one completed-step evidence record."""
    assert bool(ctx.is_step_end), "Optimizer step must run at an accumulation boundary."
    evidence = _default_step_evidence(ctx)
    if RUNTIME_EVIDENCE_EXTRACTOR is not None:
        assert callable(RUNTIME_EVIDENCE_EXTRACTOR), "RUNTIME_EVIDENCE_EXTRACTOR must be callable when set."
        extra = RUNTIME_EVIDENCE_EXTRACTOR(engine=engine, ctx=ctx)
        assert isinstance(extra, Mapping), "RUNTIME_EVIDENCE_EXTRACTOR must return a mapping."
        for key, value in extra.items():
            evidence.setdefault(key, value)

    required_keys = set(_CORE_STEP_KEYS) | set(RUNTIME_EVIDENCE_REQUIRED_KEYS)
    missing = sorted(required_keys - set(evidence))
    assert not missing, f"Runtime evidence is missing configured keys: {missing}."
    json.dumps(evidence, allow_nan=False)
    observations = getattr(engine, _OBS_ATTR, None)
    if observations is None:
        observations = []
        setattr(engine, _OBS_ATTR, observations)
    observations.append(evidence)


@smoke_assertion(
    id="cp.smoke.runtime_evidence.write",
    phase="after_train_end",
    checks="Writes one exclusive per-rank record with the actual mesh, step, and configured recipe evidence.",
    failure_means="Validation evidence is missing, stale, recipe-local, or not bound to the executed mesh and step.",
    repair=(
        "Create a unique shared directory outside the recipe, export its absolute path as "
        "MVP_CP_RUNTIME_EVIDENCE_DIR, and rerun the full smoke command."
    ),
)
def assert_after_train_end(engine) -> None:
    """Write invocation-scoped JSON evidence after the real train path completes."""
    observations = list(getattr(engine, _OBS_ATTR, ()))
    assert observations, "No completed optimizer-step evidence was collected."
    steps_completed = int(engine.train_loop.state.steps_completed)
    assert steps_completed >= 1, "The smoke run did not complete an optimizer step."
    assert_cp_grad_sync_executed(engine)

    raw_output_dir = os.environ.get("MVP_CP_RUNTIME_EVIDENCE_DIR")
    assert raw_output_dir, "Set MVP_CP_RUNTIME_EVIDENCE_DIR to a unique shared evidence directory."
    output_dir = Path(raw_output_dir).expanduser()
    assert output_dir.is_absolute(), "MVP_CP_RUNTIME_EVIDENCE_DIR must be an injected absolute path."
    assert output_dir.is_dir(), "MVP_CP_RUNTIME_EVIDENCE_DIR must exist before workers start."
    recipe_root = Path(__file__).resolve().parents[4]
    resolved_output_dir = output_dir.resolve()
    assert resolved_output_dir != recipe_root and recipe_root not in resolved_output_dir.parents, (
        "MVP_CP_RUNTIME_EVIDENCE_DIR must be outside the recipe tree."
    )

    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    payload = {
        "schema_version": 1,
        "status": "completed",
        "rank": rank,
        "world_size": int(engine.parallel_mesh.global_world_size),
        "step": steps_completed,
        "mesh": _mesh_evidence(engine.parallel_mesh),
        "cp_grad_sync": {
            "calls": int(getattr(engine, "_cp_smoke_grad_sync_calls", 0)),
            "stats": list(getattr(engine, "_cp_smoke_grad_sync_stats", ())),
        },
        "steps": observations,
    }
    result_path = resolved_output_dir / f"rank_{rank}.json"
    with result_path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _default_step_evidence(ctx) -> dict[str, object]:
    outputs = ctx.outputs if isinstance(ctx.outputs, Mapping) else {}
    data = ctx.data if isinstance(ctx.data, Mapping) else {}
    evidence: dict[str, object] = {
        "is_step_end": bool(ctx.is_step_end),
    }
    for source, source_key, target_key in (
        (data, "effective_tokens", "local_effective_tokens"),
        (data, "total_tokens", "local_total_tokens"),
        (outputs, "global_effective_token_count", "effective_tokens"),
        (outputs, "global_total_token_count", "total_tokens"),
        (outputs, "global_loss_sum", "loss_sum"),
    ):
        if source_key in source:
            evidence[target_key] = _json_scalar(source[source_key])

    if "effective_tokens" not in evidence and "local_effective_tokens" in evidence:
        evidence["effective_tokens"] = evidence["local_effective_tokens"]
    if "total_tokens" not in evidence and "local_total_tokens" in evidence:
        evidence["total_tokens"] = evidence["local_total_tokens"]

    if "loss_sum" in evidence and "effective_tokens" in evidence:
        effective_tokens = int(evidence["effective_tokens"])
        assert effective_tokens > 0, "Effective token count must be positive."
        evidence["loss"] = float(evidence["loss_sum"]) / effective_tokens
    elif "loss" in outputs:
        loss = outputs["loss"]
        if not isinstance(loss, torch.Tensor) or loss.numel() == 1:
            evidence["loss"] = _json_scalar(loss)
    return evidence


def _json_scalar(value) -> int | float | bool | str | None:
    if isinstance(value, torch.Tensor):
        assert value.numel() == 1, "Structured runtime scalar evidence must contain one value."
        value = value.detach().cpu().item()
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if hasattr(value, "item"):
        value = value.item()
        if isinstance(value, (bool, int, float)):
            return value
    raise AssertionError(f"Runtime evidence value is not a JSON scalar: {type(value).__name__}.")


def _mesh_evidence(parallel_mesh) -> dict[str, object]:
    summary = parallel_mesh.summary()
    return {
        "dim_names": list(summary["dim_names"]),
        "shape": list(summary["shape"]),
        "roles": summary["roles"],
    }


apply_recipe_config(globals())
