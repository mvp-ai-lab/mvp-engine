"""Runtime model-family ownership smoke assertions.

Test metadata:
- id: cp.smoke.model_family_ownership
- layer: smoke
- applies_when:
  - a model claims native-local handling for CP-sliced media/model-family fields
- resources:
  gpu: true when native-local behavior is only observable in real forward
- installs_to:
  copy to recipes/<recipe>/tests/skills/context-parallel/smoke/model_family_ownership.py
"""

from __future__ import annotations

from collections.abc import Mapping

from common import apply_recipe_config

from mvp_engine.testing.smoke import smoke_assertion

MODEL_FAMILY_FIELDS: tuple[str, ...] = ()
OPTIONAL_MODEL_FAMILY_FIELDS: tuple[str, ...] = ()
MODEL_FAMILY_NATIVE_LOCAL_FORWARD = False
MODEL_FAMILY_FORWARD_EXTRACTOR = None
MODEL_FAMILY_LOCAL_PROBE = None
_OBS_ATTR = "_cp_smoke_model_family_observations"
_WRAPPED_ATTR = "_cp_smoke_model_family_wrapped"


@smoke_assertion(
    id="cp.smoke.model_family_ownership.install",
    phase="before_train_end",
    checks="Wraps model.forward to observe CP-sliced model-family fields at runtime.",
    failure_means="The smoke test cannot prove media/model-family fields enter the real forward path.",
    repair=(
        "Fill MODEL_FAMILY_FIELDS with fields that must appear in this smoke batch. Put fields that are "
        "valid but absent from the selected smoke sample in OPTIONAL_MODEL_FAMILY_FIELDS."
    ),
)
def assert_before_train_end(engine) -> None:
    """Wrap model.forward before the first train step."""
    assert MODEL_FAMILY_FIELDS or OPTIONAL_MODEL_FAMILY_FIELDS, (
        "Fill MODEL_FAMILY_FIELDS or OPTIONAL_MODEL_FAMILY_FIELDS before enabling this smoke assertion."
    )
    if MODEL_FAMILY_NATIVE_LOCAL_FORWARD:
        assert callable(MODEL_FAMILY_LOCAL_PROBE), (
            "MODEL_FAMILY_NATIVE_LOCAL_FORWARD requires a runtime MODEL_FAMILY_LOCAL_PROBE."
        )
    observations: list[dict[str, object]] = []
    setattr(engine, _OBS_ATTR, observations)

    model = engine.model
    if getattr(model, _WRAPPED_ATTR, False):
        return

    original_forward = model.forward

    def wrapped_forward(*args, **kwargs):
        result = original_forward(*args, **kwargs)
        observations.append(_extract_forward_observation(args, kwargs, result))
        return result

    model.forward = wrapped_forward
    setattr(model, _WRAPPED_ATTR, True)


@smoke_assertion(
    id="cp.smoke.model_family_ownership.observed",
    phase="forward_step_end",
    checks="Verifies configured model-family fields were observed in the real model forward path.",
    failure_means="Engine-side CP slicing may not be connected to model-side media/model-family consumption.",
    repair=(
        "Route local media/model-family tensors through the patched model forward, or add native-local runtime proof."
    ),
)
def assert_forward_step_end(engine) -> None:
    """Verify model-family fields were consumed by model.forward."""
    observations = list(getattr(engine, _OBS_ATTR, ()))
    assert observations, "model.forward was not observed during forward_step."

    for observation in observations:
        assert "extractor_error" not in observation, observation["extractor_error"]

    observed_fields = set().union(*(set(observation.get("fields", ())) for observation in observations))
    missing = sorted(set(MODEL_FAMILY_FIELDS) - observed_fields)
    assert not missing, f"Model forward did not observe configured model-family fields: {missing}."

    if MODEL_FAMILY_LOCAL_PROBE is not None:
        assert callable(MODEL_FAMILY_LOCAL_PROBE), "MODEL_FAMILY_LOCAL_PROBE must be callable when set."
        result = MODEL_FAMILY_LOCAL_PROBE(engine=engine, observations=observations)
        if isinstance(result, Mapping):
            assert result.get("native_local_forward") is True, "MODEL_FAMILY_LOCAL_PROBE did not pass."
        else:
            assert bool(result), "MODEL_FAMILY_LOCAL_PROBE did not pass."


def _extract_forward_observation(args: tuple, kwargs: dict, result) -> dict[str, object]:
    if MODEL_FAMILY_FORWARD_EXTRACTOR is not None:
        try:
            extracted = MODEL_FAMILY_FORWARD_EXTRACTOR(args=args, kwargs=kwargs, result=result)
        except Exception as exc:  # noqa: BLE001 - report extractor failures through the phase assertion.
            return {"extractor_error": f"MODEL_FAMILY_FORWARD_EXTRACTOR failed: {exc!r}"}
        if isinstance(extracted, Mapping):
            return dict(extracted)
        return {"fields": tuple(extracted or ())}
    candidate_fields = tuple(dict.fromkeys((*MODEL_FAMILY_FIELDS, *OPTIONAL_MODEL_FAMILY_FIELDS)))
    return {"fields": tuple(field for field in candidate_fields if field in kwargs)}


apply_recipe_config(globals())
