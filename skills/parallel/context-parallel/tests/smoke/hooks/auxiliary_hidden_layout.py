"""Runtime auxiliary-hidden layout smoke assertions.

Test metadata:
- id: cp.smoke.auxiliary_hidden_layout
- layer: smoke
- applies_when:
  - auxiliary hidden tensors enter the LLM beside inputs_embeds
- resources:
  gpu: true when tensors are only observable in the real forward path
- installs_to:
  copy to recipes/<recipe>/tests/skills/context-parallel/smoke/auxiliary_hidden_layout.py
"""

from __future__ import annotations

from collections.abc import Mapping

from mvp_engine.testing.smoke import smoke_assertion


AUXILIARY_HIDDEN_EXTRACTOR = None
_OBS_ATTR = "_cp_smoke_auxiliary_hidden_observations"
_WRAPPED_ATTR = "_cp_smoke_auxiliary_hidden_wrapped"


@smoke_assertion(
    id="cp.smoke.auxiliary_hidden_layout.install",
    phase="before_train_end",
    checks="Wraps model.forward to collect runtime inputs_embeds and auxiliary hidden tensors.",
    failure_means="The smoke test cannot prove auxiliary hidden tensors share the LLM input layout.",
    repair="Fill AUXILIARY_HIDDEN_EXTRACTOR for this model's forward signature.",
)
def assert_before_train_end(engine) -> None:
    """Wrap model.forward before the first train step."""
    assert callable(AUXILIARY_HIDDEN_EXTRACTOR), "Fill AUXILIARY_HIDDEN_EXTRACTOR with a callable extractor."
    observations: list[dict[str, object]] = []
    setattr(engine, _OBS_ATTR, observations)

    model = engine.model
    if getattr(model, _WRAPPED_ATTR, False):
        return

    original_forward = model.forward

    def wrapped_forward(*args, **kwargs):
        result = original_forward(*args, **kwargs)
        observations.extend(_extract_auxiliary_observations(args, kwargs, result))
        return result

    model.forward = wrapped_forward
    setattr(model, _WRAPPED_ATTR, True)


@smoke_assertion(
    id="cp.smoke.auxiliary_hidden_layout.matches_inputs",
    phase="forward_step_end",
    checks="Verifies auxiliary hidden tensors share the runtime inputs_embeds sequence length.",
    failure_means="Auxiliary hidden states may still be global, padded, or otherwise misaligned with local LLM input.",
    repair="Gather/scatter or select auxiliary hidden tensors into the same local sequence layout as inputs_embeds.",
)
def assert_forward_step_end(engine) -> None:
    """Validate auxiliary hidden observations collected during model.forward."""
    observations = list(getattr(engine, _OBS_ATTR, ()))
    assert observations, "No auxiliary hidden layout evidence was observed during forward_step."

    for observation in observations:
        assert "extractor_error" not in observation, observation["extractor_error"]
        assert_auxiliary_hidden_layout(observation["inputs_embeds"], observation["auxiliary_tensors"])


def assert_auxiliary_hidden_layout(inputs_embeds, auxiliary_tensors: dict[str, object]) -> None:
    """Verify auxiliary hidden tensors share inputs_embeds sequence length."""
    expected_seq = int(inputs_embeds.shape[1])
    for name, tensor in auxiliary_tensors.items():
        actual_seq = int(tensor.shape[1])
        assert actual_seq == expected_seq, (
            f"{name} sequence length {actual_seq} must match inputs_embeds sequence length {expected_seq}."
        )


def _extract_auxiliary_observations(args: tuple, kwargs: dict, result) -> list[dict[str, object]]:
    try:
        raw = AUXILIARY_HIDDEN_EXTRACTOR(args=args, kwargs=kwargs, result=result)
    except Exception as exc:  # noqa: BLE001 - report extractor failures through the phase assertion.
        return [{"extractor_error": f"AUXILIARY_HIDDEN_EXTRACTOR failed: {exc!r}"}]

    if raw is None:
        return []
    if isinstance(raw, Mapping):
        return [dict(raw)]
    return [dict(item) for item in raw]
