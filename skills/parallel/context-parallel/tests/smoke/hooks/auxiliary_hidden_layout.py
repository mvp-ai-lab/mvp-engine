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

from common import apply_recipe_config

from mvp_engine.testing.smoke import smoke_assertion

AUXILIARY_HIDDEN_EXTRACTOR = None
AUXILIARY_HIDDEN_TARGET_GETTER = None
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

    target = engine.model
    if AUXILIARY_HIDDEN_TARGET_GETTER is not None:
        assert callable(AUXILIARY_HIDDEN_TARGET_GETTER), (
            "AUXILIARY_HIDDEN_TARGET_GETTER must be callable when configured."
        )
        target = AUXILIARY_HIDDEN_TARGET_GETTER(engine=engine)
        assert target is not None and callable(getattr(target, "forward", None)), (
            "AUXILIARY_HIDDEN_TARGET_GETTER must return the module whose forward receives LLM inputs."
        )
    if getattr(target, _WRAPPED_ATTR, False):
        return

    original_forward = target.forward

    def wrapped_forward(*args, **kwargs):
        result = original_forward(*args, **kwargs)
        observations.extend(_extract_auxiliary_observations(args, kwargs, result))
        return result

    target.forward = wrapped_forward
    setattr(target, _WRAPPED_ATTR, True)


@smoke_assertion(
    id="cp.smoke.auxiliary_hidden_layout.matches_inputs",
    phase="forward_step_end",
    checks="Verifies dense auxiliary sequence layout or sparse mask/ordinal ownership at the LLM boundary.",
    failure_means="Auxiliary hidden states may still be global, padded, reordered, or misaligned with local LLM input.",
    repair=(
        "Gather/scatter dense tensors into local sequence layout, or provide sparse tensor/token_mask/token_ordinals "
        "evidence with one ordered row per local auxiliary token."
    ),
)
def assert_forward_step_end(engine) -> None:
    """Validate auxiliary hidden observations collected during model.forward."""
    observations = list(getattr(engine, _OBS_ATTR, ()))
    assert observations, "No auxiliary hidden layout evidence was observed during forward_step."

    for observation in observations:
        assert "extractor_error" not in observation, observation["extractor_error"]
        assert_auxiliary_hidden_layout(observation["inputs_embeds"], observation["auxiliary_tensors"])


def assert_auxiliary_hidden_layout(inputs_embeds, auxiliary_tensors: dict[str, object]) -> None:
    """Verify dense or sparse auxiliary tensors share local token ownership."""
    expected_seq = int(inputs_embeds.shape[1])
    for name, value in auxiliary_tensors.items():
        if isinstance(value, Mapping):
            _assert_sparse_auxiliary_layout(inputs_embeds, name, value)
            continue
        tensor = value
        actual_seq = int(tensor.shape[1])
        assert actual_seq == expected_seq, (
            f"{name} sequence length {actual_seq} must match inputs_embeds sequence length {expected_seq}."
        )


def _assert_sparse_auxiliary_layout(inputs_embeds, name: str, value: Mapping[str, object]) -> None:
    """Verify sparse rows map one-to-one to ordered local token positions."""
    required = {"tensor", "token_mask", "token_ordinal_map", "token_ordinals"}
    missing = sorted(required - set(value))
    assert not missing, f"Sparse auxiliary {name} is missing fields: {missing}."

    tensor = value["tensor"]
    token_mask = value["token_mask"]
    token_ordinal_map = value["token_ordinal_map"]
    token_ordinals = value["token_ordinals"]
    assert int(inputs_embeds.ndim) == 3, "inputs_embeds must have dense [B,S,H] layout."
    assert int(tensor.ndim) == 2 and int(tensor.shape[1]) == int(inputs_embeds.shape[-1]), (
        f"{name} sparse tensor must have [V,H] layout with hidden width {int(inputs_embeds.shape[-1])}."
    )
    assert int(token_mask.ndim) == 2, f"{name} token_mask must have [B,S] layout."
    assert tuple(token_mask.shape) == tuple(inputs_embeds.shape[:2]), (
        f"{name} token_mask shape {tuple(token_mask.shape)} must match local token layout "
        f"{tuple(inputs_embeds.shape[:2])}."
    )
    row_count = int(token_mask.bool().sum().item())
    assert int(tensor.shape[0]) == row_count, (
        f"{name} sparse row count {int(tensor.shape[0])} must match token_mask count {row_count}."
    )
    assert int(token_ordinals.ndim) == 1 and int(token_ordinals.shape[0]) == row_count, (
        f"{name} token_ordinals must contain one global ordinal for every sparse row."
    )
    assert tuple(token_ordinal_map.shape) == tuple(token_mask.shape), (
        f"{name} token_ordinal_map must match token_mask shape {tuple(token_mask.shape)}."
    )
    ordinals = [int(value) for value in token_ordinals.detach().cpu().tolist()]
    mapped_ordinals = [int(value) for value in token_ordinal_map[token_mask.bool()].detach().cpu().tolist()]
    assert mapped_ordinals == ordinals, (
        f"{name} token_ordinals must equal token_ordinal_map at the actual masked local token positions."
    )
    outside = token_ordinal_map[~token_mask.bool()]
    assert not int(outside.numel()) or bool(outside.eq(-1).all().item()), (
        f"{name} token_ordinal_map must use -1 outside auxiliary token positions."
    )
    assert all(value >= 0 for value in ordinals), f"{name} token_ordinals must be non-negative."
    if row_count > 1:
        assert all(right > left for left, right in zip(ordinals, ordinals[1:])), (
            f"{name} token_ordinals must be unique and follow local token order."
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


apply_recipe_config(globals())
