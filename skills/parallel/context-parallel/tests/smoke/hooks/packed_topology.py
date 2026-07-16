"""Runtime packed-topology smoke assertions.

Test metadata:
- id: cp.smoke.packed_topology
- layer: smoke
- applies_when:
  - Q/K/V length is only observable at the attention runtime boundary
- resources:
  gpu: true when the attention boundary exists only in the real forward path
- installs_to:
  copy to recipes/<recipe>/tests/skills/context-parallel/smoke/packed_topology.py
"""

from __future__ import annotations

from collections.abc import Mapping

from common import apply_recipe_config, as_int_list

from mvp_engine.testing.smoke import smoke_assertion

PACKED_TOPOLOGY_CLASS_NAMES: tuple[str, ...] = ()
PACKED_TOPOLOGY_EXTRACTOR = None
_OBS_ATTR = "_cp_smoke_packed_topology_observations"
_WRAPPED_ATTR = "_cp_smoke_packed_topology_wrapped"


@smoke_assertion(
    id="cp.smoke.packed_topology.install",
    phase="before_train_end",
    checks="Installs wrappers around configured attention modules to collect runtime cu-seqlens/QKV evidence.",
    failure_means="The smoke test cannot prove packed topology matches the actual attention boundary.",
    repair="Fill PACKED_TOPOLOGY_CLASS_NAMES and PACKED_TOPOLOGY_EXTRACTOR for this recipe's attention signature.",
)
def assert_before_train_end(engine) -> None:
    """Wrap attention modules and collect recipe-local topology evidence."""
    assert PACKED_TOPOLOGY_CLASS_NAMES, "Fill PACKED_TOPOLOGY_CLASS_NAMES before enabling this smoke assertion."
    assert callable(PACKED_TOPOLOGY_EXTRACTOR), "Fill PACKED_TOPOLOGY_EXTRACTOR with a callable evidence extractor."
    observations: list[dict[str, object]] = []
    setattr(engine, _OBS_ATTR, observations)

    matched = 0
    for module in engine.model.modules():
        class_name = module.__class__.__name__
        if class_name not in PACKED_TOPOLOGY_CLASS_NAMES:
            continue
        matched += 1
        if getattr(module, _WRAPPED_ATTR, False):
            continue

        original_forward = module.forward

        def wrapped_forward(*args, __class_name=class_name, __module=module, __original=original_forward, **kwargs):
            evidence = _extract_topology_evidence(__module, args, kwargs)
            for item in evidence:
                item.setdefault("class_name", __class_name)
                observations.append(item)
            return __original(*args, **kwargs)

        module.forward = wrapped_forward
        setattr(module, _WRAPPED_ATTR, True)

    assert matched > 0, (
        f"No runtime attention modules matched PACKED_TOPOLOGY_CLASS_NAMES={PACKED_TOPOLOGY_CLASS_NAMES}."
    )


@smoke_assertion(
    id="cp.smoke.packed_topology.matches_qkv",
    phase="forward_step_end",
    checks="Verifies observed packed/varlen metadata matches the Q/K/V length consumed by attention.",
    failure_means="Attention may receive local Q/K/V with global topology, or post-gather Q/K/V with local topology.",
    repair="Rebuild, slice, or gather cu-seqlens metadata in the same layout as the attention Q/K/V tensors.",
)
def assert_forward_step_end(engine) -> None:
    """Validate topology evidence collected during attention forward calls."""
    observations = list(getattr(engine, _OBS_ATTR, ()))
    assert observations, "No packed-topology evidence was observed during forward_step."

    for observation in observations:
        assert "extractor_error" not in observation, observation["extractor_error"]
        if "local_qkv_length" in observation and "context_size" in observation:
            assert_ulysses_pregather_topology_matches_global_qkv(
                observation["cu_seqlens"],
                int(observation["local_qkv_length"]),
                int(observation["context_size"]),
                name=str(observation.get("name", "cu_seqlens")),
            )
            continue
        assert "qkv_length" in observation, (
            "Packed-topology evidence must include qkv_length for a post-gather attention boundary, "
            "or local_qkv_length plus context_size for a pre-Ulysses local-QKV boundary."
        )
        assert_packed_topology_matches_flattened_qkv(
            observation["cu_seqlens"],
            int(observation["qkv_length"]),
            name=str(observation.get("name", "cu_seqlens")),
        )


def assert_packed_topology_matches_flattened_qkv(cu_seqlens, qkv_length: int, *, name: str = "cu_seqlens") -> None:
    """Verify packed/varlen topology matches the Q/K/V tensor passed to attention."""
    values = as_int_list(cu_seqlens)
    assert len(values) >= 2, f"{name} must contain at least two entries."
    assert values[0] == 0, f"{name} must start with 0."
    assert all(curr >= prev for prev, curr in zip(values, values[1:])), f"{name} must be monotonically increasing."
    assert values[-1] == int(qkv_length), (
        f"{name}[-1] must match flattened Q/K/V length consumed by this attention call. "
        "Validate post-gather length when a CP wrapper gathers Q/K/V before attention."
    )


def assert_ulysses_pregather_topology_matches_global_qkv(
    cu_seqlens,
    local_qkv_length: int,
    context_size: int,
    *,
    name: str = "cu_seqlens",
) -> None:
    """Verify global topology at a pre-Ulysses local Q/K/V boundary."""
    assert int(context_size) > 1, "context_size must be active."
    assert int(local_qkv_length) > 0, "local_qkv_length must be positive."
    expected_global_length = int(local_qkv_length) * int(context_size)
    assert_packed_topology_matches_flattened_qkv(cu_seqlens, expected_global_length, name=name)


def _extract_topology_evidence(module, args: tuple, kwargs: dict) -> list[dict[str, object]]:
    try:
        raw = PACKED_TOPOLOGY_EXTRACTOR(module=module, args=args, kwargs=kwargs)
    except Exception as exc:  # noqa: BLE001 - report extractor failures through the phase assertion.
        return [{"extractor_error": f"PACKED_TOPOLOGY_EXTRACTOR failed: {exc!r}"}]

    if raw is None:
        return []
    if isinstance(raw, Mapping):
        return [dict(raw)]
    return [dict(item) for item in raw]


apply_recipe_config(globals())
