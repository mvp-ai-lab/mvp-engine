"""Runtime attention-dispatch smoke assertions.

Test metadata:
- id: cp.smoke.attention_dispatch
- layer: smoke
- applies_when:
  - attention dispatch cannot be proven by CPPlanSpec selector source metadata
- resources:
  gpu: true when the real model forward path is accelerator-only
- installs_to:
  copy to recipes/<recipe>/tests/skills/context-parallel/smoke/attention_dispatch.py
"""

from __future__ import annotations

from common import apply_recipe_config

from mvp_engine.testing.smoke import smoke_assertion

CP_ATTENTION_CLASS_NAMES: tuple[str, ...] = ()
CP_ATTENTION_REQUIRED_KWARGS: tuple[str, ...] = ()
_OBS_ATTR = "_cp_smoke_attention_dispatch_observations"
_WRAPPED_ATTR = "_cp_smoke_attention_dispatch_wrapped"


@smoke_assertion(
    id="cp.smoke.attention_dispatch.install",
    phase="before_train_end",
    checks="Installs instance-local wrappers around configured attention forward methods.",
    failure_means="The smoke test cannot observe whether configured attention modules execute.",
    repair="Fill CP_ATTENTION_CLASS_NAMES with runtime attention class names and ensure the model is initialized.",
)
def assert_before_train_end(engine) -> None:
    """Wrap configured attention modules before the first train step."""
    assert CP_ATTENTION_CLASS_NAMES, "Fill CP_ATTENTION_CLASS_NAMES before enabling this smoke assertion."
    observations: list[dict[str, object]] = []
    setattr(engine, _OBS_ATTR, observations)

    matched = 0
    for module in engine.model.modules():
        class_name = module.__class__.__name__
        if class_name not in CP_ATTENTION_CLASS_NAMES:
            continue
        matched += 1
        if getattr(module, _WRAPPED_ATTR, False):
            continue

        original_forward = module.forward

        def wrapped_forward(*args, __class_name=class_name, __original=original_forward, **kwargs):
            observations.append(
                {
                    "class_name": __class_name,
                    "arg_count": len(args),
                    "kwarg_names": tuple(sorted(kwargs)),
                }
            )
            return __original(*args, **kwargs)

        module.forward = wrapped_forward
        setattr(module, _WRAPPED_ATTR, True)

    assert matched > 0, f"No runtime attention modules matched CP_ATTENTION_CLASS_NAMES={CP_ATTENTION_CLASS_NAMES}."


@smoke_assertion(
    id="cp.smoke.attention_dispatch.observed",
    phase="forward_step_end",
    checks="Verifies configured attention forward methods were actually executed during the smoke step.",
    failure_means=(
        "CP attention may be only metadata/static wiring; the runtime path did not hit the configured modules."
    ),
    repair=(
        "Patch or route the model so CP-owned sequence/media states execute through CP-compatible attention forward."
    ),
)
def assert_forward_step_end(engine) -> None:
    """Verify attention wrappers observed real forward calls."""
    observations = list(getattr(engine, _OBS_ATTR, ()))
    assert observations, "No configured attention forward call was observed during forward_step."

    observed_classes = {str(observation["class_name"]) for observation in observations}
    missing_classes = sorted(set(CP_ATTENTION_CLASS_NAMES) - observed_classes)
    assert not missing_classes, f"Configured attention classes were not observed: {missing_classes}."

    if CP_ATTENTION_REQUIRED_KWARGS:
        observed_kwargs = set().union(*(set(observation["kwarg_names"]) for observation in observations))
        missing_kwargs = sorted(set(CP_ATTENTION_REQUIRED_KWARGS) - observed_kwargs)
        assert not missing_kwargs, f"Attention calls did not expose required CP kwargs: {missing_kwargs}."


apply_recipe_config(globals())
