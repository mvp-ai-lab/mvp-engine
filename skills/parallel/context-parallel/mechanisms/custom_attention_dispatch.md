# Custom Attention Dispatch

Use when the model wraps attention, overrides `forward`, calls a custom attention
interface, or uses external modules not reached only by `CPPlanSpec` module rules.

This file owns proof that the installed attention execution path reaches
CP-compatible dispatch. It does not own base `CPPlanSpec` / `CPAction` selection,
Q/K/V topology math, or gradient SUM order.

## Invariant

- `CPPlanSpec.rules` select the runtime classes that actually consume CP-sharded
  hidden states (`ModuleSelector` path or module type + `CPAction.qkv_layout`).
- The installed attention forward path reaches CP-compatible dispatch
  (`ulysses_sp` via `AttentionInterface` after `apply_cp_plan`).
- Metadata passed into dispatch matches the layout consumed by that dispatch.
- When the model calls Transformers `create_causal_mask`, the CP backend is
  registered on both `AttentionInterface` and `AttentionMaskInterface`.
- A dense local 2D padding mask remains available to the CP attention path on
  every context rank. Do not let an all-one local chunk return `None` while a
  sibling rank keeps a mask, because that can diverge collective control flow.
- A mask-free path is acceptable only when complete global packed/varlen
  topology is passed explicitly and exercised at runtime.

## Test Catalog

- Contract tests must check executable binding or a runtime probe, not only the
  presence of class names or marker strings.
- Accepted evidence includes instance-local `forward` binding, a patched
  installer that binds an adapter, inspectable `build_cp_plan_spec` /
  `CPPlanSpec` rules before `parallelize_model(...)`, or a structured probe that
  observes the CP dispatch path and reports the observed class names.
- Class-level monkeypatches are risky because they can leak across instances and
  should be rejected unless the recipe documents why they are isolated.
- For dense Transformers paths, set `CP_ATTENTION_MASK_BACKEND` in
  `recipe_config.py` to the same backend registered by the CP attention runtime,
  and set `CP_ATTENTION_MASK_INSTALLER` to its production registration
  function. The contract requires inspectable attention and mask registrations,
  invokes the installer, then sends both all-one and padded local 2D masks
  through the actual registered function. Test-only installers are rejected.

## Catalog Test

Enable `tests/contract/attention_dispatch.py`. Set
`CP_ATTENTION_CLASS_NAMES` in the sibling recipe-owned `recipe_config.py`. Also enable
`tests/smoke/hooks/attention_dispatch.py` when the model uses an external
attention interface or wrapper that source inspection cannot prove. Copy that
file into the recipe-local `smoke/` assertion directory, keep it byte-identical,
and set its class names and required kwargs in `recipe_config.py`. Dynamic
provider rules are acceptable if the configured class names remain inspectable.

## Validation Targets

- `CPPlanSpec` selects classes but attention still calls the stock path.
- Source contains the right marker names but no binding to runtime modules.
- CP-off works and CP-on fails inside a model-family attention wrapper.
- Attention dispatch is registered, but `create_causal_mask` silently drops
  padding because the matching mask interface is absent.
- One context rank sees an all-one local mask and skips a branch that sibling
  ranks with padding still execute.
