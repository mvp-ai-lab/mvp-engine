---
name: fsdp2-prefetching
description: Add, review, update, and validate recipe-local FSDP2 custom
  prefetching via ParallelPlanProvider.build_fsdp_prefetch_plan and
  FSDPPrefetchPlan for models whose wrapped module order needs explicit edges.
---

# FSDP2 Prefetching

## Goal

Add a model-local FSDP2 prefetch plan without changing model math:

- implement `ParallelPlanProvider.build_fsdp_prefetch_plan(model)`;
- return a typed `FSDPPrefetchPlan(apply=..., strategy=...)`;
- enable it with `data_parallel.fsdp_prefetch=true` in the plan config passed to
  `parallelize_model`;
- install only prefetch edges between real FSDP2-wrapped modules;
- keep wiring local to the recipe provider / model implementation.

The repo runtime contract is fixed:

1. `mvp_engine/distributed/dp/_fsdp_plan.py` calls
   `provider.build_fsdp_prefetch_plan(model)` when
   `data_parallel.fsdp_prefetch` is true and stores the result on `FSDPPlan`.
2. `mvp_engine/distributed/dp/fsdp.py` applies FSDP wrapping, then runs
   `plan.prefetch.apply(model)` when a prefetch plan is present.

Recipe prefetch intent is expressed only through
`ParallelPlanProvider.build_fsdp_prefetch_plan` returning an `FSDPPrefetchPlan`,
enabled by `data_parallel.fsdp_prefetch=true` in the plan config.

## Required Inputs

Identify these before editing:

- target recipe path;
- top-level model class used by training;
- model builder and `prepare_model()` path (must return `(model, ParallelPlan)`);
- recipe-local `ParallelPlanProvider` and its `build_fsdp_plan_spec` wrap rules;
- FSDP2 wrap targets from provider `FSDPPlanSpec` rules (`FSDPAction(wrap=True, ...)`);
- top-level `forward()` and key submodule `forward()` execution order;
- whether the model has branches, cross-layer jumps, shared blocks, mixture
  layers, TP plan rules, or high-precision FSDP module groups;
- recipe-local `tests/test_structure.py` and `tests/test_smoke.py`.

Ask the user only if the real wrapped modules or execution order cannot be
derived from the recipe.

## Workflow

### 1. Locate FSDP2 Integration

Search the recipe first:

```bash
rg -n "build_fsdp_prefetch_plan|FSDPPrefetchPlan|build_fsdp_plan_spec|fully_shard|parallelize_model" recipes/<recipe>
rg -n "fsdp_prefetch|set_modules_to_.*prefetch|FSDPAction" recipes/<recipe>
```

Find:

- the recipe `ParallelPlanProvider`;
- where FSDP2 wrapping is triggered through `parallelize_model(...)`;
- which modules `FSDPPlanSpec` wraps (`FSDPAction(wrap=True, ...)`);
- whether TP / CP plan methods already live on the same provider.

### 2. Map Runtime Order

Read the real forward path and write down the wrapped modules in execution
order. Use the actual module instances that exist after construction, not names
guessed from config.

Only include modules wrapped by FSDP2. Do not add edges to helper modules,
unwrapped projections, dataclass containers, or modules selected with
`FSDPAction(wrap=False)` (ignored params).

Read `references/prefetch_rules.md` when branch transitions or sequential edge
selection is not obvious. Prefer `mvp_engine/distributed/dp/` if anything
diverges.

### 3. Add The Prefetch Plan

Add the smallest recipe-local callable and return it from the provider:

```python
from mvp_engine.distributed.dp import FSDPPrefetchPlan

def apply_fsdp2_custom_prefetching_for_<model_name>(model: nn.Module) -> None:
    if getattr(model, "_fsdp2_prefetching_configured", False):
        return

    ...
    current_layer.set_modules_to_forward_prefetch([next_layer])
    next_layer.set_modules_to_backward_prefetch([current_layer])

    model._fsdp2_prefetching_configured = True


def build_fsdp_prefetch_plan(self, model: nn.Module) -> FSDPPrefetchPlan | None:
    return FSDPPrefetchPlan(
        apply=apply_fsdp2_custom_prefetching_for_<model_name>,
        strategy="custom",
    )
```

Enable in the plan config passed to `parallelize_model`:

```python
{
    "data_parallel": {
        "gradient_reduction": "sum",  # or "mean"; required
        "fsdp_prefetch": True,
        # "additional_args": {"mp_policy": ..., "reshard_after_forward": ...},
    },
}
```

When `fsdp_prefetch=true`, `build_fsdp_prefetch_plan` must return an
`FSDPPrefetchPlan` (not `None`). Keep TP, FSDP, CP, and prefetch methods on the
same provider object.

### 4. Keep The Wiring Local

Use explicit loops and branches that mirror the model layout. Avoid:

- `torch.fx`, tracing, or graph analysis;
- generic prefetch registries or DSLs;
- edits to `mvp_engine/` unless the user explicitly asks for runtime changes.

`data_parallel.fsdp_prefetch` is the supported enable flag for the plan builder;
do not invent alternate YAML edge lists.

## Validation

### Soft Validation

Review the modified recipe without running tests:

- provider implements `build_fsdp_prefetch_plan` and returns `FSDPPrefetchPlan`
  when prefetch is enabled;
- `data_parallel.fsdp_prefetch=true` in the plan config for prefetch-active runs;
- `prepare_model` calls `parallelize_model(..., provider=...)` and returns
  `(model, plan)`;
- FSDP wrap rules still select the expected modules;
- all prefetch targets are real wrapped modules and follow actual forward order;
- backward edges follow the reverse dependency order and are intentionally
  minimal;
- the apply callable is idempotent and safe to call twice;
- TP and FSDP plans share the same provider when both are present;
- prefetch intent stays in the recipe provider `FSDPPrefetchPlan` (no unsolicited
  `mvp_engine/` runtime change);
- structure or smoke checks are not reported as completed prefetch-edge impact
  validation.

### Hard Validation

Copy and adapt `references/asserts.py` into:

```text
recipes/<recipe>/tests/skills/fsdp2-prefetching/asserts.py
```

The template already targets `FSDPPrefetchPlan` / `build_fsdp_prefetch_plan`;
adapt paths and selectors to the recipe.

Ensure the recipe has `tests/test_structure.py` and `tests/test_smoke.py`; use
`tests/templates/` if missing.

Run in fresh subagents, in order, stopping on first failure:

```bash
pytest recipes/<recipe>/tests/test_structure.py -q
pytest recipes/<recipe>/tests/test_smoke.py -q
```

Run smoke with an FSDP2-active config or override, for example a shard mesh
greater than one, and plan config with `data_parallel.fsdp_prefetch=true`.

Add optional impact validation when the task requires proof of installed edge
identity. Use a recipe-local file such as:

```text
recipes/<recipe>/tests/skills/fsdp2-prefetching/test_prefetch_edges_impact.py
```

The impact test should build the real FSDP2-wrapped model, resolve expected
module paths to live module objects, and compare forward/backward prefetch
targets by object identity.

## Output

- State which provider / model file and apply callable were updated.
- State how `fsdp_prefetch` is enabled in the plan config.
- Summarize the main forward and backward prefetch edges.
- Report soft validation and hard validation status.
- Call out any remaining gap, such as no FSDP2 smoke run or no edge-identity
  impact validation.

## Read On Demand

- `mvp_engine/distributed/dp/_fsdp_plan.py`, `dp/fsdp.py`, `core/provider.py`,
  `parallelize.py`: source-of-truth prefetch contract.
- `references/asserts.py`: recipe-local hard-validation assertion template for
  plan-provider APIs.
- `references/prefetch_rules.md`: edge selection rules and compact examples.
