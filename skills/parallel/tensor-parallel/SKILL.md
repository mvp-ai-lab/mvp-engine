---
name: tensor-parallel
description: Add, review, update, and validate recipe-local tensor-parallel
  plans via ParallelPlanProvider, TPPlanSpec rules, and compatible mesh config
  for mvp-engine models.
---

# Tensor Parallel

## Goal

Add tensor parallelism without changing model math:

- implement a recipe-local `ParallelPlanProvider.build_tp_plan_spec(model)`;
- express TP with `TPPlanSpec` / `ModuleRuleSpec` / `TPAction` / `TPPlacement`;
- attach optional per-action `postprocess` only when sharding changes module-local
  runtime metadata;
- TP is activated by the resolved `ParallelMesh` (`parallel.mesh.tensor > 1`);
  there is no `tensor_parallel.enabled` flag;
- call `parallelize_model(model, mesh, config, provider)` and return
  `(model, ParallelPlan)` from `prepare_model()`.

The repo runtime contract is fixed:

1. `mvp_engine/distributed/parallelize.py` builds a bound plan via
   `ParallelPlanProvider`, then applies CP → TP → DP.
2. `mvp_engine/distributed/tp/plan.py` builds `TPPlan` from
   `provider.build_tp_plan_spec(model)` when the resolved tensor mesh dimension
   is greater than one.
3. `mvp_engine/distributed/tp/tp.py` applies placements with
   `parallelize_module(...)`, then runs each action's optional `postprocess`.

Recipe TP intent is expressed only through `ParallelPlanProvider.build_tp_plan_spec`
returning a `TPPlanSpec` of `ModuleRuleSpec` / `TPAction` / `TPPlacement` values,
optionally with per-action `postprocess` callables.

## Required Inputs

Identify these before editing:

- target recipe path;
- top-level model class used by training;
- model builder and `prepare_model()` path (must return `(model, ParallelPlan)`);
- recipe-local `ParallelPlanProvider` (or where one must be added);
- repeated module classes containing TP-covered linears;
- direct child names of target `nn.Linear` modules;
- forward code that reshapes, splits, indexes, or caches head/expert metadata;
- dataset or dataloader sharding code, including any `RuntimeContext`,
  `DataLoadMesh`, sampler, or rank/world-size logic;
- current `parallel.mesh` values and intended TP size;
- recipe-local `tests/test_structure.py` and `tests/test_smoke.py`.

Ask the user only if TP size, available devices, or target module ownership
cannot be derived from the task.

## Workflow

### 1. Locate Runtime Integration

Search the recipe first:

```bash
rg -n "ParallelPlanProvider|build_tp_plan_spec|TPPlanSpec|parallelize_model|parallel.mesh" recipes/<recipe>
rg -n "RuntimeContext|DataLoadMesh|device_mesh|dp_dims|DistributedSampler|rank|world_size" recipes/<recipe>
rg -n "q_proj|k_proj|v_proj|out_proj|fc1|fc2|gate_proj|up_proj|down_proj" recipes/<recipe>
```

Find:

- where the top-level model class is defined or subclassed;
- where `parallelize_model(...)` is called and which provider is passed;
- which repeated block classes contain attention, MLP, projector, expert, or
  head linears;
- whether dataloading shards samples by all global ranks or only by data-parallel
  mesh dimensions;
- whether FSDP wrap rules or prefetch plans live on the same provider.

### 2. Draft The TP Plan Spec

Build `TPPlanSpec` rules as:

```python
from mvp_engine.distributed.core.rules import ModuleRuleSpec, ModuleSelector
from mvp_engine.distributed.tp import TPAction, TPPlacement, TPPlanSpec

def build_tp_plan_spec(self, model: nn.Module) -> TPPlanSpec:
    return TPPlanSpec(
        rules=(
            ModuleRuleSpec(
                name="decoder_layer_tp",
                selector=ModuleSelector(module_type="<RuntimeBlockClass>"),
                action=TPAction(
                    placements=(
                        TPPlacement("q_proj", "col"),
                        TPPlacement("k_proj", "col"),
                        TPPlacement("v_proj", "col"),
                        TPPlacement("o_proj", "row"),
                    ),
                    postprocess=None,  # or a callable(module, tp_mesh)
                ),
                expect="one_or_more",
            ),
        ),
    )
```

Rules:

- select modules by exact path or runtime class name / type;
- placement names must be direct children of the selected module;
- `"col"` / `"row"` placements require `nn.Linear`;
- `"sequence"` placements are sequence-parallel only (see sequence-parallel skill);
- plan values are `"col"`, `"row"`, or `"sequence"` only.
- declare `TPPlanSpec.parameter_grad_sums` with `ParameterGradSumAction` for
  replicated parameters whose gradients are partial per TP rank (per-head norms
  such as Qwen3 `q_norm` / `k_norm` consuming column-sharded Q/K slices);
  read `references/tp_rules.md` "Parameter Gradient SUMs Under TP" for the
  do/don't list — block-boundary layer norms, final norms, embeddings, and
  LM heads are rank-identical and must NOT be declared (SUM would scale them
  by the TP size).

Read `references/tp_rules.md` for attention, MLP, VLM, MoE, and metadata notes.
Treat code under `mvp_engine/distributed/tp/` as source of truth if anything
diverges.

### 3. Wire Provider And Engine

Implement all provider methods required by `ParallelPlanProvider` on one recipe
object (TP, FSDP, DDP, CP, prefetch). Example call shape:

```python
from mvp_engine.distributed import ParallelPlan, parallelize_model

def prepare_model(self) -> tuple[torch.nn.Module, ParallelPlan]:
    model = ...
    return parallelize_model(
        model,
        self.parallel_mesh,
        {
            "data_parallel": {
                "gradient_reduction": "sum",  # or "mean"; required
                # "fsdp_backend_args": {"mp_policy": ..., "reshard_after_forward": ...},
            },
            "tensor_parallel": {
                "sequence_parallel": False,
            },
        },
        provider=self.parallel_plan_provider,  # recipe-local ParallelPlanProvider
    )
```

Engine contract: `Engine.prepare_model` must return `(model, ParallelPlan)`;
`before_train` unpacks into `self.model` and `self.parallel_plan`.

### 4. Add Postprocessors Only When Needed

Set `TPAction.postprocess` only when module-local metadata must change after TP
sharding. Common examples:

- attention modules cache `num_heads`, `num_key_value_heads`, or `all_head_size`;
- MoE or routed modules cache local expert counts;
- forward code uses `view`, `reshape`, `split`, loops, or indexing based on
  global head/expert/hidden dimensions.

Keep postprocessors local and idempotent. Mutate module runtime fields, not the
global config. Signature: `Callable[[nn.Module, Any], None]` (module, tp mesh).

### 5. Update Mesh Config

Set `parallel.mesh.tensor` to the desired TP size. An active tensor mesh requires
a non-empty `TPPlan`. FSDP2 requires an active `shard` mesh dimension; pure TP
without FSDP2 is rejected by aggregate plan validation, so `parallel.mesh.shard`
must be greater than one when `tensor > 1`.

Preserve the intended data-parallel product:

```yaml
parallel:
  mesh:
    replicate: <D>
    shard: <S>
    tensor: <T>
```

Data-loading rules:

- all ranks in the same `tensor` group must read the same samples and
  micro-batches;
- `tensor` is model-parallel, not data-parallel, and must not multiply global
  batch size or dataset slots;
- shard data only over data-parallel dimensions, normally `replicate` and
  FSDP2 `shard`;
- exclude `tensor` and any other non-data-parallel dimensions such as `context`
  from dataloader sharding;
- when using `mvp_dataset`, pass a `device_mesh` plus `dp_dims` that excludes
  `tensor`, or provide an equivalent sampler/loader guarantee.

## Validation

### Soft Validation

Review the modified recipe without running tests:

- a real `ParallelPlanProvider` supplies `build_tp_plan_spec`;
- `prepare_model` calls `parallelize_model(..., provider=...)` and returns
  `(model, plan)`;
- an active tensor mesh (`parallel.mesh.tensor > 1`) resolves to a built
  `TPPlan`;
- selectors resolve to the intended modules; placement names are direct children;
- plan styles are valid and match expansion/merge semantics;
- replicated parameters with rank-partial gradients (per-head Q/K norms) are
  declared in `parameter_grad_sums`; rank-identical parameters (layer norms,
  final norm, embeddings, LM head) are not declared;
- postprocess callables, if present, are idempotent and mutate only local
  runtime metadata;
- FSDP wrap / prefetch plans share the same provider when used together;
- mesh `replicate`, `shard`, and `tensor` are compatible with the intended world
  size;
- dataloading uses identical samples for ranks that differ only on the `tensor`
  mesh dimension;
- global batch accounting excludes `tensor` and includes only data-parallel
  dimensions such as `replicate` and `shard`;
- TP intent stays in the recipe provider `TPPlanSpec` (no generic TP DSL and no
  unsolicited `mvp_engine/` runtime change);
- structure or smoke checks are not reported as completed sharding-impact
  validation.

### Hard Validation

Copy and adapt `references/asserts.py` into:

```text
recipes/<recipe>/tests/skills/tensor-parallel/asserts.py
```

The template already targets `ParallelPlanProvider` / `TPPlanSpec`; adapt
paths and selectors to the recipe.

Ensure the recipe has `tests/test_structure.py` and `tests/test_smoke.py`; use
`tests/templates/` if missing.

Run in fresh subagents, in order, stopping on first failure:

```bash
pytest recipes/<recipe>/tests/test_structure.py -q
pytest recipes/<recipe>/tests/test_smoke.py -q --config-override parallel.mesh.tensor=2
```

Also supply a compatible shard override if the base config has `shard: 1`.

Add optional sharding impact validation when the task requires proof of local
shard shapes. Use a recipe-local file such as:

```text
recipes/<recipe>/tests/skills/tensor-parallel/test_sharding_impact.py
```

The impact test should compare TP-covered parameter local shapes against
pre-parallel reference shapes under the active tensor mesh.

Add optional numerical impact validation when the task requires proof that TP
preserves model semantics. Use a recipe-local file such as:

```text
recipes/<recipe>/tests/skills/tensor-parallel/test_loss_parity_impact.py
```

The impact test should run the same deterministic batch through TP-off and
TP-on models and compare loss or logits within recipe-appropriate tolerances.
Use eval mode, fixed seeds, no optimizer step, identical weights, and the same
mixed precision policy where feasible.

Add a dataloader identity impact test when changing recipe data loading: within
one `tensor` group, assert sample ids or a stable batch fingerprint are identical
across tensor ranks, while data-parallel ranks receive distinct slots.

## Output

- State which model, provider, and config files changed.
- Summarize the TP plan by selector / runtime module class.
- State whether TP postprocessors were added and why.
- State final mesh settings and `tensor_parallel` config.
- State how dataloader sharding preserves identical batches within tensor groups.
- Report soft validation and hard validation status.
- Call out any remaining gap, such as no TP-active smoke run, no local-shape
  impact validation, or no loss-parity validation.

## Read On Demand

- `mvp_engine/distributed/tp/plan.py`, `tp/tp.py`, `core/provider.py`,
  `parallelize.py`: source-of-truth runtime contract.
- `references/asserts.py`: recipe-local hard-validation assertion template for
  plan-provider APIs.
- `references/tp_rules.md`: TP plan, postprocessor, mesh, and impact rules.
