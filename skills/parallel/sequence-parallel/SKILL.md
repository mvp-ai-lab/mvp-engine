---
name: sequence-parallel
description: Add, review, update, and validate recipe-local sequence-parallel
  plans that reuse the tensor-parallel mesh via TPPlanSpec sequence placements
  in mvp-engine models.
---

# Sequence Parallel

## Goal

Add Megatron-style sequence parallelism for models that already use tensor
parallelism:

- enable `tensor_parallel.sequence_parallel` together with an active tensor
  mesh (`parallel.mesh.tensor > 1`);
- keep `parallel.mesh.tensor` as the SP size (role `sp` maps to the same dim);
- do not add a separate sequence mesh dimension;
- put sequence placements and col/row placements in the same `TPPlanSpec`;
- declare explicit `parameter_grad_sums` for replicated parameters that consume
  sequence-sharded activations.

The repo runtime contract is fixed:

1. `mvp_engine/distributed/tp/plan.py` sets `TPArgs.sequence_parallel` from
   `tensor_parallel.sequence_parallel` and requires at least one `"sequence"`
   placement when that flag is true. TP itself is activated solely by the
   resolved `ParallelMesh` (tensor dimension size > 1).
2. `mvp_engine/distributed/tp/tp.py` builds sequence-aware `ColwiseParallel` /
   `RowwiseParallel` layouts and `SequenceParallel` using each action's
   `sequence_dim` (default 1).
3. Explicit tensor-sequence parameter SUMs live on `TPPlan.parameter_grad_sums`
   and run through `grad_accumulation_scope` / `reduce_cp_tp_parameter_grads`
   after the accumulation window closes.

Recipe SP intent is expressed only through the same `TPPlanSpec`: `"sequence"`
placements and `sequence_dim` on `TPAction`, optional official prepare boundaries
through `TPPrepareAction`, `tensor_parallel.sequence_parallel=true` in the plan
config passed to `parallelize_model`, and `parameter_grad_sums` for replicated
parameters that consume sequence-sharded activations. The default is
`sequence_dim=1` (`[batch, seq, hidden]`).

## Required Inputs

Identify these before editing:

- target recipe path;
- top-level model class used by training;
- existing `ParallelPlanProvider.build_tp_plan_spec` / `TPPlanSpec`;
- modules that should run on sequence shards and satisfy the sequence-local
  compatibility contract;
- tensor kwargs passed into those modules, such as masks, scales, position ids,
  or cache tensors;
- sequence dimension used by the model's hidden states (default
  `sequence_dim=1`, i.e. `[batch, seq, hidden]`);
- dataset or dataloader sharding code, including any `RuntimeContext`,
  `DataLoadMesh`, sampler, or rank/world-size logic;
- current `parallel.mesh` values and intended TP/SP size;
- sequence length or packing/collation rule, and whether it is divisible by
  TP/SP size;
- derived sequence lengths from routing, top-k, packing, or cache slicing;
- recipe-local `tests/test_structure.py` and `tests/test_smoke.py`.

Ask the user only if TP/SP size, sequence dimension, available devices, or
target module ownership cannot be derived from the task.

## Workflow

### 1. Locate TP Wiring

Search the recipe first:

```bash
rg -n "build_tp_plan_spec|TPPlanSpec|TPPlacement|sequence_parallel|parallelize_model|parallel.mesh" recipes/<recipe>
rg -n "parameter_grad_sums|ParameterGradSumAction|RuntimeContext|DataLoadMesh|dp_dims" recipes/<recipe>
rg -n "LayerNorm|RMSNorm|Dropout|dropout|norm" recipes/<recipe>
```

Find:

- the recipe `ParallelPlanProvider` and current TP rules;
- which repeated block classes already have TP-covered linears;
- which modules consume and return hidden states shaped like `[batch, seq, hidden]`;
- whether dataloading shards samples by all global ranks or only by data-parallel
  mesh dimensions.

### 2. Confirm Mesh And Plan Config

Sequence parallel reuses tensor parallelism:

```yaml
parallel:
  mesh:
    shard: <fsdp2 shard size>
    tensor: <tp_sp_size>
```

Plan config passed to `parallelize_model`:

```python
{
    "data_parallel": {"gradient_reduction": "sum"},  # or "mean"
    "tensor_parallel": {
        "sequence_parallel": True,
    },
}
```

Rules:

- `parallel.mesh.tensor > 1` is required; TP activation is decided solely by
  the resolved `ParallelMesh` (no `tensor_parallel.enabled` flag);
- `parallel.mesh.shard > 1` is required because FSDP2 must own an active shard
  dim when TP is active;
- `sp_size == tp_size` (mesh role `sp` uses the `tensor` dim);
- all ranks in the same TP/SP group must read the same samples and micro-batches;
- `tensor` is model-parallel, not data-parallel, and must not multiply global
  batch size or dataset slots;
- shard data only over data-parallel dimensions, normally `replicate` and
  FSDP2 `shard`;
- exclude `tensor` and any other non-data-parallel dimensions such as `context`
  from dataloader sharding;
- when using `mvp_dataset`, pass a `device_mesh` plus `dp_dims` that excludes
  `tensor`, or provide an equivalent sampler/loader guarantee;
- CP + sequence placements on BHSD modules are rejected by aggregate plan
  validation; prefer BSHD if composing CP with sequence TP;
- prefer `seq_len % parallel.mesh.tensor == 0`; otherwise pad/mask explicitly
  and verify every SP gather/scatter/reduce path handles uneven sequence shards;
- check routed, packed, or cached sequence lengths too, not only the raw input
  length;
- do not add `parallel.mesh.sequence`.

### 3. Add Sequence Placements To TPPlanSpec

Keep normal TP linears as `"col"` / `"row"`. Add sequence-sharded modules as
`"sequence"` placements on the same or sibling rules:

```python
from mvp_engine.distributed import ParameterGradSumAction
from mvp_engine.distributed.core.rules import ModuleRuleSpec, ModuleSelector
from mvp_engine.distributed.tp import TPAction, TPPlacement, TPPlanSpec

def build_tp_plan_spec(self, model: nn.Module) -> TPPlanSpec:
    return TPPlanSpec(
        rules=(
            ModuleRuleSpec(
                name="decoder_layer_tp_sp",
                selector=ModuleSelector(module_type="<RuntimeBlockClass>"),
                action=TPAction(
                    placements=(
                        TPPlacement("q_proj", "col"),
                        TPPlacement("k_proj", "col"),
                        TPPlacement("v_proj", "col"),
                        TPPlacement("o_proj", "row"),
                        TPPlacement("input_layernorm", "sequence"),
                        TPPlacement("post_attention_layernorm", "sequence"),
                    ),
                ),
                expect="one_or_more",
            ),
        ),
        parameter_grad_sums=(
            ModuleRuleSpec(
                name="decoder_norm_grad_sum",
                selector=ModuleSelector(module_type="<RuntimeBlockClass>"),
                action=ParameterGradSumAction(
                    parameter_paths=("input_layernorm.weight", "post_attention_layernorm.weight"),
                ),
                expect="one_or_more",
            ),
        ),
    )
```

Notes:

- runtime SP layouts use `TPAction.sequence_dim`, defaulting to 1 for
  `[batch, seq, hidden]`; recipes may set 0, 2, or a negative dimension;
- `"sequence"` placements must target direct-child modules compatible with
  `SequenceParallel`; the placement is an explicit compatibility declaration;
- when `sequence_parallel=true`, at least one sequence placement is required.

### 4. Review Boundaries

Read `references/sp_rules.md` for layout notes. Prefer
`mvp_engine/distributed/tp/` and `grad/` if anything diverges. Check:

- entry modules that receive full hidden states before the first column-parallel
  projection;
- column-parallel projections gather sequence-sharded inputs before computing,
  while row-parallel outputs remain sequence-sharded;
- replicated parameters that consume local sequence shards and therefore need
  `parameter_grad_sums` (owner `tensor_sequence`);
- FSDP2-wrapped replicated DTensor parameters without a `"tensor"` mesh dim,
  which need the plan-owned SUM of the newly added `.grad` delta after the
  accumulation window closes;
- norms that are safe on local sequence shards;
- tensor kwargs passed into SP-planned modules; use `TPPrepareAction` positional
  and kwarg layouts when an official prepare boundary must redistribute them;
- any loss, router, sampler, cache, logging, or metric code that needs the full
  sequence.

### 5. Keep Postprocessors Local

Use `TPAction.postprocess` only for metadata changed by TP sharding, such as
head counts or hidden dimensions. Sequence parallel usually should not mutate
model config or cached global sequence length.

## Validation

### Soft Validation

Review the modified recipe without running tests:

- `tensor_parallel.sequence_parallel=true` with an active tensor mesh;
- `parallel.mesh.tensor > 1` and `parallel.mesh.shard > 1` for SP-active smoke;
- no `parallel.mesh.sequence` field was introduced;
- dataloading uses identical samples for ranks that differ only on the `tensor`
  mesh dimension;
- global batch accounting excludes `tensor` and includes only data-parallel
  dimensions such as `replicate` and `shard`;
- `TPPlanSpec` is provided by the recipe `ParallelPlanProvider`;
- sequence placements use `"sequence"` and TP placements use `"col"` or `"row"`;
- sequence targets are direct-child, sequence-local, DTensor-compatible modules;
- entry and output boundaries have been reviewed for full-sequence assumptions;
- tensor kwargs into SP-planned modules are absent, already layout-compatible, or
  handled in recipe code;
- `parameter_grad_sums` cover replicated parameters that see sequence-local
  activations, and grads are reduced via plan-owned SUM through the accumulation
  window.

### Hard Validation

Copy and adapt `references/asserts.py` into:

```text
recipes/<recipe>/tests/skills/sequence-parallel/asserts.py
```

The template already targets `TPPlanSpec` sequence placements and
`tensor_parallel.sequence_parallel`; adapt paths and selectors to the recipe.

Ensure the recipe has `tests/test_structure.py` and `tests/test_smoke.py`; use
`tests/templates/` if missing.

Run in fresh subagents, in order, stopping on first failure:

```bash
pytest recipes/<recipe>/tests/test_structure.py -q
pytest recipes/<recipe>/tests/test_smoke.py -q \
  --config-override parallel.mesh.tensor=2 \
  --config-override parallel.mesh.shard=2
```

Ensure the recipe plan config used by smoke enables
`tensor_parallel.sequence_parallel=true` (via recipe wiring or an equivalent
override path). Also pass `--world-size 4` or another compatible value when the
recipe smoke test requires the world size to match
`replicate * shard * tensor`.

Add optional sequence-layout impact validation when the task requires proof that
norm modules receive sequence-local tensors. Use a recipe-local file such as:

```text
recipes/<recipe>/tests/skills/sequence-parallel/test_sequence_layout_impact.py
```

The impact test should run with `tensor_parallel.sequence_parallel=true` and
inspect a stable hook point before/after SP-planned modules. Assert local
hidden-state sequence length is divided across the tensor mesh, while batch and
hidden dimensions remain compatible with the recipe's configured
`TPAction.sequence_dim` (default 1 for `[batch, seq, hidden]`).

Add optional numerical impact validation when the task requires proof that SP
preserves model semantics. Use a recipe-local file such as:

```text
recipes/<recipe>/tests/skills/sequence-parallel/test_loss_parity_impact.py
```

The impact test should run the same deterministic batch through TP/SP-off and
TP/SP-on models and compare loss or logits within recipe-appropriate tolerances.
Use eval mode, fixed seeds, no optimizer step, identical weights, identical
packing/collation, and the same mixed precision policy where feasible. Gather or
reduce global token counts before loss/metric normalization when the loss path
consumes sequence-local tensors.

Add optional replicated-gradient impact validation when replicated parameters
consume sequence-sharded activations, especially norms. Use a recipe-local file
such as:

```text
recipes/<recipe>/tests/skills/sequence-parallel/test_replicated_grad_impact.py
```

The impact test should compare TP/SP-off and TP/SP-on gradients for parameters
listed in `parameter_grad_sums`, across at least two accumulation micro-batches
before optimizer step when windowed reduction is used.

Add a dataloader identity impact test when changing recipe data loading. Within
one TP/SP group, assert sample ids or a stable batch fingerprint are identical
across tensor ranks, while data-parallel ranks receive distinct slots. Use a
recipe-local file such as:

```text
recipes/<recipe>/tests/skills/sequence-parallel/test_dataloader_identity_impact.py
```

## Output

- State which model, provider, config, and test files changed.
- Summarize TP/SP size and final mesh / `tensor_parallel` settings.
- State how dataloader sharding preserves identical batches within TP/SP
  groups.
- Summarize sequence placements and `parameter_grad_sums` by selector.
- Report soft validation and hard validation status.
- Call out any remaining gap, such as no SP-active smoke run or no parity check.

## Read On Demand

- `mvp_engine/distributed/tp/plan.py`, `tp/tp.py`, `grad/plan.py`,
  `accumulation.py`: source-of-truth SP and grad-SUM contract.
- `references/sp_rules.md`: sequence-parallel layout and boundary rules.
- `references/asserts.py`: recipe-local hard-validation assertion template for
  plan-provider APIs.
