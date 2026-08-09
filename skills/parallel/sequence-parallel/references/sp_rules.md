# Sequence Parallel Rules

Use this reference when adding recipe-local sequence parallelism that reuses
`mvp_engine/distributed/tp/`.

## Runtime Contract

Sequence parallel reuses the tensor-parallel plan path. The recipe
`ParallelPlanProvider.build_tp_plan_spec(model)` returns a `TPPlanSpec` that
already includes `"col"` / `"row"` placements and adds `"sequence"` placements
plus optional `parameter_grad_sums`.

Enable SP in the plan config passed to `parallelize_model(...)`:

```python
{
    "data_parallel": {"gradient_reduction": "sum"},  # or "mean"
    "tensor_parallel": {
        "sequence_parallel": True,
    },
}
```

Example:

```python
from mvp_engine.distributed import ParameterGradSumAction
from mvp_engine.distributed.core.rules import ModuleRuleSpec, ModuleSelector
from mvp_engine.distributed.tp import TPAction, TPPlacement, TPPlanSpec

def build_tp_plan_spec(self, model: nn.Module) -> TPPlanSpec:
    return TPPlanSpec(
        rules=(
            ModuleRuleSpec(
                name="decoder_layer_tp_sp",
                selector=ModuleSelector(module_type="DecoderLayer"),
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
                selector=ModuleSelector(module_type="DecoderLayer"),
                action=ParameterGradSumAction(
                    parameter_paths=(
                        "input_layernorm.weight",
                        "post_attention_layernorm.weight",
                    ),
                ),
                expect="one_or_more",
            ),
        ),
    )
```

## Mesh Rules

- SP size equals TP size.
- `parallel.mesh.tensor` is the TP/SP size.
- `parallel.mesh.tensor > 1` is required; TP/SP activation is decided solely
  by the resolved `ParallelMesh` (no `tensor_parallel.enabled` flag).
- `parallel.mesh.shard > 1` is required because this repo rejects pure TP/SP
  without FSDP2.
- Prefer sequence length divisible by TP/SP size
  (`seq_len % parallel.mesh.tensor == 0`).
- If sequence length is not divisible, pad in the dataloader/collator and mask
  padding tokens in loss/metrics, or verify every SP path supports uneven shards.
- Do not add `parallel.mesh.sequence`.
- The product of explicit or inferred mesh dimensions must match world size.
- Preserve global batch semantics when changing `replicate`.
- CP + sequence placements on BHSD modules are rejected by aggregate plan
  validation; prefer BSHD if composing CP with sequence TP.

## Data-Loading Rules

Sequence parallel reuses the tensor-parallel mesh. SP ranks cooperate on the
same logical model replica and must not consume different samples.

- All ranks in the same TP/SP group must receive identical samples and
  micro-batches.
- `tensor` is not data-parallel and must not contribute to dataset sharding,
  dataloader slots, or global batch size.
- Shard data over data-parallel dimensions only, normally `replicate` and FSDP2
  `shard`.
- Exclude `tensor` and other non-data-parallel dimensions such as `context` from
  sampler or `RuntimeContext` sharding.
- For `mvp_dataset`, construct `RuntimeContext` with `device_mesh` and `dp_dims`
  that include only data-parallel dimensions, or provide an equivalent
  recipe-local sampler guarantee.
- Validate recipe loaders with a stable sample id or batch fingerprint when
  changing mesh-aware data loading.

## TP/SP Layout Rules

When `tensor_parallel.sequence_parallel=false`, TP styles keep the existing
behavior:

- `"col"` maps to `ColwiseParallel()`;
- `"row"` maps to `RowwiseParallel()`.

When `tensor_parallel.sequence_parallel=true`, the same TP styles become
sequence-layout aware using `TPAction.sequence_dim` (default 1):

- `"col"` maps to `ColwiseParallel(input_layouts=Shard(sequence_dim))`;
- `"row"` maps to `RowwiseParallel(output_layouts=Shard(sequence_dim))`;
- `"sequence"` maps to `SequenceParallel(sequence_dim=sequence_dim)` and preserves DTensor outputs.

Column-parallel modules annotate local tensor inputs as sequence-sharded, then
redistribute to the replicated layout they need before computing. Row-parallel
modules produce sequence-sharded outputs. Do not assume every op inside a
TP-covered module sees the same local sequence length as its caller.

The default `sequence_dim=1` covers `[batch, seq, hidden]`. Recipes may configure
other integer dimensions, including negative dimensions, directly on each
`TPAction`.

Preflight validation requires `"sequence"` placements to target direct-child
modules, but does not infer compatibility from module types or class names. The
placement is an explicit compatibility declaration. At least one `"sequence"`
placement is required when `sequence_parallel=true`.

## Planning Rules

- Keep projection linears as `"col"` and `"row"` placements.
- Put sequence-local modules safe on sequence shards, such as compatible norms
  and dropout, as `"sequence"` placements.
- Put col/row and sequence placements in the same `TPPlanSpec` (same or sibling
  rules).
- Use `TPPlanSpec.prepare_rules` with `TPPrepareAction` when positional inputs,
  tensor kwargs, or outputs need official `PrepareModuleInput`,
  `PrepareModuleOutput`, or `PrepareModuleInputOutput` redistribution.
- Use runtime class names / types or exact paths in selectors.
- Use direct child module names as placement names.
- Declare `parameter_grad_sums` for replicated parameters that consume
  sequence-sharded activations (owner `tensor_sequence`).
- Do not move TP/SP module plans into YAML unless the user explicitly asks for a
  config-driven mechanism.

Common attention + norm block pattern:

```python
TPAction(
    placements=(
        TPPlacement("q_proj", "col"),
        TPPlacement("k_proj", "col"),
        TPPlacement("v_proj", "col"),
        TPPlacement("o_proj", "row"),
        TPPlacement("input_layernorm", "sequence"),
        TPPlacement("post_attention_layernorm", "sequence"),
    ),
)
```

Common MLP block pattern (merge with attention under the same runtime class when
children share one block):

```python
TPAction(
    placements=(
        TPPlacement("gate_proj", "col"),
        TPPlacement("up_proj", "col"),
        TPPlacement("down_proj", "row"),
    ),
)
```

## Entry And Output Boundaries

Review every boundary where tensors enter or leave the TP/SP-covered repeated
blocks.

Entry boundaries:

- Embedding outputs, vision projector outputs, and packed-batch adapters may
  produce full sequence tensors before the first SP-aware column projection.
- If a module expects replicated full sequence input, do not mark it
  `"sequence"` unless the upstream layout is already sequence-sharded.
- Pick the SP entry boundary deliberately. Prefer sharding tokens or hidden
  states before replicated modules that should process local sequence shards.
- Avoid running tied embeddings on full sequence and the tied LM head on local
  sequence shards; that mixes two gradient meanings for one shared parameter.

Output boundaries:

- Row-parallel outputs are sequence-sharded when SP is enabled.
- Final loss, logits gathering, metrics, routing summaries, generation caches,
  and checkpoint-only debug outputs may need full sequence tensors.
- Add explicit gather logic only in recipe code that truly consumes global
  sequence tensors.
- For routed, packed, or cached flows, review derived lengths such as `top_k`,
  packed segment length, and cache slice length. They need either divisibility by
  TP/SP size or explicit uneven-shard handling.

## Norm, Dropout, And Elementwise Modules

Usually safe for `"sequence"` when their implementation supports DTensor:

- LayerNorm and RMSNorm over hidden dimension;
- dropout applied independently per element;
- activation functions;
- residual dropout when both residual branches have matching sequence-sharded
  layouts.

Review carefully:

- BatchNorm or modules reducing over sequence/batch dimensions;
- modules that take tensor kwargs, such as `scale`, masks, position ids, or
  cache tensors;
- routers or top-k selectors that choose globally across tokens;
- packed-sequence utilities that compute global token positions;
- logging and loss normalization that count global tokens;
- attention mask construction that assumes full local sequence length.

## Replicated Parameters On Sequence Shards

If a non-TP / replicated module consumes only local sequence shards, each TP rank
computes only its local-token gradient contribution.

Required action:

- declare those parameters in `TPPlanSpec.parameter_grad_sums` with
  `ParameterGradSumAction`.

Grad SUMs for owner `tensor_sequence` run through
`grad_accumulation_scope` / `reduce_cp_tp_parameter_grads` after the
accumulation window closes.

Use `SUM`, not average, across the tensor mesh: each sequence-parallel rank owns
a different token slice, so the full replicated-parameter gradient is the sum of
those local contributions.

Do not validate this with only one backward. Run at least two backward calls
before `zero_grad` when accumulation windows are used.

Common examples: embeddings, tied LM heads, final projections, routers, fusion
layers, and custom norms/dropouts not covered by `SequenceParallel`.

## Common Failure Cases

- `tensor_parallel.sequence_parallel=true` with `parallel.mesh.tensor == 1`.
- `tensor_parallel.sequence_parallel=true` with `parallel.mesh.shard == 1`.
- `sequence_parallel=true` without any `"sequence"` placement.
- Sequence length is not divisible by TP/SP size and no explicit padding/masking
  or uneven-shard handling exists.
- TP/SP group ranks read different samples or different packed-batch layouts.
- A `"sequence"` plan selects a wrapper class that training never instantiates.
- A `"sequence"` target is not a direct-child module.
- A `"sequence"` module receives tensor kwargs whose layouts were not prepared.
- A row-parallel output is consumed by code that expects a replicated full
  sequence.
- A router, sampler, metric, or loss uses local sequence shards as if they were
  global tensors.
- A replicated parameter sees only local sequence shards but is missing from
  `parameter_grad_sums`.
- The model shards sequence after embedding, while a tied LM head later consumes
  sequence-local outputs.
- TP postprocess updates head counts but sequence-local code still uses a
  cached global hidden dimension.
- `tensor_parallel.sequence_parallel=true` without a provider `TPPlanSpec` that
  includes `"sequence"` placements and any needed `parameter_grad_sums`.

## Validation Notes

Structure validation can prove the plan and config exist. Smoke validation proves
the SP-active training path runs. It does not prove global parity or speedup.

Use an optional impact test when correctness depends on a nontrivial boundary:

- compare TP/SP-off and TP/SP-on loss or logits on the same deterministic batch;
- assert same-batch identity across ranks in one TP/SP group when recipe
  dataloading is mesh-aware;
- compare TP/SP-off and TP/SP-on gradients for parameters listed in
  `parameter_grad_sums`;
- inspect DTensor local shapes for sequence-sharded hidden-state parameters or
  activations when the recipe has a stable hook point;
- assert global token counts are gathered or reduced before loss/metric
  normalization.
