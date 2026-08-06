# Tensor Parallel Rules

Use this reference when choosing recipe-local TP plans for
`mvp_engine/distributed/tp/`.

## Runtime Contract

Recipes supply TP intent through a `ParallelPlanProvider`:

```python
def build_tp_plan_spec(self, model: nn.Module) -> TPPlanSpec: ...
```

Enable TP in the plan config passed to `parallelize_model(...)`:

```python
{
    "data_parallel": {"gradient_reduction": "sum"},  # or "mean"
    "tensor_parallel": {
        "sequence_parallel": False,
    },
}
```

`TPPlanSpec` holds `ModuleRuleSpec` rules. Each rule selects modules and attaches
a `TPAction` of `TPPlacement(name, style)` values where `style` is `"col"` or
`"row"` (or `"sequence"` for sequence-parallel; see that skill):

```python
from mvp_engine.distributed.core.rules import ModuleRuleSpec, ModuleSelector
from mvp_engine.distributed.tp import TPAction, TPPlacement, TPPlanSpec

TPPlanSpec(
    rules=(
        ModuleRuleSpec(
            name="attention_block_tp",
            selector=ModuleSelector(module_type="AttentionBlock"),
            action=TPAction(
                placements=(
                    TPPlacement("q_proj", "col"),
                    TPPlacement("k_proj", "col"),
                    TPPlacement("v_proj", "col"),
                    TPPlacement("o_proj", "row"),
                ),
                postprocess=None,  # or Callable[[nn.Module, Any], None]
            ),
            expect="one_or_more",
        ),
    ),
)
```

## Planning Rules

- Select modules by exact path or runtime class name / type.
- Placement names must be direct children of the selected module
  (`module.named_children()` / `module._modules`).
- `"col"` / `"row"` placements require `nn.Linear`.
- Use `"col"` for input-expansion projections whose output feature dimension is
  partitioned across TP ranks.
- Use `"row"` for output-merge projections whose input feature dimension is
  partitioned across TP ranks.
- Keep rules at repeated compute block granularity. Do not plan unrelated helper
  modules just because they contain a small linear.
- Declare `parameter_grad_sums` for replicated parameters whose gradients are
  partial per TP rank (e.g. per-head Q/K norms). See
  `Parameter Gradient SUMs Under TP` for the do/don't list.
- Do not represent TP plans in YAML unless the user explicitly asks for a
  config-driven mechanism.

## Common Plan Patterns

Attention:

```python
(
    TPPlacement("q_proj", "col"),
    TPPlacement("k_proj", "col"),
    TPPlacement("v_proj", "col"),
    TPPlacement("o_proj", "row"),
)
```

Fused QKV attention:

```python
(
    TPPlacement("qkv", "col"),
    TPPlacement("proj", "row"),
)
```

Dense MLP:

```python
(
    TPPlacement("fc1", "col"),
    TPPlacement("fc2", "row"),
)
```

Gated MLP / SwiGLU:

```python
(
    TPPlacement("gate_proj", "col"),
    TPPlacement("up_proj", "col"),
    TPPlacement("down_proj", "row"),
)
```

VLM projector:

- shard large MLP projector expansion layers as `"col"`;
- shard the final projection back to language hidden size as `"row"`;
- leave tiny or shape-glue projections unsharded unless profiler evidence says
  they matter.

MoE:

- shard expert MLP internals like normal gated MLPs when experts are dense local
  modules;
- review router inputs carefully because routers often need full hidden states;
- do not shard expert-count or routing metadata without a postprocess callable.

## Postprocessor Rules

Set `TPAction.postprocess` when forward uses cached metadata that changes under
TP:

- `num_attention_heads`;
- `num_key_value_heads`;
- `all_head_size`;
- local expert count;
- tensor split sizes;
- cached hidden/intermediate dimensions.

Signature: `Callable[[nn.Module, Any], None]` (module, tp mesh). Example:

```python
def _adjust_attention_for_tp(module, tp_mesh) -> None:
    tp_size = tp_mesh.size()
    if tp_size <= 1 or getattr(module, "_tp_adjusted", False):
        return
    if module.num_attention_heads % tp_size != 0:
        raise ValueError("num_attention_heads must be divisible by TP size.")
    module.num_attention_heads //= tp_size
    module.all_head_size = module.num_attention_heads * module.attention_head_size
    module._tp_adjusted = True
```

Keep postprocessors idempotent. Prefer updating derived module fields over
mutating config objects. Attach postprocess on the same `TPAction` as the
placements.

## Parameter Gradient SUMs Under TP

Col-parallel projections shard their output feature dimension across TP ranks.
A replicated parameter that consumes those local shards accumulates only a
partial gradient on each rank. Declare such parameters on
`TPPlanSpec.parameter_grad_sums` so the engine SUMs their gradients across the
TP group before the optimizer step.

Required action:

- declare replicated parameters with rank-partial gradients using
  `ParameterGradSumAction` on `TPPlanSpec.parameter_grad_sums`;
- SUM (not average) across the tensor mesh: each TP rank owns a disjoint slice
  of the consumed sharded dimension, so the full gradient is the sum of the
  local contributions.

TP gradient SUMs (owner `tensor_sequence`) run through
`grad_accumulation_scope` / `reduce_cp_tp_parameter_grads` after the
accumulation window closes, before clipping and the optimizer step.

Typical case — per-head Q/K norms (Qwen3-style attention):

`q_norm` / `k_norm` normalize the local Q/K slice head-by-head over
`head_dim`. The weight stays replicated (`head_dim` is never sharded), but
each rank accumulates gradients only for its local heads:

```python
from mvp_engine.distributed import ParameterGradSumAction
from mvp_engine.distributed.core.rules import ModuleRuleSpec, ModuleSelector
from mvp_engine.distributed.tp import TPAction, TPPlacement, TPPlanSpec

TPPlanSpec(
    rules=(...),
    parameter_grad_sums=(
        ModuleRuleSpec(
            name="qk_norm_tp_grad_sum",
            selector=ModuleSelector(module_type="Qwen3Attention"),
            action=ParameterGradSumAction(
                parameter_paths=("q_norm.weight", "k_norm.weight"),
            ),
            expect="one_or_more",
        ),
    ),
)
```

Do NOT declare parameters whose gradients are already rank-identical under
plain TP (`tensor_parallel.sequence_parallel=false`):

- block-boundary layer norms (`input_layernorm`, `post_attention_layernorm`)
  and the final norm: the input-side gradients of col-parallel projections are
  redistributed replicated by DTensor, so every rank computes the full norm
  gradient;
- embeddings and LM heads that are not TP-covered: their gradients are also
  rank-identical, including tied embeddings (the LM-head contribution is full
  on every rank).

SUMming an already-full gradient over `T` TP ranks scales it by `T`
(measured exactly 2.0 at TP=2 for decoder layer norms). Never declare these.

Sequence parallelism is a different case: layer norms with `"sequence"`
placements consume sequence-sharded activations and DO belong in
`parameter_grad_sums` (see the sequence-parallel skill's "Replicated
Parameters On Sequence Shards"). The negative list above applies to plain TP
only.

Verification:

- run one backward on identical inputs on all TP ranks and compare the
  candidate parameter's gradient across TP peers (same data-parallel shard);
- divergent values -> declare it in `parameter_grad_sums`;
- identical values -> do not declare it;
- after declaring, re-check that SUMmed gradients are TP-peer-identical and
  that untouched replicated parameters keep the same magnitude (their l1 norm
  must not change).

## Mesh Rules

`parallel.mesh.tensor` is the TP size. In this repo, TP is applied before FSDP2
inside `parallelize_model(...)`, and pure TP without FSDP2 is rejected.

Use:

```yaml
parallel:
  mesh:
    replicate: <data-parallel replicas>
    shard: <fsdp2 shard size>
    tensor: <tp size>
```

Rules:

- `tensor > 1` requires `shard > 1`.
- The product of inferred or explicit mesh dimensions must match world size.
- Attention head counts and any grouped-query KV head counts must be divisible
  by TP size unless the recipe has a specialized sharding strategy.
- Preserve global batch semantics when changing `replicate`.
- TP is activated solely by the resolved `ParallelMesh` (tensor dimension size
  > 1); there is no `tensor_parallel.enabled` flag.

## Data-Loading Rules

Tensor-parallel ranks cooperate on the same logical model replica. They must not
consume different samples.

- All ranks in the same `tensor` group must receive identical samples and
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

## Sharding Impact Validation

Structure checks can prove the plan exists. Smoke checks can prove the TP-active
training path runs. Sharding impact requires inspecting local parameter shapes.

For each TP-covered child linear:

- record the pre-parallel global parameter shape;
- build the TP-active model;
- read DTensor local shapes with `param.to_local().shape` when available;
- for `"col"`, expect output-feature dimension to be divided by TP size;
- for `"row"`, expect input-feature dimension to be divided by TP size before
  any additional FSDP2 local sharding;
- compare by module path and parameter name, not only by class name.

## Loss Parity Impact Validation

Tensor parallelism should preserve model semantics. For the same weights and
same batch, TP-off and TP-on forward loss should match within expected numeric
tolerance.

Use this validation when a TP plan or postprocessor is complex enough that a
shape check is insufficient.

Recommended setup:

- fix random seeds;
- build a TP-off reference model and a TP-on model from identical weights;
- use eval mode or otherwise disable dropout and data augmentation;
- run one deterministic batch without an optimizer step;
- compare scalar loss when the recipe has a stable loss path;
- compare selected logits or hidden states when loss includes extra stochastic
  or distributed reductions;
- use dtype-aware tolerances, stricter for fp32 and looser for bf16/fp16.

Common failure signals:

- missing attention-head or KV-head postprocess;
- wrong `"col"` versus `"row"` placement;
- sharded router input that expected full hidden states;
- output projection missing the row-parallel reduction;
- a replicated per-head norm (e.g. `q_norm` / `k_norm`) missing from
  `parameter_grad_sums` (silent per-rank divergence after the first optimizer
  step);
- a layer norm, final norm, embedding, or LM head wrongly declared in
  `parameter_grad_sums` (gradient scaled by the TP size);
- tensor-group ranks reading different samples or different packed-batch layouts;
- TP-on run using a different precision, dropout state, or packed batch layout.

Loss parity proves semantic preservation for the tested path. It does not prove
that TP improved throughput or memory.
