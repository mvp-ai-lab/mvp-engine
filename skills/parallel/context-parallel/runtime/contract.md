# Context Parallel Runtime Contract

Use this file for stable CP runtime and kit facts that apply before any
model-family or mechanism-specific reference.

This file owns:

- mesh semantics;
- plan-provider intent consumed by `parallelize_model(..., provider)`;
- generic `CPKit` batch and layout boundaries;
- plan-owned CP/TP parameter-gradient SUM via `grad_accumulation_scope`.

This file does not own:

- packed/varlen topology details;
- model-family field ownership;
- custom attention wrapper details;
- auxiliary hidden layout;
- parity test design.

Those belong in the mechanism files.

## Mesh Contract

- `parallel.mesh.context` is the context-parallel model-parallel size.
- `parallel.mesh.context > 1` activates context-parallel attention.
- Ulysses degree is inferred from `parallel.mesh.context`.
- `context` is not data parallel and must not multiply global batch size.
- Exclude both `tensor` and `context` from samplers and loaders that choose
  dataset shards.
- Use the repository data kit's
  `build_distribution_spec(parallel_mesh=self.parallel_mesh)` and pass that
  result through the data spec consumed by the real dataset builder; route the
  resulting dataset and the same spec into the dataloader. Data-parallel roles
  must be derived before dataset sharding. Prove at runtime that pre-slice
  logical sample identities match inside every context group.
- Keep mesh order as `replicate / shard / context / tensor`; PyTorch TP needs
  `tensor` to be innermost.
- CP activation is decided solely by the resolved `ParallelMesh` (context
  dimension size > 1). When the context mesh is active, `parallelize_model`
  builds a `CPPlan` from the provider `CPPlanSpec` rules; mesh size alone drives
  activation, so YAML `-1` resolving to 1 correctly stays inactive.
- Sequence TP placements on BHSD CP modules are rejected by aggregate plan
  validation; prefer BSHD when composing CP with sequence TP.

## Attention Runtime Contract

Recipes supply CP attention intent through `ParallelPlanProvider`:

```python
# provider.build_cp_plan_spec(model) -> CPPlanSpec
CPPlanSpec(
    rules=(
        ModuleRuleSpec(
            name="ulysses_attn",
            selector=ModuleSelector(module_type="<AttentionRuntimeClass>"),
            action=CPAction(qkv_layout="BHSD", implementation="ulysses"),
            expect="one_or_more",
        ),
    ),
    parameter_grad_sums=(...),
)
```

`parallelize_model(model, mesh, config, provider)` builds the plan, applies
`apply_cp_plan`, and binds `(model, ParallelPlan)`. Matching modules are routed
through Ulysses (`AttentionInterface` name `ulysses_sp`).

Supported Q/K/V layouts are `BSHD` and `BHSD`
(`mvp_engine.distributed.cp.CPAction` / `UlyssesSPAttention`).

`UlyssesSPAttention` consumes:

```text
q, k, v: [batch, local_seq, heads, head_dim]
out:     [batch, local_seq, heads, head_dim]
```

If a model wraps or bypasses the runtime attention module, use
`custom_attention_dispatch.md`.

Transformers models that call `create_causal_mask` also need a mask backend for
the same CP dispatch name. Register it through `AttentionMaskInterface` and
preserve local 2D padding masks consistently on all context ranks. An
`AttentionInterface` registration alone is insufficient. Packed varlen paths
may remain mask-free only when global `cu_seq_lens*` and maximum lengths are
passed explicitly and validated at runtime.

## CPKit Boundary

Recipe `train_pre_step` returns ready context-local dense batches:

- local token tensors;
- local labels and shifted labels;
- local position ids;
- local model-family dense fields when those fields are sliced;
- topology metadata in the layout expected by the downstream attention path.

Use `mvp_engine.kit.CPKit` for generic operations:

- dense sequence padding;
- rank-local sequence slicing;
- sequence gather;
- sequence/full-hidden layout transforms.

Use recipe-local or model-family helpers only for semantics not owned by the
generic kit, such as model-family row ownership or model-specific local
indices.

The pre-slice batch is the data-distribution proof boundary. Context peers must
have identical logical sample identity there; after `slice_sequence_batch`,
token and model-family tensors are expected to differ by context rank.

## Label And Position Contract

- Build next-token labels on the global dense sequence before CP slicing.
- Slice labels and shifted labels with the same ownership as `input_ids`.
- Build global position ids before extracting context-local positions.
- Do not restart RoPE or absolute positions from zero on each context rank.

## Gradient SUM Contract

Every context rank processes a different token slice for the same logical
samples. Replicated parameters therefore need CP gradient contributions summed
across the context group.

Declare those parameters on `CPPlanSpec.parameter_grad_sums` with
`ParameterGradSumAction`. The base engine owns execution:

```python
with grad_accumulation_scope(model, plan, micro_step, window_size=window_size):
    forward_step(...)
    backward_step(...)
# on window close, scope calls:
reduce_cp_tp_parameter_grads(model=model, plan=plan)  # CP then TP
# then optimizer_step: optional unscale/rescale, clip_grad_norm_, step
```

Imports: `grad_accumulation_scope` and `reduce_cp_tp_parameter_grads` from
`mvp_engine.distributed` (implementation under `distributed.accumulation` /
`distributed.grad`).

Runtime validation must observe a real `reduce_cp_tp_parameter_grads` call on a
completed accumulation window with a non-empty CP parameter schedule when
`plan.cp.parameter_grad_sums` is non-empty. Plan attachment alone is not
execution proof.

When tensor parallelism also SUMs a parameter, coordinate ownership so the same
parameter is not claimed by both CP and TP schedules inconsistently.
