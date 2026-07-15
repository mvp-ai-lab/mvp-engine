# Context Parallel Runtime Contract

Use this file for stable CP runtime and kit facts that apply before any
model-family or mechanism-specific reference.

This file owns:

- mesh semantics;
- runtime metadata consumed by `parallelize_model(...)`;
- generic `CPKit` batch and layout boundaries;
- the required CP gradient-sync primitive.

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
- CP is not compatible with `tp.builtin_sequence_parallel=true`.
- Use `parallel.backend_kwargs.cp.grad_reduce_dtype=float32` for BF16/FP16
  training unless bandwidth forces `same`.

## Attention Runtime Contract

The top-level model class instantiated by training exposes:

```python
CP_MODULE_CONFIG = {
    "<AttentionRuntimeClass>": {"qkv_layout": "BHSD"},
}
```

`parallelize_model(...)` reads this map when CP is active and routes matching
attention modules through Ulysses.

Supported Q/K/V layouts are `BSHD` and `BHSD`.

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

## Gradient Sync Contract

Every context rank processes a different token slice for the same logical
samples. Replicated parameters therefore need CP gradient contributions summed
across the context group.

Use:

```python
sync_cp_grads(model)
```

after unscale and token/global gradient rescale, before clipping and
`optimizer.step()`.

Runtime validation must observe the attached synchronizer's real `sync()` call
on a completed optimizer step and require non-empty bucket/tensor/byte stats.
Attachment alone is not execution proof.

When tensor parallelism also syncs a parameter, coordinate ownership so the same
parameter is not independently synchronized twice.
