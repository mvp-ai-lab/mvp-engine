# Loss Spike Guard Logic

Use this reference when implementing or reviewing skip semantics.

## Scalar Loss

The scalar guard keeps a fixed-size history of non-spike loss values:

```python
baseline = sum(loss_history) / len(loss_history)
is_spike = current_loss > baseline * spike_multiplier
```

Rules:

- return `False` when `spike_multiplier is None`;
- append warmup losses until `min_history` is reached;
- skip only after enough history exists;
- append normal non-spike losses;
- do not append spike losses;
- log current loss, baseline, history size, loss factor, and multiplier when
  skipping.

## Per-Token Loss

Use `TokenNormedLossGuard` (via `TokenNormedLossKit`) when the recipe computes
unreduced loss and owns a supervised token count. The kit always constructs the
guard in `__init__`; it is a no-op when `spike_multiplier` is `None`.

Inputs:

- local loss sum;
- local supervised token count;
- current step;
- device for reduction tensors.

Rules:

- reduce local `loss_sum` as float32 and `token_count` as int64 (separate
  tensors; HCCL does not support float64 stacked pairs);
- when distributed is initialized and the stats group size is > 1, all-reduce
  both tensors with `SUM` on the kit stats group (defaults from
  `TokenNormedLossKit` / non-`tensor` mesh dims);
- return `False` when global token count is zero;
- compare `global_loss_sum / global_token_count` through the scalar guard;
- include global token count in skip diagnostics.

Do not feed unreduced tensors directly into the scalar guard.

## Engine Wiring

Call the guard before backward. Prefer `loss_step` on the token SUM path so base
`backward_step` only sees `ctx.loss`.

Scalar:

```python
if not self.loss_kit.guard_loss(loss_value, step=ctx.step_before):
    loss = loss * 0.0
```

Token-normalized (`TokenNormedLossKit` / `LLMEngine` policy):

```python
if not self.token_loss_kit.guard_loss(loss_sum, token_count, step=ctx.step_before):
    # Engine policy: zero loss contribution; keep a unit loss-token count so the
    # accumulation window remains reducible after reduce_window().
    loss_sum = loss_sum * 0.0
    loss_token_count = 1
ctx.loss = self.token_loss_kit.accumulate_microbatch(
    loss_sum=loss_sum,
    loss_token_count=loss_token_count,
    input_token_count=input_token_count,
)
```

`input_token_count` stays the real batch total. The unit `loss_token_count` on skip is
an **engine policy** implemented by `LLMEngine`, not a kit default.

Do not alter gradient accumulation, optimizer stepping, scaler updates,
scheduler stepping, or introduce `backward_divisor` / provisional loss only to
support the guard.
