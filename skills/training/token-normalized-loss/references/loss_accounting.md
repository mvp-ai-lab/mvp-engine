# Token-Normalized Loss Accounting

Use this reference when implementing or reviewing gradient and logging
accounting.

## Objective

For one optimizer step:

```text
loss = sum(per_token_loss over all micro-batches and DP ranks)
       / global_supervised_tokens
```

The supervised-token denominator should count only positions that contribute to
loss after shifting, masking, truncation, packing, and ignore-index handling.

## Unreduced Loss

Use unreduced per-token loss:

```python
per_token_loss = F.cross_entropy(
    logits,
    labels,
    ignore_index=-100,
    reduction="none",
)
```

The model or forward wrapper may flatten or chunk logits, but it must preserve
one loss value per supervised position before summing in the engine.

## Train Phase Contract

Base `train_exec_step` order:

```text
forward_step → loss_step → backward_step
```

all inside `grad_accumulation_scope`. Then, when `ctx.is_step_end`,
`optimizer_step` runs outside the scope.

### `loss_step` (token SUM path)

1. Read unreduced `ctx.outputs["loss"]` and sum to `loss_sum` (float32).
2. Optionally run the token spike guard; on skip, apply the engine policy below.
3. Call `TokenNormedLossKit.accumulate_microbatch(...)` with the (possibly
   zeroed) `loss_sum` and token counts.
4. Store the returned value in `ctx.loss`. The kit returns the **direct**
   unnormalized loss sum — there is no `backward_divisor` and no provisional
   division.

### `backward_step`

Base engine backpropagates `ctx.loss` only:

```python
ctx.loss.backward()
```

### Plan requirement

Token-normed loss requires SUM-reduced data-parallel gradients on the same mesh
as the kit (`data_parallel.gradient_reduction == "sum"`). `TokenLossPlanHook`
validates mesh identity and reduction after `prepare_model`.

## Gradient Scale (Once)

Backward runs on the raw micro-batch loss sum. After the accumulation window
closes, reduce global token/loss stats, then scale gradients **once**:

```python
gradient_scale = 1 / global_effective_token_count
```

Multiply every non-None parameter gradient by `gradient_scale`
(`TokenNormedLossKit.rescale_grads`). There is no provisional divisor to undo
and no extra `grad_average_world_size` factor: the plan uses SUM reduction, so
the single token-count scale completes the global mean.

Token/loss statistics are reduced across all non-`tensor` mesh dimensions, so
context-parallel ranks contribute their local token counts without treating
tensor-parallel ranks as separate token owners.

## Skipped-Loss Policy (`LLMEngine`)

When `TokenNormedLossKit.guard_loss` returns `False` (spike skip), `LLMEngine`
applies this **engine policy** before `accumulate_microbatch`:

```python
loss_sum = loss_sum * 0.0
loss_token_count = 1
```

Effects:

- the micro-batch contributes zero to the loss sum and to backward;
- a unit loss-token count is still accumulated so the window denominator
  stays positive even if every micro-batch in the window is skipped for spike
  reasons (subject to other ranks/window totals);
- `input_token_count` is unchanged (still the real batch input-token total).

This unit-token keep-alive is deliberately an engine policy, not a kit default.
Recipes that override `loss_step` may choose a different skip accounting, but
must keep the window reducible (`global_loss_token_count > 0`).

## Operation Order

At sync step (`optimizer_step`, window end):

1. reduce accumulated `loss_sum`, `total_token_count`, and
   `effective_token_count` (`reduce_window`);
2. require positive `global_effective_token_count`;
3. if the recipe owns a `GradientScaler`, `unscale_` optimizer gradients first
   (base Engine does not; bf16/fp32 pass through);
4. multiply gradients by `1 / global_effective_token_count` (`rescale_grads`);
5. clip gradients;
6. optimizer step, optional scaler update, scheduler step;
7. log global token metrics;
8. reset accumulation metrics.

Token/loss stats reduce as int64 counts and float32 loss sums (not float64) so
HCCL/NCCL backends both work.

## Logging

Use reduced global values:

```python
logs["train/loss"] = global_loss_sum / global_effective_token_count
logs["tokens/input"] = global_input_token_count
logs["tokens/loss"] = global_loss_token_count
logs["perf/toks_per_sec"] = global_total_token_count / step_time_seconds
```

Do not log per-rank or per-micro-batch token-normalized loss as the optimizer-step
training loss unless the metric name explicitly says so.
