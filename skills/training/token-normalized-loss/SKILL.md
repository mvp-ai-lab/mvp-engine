---
name: token-normalized-loss
description: Add, review, update, and validate token-normalized training loss
  using TokenNormedLossKit, including unreduced per-token loss patching,
  accumulation-window global supervised-token normalization, gradient rescaling,
  and token-level logging.
---

# Token-Normalized Loss

## Goal

Use `TokenNormedLossKit` for the standard objective:

```text
objective = sum(per_token_loss) / global_supervised_tokens
```

Prefer `LLMEngine` when the recipe is a causal LM: it owns the shared
`loss_step` / deferred-rescale path. Do not reimplement distributed loss/token
accumulation in each recipe unless the kit cannot represent the training loop.

## Required Inputs

- target recipe path;
- model forward path and loss shape;
- batch fields for total and supervised token counts;
- engine train path: `forward_step()`, `loss_step()`, `backward_step()`,
  `optimizer_step()`, and `train_post_step()`;
- gradient accumulation, `parallel_mesh`, and
  `data_parallel.gradient_reduction == "sum"`;
- recipe-local structure/smoke tests.

## Workflow

### 1. Initialize The Kit

```python
from mvp_engine.kit import TokenNormedLossKit

self.token_loss_kit = TokenNormedLossKit(
    device=self.device,
    parallel_mesh=self.parallel_mesh,
    spike_multiplier=getattr(self.config.optim, "loss_spike_skip_multiplier", None),
    spike_window_size=int(getattr(self.config.optim, "loss_spike_skip_window_size", 8)),
    spike_min_history=int(getattr(self.config.optim, "loss_spike_skip_min_history", 3)),
)
```

`TokenNormedLossKit` always constructs an internal `TokenNormedLossGuard`; the
guard is a no-op when `spike_multiplier` is `None`. Do not call a separate
`build_loss_guard` on the token-loss kit.

Token/loss statistics reduce across all non-`tensor` mesh dimensions (including
`context` when CP is active). Tensor-parallel ranks that do not own different
token slices are excluded. Gradients must use SUM reduction on the same kit mesh
(`TokenLossPlanHook` enforces `data_parallel.gradient_reduction == "sum"` and
mesh identity after `prepare_model`).

### 2. Ensure Unreduced Per-Token Loss

Prefer:

```python
from mvp_engine.kit.loss import patch_chunked_token_loss

model = model_kit.apply_model_patches(model, [patch_chunked_token_loss])
```

Use recipe-local loss code only when the model is not compatible with the
chunked causal-LM patch.

### 3. Loss Step And Backward

Base `train_exec_step` runs `forward_step` → `loss_step` → `backward_step`
inside `grad_accumulation_scope`. Prefer overriding `loss_step()` (as
`LLMEngine` does), not inventing a provisional backward divisor in
`backward_step`.

On **every** micro-batch in `loss_step`:

- require `ctx.outputs["loss"]` as an unreduced per-token real float tensor with
  grad;
- `loss_sum = outputs["loss"].to(dtype=torch.float32).sum()`;
- read `loss_token_count` and `input_token_count` from `batch["metadata"]`;
- optionally `guard_loss(loss_sum, loss_token_count, step=...)`; on skip, apply
  the engine policy (zero the loss sum and accumulate with `loss_token_count=1`;
  see `references/loss_accounting.md`);
- `ctx.loss = accumulate_microbatch(loss_sum=..., loss_token_count=...,
  input_token_count=...)` — the kit returns the **direct** unnormalized loss sum
  (no `backward_divisor`, no provisional division).

Base `backward_step` then runs `ctx.loss.backward()`. Do not gate accumulation
on `ctx.is_step_end`. Do not re-wrap with the removed
`mvp_engine.utils.training.accumulate_gradients`.

### 4. Reduce And Rescale

At the loop-owned optimizer-step boundary (`optimizer_step`, when
`ctx.is_step_end`):

```python
stats = self.token_loss_kit.reduce_window()
# If the recipe owns a GradientScaler: unscale_ before rescale_grads.
# Base Engine has no self.scaler; optim.mixed_precision is bf16|fp32.
self.token_loss_kit.rescale_grads(self.model.parameters(), stats)
```

`rescale_grads` multiplies every non-None gradient by
`1 / stats.global_loss_token_count` once. Then clip, step optimizer/scheduler,
log reduced stats, and call `reset()`.

## Validation

### Soft Validation

- model returns unreduced per-token loss when labels are present;
- pre-shifted `shift_labels` may be passed when the recipe must handle packed
  sequence boundaries before local slicing;
- `metadata.loss_token_count` matches shifted supervised labels after masking and
  packing;
- plan uses gradient reduction `"sum"` on the kit mesh;
- `reduce_window()` happens once per synchronized optimizer step;
- `rescale_grads()` runs after `reduce_window` and before clipping/optimizer
  step (and after any AMP unscale if a recipe-owned scaler is present);
- logs use `TokenLossStats.global_*` values;
- skipped-loss policy (when using `LLMEngine`) zeros the loss sum and keeps a
  unit loss-token count for that micro-batch.

### Hard Validation

Run:

```bash
pytest recipes/<recipe>/tests/test_structure.py -q
pytest recipes/<recipe>/tests/test_smoke.py -q
```

Add impact validation only when proving numerical equivalence across variable
token counts or ranks is part of the task.

## Output

- State whether the model used `patch_chunked_token_loss` or a fallback.
- State where token counts are produced, accumulated, reduced, and logged.
- Report validation and any distributed-runtime gap.

## Read On Demand

- `skills/kit/token-loss-kit/SKILL.md`: kit API guide.
- `references/loss_accounting.md`: objective, gradient scaling, and logging
  rules.
