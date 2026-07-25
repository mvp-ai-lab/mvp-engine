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

Do not reimplement distributed loss/token accumulation in each recipe unless the
kit cannot represent the training loop.

## Required Inputs

- target recipe path;
- model forward path and loss shape;
- batch fields for total and supervised token counts;
- engine `forward_step()`, `backward_step()`, `optimizer_step()`, and
  `train_post_step()` paths;
- gradient accumulation and `parallel_mesh`;
- recipe-local structure/smoke tests.

## Workflow

### 1. Initialize The Kit

```python
from mvp_engine.kit import TokenNormedLossKit

self.token_loss_kit = TokenNormedLossKit(
    device=self.device,
    parallel_mesh=self.parallel_mesh,
)
```

The kit infers the gradient-average layout from `parallel_mesh.dp` and reduces
token/loss statistics across all non-`tensor` mesh dimensions. This includes
`context` when context parallelism is active, while excluding tensor-parallel
ranks that do not own different token slices.

### 2. Ensure Unreduced Per-Token Loss

Prefer:

```python
model = self.token_loss_kit.apply_chunked_token_loss_patch(model)
```

Use recipe-local loss code only when the model is not compatible with the
chunked causal-LM patch.

### 3. Accumulate And Backward

Override `backward_step()` (token SUM path is not the base equal-weight
`loss_step` mean path). On **every** micro-batch:

- compute `local_micro_loss_sum = outputs["loss"].sum()`;
- read `effective_tokens` and `total_tokens` from the batch;
- call `accumulate_microbatch(..., backward_divisor=...)`;
- backward the returned provisional loss.

Do not gate accumulation on `ctx.is_step_end`. Base `train_exec_step` already
wraps forward+backward in `grad_accumulation_scope`; do not re-wrap with the
removed `mvp_engine.utils.training.accumulate_gradients`.

### 4. Reduce And Rescale

At the loop-owned optimizer-step boundary (`optimizer_step`, when
`ctx.is_step_end`):

```python
stats = self.token_loss_kit.reduce_window()
# Optional: only if the recipe owns a GradientScaler (no-op for bf16/fp32).
# Base Engine no longer provides self.scaler; optim.mixed_precision is bf16|fp32.
self.token_loss_kit.rescale_grads(self.model.parameters(), stats)
```

Then clip, step optimizer/scheduler, log reduced stats, and call `reset()`.

## Validation

### Soft Validation

- model returns unreduced per-token loss when labels are present;
- pre-shifted `shift_labels` may be passed when the recipe must handle packed
  sequence boundaries before local slicing;
- `effective_tokens` matches shifted supervised labels after masking and
  packing;
- all microbatches in one accumulation window use the same backward divisor;
- `reduce_window()` happens once per synchronized optimizer step;
- `rescale_grads()` runs before clipping/optimizer step (and after any AMP
  unscale if a recipe-owned scaler is present);
- logs use `TokenLossStats.global_*` values.

### Hard Validation

Run:

```bash
pytest recipes/<recipe>/tests/test_structure.py -q
pytest recipes/<recipe>/tests/test_smoke.py -q
```

Add impact validation only when proving numerical equivalence across variable
token counts or ranks is part of the task.

## Output

- State whether the model used `apply_chunked_token_loss_patch` or a fallback.
- State where token counts are produced, accumulated, reduced, and logged.
- Report validation and any distributed-runtime gap.

## Read On Demand

- `skills/kit/token-loss-kit/SKILL.md`: kit API guide.
- `references/loss_accounting.md`: objective, gradient scaling, and logging
  rules.
