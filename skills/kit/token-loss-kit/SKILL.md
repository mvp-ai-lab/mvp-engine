---
name: token-loss-kit
description: Use TokenNormedLossKit for unreduced per-token loss patching,
  accumulation-window global token normalization, gradient rescaling, and token
  loss logging in MVP-Engine recipes.
---

# Token Loss Kit

## Goal

Use `TokenNormedLossKit` for the standard token-normalized objective:

```text
sum(per_token_loss) / global_supervised_tokens
```

The kit provides:

- module-level `apply_chunked_token_loss_patch(...)` (import from
  `mvp_engine.kit` / `mvp_engine.kit.loss`);
- internal `TokenNormedLossGuard` construction (no separate
  `build_loss_guard` on the token kit);
- `guard_loss(...)` for optional per-token spike detection;
- `accumulate_microbatch(...)` — returns the direct unnormalized loss sum;
- `reduce_window()`;
- `rescale_grads(...)` — multiplies grads by `1 / global_effective_tokens`;
- `reset()`.

Prefer `LLMEngine` for the shared train path: `loss_step` accumulates and sets
`ctx.loss`; base `backward_step` backprops `ctx.loss`; `optimizer_step` reduces
and rescales.

## Required Inputs

- recipe engine `forward_step` / `loss_step` / `backward_step` /
  `optimizer_step` hooks (or subclass of `LLMEngine`);
- batch fields for total and supervised token counts;
- `parallel_mesh` for token-statistics communication (non-`tensor` dims);
- plan with `data_parallel.gradient_reduction == "sum"` on the same mesh;
- model compatibility with the chunked causal-LM loss patch when used.

## Workflow

1. Create the kit in engine init with the local reduction device,
   `parallel_mesh`, and optional spike config
   (`spike_multiplier` / `spike_window_size` / `spike_min_history`). The guard
   is constructed inside the kit.
2. Patch the model with `apply_chunked_token_loss_patch` if it does not already
   return unreduced per-token loss.
3. Register `TokenLossPlanHook` (or use `LLMEngine.prepare_hooks`) so the bound
   plan mesh matches the kit and uses SUM gradient reduction.
4. In `loss_step()`, sum the microbatch loss, optionally `guard_loss(...)`, call
   `accumulate_microbatch(...)`, and store the returned direct loss sum in
   `ctx.loss`. Do not use `backward_divisor` or provisional division.
5. Let base `backward_step` run `ctx.loss.backward()`.
6. At synchronized optimizer step: `reduce_window()`, then if the recipe owns a
   `GradientScaler` unscale first, then `rescale_grads(...)`, then clip / step /
   log reduced stats / `reset()`.

## Validation

### Soft Validation

- model loss is unreduced per supervised token;
- `effective_tokens` matches shifted labels after masking and packing;
- gradients use SUM reduction on the kit mesh;
- no provisional backward divisor;
- gradient rescale happens after reduction (and after AMP unscale if present),
  before clipping and optimizer step;
- logging uses reduced global stats;
- when using `LLMEngine` skip policy, skipped micro-batches zero the loss sum
  and accumulate `effective_tokens=1` (engine policy).

### Hard Validation

Run recipe structure and smoke tests. Add impact tests only when numerical
equivalence must be proven across variable token counts or ranks.

## Output

- State where the kit is initialized, where loss is accumulated, and where
  gradients are rescaled.
- State token-count fields and validation status.

## Read On Demand

- `skills/training/token-normalized-loss/SKILL.md`: feature-oriented workflow
  for adding this behavior to a recipe.
