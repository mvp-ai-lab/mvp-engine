# Gradient SUM And Optimizer Order

Use when the recipe customizes optimizer steps, loss scaling, gradient clipping,
or mixed precision.

This file owns ordering around plan-owned CP/TP parameter-gradient SUM relative
to clip and optimizer step. It does not own attention behavior or parity
artifact format.

## Invariant

- `train_exec_step` wraps forward+backward in `grad_accumulation_scope`.
- On accumulation window close, the scope runs
  `reduce_cp_tp_parameter_grads(model, plan)` (CP SUM then TP sequence SUM).
- Optional AMP unscale and token/global rescale run after the closed scope and
  before clipping / `optimizer.step()`.
- Each parameter appears under at most one of the CP or TP SUM schedules.

## Test Catalog

- Structure tests may confirm `train_exec_step` / `optimizer_step` hook points.
- Contract tests must assert the engine uses `grad_accumulation_scope` (or an
  equivalent call to `reduce_cp_tp_parameter_grads` after backward on window
  close) and that clip precedes optimizer step.
- Smoke hooks must instrument `reduce_cp_tp_parameter_grads` and require a real
  reduction on a completed synchronized step when CP grad SUM rules exist.

## Catalog Test

Enable `tests/contract/gradient_sync_order.py`. Use
`assert_optimizer_order_contract(...)` for AST-based ordering, and enable
`tests/smoke/hooks/gradient_sync.py` to check that the runtime executed CP
gradient SUM when the bound plan requires it.

## Validation Targets

- Loss matches but gradients differ by context size.
- Clipping happens before CP gradients are summed (wrong order).
- Plan has `parameter_grad_sums` but `reduce_cp_tp_parameter_grads` never runs.
