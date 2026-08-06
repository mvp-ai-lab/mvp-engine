---
name: optim-kit
description: Use OptimKit to build parameter groups, optimizers over trainable
  parameters, and Transformers learning-rate schedulers in MVP-Engine recipes.
---

# Optim Kit

## Goal

Use `OptimKit` for standard optimizer and scheduler construction via a two-phase
API:

1. `build_parameter_groups(model, *, policy="all") -> list[dict]`
   - Includes only parameters with `requires_grad=True`.
   - Built-in policies: `"all"`, `"weight_decay_except_bias_norm"`.
   - Extension: pass a callable `policy(model) -> list[dict]` for recipe-specific
     grouping.
   - Validates every policy result: no duplicates, no omissions, no frozen/foreign
     parameters; empty groups are filtered; zero trainable parameters raises.
2. `build_optimizer(parameter_groups, optimizer, lr, weight_decay, **kwargs)`
   - Accepts only parameter groups (does not read the model).
   - `optimizer` is a `torch.optim` class name or a callable factory
     `(parameter_groups, **kwargs) -> Optimizer`.
   - Unknown names raise `ValueError` (not assert).
   - When `weight_decay is None`, the key is not passed to the optimizer.
   - Optimizer-specific kwargs are forwarded.
3. `build_lr_scheduler(optimizer, lr_scheduler, **kwargs)` delegates to
   Transformers `get_scheduler` (unchanged).

## Built-in Policies

Public functions live under `mvp_engine.kit.optim.policy` (also re-exported from
`mvp_engine.kit.optim`):

| Policy name | Function | Groups |
| --- | --- | --- |
| `all` (default) | `build_all_parameter_groups(model)` | One group of all trainable parameters. Matches historical single-list behavior. |
| `weight_decay_except_bias_norm` | `build_weight_decay_except_bias_norm_parameter_groups(model)` | Decays embeddings and matrix weights; biases and norm-like parameters use `weight_decay=0.0`. |

`OptimKit.build_parameter_groups` dispatches string names to these functions.
Recipes may also call the public functions directly or pass them as a callable
`policy`.

`weight_decay_except_bias_norm` places into **no-decay**:

- bias parameters;
- 0-d / 1-d parameters (norms, scalars);

Embedding weights remain in the decay group.

Tied / shared `Parameter` objects are identity-deduped. If the same object would
be classified both ways, **no-decay wins**.

## Required Inputs

- recipe optimizer config;
- model after freeze policy has been applied;
- total training steps and warmup policy;
- optional parameter-group policy (default `"all"`);
- any optimizer-specific kwargs.

## Workflow

1. Apply freeze policy before building parameter groups.
2. Call `build_parameter_groups(model, policy=...)`. Default `policy="all"` keeps
   training behavior identical to the previous single trainable-parameter list.
   Opt into `"weight_decay_except_bias_norm"` or a recipe callable only when intended.
3. Call `build_optimizer(parameter_groups, optimizer, lr, weight_decay, **kwargs)`.
4. Build the scheduler after total steps are known.
5. Keep recipe-specific scheduler math (e.g. warmup-step calculation) in the
   recipe engine.

### Recipe example

```python
parameter_groups = self.optim_kit.build_parameter_groups(self.model, policy="all")
return self.optim_kit.build_optimizer(
    parameter_groups,
    optimizer=self.config.optim.optimizer,
    lr=float(self.config.optim.lr),
    weight_decay=float(self.config.optim.weight_decay),
)
```

### Callable policy extension

```python
def my_policy(model: torch.nn.Module) -> list[dict]:
    # return groups covering every requires_grad parameter exactly once
    ...

groups = optim_kit.build_parameter_groups(model, policy=my_policy)
```

## Checkpoint Compatibility

Optimizer checkpoints store per-parameter state keyed by parameter-group layout.
Changing group count, group order, or which parameters share a group (for example
switching from `all` to `weight_decay_except_bias_norm`) can break loading of an existing
optimizer state dict even when model weights load cleanly.

- Prefer keeping the same policy when resuming a run.
- After intentionally changing grouping, either start optimizer state fresh or
  provide an explicit migration path outside OptimKit.

## Validation

### Soft Validation

- freeze policy applied before `build_parameter_groups`;
- at least one parameter remains trainable;
- scheduler step count matches the recipe loop config;
- optimizer-specific kwargs are intentional;
- resume runs use a compatible parameter-group policy.

### Hard Validation

Run relevant recipe structure and smoke tests.

## Output

- State optimizer, scheduler, parameter-group policy, warmup/step inputs, and
  validation status.

## Read On Demand

- `mvp_engine/kit/optim/__init__.py` for the kit API.
- `mvp_engine/kit/optim/policy/` for built-in policy implementations.
