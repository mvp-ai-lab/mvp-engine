---
name: mfu-kit
description: Use MFUHook and MFUKit for sampled global model FLOPs utilization
  logging, including logical FLOPs ownership, synchronized timing windows,
  device peak resolution, distributed reduction, and perf/mfu payloads.
---

# MFU Kit

## Goal

Use `MFUHook` with `MFUKit` to log optimizer-step model FLOPs utilization:

- recipes provide a CPU-batch FLOPs callback through `model_flops_provider`;
- `MFUHook` invokes the provider at `train_pre_step.enter` and stores the result
  on the microbatch context without recipe-engine wiring;
- `MFUHook` accumulates microbatches and synchronizes only at sampling-window
  boundaries;
- timing starts at `data_step.enter`, so data loading and preprocessing are part
  of the measured training wall time;
- TP/CP logical FLOPs are counted by one owner rank per model-parallel replica;
- `MFUHook` uses a private `MetricHub` to reduce global FLOPs, maximum step time,
  and total peak TFLOPs without publishing those raw values;
- `MFUKit` resolves peak TFLOPs and calculates the final `{"perf/mfu": ...}`;
- recipe/model code still owns architecture-specific `calculate_model_flops`.
- use the kit-owned `MFUHookConfig` schema (also exposed as
  `MFUHook.ConfigSchema`) instead of redefining MFU fields in recipes.

## Required Inputs

- a CPU-batch provider near the recipe/model FLOPs implementation;
- a model method producing logical microbatch FLOPs;
- device type, effective precision, and optional configured device peak.

## Workflow

1. Add a recipe model patch that attaches `calculate_model_flops(...)` when the
   model does not provide it.
2. Add a recipe/model provider that accepts `model`, CPU `batch`, and explicit
   model-specific arguments, then returns logical microbatch FLOPs.
3. Bind fixed provider arguments with `functools.partial`, then pass the bound
   provider and `device=self.device` to `MFUHook.from_config(...)`.
4. Let the Hook inject `perf/mfu` into the normal post-step log only when a
   sampling window closes.

## Validation

### Soft Validation

- FLOPs use actual batch metadata, not only config defaults;
- gradient accumulation microbatches are included exactly once;
- TP/CP ranks do not duplicate logical FLOPs;
- step time is synchronized only at sampling-window boundaries;
- measured wall time includes data loading and preprocessing;
- effective precision and device peak are explicit or resolved by the kit;
- missing peak data results in no MFU log rather than a guessed value.

## Output

- State where FLOPs are computed, accumulated, and logged.
- State device/precision/peak source and validation status.

## Read On Demand

- `skills/training/model-flops-utilization/SKILL.md`: feature-oriented workflow
  and formula details.
