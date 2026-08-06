---
name: accelerator-memory-hook
description: Use AcceleratorMemoryHook to log sampled cross-rank maximum
  accelerator allocator memory, with optional reserved-memory metrics.
---

# Accelerator Memory Hook

## Goal

Use `AcceleratorMemoryHook` for concise training memory logs:

- `mem/cur_gib`: maximum current allocated memory across ranks;
- `mem/peak_gib`: maximum allocated memory since the previous sample (per
  `interval_steps` window) across ranks;
- optional `mem/rsv_gib` and `mem/rsv_peak_gib` for allocator-reserved memory.

The Hook reads the active CUDA or NPU allocator backend and injects rank-local
samples into the Engine `MetricHub`, which performs the global `MAX` reduction.

## Workflow

1. Compose the kit-owned `AcceleratorMemoryHookConfig` under the recipe's
   `hooks` schema.
2. Register `AcceleratorMemoryHook.from_config(config.memory)` when enabled.
3. Keep `include_reserved` disabled unless allocator-cache diagnostics are
   needed.

## Timing

- Peak statistics reset at `before_train.exit` by default, after model and
  optimizer initialization.
- Sampling runs at `train_post_step.enter` every configured optimizer steps.
- Peak statistics are reset again after each sample, so `mem/peak_gib` covers
  only the interval since the previous sample; the first sample covers the run
  since the `before_train` reset (or since process start when
  `reset_peak_on_start` is disabled).
- Sampling occurs before `PeriodicMemoryCleanupHook`, so reserved metrics reflect
  the training step before any same-step cache cleanup.
- Memory counters do not require an explicit accelerator synchronization.
- The Engine `MetricHub` performs global `MAX` reduction when metrics are
  aggregated for logging.

## Validation

- Treat values as allocator memory, not full device usage reported by system
  tools such as `nvidia-smi`.
- Verify real GPU/NPU logs when claiming runtime memory behavior.
- Register memory metrics with `accumulate="last"` and `reduce="max"`.
