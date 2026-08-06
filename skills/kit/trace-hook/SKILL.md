---
name: trace-hook
description: Use TraceHook for finite rank-selective CUDA or NPU profiler
  capture windows with semantic Engine phase ranges.
---

# Trace Hook

## Goal

Use one recipe-registered `TraceHook` for finite profiler captures:

- `nsys`: CUDA NVTX ranges for Nsight Systems;
- `torch_gpu`: CUDA PyTorch profiler Chrome traces;
- `msprof`: Ascend MSTX ranges for msprof;
- `torch_npu`: Ascend PyTorch profiler traces.

## Configuration

Compose the kit-owned `TraceHookConfig` under the recipe's `hooks` schema:

```yaml
hooks:
  trace:
    enabled: true
    backend: torch_npu
    ranks: [0]
    start_step: 10
    capture_steps: 3
    discard_initial_capture_steps: 0
```

## Registration

Base `Engine.prepare_hooks()` registers the enabled `TraceHook` from
`config.hooks.trace` at the earliest Hook priority. Recipes must not register a
second TraceHook. Recipes that replace the base `hooks` schema only need to
compose the kit-owned `TraceHookConfig` field.

`TraceHook` initializes its backend at `prepare_runtime_info.complete`, after
distributed rank and output-directory metadata are available. The same Hook
then owns data, preprocessing, forward, backward, optimizer, evaluation, and
checkpoint phase ranges.

## Validation

- Selected ranks must be smaller than world size.
- CUDA backends require CUDA; Ascend backends require NPU.
- Runtime profiler claims require real accelerator artifacts, not import-only
  checks.
- Trace manifests are written under `{project_dir}/traces/`.
