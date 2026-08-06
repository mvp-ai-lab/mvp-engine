---
name: model-flops-utilization
description: Add, review, update, and validate sampled model FLOPs utilization
  using MFUHook and MFUKit, including recipe-provided calculate_model_flops,
  logical FLOPs ownership, synchronized timing windows, device peak resolution,
  distributed reduction, and perf/mfu logging.
---

# Model FLOPs Utilization

## Goal

Use `MFUHook` with `MFUKit` for standard optimizer-step MFU logging:

```text
global_mfu =
  global_logical_model_flops_per_optimizer_step
  / synchronized_step_time_seconds
  / total_active_device_peak_flops_per_second
```

The Hook owns accumulation-window sampling, synchronization, TP/CP ownership,
private `MetricHub` reduction, and log injection. The kit owns peak resolution
and MFU calculation. The recipe/model still owns architecture-specific
`calculate_model_flops(...)`.
Recipes should compose the kit-owned `MFUHookConfig` under their `hooks` schema,
not redefine MFU configuration fields.

## Required Inputs

- model creation path and recipe model patches;
- actual batch metadata used for FLOPs: sequence length, packed segments,
  visual grids, routing counts, or freeze flags;
- recipe/model FLOPs provider and Hook registration paths;
- device type, effective precision, and optional configured hardware peak;
- distributed topology and gradient accumulation boundary.

## Workflow

### 1. Register MFUHook

```python
from functools import partial

from mvp_engine.kit import MFUHook

mfu = self.config.hooks.mfu
if mfu.enabled:
    self.hooks.register(
        MFUHook.from_config(
            mfu,
            device=self.device,
            model_flops_provider=partial(
                calculate_batch_flops,
                freeze_llm=self.config.model.freeze_llm,
            ),
        )
    )
```

### 2. Provide Model FLOPs

Patch or implement `model.calculate_model_flops(...)` near the model code. Pass
actual metadata such as `attention_mask`, `metadata.attention_segment_ids`, `image_grid_thw`,
and freeze flags. Do not compute MFU itself in the model patch.

### 3. Provide CPU-Batch FLOPs

Keep batch extraction near the recipe model code:

```python
def calculate_batch_flops(*, model, batch, freeze_llm):
    attention_mask = batch["metadata"].get("attention_segment_ids")
    if attention_mask is None:
        attention_mask = batch.get("attention_mask")
    return model.calculate_model_flops(
        batch_size=int(batch["input_ids"].shape[0]),
        seq_len=int(batch["input_ids"].shape[1]),
        attention_mask=attention_mask,
        freeze_llm=freeze_llm,
    )
```

`MFUHook` calls the provider from `train_pre_step.enter`, before the engine moves
the batch to the accelerator. The recipe engine does not publish MFU extras.

### 4. Let The Hook Log Sampling Windows

`MFUHook` accumulates every microbatch, synchronizes at the beginning and end of
each configured optimizer-step window, uses a private `MetricHub` to reduce
global FLOPs, maximum elapsed time, and total peak TFLOPs, then injects only
`perf/mfu` into the closing step. Raw MFU inputs are never published to Logger.
Intermediate steps do not repeat stale MFU values. The window begins before data
loading, so loader wait and preprocessing contribute to wall-clock MFU. Missing
device peak data produces no MFU entry.

Runtime peak resolution uses `MFUKit.PEAK_TFLOPS_BY_DEVICE_AND_PRECISION` (and
optional configured peak), not the CSV. Common CUDA and Ascend NPU names are
normalized from their runtime device APIs. Base engine
`optim.mixed_precision` is `bf16` or `fp32` only. Prefer dense peaks for
standard MFU unless structured sparsity is actually enabled.

## Validation

### Soft Validation

- FLOPs use actual batch metadata rather than static config defaults;
- accumulated FLOPs cover exactly the configured optimizer-step window;
- TP/CP ranks count each logical batch once;
- timing synchronizes only at sampling-window boundaries;
- data loading and preprocessing are inside the measured wall-time window;
- effective precision and peak TFLOPs are explicit or resolved by `MFUKit`;
- missing peak data does not create a guessed MFU value.

### Hard Validation

Runtime MFU validation requires real accelerator logs. CPU-only tests can check
wiring but not reported metric accuracy.

## Output

- State where `calculate_model_flops(...)` is injected.
- State where the CPU-batch FLOPs provider and `MFUHook` are registered.
- State device, precision, peak source, topology, validation, and remaining
  runtime gaps.

## Read On Demand

- `skills/kit/mfu-kit/SKILL.md`: kit API guide.
- `references/flops_formulas.md`: model FLOPs formulas.
- `references/distributed_mfu.md`: distributed scope and effective precision.
- `references/hardware_peak_flops.csv`: extended human peak table (not auto-loaded).
