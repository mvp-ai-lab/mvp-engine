"""Runtime hooks and utilities for sampled MFU logging."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable, Mapping
from math import isfinite
from typing import Any, ClassVar

import torch
import torch.distributed as dist
from pydantic import BaseModel, ConfigDict, Field

from mvp_engine.engine.hooks import Hook, HookContext, on
from mvp_engine.observability import MetricHub, logger

MODEL_FLOPS_KEY = "model_flops"
ModelFlopsProvider = Callable[..., float]


class MFUHookConfig(BaseModel):
    """Sampled model FLOPs utilization options."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    enabled: bool = False
    interval_steps: int = Field(100, ge=1)
    warmup_steps: int = Field(0, ge=0)
    device_name: str | None = None
    peak_tflops: float | None = Field(None, gt=0)


class MFUKit:
    """Build model FLOPs utilization metrics from recipe-provided FLOPs."""

    PEAK_TFLOPS_BY_DEVICE_AND_PRECISION: ClassVar[dict[tuple[str, str], float]] = {
        ("NVIDIA H100 SXM", "bf16"): 989.0,
        ("NVIDIA H100 SXM", "fp16"): 989.0,
        ("NVIDIA H100 PCIe", "bf16"): 756.0,
        ("NVIDIA H100 PCIe", "fp16"): 756.0,
        ("NVIDIA H200", "bf16"): 989.0,
        ("NVIDIA H200", "fp16"): 989.0,
        ("NVIDIA A100 80GB", "bf16"): 312.0,
        ("NVIDIA A100 80GB", "fp16"): 312.0,
        ("NVIDIA A100 40GB", "bf16"): 312.0,
        ("NVIDIA A100 40GB", "fp16"): 312.0,
        ("NVIDIA L40S", "bf16"): 733.0,
        ("NVIDIA L40S", "fp16"): 733.0,
        ("NVIDIA RTX 4090", "bf16"): 330.0,
        ("NVIDIA RTX 4090", "fp16"): 330.0,
        ("Huawei Ascend 950DT", "fp8"): 1000.0,
        ("Huawei Ascend 950DT", "fp4"): 2000.0,
        ("Huawei Ascend 950PR", "fp8"): 1000.0,
        ("Huawei Ascend 950PR", "fp4"): 2000.0,
        ("Huawei Ascend 910C", "bf16"): 780.0,
        ("Huawei Ascend 910C", "fp16"): 780.0,
        ("Huawei Ascend 910C", "int8"): 1560.0,
        ("Huawei Ascend 910B", "bf16"): 313.0,
        ("Huawei Ascend 910B", "fp16"): 313.0,
        ("Huawei Ascend 910B", "fp32"): 82.0,
        ("Huawei Ascend 910B", "int8"): 626.0,
        ("Huawei Ascend 910", "fp16"): 256.0,
        ("Huawei Ascend 910", "int8"): 512.0,
        ("Huawei Ascend 310P", "fp16"): 88.0,
        ("Huawei Ascend 310P", "int8"): 176.0,
        ("Huawei Ascend 310", "fp16"): 8.0,
        ("Huawei Ascend 310", "int8"): 16.0,
    }

    def __init__(self) -> None:
        """Initialize empty per-step FLOPs accounting state."""
        self.reset()

    def reset(self) -> None:
        """Clear accumulated FLOPs state."""
        self._accumulated_model_flops = 0.0

    def accumulate_microbatch(
        self,
        *,
        model_flops: float | None = None,
        model: Any | None = None,
        batch_size: int | None = None,
        seq_len: int | None = None,
        **model_flops_kwargs: Any,
    ) -> float:
        """Accumulate model FLOPs for one micro-batch."""
        microbatch_flops = model_flops
        if microbatch_flops is None:
            if model is None or batch_size is None or seq_len is None:
                raise ValueError("Either model_flops or model/batch_size/seq_len must be provided.")
            microbatch_flops = model.calculate_model_flops(
                batch_size=int(batch_size),
                seq_len=int(seq_len),
                **model_flops_kwargs,
            )
        if not isfinite(float(microbatch_flops)) or microbatch_flops < 0:
            raise ValueError("model_flops must be finite and non-negative.")

        self._accumulated_model_flops += float(microbatch_flops)
        return float(microbatch_flops)

    def calculate_mfu(
        self,
        *,
        model_flops_per_step: float,
        step_time_seconds: float,
        device_peak_tflops: float,
        world_size: int,
    ) -> float:
        """Compute model FLOPs utilization for one synchronized optimizer step."""
        if not isfinite(model_flops_per_step) or model_flops_per_step < 0:
            raise ValueError("model_flops_per_step must be finite and non-negative")
        if not isfinite(step_time_seconds) or step_time_seconds <= 0:
            raise ValueError("step_time_seconds must be finite and > 0")
        if not isfinite(device_peak_tflops) or device_peak_tflops <= 0:
            raise ValueError("device_peak_tflops must be finite and > 0")
        if world_size <= 0:
            raise ValueError("world_size must be > 0")

        total_peak_flops = device_peak_tflops * 1e12 * world_size
        achieved_flops_per_second = model_flops_per_step / step_time_seconds
        return float(achieved_flops_per_second / total_peak_flops)

    def reduce_to_global_flops_and_step_time(
        self,
        *,
        model_flops_per_step: float,
        step_time_seconds: float,
    ) -> tuple[float, float]:
        """Reduce local rank FLOPs by sum and synchronized step time by max."""
        if not dist.is_available() or not dist.is_initialized():
            return float(model_flops_per_step), float(step_time_seconds)

        device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else torch.device("cpu")
        values = torch.tensor(
            [float(model_flops_per_step), float(step_time_seconds)],
            device=device,
            dtype=torch.float64,
        )
        dist.all_reduce(values[0], op=dist.ReduceOp.SUM)
        dist.all_reduce(values[1], op=dist.ReduceOp.MAX)
        return float(values[0].item()), float(values[1].item())

    def reduce_to_global_mfu_inputs(
        self,
        *,
        model_flops: float,
        step_time_seconds: float,
        device_peak_tflops: float | None,
    ) -> tuple[float, float, float | None]:
        """Reduce global FLOPs, maximum elapsed time, and total device peak."""
        if not dist.is_available() or not dist.is_initialized():
            return float(model_flops), float(step_time_seconds), device_peak_tflops

        device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else torch.device("cpu")
        values = torch.tensor(
            [
                float(model_flops),
                float(step_time_seconds),
                float(device_peak_tflops or 0.0),
                float(device_peak_tflops is not None),
            ],
            device=device,
            dtype=torch.float64,
        )
        dist.all_reduce(values[0], op=dist.ReduceOp.SUM)
        dist.all_reduce(values[1], op=dist.ReduceOp.MAX)
        dist.all_reduce(values[2], op=dist.ReduceOp.SUM)
        dist.all_reduce(values[3], op=dist.ReduceOp.MIN)
        total_peak_tflops = float(values[2].item()) if bool(values[3].item()) else None
        return float(values[0].item()), float(values[1].item()), total_peak_tflops

    def normalize_device_name(self, device_name: str) -> str | None:
        """Map a raw GPU name to a canonical peak-table key."""
        normalized = device_name.strip()
        if not normalized:
            return None

        upper_name = normalized.upper().replace("-", " ").replace("_", " ")
        if "H200" in upper_name:
            return "NVIDIA H200"
        if "H100" in upper_name and "PCIE" in upper_name:
            return "NVIDIA H100 PCIe"
        if "H100" in upper_name and ("SXM" in upper_name or "80GB HBM3" in upper_name):
            return "NVIDIA H100 SXM"
        if "A100" in upper_name and "80GB" in upper_name:
            return "NVIDIA A100 80GB"
        if "A100" in upper_name and "40GB" in upper_name:
            return "NVIDIA A100 40GB"
        if "L40S" in upper_name:
            return "NVIDIA L40S"
        if "RTX 4090" in upper_name:
            return "NVIDIA RTX 4090"
        compact_name = upper_name.replace(" ", "")
        if "ASCEND950DT" in compact_name:
            return "Huawei Ascend 950DT"
        if "ASCEND950PR" in compact_name:
            return "Huawei Ascend 950PR"
        if "ASCEND910C" in compact_name:
            return "Huawei Ascend 910C"
        if "ASCEND910B" in compact_name:
            return "Huawei Ascend 910B"
        if "ASCEND910" in compact_name:
            return "Huawei Ascend 910"
        if "ASCEND310P" in compact_name:
            return "Huawei Ascend 310P"
        if "ASCEND310" in compact_name:
            return "Huawei Ascend 310"
        return normalized

    def detect_cuda_device_name(self) -> str | None:
        """Return the first CUDA device name reported by ``nvidia-smi``."""
        if torch.cuda.is_available():
            return self.normalize_device_name(torch.cuda.get_device_name(torch.cuda.current_device()))

        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                check=True,
                capture_output=True,
                text=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError):
            return None

        first_device = next((line.strip() for line in result.stdout.splitlines() if line.strip()), None)
        return self.normalize_device_name(first_device) if first_device is not None else None

    def detect_npu_device_name(self) -> str | None:
        """Return the active NPU device name reported by ``torch.npu``."""
        backend = getattr(torch, "npu", None)
        is_available = getattr(backend, "is_available", None)
        current_device = getattr(backend, "current_device", None)
        get_device_name = getattr(backend, "get_device_name", None)
        if not all(callable(function) for function in (is_available, current_device, get_device_name)):
            return None
        if not is_available():
            return None

        device_name = get_device_name(current_device())
        return self.normalize_device_name(device_name) if isinstance(device_name, str) else None

    def resolve_peak_tflops(
        self,
        *,
        device_type: str,
        precision: str,
        configured_device_name: str | None = None,
        configured_peak_tflops: float | None = None,
    ) -> tuple[str | None, float | None]:
        """Resolve the device name and peak TFLOPs used for MFU logging."""
        if configured_peak_tflops is not None:
            if not isfinite(configured_peak_tflops) or configured_peak_tflops <= 0:
                raise ValueError("configured_peak_tflops must be finite and positive.")
            resolved_device_name = (
                self.normalize_device_name(configured_device_name) if configured_device_name else None
            )
            return resolved_device_name, float(configured_peak_tflops)

        resolved_device_name = self.normalize_device_name(configured_device_name) if configured_device_name else None
        if resolved_device_name is None and device_type == "cuda":
            resolved_device_name = self.detect_cuda_device_name()
        if resolved_device_name is None and device_type == "npu":
            resolved_device_name = self.detect_npu_device_name()
        if resolved_device_name is None:
            return None, None

        peak_tflops = self.PEAK_TFLOPS_BY_DEVICE_AND_PRECISION.get((resolved_device_name, precision))
        if peak_tflops is None:
            return resolved_device_name, None
        return resolved_device_name, float(peak_tflops)

    def build_log(
        self,
        *,
        model_flops_per_step: float | None = None,
        model: Any | None = None,
        device_type: str,
        precision: str,
        batch_size: int | None = None,
        seq_len: int | None = None,
        step_time_seconds: float,
        gradient_accumulation_steps: int = 1,
        configured_device_name: str | None = None,
        configured_peak_tflops: float | None = None,
        **model_flops_kwargs: Any,
    ) -> dict[str, float]:
        """Build a standard ``perf/mfu`` log payload."""
        if step_time_seconds <= 0:
            if model_flops_per_step is None and model is None:
                self.reset()
            return {}

        local_model_flops_per_step = model_flops_per_step
        if local_model_flops_per_step is None:
            if model is not None and batch_size is not None and seq_len is not None:
                local_model_flops_per_step = model.calculate_model_flops(
                    batch_size=int(batch_size),
                    seq_len=int(seq_len),
                    **model_flops_kwargs,
                ) * int(gradient_accumulation_steps)
            elif self._accumulated_model_flops > 0:
                local_model_flops_per_step = self._accumulated_model_flops
            else:
                raise ValueError("No model FLOPs are available for MFU logging.")

        if model_flops_per_step is None and model is None:
            self.reset()

        _, device_peak_tflops = self.resolve_peak_tflops(
            device_type=device_type,
            precision=precision,
            configured_device_name=configured_device_name,
            configured_peak_tflops=configured_peak_tflops,
        )
        global_model_flops, global_step_time_seconds, total_peak_tflops = self.reduce_to_global_mfu_inputs(
            model_flops=float(local_model_flops_per_step),
            step_time_seconds=float(step_time_seconds),
            device_peak_tflops=device_peak_tflops,
        )
        if total_peak_tflops is None:
            return {}

        return {
            "perf/mfu": self.calculate_mfu(
                model_flops_per_step=float(global_model_flops),
                step_time_seconds=float(global_step_time_seconds),
                device_peak_tflops=float(total_peak_tflops),
                world_size=1,
            )
        }


class MFUHook(Hook):
    """Sample synchronized global MFU over optimizer-step windows."""

    ConfigSchema = MFUHookConfig
    checkpointable = False

    def __init__(
        self,
        device: torch.device,
        interval_steps: int = 100,
        *,
        warmup_steps: int = 0,
        configured_device_name: str | None = None,
        configured_peak_tflops: float | None = None,
        model_flops_provider: ModelFlopsProvider | None = None,
        kit: MFUKit | None = None,
    ) -> None:
        """Initialize MFU sampling and optional hardware peak overrides."""
        if isinstance(interval_steps, bool) or not isinstance(interval_steps, int):
            raise TypeError("interval_steps must be an integer.")
        if interval_steps <= 0:
            raise ValueError("interval_steps must be positive.")
        if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int):
            raise TypeError("warmup_steps must be an integer.")
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative.")
        if configured_peak_tflops is not None and (not isfinite(configured_peak_tflops) or configured_peak_tflops <= 0):
            raise ValueError("configured_peak_tflops must be finite and positive.")
        if model_flops_provider is not None and not callable(model_flops_provider):
            raise TypeError("model_flops_provider must be callable.")

        self.interval_steps = interval_steps
        self.warmup_steps = warmup_steps
        self.configured_device_name = configured_device_name
        self.configured_peak_tflops = configured_peak_tflops
        self.model_flops_provider = model_flops_provider
        self.kit = kit or MFUKit()
        self._metrics = MetricHub(device=device)
        self._metrics.register(
            ("model_flops", "peak_tflops", "peak_present"),
            accumulate="sum",
            reduce="sum",
        )
        self._metrics.register(
            "elapsed",
            accumulate="max",
            reduce="max",
        )
        self._metric_world_size = 1
        self._reset_window()

    @classmethod
    def from_config(
        cls,
        config: MFUHookConfig,
        *,
        device: torch.device,
        model_flops_provider: ModelFlopsProvider | None = None,
    ) -> MFUHook:
        """Build an MFU Hook from its shared configuration schema."""
        return cls(
            device=device,
            interval_steps=config.interval_steps,
            warmup_steps=config.warmup_steps,
            configured_device_name=config.device_name,
            configured_peak_tflops=config.peak_tflops,
            model_flops_provider=model_flops_provider,
        )

    @on("prepare_logger.exit")
    def register_metric(self, context: HookContext) -> None:
        """Register final MFU output and private distributed input metrics."""
        context.engine.metrics.register(
            "perf/mfu",
            accumulate="last",
            reduce="none",
        )
        self._metric_world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1

    @on("train_pre_step.enter")
    def prepare_microbatch_flops(self, context: HookContext) -> None:
        """Compute logical FLOPs from the recipe's CPU-batch provider."""
        if self.model_flops_provider is None:
            return

        microbatch = _microbatch_context(context)
        if microbatch.target_step <= self.warmup_steps or not _owns_logical_model_flops(context.engine):
            return
        microbatch.extras[MODEL_FLOPS_KEY] = self.model_flops_provider(
            model=context.engine.unwrapped_model,
            batch=microbatch.data,
        )

    @on("evaluate.enter")
    def pause_for_evaluation(self, context: HookContext) -> None:
        """Exclude evaluation from an open MFU timing window."""
        if self._window_started_at is None:
            return
        _synchronize_accelerator(context.engine)
        self._evaluation_started_at = time.perf_counter()

    @on("evaluate.exit")
    def resume_after_evaluation(self, context: HookContext) -> None:
        """Resume an open MFU timing window after evaluation completes."""
        if self._evaluation_started_at is None:
            return
        _synchronize_accelerator(context.engine)
        paused = time.perf_counter() - self._evaluation_started_at
        if self._window_started_at is not None:
            self._window_started_at += paused
        self._evaluation_started_at = None

    @on("data_step.enter")
    def start_window(self, context: HookContext) -> None:
        """Synchronize before loading the first microbatch in a measured window."""
        state = context.engine.train_loop.state
        if self._window_started_at is not None or state.micro_step != 0:
            return
        if state.steps_completed + 1 <= self.warmup_steps:
            return

        _synchronize_accelerator(context.engine)
        self._window_started_at = time.perf_counter()

    @on("forward_step.exit")
    def accumulate_microbatch(self, context: HookContext) -> None:
        """Accumulate recipe-provided logical FLOPs for one micro-batch."""
        if self._window_started_at is None:
            return

        microbatch = _microbatch_context(context)
        model_flops = 0.0
        if _owns_logical_model_flops(context.engine):
            if MODEL_FLOPS_KEY not in microbatch.extras:
                raise KeyError(f"train_pre_step must set ctx.extras[{MODEL_FLOPS_KEY!r}] for MFU logging.")
            model_flops = float(microbatch.extras[MODEL_FLOPS_KEY])

        self._window_model_flops += self.kit.accumulate_microbatch(model_flops=model_flops)

    @on("train_post_step.enter")
    def finish_window(self, context: HookContext) -> None:
        """Synchronize and inject MFU only when the configured window closes."""
        if self._window_started_at is None:
            return

        self._window_steps += 1
        engine = context.engine
        if self._window_steps < self.interval_steps and not engine.train_loop.should_stop:
            return

        microbatch = _microbatch_context(context)
        logs = self._build_window_log(engine)
        if logs:
            if not isinstance(microbatch.outputs, Mapping):
                raise TypeError("forward_step must set mapping outputs before MFU logging.")
            output_logs = microbatch.outputs.get("logs")
            if not isinstance(output_logs, dict):
                raise TypeError("forward_step outputs must contain a mutable logs dict.")
            output_logs.update(logs)

    @on("after_train.enter")
    def finish_partial_window(self, context: HookContext) -> None:
        """Log a final partial window after epoch or hook-driven early stopping."""
        if self._window_started_at is None or self._window_steps == 0:
            return
        engine = context.engine
        logs = self._build_window_log(engine)
        if logs:
            logger.log_metrics(
                logs,
                step=engine.train_loop.state.steps_completed,
                total_steps=engine.total_steps,
                force=True,
            )

    @on("train_pre_step.error")
    @on("train_exec_step.error")
    def reset_on_error(self, context: HookContext) -> None:
        """Discard an incomplete timing window after a failed train step."""
        self.kit.reset()
        self._metrics.reset()
        self._reset_window()

    def dispose(self) -> None:
        """Discard transient timing state."""
        self.kit.reset()
        self._metrics.reset()
        self._reset_window()

    def _reset_window(self) -> None:
        self._window_started_at: float | None = None
        self._evaluation_started_at: float | None = None
        self._window_steps = 0
        self._window_model_flops = 0.0

    def _build_window_log(self, engine: Any) -> dict[str, float]:
        _synchronize_accelerator(engine)
        elapsed = time.perf_counter() - self._window_started_at
        try:
            _, device_peak_tflops = self.kit.resolve_peak_tflops(
                device_type=engine.device.type,
                precision=str(engine.config.optim.mixed_precision),
                configured_device_name=self.configured_device_name,
                configured_peak_tflops=self.configured_peak_tflops,
            )
            self._metrics.update("model_flops", self._window_model_flops)
            self._metrics.update("elapsed", elapsed)
            self._metrics.update("peak_tflops", device_peak_tflops or 0.0)
            self._metrics.update("peak_present", device_peak_tflops is not None)
            raw = self._metrics.aggregate()
            if int(raw["peak_present"]) != self._metric_world_size:
                return {}
            return {
                "perf/mfu": self.kit.calculate_mfu(
                    model_flops_per_step=float(raw["model_flops"]),
                    step_time_seconds=float(raw["elapsed"]),
                    device_peak_tflops=float(raw["peak_tflops"]),
                    world_size=1,
                )
            }
        finally:
            self.kit.reset()
            self._metrics.reset()
            self._reset_window()


def _microbatch_context(context: HookContext) -> Any:
    if not context.args:
        raise ValueError(f"{context.name} must receive a MicrobatchContext argument.")
    return context.args[0]


def _owns_logical_model_flops(engine: Any) -> bool:
    mesh = getattr(engine, "parallel_mesh", None)
    if mesh is None:
        return True
    return mesh.tp.rank == 0 and mesh.cp.rank == 0


def _synchronize_accelerator(engine: Any) -> None:
    device = getattr(engine, "device", None)
    if device is None or device.type == "cpu":
        return
    backend = getattr(torch, device.type, None)
    is_available = getattr(backend, "is_available", None)
    synchronize = getattr(backend, "synchronize", None)
    if callable(is_available) and is_available() and callable(synchronize):
        synchronize()


__all__ = [
    "MODEL_FLOPS_KEY",
    "MFUHook",
    "MFUHookConfig",
    "MFUKit",
    "ModelFlopsProvider",
]
