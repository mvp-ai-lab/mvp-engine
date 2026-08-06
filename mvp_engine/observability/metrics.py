"""Local accumulation and distributed aggregation for training metrics."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.distributed as dist

AccumulateMode = Literal["sum", "mean", "max", "last"]
ReduceMode = Literal["sum", "mean", "max", "none"]
MetricResult = float | str | torch.Tensor


@dataclass(slots=True)
class _Metric:
    name: str
    device: torch.device
    accumulate: AccumulateMode
    reduce: ReduceMode
    group: dist.ProcessGroup | None
    shape: tuple[int, ...]
    value: torch.Tensor | None = None
    count: torch.Tensor | None = None

    def update(self, value: Any, count: float = 1) -> None:
        if value is None:
            return
        if self.accumulate == "mean" and count <= 0:
            raise ValueError(f"Metric '{self.name}' count must be greater than zero.")
        if self.accumulate != "mean" and count != 1:
            raise ValueError(f"Metric '{self.name}' only accepts count for mean accumulation.")

        tensor = self._as_tensor(value)
        if tensor.shape != self.shape:
            raise ValueError(f"Metric '{self.name}' expected shape {self.shape}, got {tuple(tensor.shape)}.")

        if self.accumulate == "last":
            self.value = tensor
        elif self.accumulate in {"sum", "mean"}:
            self.value = tensor if self.value is None else self.value + tensor
        elif self.accumulate == "max":
            self.value = tensor if self.value is None else torch.maximum(self.value, tensor)

        if self.accumulate == "mean":
            count_tensor = torch.tensor(float(count), device=self.device, dtype=torch.float32)
            self.count = count_tensor if self.count is None else self.count + count_tensor

    def reset(self) -> None:
        self.value = None
        self.count = None

    def _as_tensor(self, value: Any) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            if value.is_complex():
                raise TypeError(f"Metric '{self.name}' does not support complex tensors.")
            if not value.is_floating_point():
                value = value.float()
            return value.detach().to(device=self.device, dtype=torch.float32)
        if isinstance(value, bool):
            return torch.tensor(float(value), device=self.device, dtype=torch.float32)
        if isinstance(value, (int, float)):
            return torch.tensor(float(value), device=self.device, dtype=torch.float32)
        raise TypeError(f"Unsupported metric value type for '{self.name}': {type(value).__name__}")


@dataclass(slots=True)
class _FusedMetric:
    metric: _Metric
    value_bucket: Literal["sum", "max"]
    value_offset: int
    value_size: int
    divisor_offset: int


@dataclass(slots=True)
class _FusedBucket:
    group: dist.ProcessGroup | None
    sum_parts: list[torch.Tensor]
    max_parts: list[torch.Tensor]
    metrics: list[_FusedMetric]
    sum_size: int = 0
    max_size: int = 0

    def add_sum(self, value: torch.Tensor) -> int:
        """Append one flattened SUM payload and return its offset."""
        flattened = value.reshape(-1)
        offset = self.sum_size
        self.sum_parts.append(flattened)
        self.sum_size += flattened.numel()
        return offset

    def add_max(self, value: torch.Tensor) -> int:
        """Append one flattened MAX payload and return its offset."""
        flattened = value.reshape(-1)
        offset = self.max_size
        self.max_parts.append(flattened)
        self.max_size += flattened.numel()
        return offset


class MetricHub:
    """Register, accumulate, and aggregate metric values.

    Process groups are injected per metric. Metrics sharing a process group are
    fused into at most one SUM and one MAX collective. The hub never creates or
    destroys distributed groups, and sorted metric names determine bucket and
    collective execution order. Strings use last-value semantics and do not
    participate in distributed reduction.
    """

    def __init__(self, device: torch.device, *, auto_register: bool = False) -> None:
        """Create an empty metric hub using ``device`` for aggregation state.

        Args:
            device: Device used for metric state and distributed collectives.
            auto_register: Register unknown updates as scalar or fixed-shape ``mean`` metrics.
        """
        self.device = device
        self.auto_register = auto_register
        self._metrics: dict[str, _Metric] = {}
        self._auto_metric_shapes: dict[str, tuple[int, ...]] = {}
        self._string_values: dict[str, str] = {}

    def register(
        self,
        name: str | Iterable[str],
        *,
        accumulate: AccumulateMode = "sum",
        reduce: ReduceMode = "sum",
        group: dist.ProcessGroup | None = None,
        shape: tuple[int, ...] = (),
    ) -> None:
        """Register one or more metrics with shared aggregation settings.

        Args:
            name: One metric name or an iterable of metric names.
            accumulate: Reduction applied to updates on each rank.
            reduce: Reduction applied across ``group``.
            group: Process group contributing to this metric; ``None`` uses the
                default group. Participating ranks must register an identical
                metric schema and group assignment.
            shape: Fixed tensor shape. The default empty shape represents a scalar.
        """
        if accumulate not in {"sum", "mean", "max", "last"}:
            raise ValueError(f"Unsupported accumulation mode: {accumulate}")
        if reduce not in {"sum", "mean", "max", "none"}:
            raise ValueError(f"Unsupported distributed reduce mode: {reduce}")

        names = (name,) if isinstance(name, str) else tuple(name)
        if not names:
            raise ValueError("At least one metric name is required.")
        if any(not isinstance(metric_name, str) for metric_name in names):
            raise TypeError("Metric names must be strings.")
        if len(names) != len(set(names)):
            raise ValueError("Metric names must be unique.")
        for metric_name in names:
            if metric_name in self._metrics or metric_name in self._string_values:
                raise ValueError(f"Metric '{metric_name}' is already registered.")

        for metric_name in names:
            self._metrics[metric_name] = _Metric(
                name=metric_name,
                device=self.device,
                accumulate=accumulate,
                reduce=reduce,
                group=group,
                shape=shape,
            )

    def is_registered(self, name: str) -> bool:
        """Return whether a metric name is registered."""
        return name in self._metrics or name in self._string_values

    def update(self, name: str, value: Any, *, count: float = 1) -> None:
        """Add a scalar, fixed-shape tensor, or string metric update.

        For mean accumulation, ``value`` is an additive total and ``count`` is
        its weight. For all other modes, ``count`` must remain one. When
        ``auto_register`` is enabled, unknown metrics default to ``mean`` local
        accumulation and distributed reduction.
        """
        if isinstance(value, str):
            if count != 1:
                raise ValueError(f"String metric '{name}' does not accept count.")
            if name in self._metrics:
                raise TypeError(f"Numeric metric '{name}' cannot be updated with a string.")
            self._string_values[name] = value
            return

        if name in self._string_values:
            raise TypeError(f"String metric '{name}' cannot be updated with a numeric value.")
        if name not in self._metrics:
            if not self.auto_register:
                raise KeyError(f"Metric '{name}' is not registered.")
            shape = tuple(value.shape) if isinstance(value, torch.Tensor) else ()
            self.register(name, accumulate="mean", reduce="mean", shape=shape)
            self._auto_metric_shapes[name] = shape
        self._metrics[name].update(value, count=count)

    def aggregate(self, *, reset: bool = False) -> dict[str, MetricResult]:
        """Return aggregated values using fused collectives per process group."""
        if self.auto_register:
            self._sync_auto_metrics()

        numeric = self._aggregate_numeric_metrics()
        aggregated = {name: numeric[name] for name in sorted(self._metrics) if name in numeric}
        aggregated.update(self._string_values)
        if reset:
            self.reset()
        return aggregated

    def reset(self) -> None:
        """Clear all accumulated metric state."""
        for metric in self._metrics.values():
            metric.reset()
        self._string_values.clear()

    def _aggregate_numeric_metrics(self) -> dict[str, MetricResult]:
        distributed = dist.is_available() and dist.is_initialized()
        results: dict[str, MetricResult] = {}
        buckets: list[_FusedBucket] = []
        buckets_by_group: dict[object, _FusedBucket] = {}

        for name in sorted(self._metrics):
            metric = self._metrics[name]
            if not distributed or metric.reduce == "none":
                value = self._local_result(metric)
                if value is not None:
                    results[name] = value
                continue

            group_key = None if metric.group is None or metric.group is dist.group.WORLD else id(metric.group)
            bucket = buckets_by_group.get(group_key)
            if bucket is None:
                bucket = _FusedBucket(
                    group=metric.group,
                    sum_parts=[],
                    max_parts=[],
                    metrics=[],
                )
                buckets_by_group[group_key] = bucket
                buckets.append(bucket)
            self._append_fused_metric(bucket, metric)

        for bucket in buckets:
            results.update(self._aggregate_bucket(bucket))
        return results

    def _append_fused_metric(self, bucket: _FusedBucket, metric: _Metric) -> None:
        weighted_mean = metric.accumulate == "mean" and metric.reduce == "mean"
        if metric.value is None:
            fill_value = float("-inf") if metric.reduce == "max" else 0.0
            value = torch.full(
                metric.shape,
                fill_value,
                device=self.device,
                dtype=torch.float32,
            )
        else:
            value = metric.value.clone()
            if metric.accumulate == "mean" and not weighted_mean:
                assert metric.count is not None
                value = value / metric.count

        if metric.reduce == "max":
            value_bucket: Literal["sum", "max"] = "max"
            value_offset = bucket.add_max(value)
        else:
            value_bucket = "sum"
            value_offset = bucket.add_sum(value)

        divisor = (
            metric.count.clone()
            if weighted_mean and metric.count is not None
            else torch.tensor(
                float(metric.value is not None),
                device=self.device,
                dtype=torch.float32,
            )
        )
        divisor_offset = bucket.add_sum(divisor)
        bucket.metrics.append(
            _FusedMetric(
                metric=metric,
                value_bucket=value_bucket,
                value_offset=value_offset,
                value_size=value.numel(),
                divisor_offset=divisor_offset,
            )
        )

    @staticmethod
    def _aggregate_bucket(bucket: _FusedBucket) -> dict[str, MetricResult]:
        sum_values = torch.cat(bucket.sum_parts)
        dist.all_reduce(sum_values, op=dist.ReduceOp.SUM, group=bucket.group)

        max_values = torch.cat(bucket.max_parts) if bucket.max_parts else None
        if max_values is not None:
            dist.all_reduce(max_values, op=dist.ReduceOp.MAX, group=bucket.group)

        results: dict[str, MetricResult] = {}
        for fused in bucket.metrics:
            divisor = sum_values[fused.divisor_offset]
            if divisor.item() == 0:
                continue
            source = sum_values if fused.value_bucket == "sum" else max_values
            assert source is not None
            value = source[fused.value_offset : fused.value_offset + fused.value_size].reshape(fused.metric.shape)
            if fused.metric.reduce == "mean":
                value = value / divisor
            results[fused.metric.name] = MetricHub._format_result(value)
        return results

    @staticmethod
    def _local_result(metric: _Metric) -> MetricResult | None:
        if metric.value is None:
            return None
        value = metric.value.clone()
        if metric.accumulate == "mean":
            assert metric.count is not None
            value = value / metric.count
        return MetricHub._format_result(value)

    @staticmethod
    def _format_result(value: torch.Tensor) -> MetricResult:
        if value.numel() == 1:
            return float(value.item())
        return value.detach().cpu()

    def _sync_auto_metrics(self) -> None:
        if not dist.is_available() or not dist.is_initialized():
            return

        local_schema = (self._auto_metric_shapes, tuple(sorted(self._string_values)))
        gathered_schemas: list[tuple[dict[str, tuple[int, ...]], tuple[str, ...]] | None] = [
            None
        ] * dist.get_world_size()
        dist.all_gather_object(gathered_schemas, local_schema)

        merged_shapes: dict[str, tuple[int, ...]] = {}
        string_names: set[str] = set()
        for schema in gathered_schemas:
            assert schema is not None
            shapes, strings = schema
            string_names.update(strings)
            for name, shape in shapes.items():
                previous_shape = merged_shapes.setdefault(name, shape)
                if previous_shape != shape:
                    raise ValueError(
                        f"Metric '{name}' has inconsistent shapes across ranks: {previous_shape} and {shape}."
                    )

        conflicting_names = sorted(string_names.intersection(merged_shapes))
        if conflicting_names:
            raise TypeError(f"Metrics have inconsistent string and numeric types across ranks: {conflicting_names}.")

        for name in sorted(merged_shapes):
            if not self.is_registered(name):
                self.register(name, accumulate="mean", reduce="mean", shape=merged_shapes[name])
        self._auto_metric_shapes = merged_shapes
