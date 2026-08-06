"""Cumulative multi-source token-mix observation for LLM training."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from mvp_engine.engine import Hook, HookContext, on


class TokenMixHook(Hook):
    """Accumulate, reduce, log, and restore per-source token counts."""

    def __init__(self, source_names: tuple[str, ...]) -> None:
        """Initialize zero-valued window and cumulative source counts."""
        if not source_names or len(source_names) != len(set(source_names)):
            raise ValueError("Token-mix source names must be non-empty and unique.")
        self.source_names = source_names
        self.window_input = torch.zeros(len(source_names), dtype=torch.int64)
        self.window_loss = torch.zeros(len(source_names), dtype=torch.int64)
        self.total_input = torch.zeros(len(source_names), dtype=torch.int64)
        self.total_loss = torch.zeros(len(source_names), dtype=torch.int64)
        self._metrics_registered = False

    @on("before_train.exit")
    def register_metrics(self, context: HookContext) -> None:
        """Register cumulative metrics with last-value interval semantics."""
        if self._metrics_registered:
            return
        ratio_names = tuple(name for name in self._metric_values() if name.endswith("_ratio"))
        context.engine.metrics.register(
            ratio_names,
            accumulate="last",
            reduce="none",
        )
        self._metrics_registered = True

    @on("loss_step.enter")
    def accumulate_microbatch(self, context: HookContext) -> None:
        """Accumulate local per-source counts for one training microbatch."""
        ctx = context.args[0]
        metadata = ctx.data["metadata"]
        input_counts = self._source_counts(
            metadata.get("source_input_token_counts"),
            name="source_input_token_counts",
        )
        loss_counts = self._source_counts(
            metadata.get("source_loss_token_counts"),
            name="source_loss_token_counts",
        )
        self.window_input += input_counts
        self.window_loss += loss_counts

    @on("train_exec_step.error")
    def reset_failed_window(self, context: HookContext) -> None:
        """Discard counts from an execution window that did not complete."""
        del context
        self.window_input.zero_()
        self.window_loss.zero_()

    @on("optimizer_step.exit")
    def reduce_window(self, context: HookContext) -> None:
        """Reduce the completed accumulation window and update cumulative counts."""
        if context.exception is not None:
            return
        engine = context.engine
        counts = torch.stack((self.window_input, self.window_loss)).to(engine.device)
        group = engine.parallel_mesh.dp.group
        if group is not None and dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=group)
        reduced = counts.to(device="cpu", dtype=torch.int64)
        self.total_input += reduced[0]
        self.total_loss += reduced[1]
        self.window_input.zero_()
        self.window_loss.zero_()

    @on("train_post_step.enter")
    def publish_metrics(self, context: HookContext) -> None:
        """Attach cumulative source-mix metrics to the main step log."""
        ctx = context.args[0]
        if not isinstance(ctx.outputs, dict):
            raise TypeError("Token-mix logging requires mapping outputs.")
        logs = ctx.outputs.get("logs")
        if not isinstance(logs, dict):
            raise TypeError("Token-mix logging requires outputs['logs'] mapping.")
        logs.update(self._metric_values())

    def state_dict(self) -> dict[str, Any]:
        """Return cumulative counts for Hook checkpoint persistence."""
        return {
            "schema_version": 1,
            "source_names": list(self.source_names),
            "total_input": self.total_input.tolist(),
            "total_loss": self.total_loss.tolist(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore cumulative counts while validating source identity and shape."""
        if state.get("schema_version") != 1:
            raise ValueError("Unsupported token-mix state schema version.")
        if state.get("source_names") != list(self.source_names):
            raise ValueError("Token-mix source names do not match the current config.")
        self.total_input = self._restored_counts(state.get("total_input"), "total_input")
        self.total_loss = self._restored_counts(state.get("total_loss"), "total_loss")
        self.window_input.zero_()
        self.window_loss.zero_()

    def _metric_values(self) -> dict[str, float | str]:
        input_total = int(self.total_input.sum().item())
        loss_total = int(self.total_loss.sum().item())
        values: dict[str, float | str] = {}
        for source_id, source_name in enumerate(self.source_names):
            source_input = int(self.total_input[source_id].item())
            source_loss = int(self.total_loss[source_id].item())
            prefix = f"mix/{source_name}"
            values[f"{prefix}/input_tokens_total"] = str(source_input)
            values[f"{prefix}/input_ratio"] = source_input / input_total if input_total > 0 else 0.0
            values[f"{prefix}/loss_tokens_total"] = str(source_loss)
            values[f"{prefix}/loss_ratio"] = source_loss / loss_total if loss_total > 0 else 0.0
        return values

    def _source_counts(self, value: Any, *, name: str) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"metadata.{name} must be a tensor.")
        counts = value.detach().to(device="cpu", dtype=torch.int64)
        if counts.ndim != 1 or counts.numel() != len(self.source_names):
            raise ValueError(f"metadata.{name} must have shape ({len(self.source_names)},).")
        return counts

    def _restored_counts(self, value: Any, name: str) -> torch.Tensor:
        if not isinstance(value, list) or len(value) != len(self.source_names):
            raise ValueError(f"Token-mix state {name} must contain one value per source.")
        if any(not isinstance(item, int) or isinstance(item, bool) or item < 0 for item in value):
            raise ValueError(f"Token-mix state {name} must contain non-negative integers.")
        return torch.tensor(value, dtype=torch.int64)


__all__ = ["TokenMixHook"]
