"""Token-normalized SUM training path for causal language models."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from omegaconf import DictConfig

from mvp_engine.kit.loss import TokenLossPlanHook
from mvp_engine.kit.loss.token_loss import TokenLossStats, TokenNormedLossKit

from .engine import Engine
from .loop import MicrobatchContext


class LLMEngine(Engine):
    """Orchestrate token-normalized SUM loss for causal LMs.

    Train micro-batch order is ``forward_step → loss_step → backward_step``.
    ``loss_step`` sums unreduced per-token loss, optionally spike-skips, calls
    ``TokenNormedLossKit.accumulate_microbatch``, and stores the returned direct
    loss sum in ``ctx.loss``. Base ``backward_step`` backprops ``ctx.loss`` with
    no provisional divisor. At window end, ``optimizer_step`` reduces stats and
    scales gradients once by ``1 / global_effective_tokens`` so the objective is
    ``Σ loss_sum / Σ effective_tokens``.

    Contract:

    - ``ctx.outputs["loss"]``: unreduced per-token real float tensor (requires grad)
    - ``ctx.outputs["logs"]``: mutable mapping for step metrics
    - ``ctx.data["effective_tokens"]`` / ``ctx.data["total_tokens"]``: non-negative ints
    - ``data_parallel.gradient_reduction == "sum"`` (validated once after prepare_model)
    - ``TokenNormedLossKit`` uses the same mesh and SUM-reduced gradients
    - spike skip (engine policy): zero ``loss_sum``, accumulate ``effective_tokens=1``

    Subclasses own model construction, ``ParallelPlanProvider``, packing, eval,
    checkpoint policy, and extra metrics. Cadence (``window`` / ``auto`` / integer
    N) stays with the parallel plan. ``TokenNormedLossGuard`` is constructed
    inside the kit from optim spike config.
    """

    token_loss_kit: TokenNormedLossKit

    def __init__(self, config: DictConfig) -> None:
        """Initialize the base engine and token-loss kit."""
        super().__init__(config)
        optim = self.config.optim
        self.token_loss_kit = TokenNormedLossKit(
            device=self.device,
            parallel_mesh=self.parallel_mesh,
            spike_multiplier=getattr(optim, "loss_spike_skip_multiplier", None),
            spike_window_size=int(getattr(optim, "loss_spike_skip_window_size", 8)),
            spike_min_history=int(getattr(optim, "loss_spike_skip_min_history", 3)),
        )

    def prepare_hooks(self) -> None:
        """Register the SUM plan validation hook."""
        super().prepare_hooks()
        self.hooks.register(TokenLossPlanHook())

    def loss_step(self, ctx: MicrobatchContext) -> None:
        """Accumulate the token SUM objective and store it in ``ctx.loss``."""
        outputs = ctx.outputs
        if not isinstance(outputs, Mapping) or "loss" not in outputs:
            raise KeyError("forward_step must set ctx.outputs['loss'].")
        loss = outputs["loss"]
        if not isinstance(loss, torch.Tensor) or loss.ndim == 0:
            raise ValueError("outputs['loss'] must be an unreduced per-token tensor.")
        if not loss.is_floating_point() or loss.is_complex() or not loss.requires_grad:
            raise ValueError("outputs['loss'] must be a real floating-point tensor that requires grad.")

        effective_tokens = int(ctx.data["effective_tokens"])
        loss_sum = loss.to(dtype=torch.float32).sum()
        if not self.token_loss_kit.guard_loss(loss_sum, effective_tokens, step=ctx.step_before):
            loss_sum = loss_sum * 0.0
            effective_tokens = 1
        ctx.loss = self.token_loss_kit.accumulate_microbatch(
            loss_sum=loss_sum,
            effective_tokens=effective_tokens,
            total_tokens=int(ctx.data["total_tokens"]),
        )

    def optimizer_step(self, ctx: MicrobatchContext) -> None:
        """Reduce token stats, rescale grads, then run the base optimizer step."""
        if not ctx.is_step_end:
            raise ValueError("optimizer_step is only valid at accumulation window end.")

        stats = self.token_loss_kit.reduce_window()
        self.token_loss_kit.rescale_grads(self.model.parameters(), stats)
        ctx.extras["token_loss_stats"] = stats
        super().optimizer_step(ctx)
        self.token_loss_kit.reset()

    def train_post_step(self, ctx: MicrobatchContext) -> None:
        """Write reduced token metrics, then delegate to base logging."""
        stats: TokenLossStats = ctx.extras["token_loss_stats"]
        step_time = float(self.timer.progress_time_latest)
        ctx.outputs["logs"].update(
            {
                "train/loss": stats.global_loss_sum / stats.global_effective_tokens,
                "perf/batch_time": step_time,
                "perf/toks_per_sec": (stats.global_total_tokens / step_time if step_time > 0 else 0.0),
                "tokens/total": stats.global_total_tokens,
                "tokens/effective": stats.global_effective_tokens,
            }
        )
        super().train_post_step(ctx)


__all__ = ["LLMEngine"]
