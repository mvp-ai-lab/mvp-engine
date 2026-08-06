"""Token-normalized SUM training path for causal language models."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from omegaconf import DictConfig

from mvp_engine.kit.llm import prepare_packed_text_model_inputs
from mvp_engine.kit.loss import TokenLossPlanHook
from mvp_engine.kit.loss.token_loss import TokenLossStats, TokenNormedLossKit
from mvp_engine.kit.optim import OptimKit

from .engine import Engine
from .loop import MicrobatchContext


class LLMEngine(Engine):
    """Orchestrate token-normalized SUM loss for causal LMs.

    Train micro-batch order is ``forward_step → loss_step → backward_step``.
    ``loss_step`` sums unreduced per-token loss, optionally spike-skips, calls
    ``TokenNormedLossKit.accumulate_microbatch``, and stores the returned direct
    loss sum in ``ctx.loss``. Base ``backward_step`` backprops ``ctx.loss`` with
    no provisional divisor. At window end, ``optimizer_step`` reduces stats and
    scales gradients once by ``1 / global_loss_token_count`` so the objective is
    ``Σ loss_sum / Σ loss_token_count``.

    Contract:

    - ``ctx.outputs["loss"]``: unreduced per-token real float tensor (requires grad)
    - ``ctx.outputs["logs"]``: mutable mapping for step metrics
    - ``ctx.data["metadata"]["loss_token_count"]``: positive loss-normalization denominator
    - ``ctx.data["metadata"]["input_token_count"]``: non-negative throughput accounting
    - ``data_parallel.gradient_reduction == "sum"`` (validated once after prepare_model)
    - ``TokenNormedLossKit`` uses the same mesh and SUM-reduced gradients
    - spike skip (engine policy): zero ``loss_sum``, accumulate ``loss_token_count=1``

    Subclasses own model construction, ``ParallelPlanProvider``, packing, eval,
    checkpoint policy, and extra metrics. Cadence (``window`` / ``auto`` / integer
    N) stays with the parallel plan. ``TokenNormedLossGuard`` is constructed
    inside the kit from optim spike config.
    """

    token_loss_kit: TokenNormedLossKit
    optim_kit: OptimKit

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
        self.optim_kit = OptimKit()

    def prepare_hooks(self) -> None:
        """Register the SUM plan validation hook."""
        super().prepare_hooks()
        self.hooks.register(TokenLossPlanHook())

    def prepare_optimizer(self) -> torch.optim.Optimizer:
        """Build the configured optimizer over all trainable LM parameters."""
        optim = self.config.optim
        parameter_groups = self.optim_kit.build_parameter_groups(
            self.model,
            policy=optim.parameter_group_policy,
        )
        optimizer_kwargs = {}
        if optim.optimizer in {"Adam", "AdamW"}:
            optimizer_kwargs = {
                "betas": (float(optim.adam_beta1), float(optim.adam_beta2)),
                "eps": float(optim.adam_epsilon),
            }
        return self.optim_kit.build_optimizer(
            parameter_groups,
            optimizer=optim.optimizer,
            lr=float(optim.lr),
            weight_decay=float(optim.weight_decay),
            **optimizer_kwargs,
        )

    def prepare_scheduler(self) -> torch.optim.lr_scheduler.LRScheduler:
        """Build the configured warmup and learning-rate schedule."""
        optim = self.config.optim
        scheduler_kwargs = {
            "num_warmup_steps": optim.resolve_warmup_steps(self.total_steps),
            "num_training_steps": self.total_steps,
        }
        if optim.lr_scheduler == "cosine_with_min_lr":
            if optim.min_lr_rate is None:
                raise ValueError("`optim.min_lr_rate` is required for `optim.lr_scheduler=cosine_with_min_lr`.")
            scheduler_kwargs["scheduler_specific_kwargs"] = {
                "min_lr_rate": float(optim.min_lr_rate),
            }
        return self.optim_kit.build_lr_scheduler(
            optimizer=self.optimizer,
            lr_scheduler=optim.lr_scheduler,
            **scheduler_kwargs,
        )

    def forward_step(self, ctx: MicrobatchContext) -> None:
        """Run a causal-LM forward pass and expose unreduced token loss."""
        data = ctx.data
        with torch.autocast(
            device_type=self.device_type,
            dtype=self.dtype,
            enabled=self.dtype != torch.float32,
        ):
            model_inputs = {key: value for key, value in data.items() if key != "metadata"}
            outputs = self.model(**model_inputs)
        ctx.outputs = {"loss": outputs.loss, "logs": {}}

    def train_pre_step(self, ctx: MicrobatchContext) -> MicrobatchContext:
        """Move and prepare one packed text batch for causal-LM forward."""
        batch = self.data_kit.to_device(ctx.data, self.device)
        ctx.data = prepare_packed_text_model_inputs(
            batch,
            attn_implementation=getattr(
                self.unwrapped_model.config,
                "_attn_implementation",
                None,
            ),
            mask_dtype=self.dtype if self.dtype.is_floating_point else torch.float32,
        )
        return ctx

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

        metadata = ctx.data["metadata"]
        loss_token_count = int(metadata["loss_token_count"])
        loss_sum = loss.to(dtype=torch.float32).sum()
        if not self.token_loss_kit.guard_loss(loss_sum, loss_token_count, step=ctx.step_before):
            loss_sum = loss_sum * 0.0
            loss_token_count = 1
        ctx.loss = self.token_loss_kit.accumulate_microbatch(
            loss_sum=loss_sum,
            loss_token_count=loss_token_count,
            input_token_count=int(metadata["input_token_count"]),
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
                "train/loss": stats.global_loss_sum / stats.global_loss_token_count,
                "perf/batch_time": step_time,
                "perf/toks_per_sec": (stats.global_input_token_count / step_time if step_time > 0 else 0.0),
                "tokens/input": stats.global_input_token_count,
                "tokens/loss": stats.global_loss_token_count,
            }
        )
        super().train_post_step(ctx)


__all__ = ["LLMEngine"]
