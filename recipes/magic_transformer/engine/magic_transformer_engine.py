"""Training engine for the Magic Transformer fake-data recipe."""

from __future__ import annotations

from typing import TypedDict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler

from mvp_engine.distributed import ParallelPlan, parallelize_model
from mvp_engine.engine import ENGINE_REGISTRY, Engine, MicrobatchContext
from mvp_engine.kit import OptimKit
from mvp_engine.observability import logger

from ..configs.schema import MagicTransformerConfig
from ..dataset import InfiniteDistributedSampler, build_dataset
from ..model import MagicTransformerParallelPlanProvider, build_magic_transformer_model


class TrainBatch(TypedDict):
    """Normalized batch structure consumed by the Magic Transformer."""

    input_ids: torch.Tensor
    labels: torch.Tensor


@ENGINE_REGISTRY.register()
class MagicTransformerEngine(Engine):
    """Minimal next-token training engine backed by fake token data."""

    ConfigClass = MagicTransformerConfig
    config: MagicTransformerConfig

    def __init__(self, config: MagicTransformerConfig):
        """Initialize recipe-local reusable kits."""
        super().__init__(config)
        self.optim_kit = OptimKit()

    def prepare_dataloader(self, workflow: str = "train") -> DataLoader:
        """Build the requested split with distributed-aware sampling."""
        dataset = build_dataset(self.config, workflow)
        is_train = workflow == "train"

        if is_train:
            sampler = InfiniteDistributedSampler(
                dataset,
                num_replicas=self.parallel_mesh.dp.world_size,
                rank=self.parallel_mesh.dp.rank,
                shuffle=True,
                seed=self.config.seed,
            )
        else:
            sampler = DistributedSampler(
                dataset,
                num_replicas=self.parallel_mesh.dp.world_size,
                rank=self.parallel_mesh.dp.rank,
                shuffle=False,
            )

        return DataLoader(
            dataset,
            batch_size=int(self.config.data.batch_size),
            sampler=sampler,
            num_workers=int(self.config.data.num_workers),
            pin_memory=self.device.type == "cuda",
            drop_last=is_train,
            persistent_workers=int(self.config.data.num_workers) > 0,
        )

    def prepare_model(self) -> tuple[torch.nn.Module, ParallelPlan]:
        """Build the recipe model and adapt it to the configured mesh."""
        model = build_magic_transformer_model(self.config.model).to(self.device)
        logger.info(f" - Model name: {model.__class__.__name__}")

        provider = MagicTransformerParallelPlanProvider()
        return parallelize_model(model, self.parallel_mesh, self.config.parallel.model_dump(), provider)

    def prepare_optimizer(self) -> torch.optim.Optimizer:
        """Build the AdamW optimizer for all trainable parameters."""
        parameter_groups = self.optim_kit.build_parameter_groups(self.model, policy="all")
        return self.optim_kit.build_optimizer(
            parameter_groups,
            optimizer="AdamW",
            lr=float(self.config.optim.lr),
            weight_decay=float(self.config.optim.weight_decay),
        )

    def prepare_scheduler(self) -> torch.optim.lr_scheduler.LRScheduler:
        """Build the warmup-plus-cosine learning-rate schedule."""
        warmup_steps = int(self.total_steps * float(self.config.optim.warmup_ratio))
        return self.optim_kit.build_lr_scheduler(
            optimizer=self.optimizer,
            lr_scheduler="cosine",
            num_warmup_steps=warmup_steps,
            num_training_steps=self.total_steps,
        )

    def train_pre_step(self, ctx: MicrobatchContext) -> MicrobatchContext:
        """Move the fake token batch to the active device."""
        data: dict[str, torch.Tensor] = ctx.data
        ctx.data = {
            "input_ids": data["input_ids"].to(self.device, non_blocking=True),
            "labels": data["labels"].to(self.device, non_blocking=True),
        }
        return ctx

    def forward_step(self, ctx: MicrobatchContext) -> None:
        """Run one next-token prediction step and collect metrics."""
        data: TrainBatch = ctx.data
        self._last_batch_size = int(data["input_ids"].shape[0])
        self._last_seq_len = int(data["input_ids"].shape[1])

        with torch.autocast(
            device_type=self.device_type,
            dtype=self.dtype,
            enabled=self.dtype != torch.float32,
        ):
            logits = self.model(input_ids=data["input_ids"])
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                data["labels"].reshape(-1),
            )

        predictions = logits.argmax(dim=-1)
        token_accuracy = (predictions == data["labels"]).float().mean()

        ctx.outputs = {
            "loss": loss,
            "logs": {
                "train/loss": float(loss.item()),
                "train/token_acc": float(token_accuracy.item()),
            },
        }
