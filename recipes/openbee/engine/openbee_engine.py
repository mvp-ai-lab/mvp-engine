"""Training engine for the OpenBee recipe."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from mvp_engine.distributed import ParallelPlan, parallelize_model
from mvp_engine.engine import ENGINE_REGISTRY, LLMEngine, MicrobatchContext
from mvp_engine.kit import (
    MFUKit,
    MLLMDataKit,
    MLLMDataSpec,
    MLLMLoaderSpec,
    MLLMModelKit,
    MLLMPackingSpec,
    MLLMSampleSpec,
    MLLMSourceSpec,
    MLLMStepEstimationKit,
    MLLMTextOnlyBatchGuard,
    ModelInputs,
    OptimKit,
    QwenImageHandler,
    QwenVLChatSchemaHandler,
    QwenVLMediaHandler,
    QwenVLTokenizationHandler,
)
from mvp_engine.kit.loss import apply_chunked_token_loss_patch
from mvp_engine.utils.log import logger

from ..configs.schema import OpenBeeConfig
from ..model import (
    OpenBeeParallelPlanProvider,
    patch_qwen3vl_conv3d,
    patch_qwen3vl_model_flops,
)
from ..model.packing import prepare_packed_model_inputs

if TYPE_CHECKING:
    from transformers import ProcessorMixin


@ENGINE_REGISTRY.register()
class OpenBeeEngine(LLMEngine):
    """Recipe-local engine for the OpenBee recipe."""

    ConfigClass = OpenBeeConfig
    config: OpenBeeConfig

    processor: ProcessorMixin

    data_kit: MLLMDataKit
    model_kit: MLLMModelKit
    step_estimation_kit: MLLMStepEstimationKit
    mfu_kit: MFUKit
    optim_kit: OptimKit

    def __init__(self, config):
        """Initialize OpenBee-local distributed state and metric reducers."""
        super().__init__(config)
        self.config.resolve_batching_config(data_parallel_world_size=self.parallel_mesh.dp.world_size)
        self.data_kit = MLLMDataKit()
        self.model_kit = MLLMModelKit()
        self.step_estimation_kit = MLLMStepEstimationKit()
        self.mfu_kit = MFUKit()
        self.optim_kit = OptimKit()

    def prepare_dataloader(self, workflow: str = "train"):
        """Build the train dataloader over preprocessed multimodal samples.

        Args:
            workflow: Workflow name passed by the shared engine. Only ``train``
                is supported by this recipe.

        Returns:
            A ``TorchLoader`` pipeline that yields padded multimodal batches,
            or ``None`` for unsupported non-training workflows.
        """
        if workflow != "train":
            logger.warning(f"OpenBee engine does not support workflow '{workflow}'.")
            return

        # Step 1: build the shared processor.
        self.processor = self.data_kit.build_processor(
            self.config.model.pretrained_model_name_or_path,
            image_max_pixels=self.config.model.image_max_pixels,
        )

        # Step 2: declare the Qwen sample handlers.
        sample_spec = MLLMSampleSpec(
            schema_handler=QwenVLChatSchemaHandler(
                processor=self.processor,
                thinking_mode=self.config.data.thinking_mode,
            ),
            media_handler=QwenVLMediaHandler(processor=self.processor),
            tokenization_handler=QwenVLTokenizationHandler(
                processor=self.processor,
                max_seq_len=int(self.config.data.max_seq_len),
            ),
        )

        # Step 3: declare distributed placement and the training data spec.
        distribution = self.data_kit.build_distribution_spec(parallel_mesh=self.parallel_mesh)
        packing_spec = MLLMPackingSpec(
            max_seq_len=int(self.config.data.max_seq_len),
            algorithm="multi_pack",
            selection_strategy=self.config.data.packing_selection_strategy,
            open_pack_limit=int(self.config.data.packing_open_pack_limit),
            buffer_size=int(self.config.data.packing_buffer_size),
            block_causal=True,
        )
        loader_spec = MLLMLoaderSpec(
            batch_size=int(self.config.data.batch_size),
            num_workers=int(self.config.data.num_workers),
        )
        data_spec = MLLMDataSpec(
            source=MLLMSourceSpec(
                dataset_path=self.config.data.train_path,
                dataset_source="lance",
                ref_columns=tuple(self.config.data.ref_columns),
                seed=int(self.config.seed),
                resample=True,
                resolve_refs=True,
            ),
            sample=sample_spec,
            packing=packing_spec,
            loader=loader_spec,
            distribution=distribution,
        )

        # Step 4: when total_steps=-1, consume one finite packed data pass to estimate one-epoch steps.
        if self.config.loop.total_steps == -1:
            estimation_spec = MLLMDataSpec(
                source=MLLMSourceSpec(
                    dataset_path=self.config.data.train_path,
                    dataset_source="lance",
                    ref_columns=tuple(self.config.data.ref_columns),
                    seed=int(self.config.seed),
                    resample=False,
                    resolve_refs=False,
                ),
                sample=sample_spec,
                packing=packing_spec,
                loader=loader_spec,
                distribution=distribution,
            )
            estimation_dataset = self.data_kit.build_dataset(estimation_spec)
            dataset_meta = json.loads(Path(estimation_spec.source.dataset_path).read_text())
            estimate = self.step_estimation_kit.estimate_total_steps(
                estimation_dataset,
                total_source_samples=int(dataset_meta["row_count"]),
                batch_size=int(self.config.data.batch_size),
                gradient_accumulation_steps=int(self.config.optim.gradient_accumulation_steps),
                data_parallel_world_size=self.parallel_mesh.dp.world_size,
                data_parallel_group=self.parallel_mesh.dp.group,
                device=self.device,
            )
            self.config.loop.total_steps = estimate.total_steps

        # Step 5: build the real training dataset with the full preprocess.
        dataset = self.data_kit.build_dataset(data_spec)

        # Step 6: wrap the dataset in the normal TorchLoader.
        dataloader = self.data_kit.build_dataloader(dataset, data_spec, device=self.device)

        # Step 7: OpenBee forward requires one image tensor even for text-only batches.
        tokenizer = self.processor.tokenizer
        image_handler = QwenImageHandler()
        return dataloader.map(
            MLLMTextOnlyBatchGuard(
                dummy_inputs=image_handler.build_dummy_inputs(self.processor),
                media_keys=image_handler.OUTPUT_TENSOR_KEYS,
                pad_token_id=int(tokenizer.pad_token_id),
                ignore_index=sample_spec.tokenization_handler.ignore_index,
            )
        )

    def prepare_model(self) -> tuple[torch.nn.Module, ParallelPlan]:
        """Build, patch, compile, and parallelize the recipe model.

        Returns:
            The distributed-ready Qwen3-VL model and bound parallel plan.
        """
        model = self.model_kit.build_model(
            self.config.model.pretrained_model_name_or_path,
            trust_remote_code=getattr(self.config.model, "trust_remote_code", True),
            torch_dtype=getattr(self.config.model, "torch_dtype", "auto"),
            attn_implementation=self.config.model.attn_implementation,
        ).to(self.device)
        logger.info(f"Model name: {model.__class__.__name__}")

        model = self.model_kit.apply_model_patches(model, [patch_qwen3vl_conv3d, patch_qwen3vl_model_flops])
        model = apply_chunked_token_loss_patch(model)

        model = self.model_kit.apply_freeze_policy(
            model,
            freeze_vit=self.config.model.freeze_vit,
            freeze_projector=self.config.model.freeze_projector,
            freeze_llm=self.config.model.freeze_llm,
        )

        for parameter in model.parameters():
            if parameter.requires_grad and parameter.dtype != torch.float32:
                parameter.data = parameter.data.to(dtype=torch.float32)

        if self.config.model.gradient_checkpointing.enabled:
            model = self.model_kit.apply_gradient_checkpointing(
                model,
                use_reentrant=self.config.model.gradient_checkpointing.use_reentrant,
            )

        if self.config.model.compile.enabled:
            model = self.model_kit.apply_model_compile(
                model,
                backend=self.config.model.compile.backend,
                mode=self.config.model.compile.mode,
            )

        provider = OpenBeeParallelPlanProvider()
        return parallelize_model(model, self.parallel_mesh, self.config.parallel.model_dump(), provider)

    def prepare_optimizer(self) -> torch.optim.Optimizer:
        """Construct AdamW.

        Returns:
            The optimizer used by this recipe.
        """
        return self.optim_kit.build_optimizer(
            self.model,
            optimizer=self.config.optim.optimizer,
            lr=float(self.config.optim.lr),
            weight_decay=float(self.config.optim.weight_decay),
        )

    def prepare_scheduler(self):
        """Construct the learning-rate schedule used by this recipe.

        Returns:
            The Hugging Face cosine scheduler used by this recipe.
        """
        warmup_steps = math.ceil(self.total_steps * float(self.config.optim.warmup_ratio))
        return self.optim_kit.build_lr_scheduler(
            optimizer=self.optimizer,
            lr_scheduler="cosine",
            num_warmup_steps=warmup_steps,
            num_training_steps=self.total_steps,
        )

    def train_pre_step(self, ctx: MicrobatchContext) -> MicrobatchContext:
        """Prepare one micro-batch for forward.

        This reads DataKit token counts, moves tensors to the local device,
        prepares packed Qwen3-VL inputs, and casts visual tensors to the active
        mixed-precision dtype.
        """
        batch: ModelInputs = self.data_kit.to_device(ctx.data, self.device)
        ctx.sample_count = int(batch["num_source_samples"].sum())

        batch = prepare_packed_model_inputs(
            batch,
            model_config=self.unwrapped_model.config,
            attn_implementation=getattr(self.unwrapped_model.config, "_attn_implementation", None),
            mask_dtype=self.dtype if self.dtype.is_floating_point else torch.float32,
        )

        ctx.data = self.data_kit.to_device(batch, self.device)
        return ctx

    def forward_step(self, ctx: MicrobatchContext) -> None:
        """Run one forward pass and collect micro-batch training metrics.

        The patched model returns unreduced per-token CE loss. Token counts and
        local FLOPs are carried into later hooks for accumulation-window
        reduction and logging.
        """
        data: ModelInputs = ctx.data
        with torch.autocast(
            device_type=self.device_type,
            dtype=self.dtype,
            enabled=self.dtype != torch.float32,
        ):
            model_inputs = {
                key: value
                for key, value in data.items()
                if key not in {"pack_segment_ids", "total_tokens", "effective_tokens"}
            }
            outputs = self.model(**model_inputs)

        flops_attention_mask = data.get("pack_segment_ids")
        if flops_attention_mask is None:
            flops_attention_mask = data.get("attention_mask")
        self.mfu_kit.accumulate_microbatch(
            model=self.unwrapped_model,
            batch_size=int(data["input_ids"].shape[0]),
            seq_len=int(data["input_ids"].shape[1]),
            attention_mask=flops_attention_mask,
            image_grid_thw=data.get("image_grid_thw"),
            is_training=True,
            freeze_vit=bool(self.config.model.freeze_vit),
            freeze_projector=bool(self.config.model.freeze_projector),
            freeze_llm=bool(self.config.model.freeze_llm),
        )

        ctx.outputs = {
            "loss": outputs.loss,
            "logs": {
                "train/loss": 0,
            },
        }

    def train_post_step(self, ctx: MicrobatchContext) -> None:
        """Add recipe-specific MFU metrics to shared token-loss logging."""
        assert ctx.outputs is not None, "The forward step must populate ctx.outputs."
        ctx.outputs["logs"].update(
            self.mfu_kit.build_log(
                device_type=self.device.type,
                precision=str(self.config.optim.mixed_precision),
                step_time_seconds=float(self.timer.progress_time_latest),
            )
        )
        super().train_post_step(ctx)
