"""Recipe-local KingLLM data kit."""

from __future__ import annotations

from functools import partial
from operator import methodcaller
from typing import Literal

import torch
from mvp_dataset import Dataset, TorchLoader
from mvp_dataset.core import RuntimeContext

from mvp_engine.kit.llm.data import (
    LLMDataKit,
    LLMModelInputGuard,
    LLMRawRowGuard,
    LLMSampleGuard,
)
from mvp_engine.kit.llm.data.sample import LLMSampleAssembler

from .attribution import KingllmSourceIdAssembler
from .balance import _build_eval_dummy_batch
from .collator import KingllmBatchCollator
from .filters import apply_lance_id_filters
from .packing import KingllmSequentialPackingAssembler
from .spec import KingllmDataSpec, KingllmMixedRawSourceSpec, KingllmRawSourceSpec


class KingllmDataKit(LLMDataKit):
    """Build KingLLM single or mixed raw-row sources before shared LLM stages."""

    def build_dataset(
        self,
        spec: KingllmDataSpec,
        *,
        guard_mode: Literal["skip", "failfast"],
    ) -> Dataset:
        """Build KingLLM raw sources followed by the standard LLM stages."""
        source = spec.source
        distribution = spec.distribution
        if distribution is None or distribution.device_mesh is None or distribution.dp_dims is None:
            context = RuntimeContext.from_runtime(seed=source.seed)
        else:
            context = RuntimeContext.from_runtime(
                seed=source.seed,
                device_mesh=distribution.device_mesh,
                dp_dims=distribution.dp_dims,
            )

        if isinstance(source, KingllmMixedRawSourceSpec):
            datasets = {}
            weights = {}
            for child in source.sources:
                dataset = self._build_child_source(child, context)
                datasets[child.name] = dataset
                weights[child.name] = child.weight
            dataset = Dataset.from_source(
                "mixed",
                datasets,
                context=context,
                strategy=source.mix_strategy,
                weights=weights,
            )
            fallback_source_name = None
        else:
            dataset = self._build_child_source(source, context)
            fallback_source_name = source.name

        dataset = dataset.assemble(partial(LLMRawRowGuard, mode=guard_mode, schema_handler=spec.sample.schema_handler))
        dataset = dataset.assemble(
            partial(
                KingllmSourceIdAssembler,
                spec.source_names,
                fallback_source_name=fallback_source_name,
            )
        )
        dataset = dataset.assemble(partial(LLMSampleAssembler, spec.sample))
        dataset = dataset.assemble(partial(LLMSampleGuard, mode=guard_mode))
        dataset = dataset.assemble(partial(KingllmSequentialPackingAssembler, spec.packing))
        dataset = dataset.map(methodcaller("to_model_inputs"))
        dataset = dataset.assemble(
            partial(
                LLMModelInputGuard,
                mode=guard_mode,
                ignore_index=spec.sample.tokenization_handler.ignore_index,
                source_count=len(spec.source_names),
                verbose=False,
            )
        )
        return dataset

    def build_eval_dataset(self, spec: KingllmDataSpec) -> Dataset:
        """Build and snapshot one finite named KingLLM evaluation dataset."""
        if not isinstance(spec.source, KingllmRawSourceSpec):
            raise TypeError("KingLLM evaluation snapshots require one source per named dataset.")
        if spec.source.resample:
            raise ValueError("KingLLM evaluation snapshot sources must be finite.")
        if spec.source.shuffle_mode != "none":
            raise ValueError("KingLLM evaluation snapshot sources must not shuffle.")
        if spec.packing.tail_policy != "pad":
            raise ValueError("KingLLM evaluation snapshots must preserve the packing tail.")
        return self.build_dataset(spec, guard_mode="failfast").snapshot()

    def build_collator(self, spec: KingllmDataSpec) -> KingllmBatchCollator:
        """Build the KingLLM collator with source attribution validation."""
        tokenizer = spec.sample.tokenization_handler.tokenizer
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            raise ValueError("Tokenizer must expose a pad_token_id to build an LLM collator.")
        return KingllmBatchCollator(
            pad_token_id=int(pad_token_id),
            ignore_index=spec.sample.tokenization_handler.ignore_index,
            source_count=len(spec.source_names),
        )

    def build_dataloader(
        self,
        dataset: Dataset,
        spec: KingllmDataSpec,
        *,
        device: torch.device | None = None,
    ):
        """Wrap a dataset, applying post-mix pack shuffle before batching when enabled."""
        loader = spec.loader
        pin_memory = loader.pin_memory
        if pin_memory is None:
            pin_memory = device is not None and device.type in {"cuda", "npu"}

        torch_loader = TorchLoader(
            dataset,
            num_workers=loader.num_workers,
            pin_memory=pin_memory,
            persistent_workers=loader.persistent_workers,
            multiprocessing_context=loader.multiprocessing_context,
        )
        if loader.post_mix_shuffle:
            torch_loader = torch_loader.shuffle(
                buffer_size=loader.post_mix_shuffle_buffer_size,
                initial=loader.post_mix_shuffle_initial,
                seed=loader.post_mix_shuffle_seed,
            )
        return torch_loader.batch(
            batch_size=loader.batch_size,
            drop_last=loader.drop_last,
            collate_fn=self.build_collator(spec),
        )

    def build_eval_dataloader(
        self,
        dataset: Dataset,
        spec: KingllmDataSpec,
        *,
        device: torch.device | None = None,
        balance_process_group=None,
        balance_device_process_group=None,
    ):
        """Build and balance one finite evaluation loader over complete batches."""
        if spec.loader.drop_last:
            raise ValueError("KingLLM evaluation loaders must keep incomplete batches.")
        if spec.loader.post_mix_shuffle:
            raise ValueError("KingLLM evaluation loaders must not shuffle packed rows.")
        loader = self.build_dataloader(dataset, spec, device=device)
        if balance_process_group is None:
            if (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and torch.distributed.get_world_size() > 1
            ):
                raise ValueError("Distributed evaluation balance requires a CPU-capable process group.")
            return loader

        tokenizer = spec.sample.tokenization_handler.tokenizer
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            raise ValueError("Tokenizer must expose a pad_token_id to balance evaluation loaders.")
        return loader.balance(
            drop_last=False,
            dummy_factory=partial(
                _build_eval_dummy_batch,
                collator=self.build_collator(spec),
                pad_token_id=int(pad_token_id),
                include_position_ids=bool(spec.packing.isolate_samples),
            ),
            topology="none",
            process_group=balance_process_group,
            device_process_group=balance_device_process_group,
        )

    def _build_child_source(self, source: KingllmRawSourceSpec, context: RuntimeContext) -> Dataset:
        dataset = Dataset.from_source(
            source.dataset_source,
            source.path,
            context=context,
            resample=source.resample,
            shuffle_mode=source.shuffle_mode,
        )
        dataset = apply_lance_id_filters(
            dataset,
            dataset_source=source.dataset_source,
            include_ids_file=source.include_ids_file,
            exclude_ids_file=source.exclude_ids_file,
            id_field=source.id_field,
        )
        if source.sample_fraction is not None and source.sample_fraction < 1:
            if source.resample and source.shuffle_mode in {"global", "chunk"}:
                raise ValueError(
                    "KingLLM sample_fraction with resample and shuffled Lance sources requires mvp-dataset PR #28."
                )
            assert source.sample_seed is not None
            dataset = dataset.sample(source.sample_fraction, seed=int(source.sample_seed))
        return dataset
