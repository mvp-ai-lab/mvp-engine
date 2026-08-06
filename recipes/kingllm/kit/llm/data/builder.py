"""Recipe-local KingLLM data-spec construction."""

from __future__ import annotations

from typing import Any

from mvp_engine.kit import (
    LLMDistributionSpec,
    LLMPackingSpec,
    LLMPretrainTextTokenizationHandler,
    LLMSampleSpec,
)
from mvp_engine.utils.storage import resolve_path_config

from ....configs.schema import KingllmDataConfig
from .schema import KingllmPretrainTextSchemaHandler
from .spec import (
    KingllmDataSpec,
    KingllmLoaderSpec,
    KingllmMixedRawSourceSpec,
    KingllmRawSourceSpec,
)


def build_kingllm_data_spec(
    config: KingllmDataConfig,
    *,
    tokenizer: Any,
    distribution: LLMDistributionSpec,
    seed: int,
    resample: bool | None = None,
    drop_last: bool = True,
    post_mix_shuffle: bool | None = None,
) -> KingllmDataSpec:
    """Build one complete KingLLM train, estimation, or evaluation data spec."""

    # Step 1: Resolve every configured source into the immutable runtime form.
    # PathConfig values may represent local paths or runtime bindings, so resolve
    # them before constructing the source spec. ``resample`` is an optional
    # workflow override: training normally keeps the per-source setting, while
    # finite estimation and evaluation explicitly force it off.
    sources = []
    for source in config.sources:
        path = resolve_path_config(source.path)
        if not path:
            raise ValueError(f"Missing path for KingLLM source {source.name!r}.")
        sources.append(
            KingllmRawSourceSpec(
                name=source.name,
                path=path,
                seed=seed,
                dataset_source=source.dataset_source,
                shuffle_mode=source.shuffle_mode,
                resample=source.resample if resample is None else resample,
                sample_fraction=source.sample_fraction,
                sample_seed=source.sample_seed,
                weight=source.weight,
                include_ids_file=resolve_path_config(source.include_ids_file),
                exclude_ids_file=resolve_path_config(source.exclude_ids_file),
                id_field=source.id_field,
            )
        )

    # Step 2: Preserve a single source as-is. Only wrap sources in a mixed spec
    # when mixing is actually required, so single-source evaluation keeps the
    # simple source contract expected by snapshot construction.
    source_spec = (
        sources[0]
        if len(sources) == 1
        else KingllmMixedRawSourceSpec(
            sources=tuple(sources),
            seed=seed,
            mix_strategy=config.mix_strategy,
        )
    )

    # Step 3: Describe raw-row normalization and tokenization. The schema
    # handler extracts the configured text field, then the tokenizer emits
    # chunks bounded by the same maximum length used by the packer below.
    sample_spec = LLMSampleSpec(
        schema_handler=KingllmPretrainTextSchemaHandler(
            text_field=config.text_field,
            source_id_fields=tuple((source.name, source.id_field) for source in config.sources),
        ),
        tokenization_handler=LLMPretrainTextTokenizationHandler(
            tokenizer=tokenizer,
            chunk_size=int(config.max_seq_len),
        ),
    )

    # Step 4: Describe how tokenized samples become fixed-length model inputs.
    # Tail and isolation options remain recipe-configurable because they change
    # the actual training or evaluation objective rather than loader mechanics.
    packing_spec = LLMPackingSpec(
        max_seq_len=int(config.max_seq_len),
        tail_policy=config.packing_tail_policy,
        isolate_samples=config.packing_isolate_samples,
    )

    # Step 5: Resolve loader behavior. ``drop_last`` and
    # ``post_mix_shuffle`` are workflow-level overrides: training uses its
    # configured shuffle and drops incomplete batches, while finite evaluation
    # keeps every packed row in deterministic order.
    shuffle = config.post_mix_shuffle

    # Step 6: Combine the independent source, sample, packing, loader, and
    # distribution declarations into the single spec consumed by KingllmDataKit.
    return KingllmDataSpec(
        source=source_spec,
        sample=sample_spec,
        packing=packing_spec,
        loader=KingllmLoaderSpec(
            batch_size=int(config.batch_size),
            num_workers=int(config.num_workers),
            drop_last=drop_last,
            post_mix_shuffle=(bool(shuffle.enabled) if post_mix_shuffle is None else bool(post_mix_shuffle)),
            post_mix_shuffle_buffer_size=int(shuffle.buffer_size),
            post_mix_shuffle_initial=shuffle.initial,
            post_mix_shuffle_seed=shuffle.seed,
        ),
        distribution=distribution,
    )
