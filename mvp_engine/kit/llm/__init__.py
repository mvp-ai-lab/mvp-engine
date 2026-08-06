"""Reusable text-only LM training kits."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .data import (
        LLMBatchCollator,
        LLMDataKit,
        LLMDataSpec,
        LLMDistributionSpec,
        LLMLoaderSpec,
        LLMPack,
        LLMPackingAssembler,
        LLMPackingSpec,
        LLMPretrainTextSchemaHandler,
        LLMPretrainTextTokenizationHandler,
        LLMSample,
        LLMSampleSpec,
        LLMSchemaHandler,
        LLMSegment,
        LLMSourceSpec,
        LLMTokenizationHandler,
        ModelInputs,
        QwenChatSchemaHandler,
        QwenChatTokenizationHandler,
    )
    from .model import LLMModelKit
    from .model_inputs import prepare_packed_text_model_inputs
    from .packed_attention import (
        build_packed_block_causal_mask,
        build_packed_fa2_varlen_kwargs,
        prepare_packed_attention_inputs,
        validate_packed_attention_segment_ids,
    )
    from .token_mix import TokenMixHook
    from .utils import LLMStepEstimateResult, LLMStepEstimationKit

__all__ = [
    "LLMBatchCollator",
    "LLMDataSpec",
    "LLMDistributionSpec",
    "LLMDataKit",
    "LLMModelKit",
    "LLMLoaderSpec",
    "LLMPack",
    "LLMPackingAssembler",
    "LLMPackingSpec",
    "LLMPretrainTextSchemaHandler",
    "LLMPretrainTextTokenizationHandler",
    "LLMSample",
    "LLMSampleSpec",
    "LLMSchemaHandler",
    "LLMSegment",
    "LLMSourceSpec",
    "LLMStepEstimateResult",
    "LLMStepEstimationKit",
    "LLMTokenizationHandler",
    "ModelInputs",
    "QwenChatSchemaHandler",
    "QwenChatTokenizationHandler",
    "TokenMixHook",
    "build_packed_block_causal_mask",
    "build_packed_fa2_varlen_kwargs",
    "prepare_packed_attention_inputs",
    "prepare_packed_text_model_inputs",
    "validate_packed_attention_segment_ids",
]

_EXPORT_MODULES = {
    "LLMBatchCollator": ".data",
    "LLMDataSpec": ".data",
    "LLMDistributionSpec": ".data",
    "LLMDataKit": ".data",
    "LLMLoaderSpec": ".data",
    "LLMPack": ".data",
    "LLMPackingAssembler": ".data",
    "LLMPackingSpec": ".data",
    "LLMPretrainTextSchemaHandler": ".data",
    "LLMPretrainTextTokenizationHandler": ".data",
    "LLMSample": ".data",
    "LLMSampleSpec": ".data",
    "LLMSchemaHandler": ".data",
    "LLMSegment": ".data",
    "LLMSourceSpec": ".data",
    "LLMStepEstimateResult": ".utils",
    "LLMStepEstimationKit": ".utils",
    "LLMTokenizationHandler": ".data",
    "ModelInputs": ".data",
    "QwenChatSchemaHandler": ".data",
    "QwenChatTokenizationHandler": ".data",
    "TokenMixHook": ".token_mix",
    "build_packed_block_causal_mask": ".packed_attention",
    "build_packed_fa2_varlen_kwargs": ".packed_attention",
    "LLMModelKit": ".model",
    "prepare_packed_attention_inputs": ".packed_attention",
    "prepare_packed_text_model_inputs": ".model_inputs",
    "validate_packed_attention_segment_ids": ".packed_attention",
}


def __getattr__(name: str):
    """Lazily resolve text-LM kit exports from their implementation modules."""
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    return getattr(import_module(_EXPORT_MODULES[name], __name__), name)
