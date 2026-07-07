"""Stable, process-independent fingerprints for MLLM processor-backed handlers.

The mvp-dataset resume machinery validates that a resumed loader/dataset pipeline
is configured identically to the one that produced a checkpoint by comparing
per-stage/collator fingerprints. MLLM handlers hold a live Hugging Face
``processor`` object; its default ``repr`` embeds a per-process memory address, so
any fingerprint that falls back to it changes every run and makes resume fail with
``ResumeLoaderMismatch`` (issue #139).

``processor_fingerprint`` extracts the processor's *behavior-relevant* config into a
stable hash. It must stay behavior-complete: any processor field that changes how
samples are rendered, tokenized, or image-processed should be included, so a genuine
config change is still detected on resume rather than silently accepted. To that end
it hashes the full serialized fast tokenizer (vocab/merges/normalizer) and the full
image-processor config (``to_dict``), not just a shallow summary.
"""

from __future__ import annotations

import hashlib
from typing import Any

from mvp_dataset.core.resume import stable_fingerprint


def _tokenizer_fingerprint(tokenizer: Any) -> dict[str, Any] | None:
    """Return a stable identity for a tokenizer, including full vocab/merges when available."""
    if tokenizer is None:
        return None
    # HF tokenizer repr is value-based (class, name_or_path, vocab size, special/added
    # tokens) but shallow. For fast tokenizers, also hash the serialized backend, which
    # covers the actual vocab, merges, normalizer, and pre-tokenizer.
    fingerprint: dict[str, Any] = {"repr": repr(tokenizer), "chat_template": getattr(tokenizer, "chat_template", None)}
    to_str = getattr(getattr(tokenizer, "backend_tokenizer", None), "to_str", None)
    if callable(to_str):
        try:
            fingerprint["serialized_sha256"] = hashlib.sha256(to_str().encode("utf-8")).hexdigest()
        except Exception:  # noqa: BLE001 - best-effort; repr still identifies the tokenizer
            pass
    return fingerprint


def _image_processor_fingerprint(image_processor: Any) -> dict[str, Any] | None:
    """Return a stable identity for an image processor, using its full config when available."""
    if image_processor is None:
        return None
    fingerprint: dict[str, Any] = {"type": type(image_processor).__name__}
    to_dict = getattr(image_processor, "to_dict", None)
    if callable(to_dict):
        try:
            # Full config: geometry plus rescale/normalize params (image_mean/std, do_*),
            # which change pixel_values even when placeholder geometry is unchanged.
            fingerprint["config"] = repr(sorted(to_dict().items()))
            return fingerprint
        except Exception:  # noqa: BLE001 - fall back to explicit geometry below
            pass
    fingerprint.update(
        {
            "patch_size": getattr(image_processor, "patch_size", None),
            "merge_size": getattr(image_processor, "merge_size", None),
            "size": repr(getattr(image_processor, "size", None)),
        }
    )
    return fingerprint


def processor_fingerprint(processor: Any) -> dict[str, Any]:
    """Return a stable, JSON-serializable descriptor of a processor's config.

    Args:
        processor: Hugging Face processor (or tokenizer-only stand-in) shared by the
            schema, tokenization, and media handlers.

    Returns:
        A dict of behavior-relevant processor config with no per-process object
        identity. Suitable as a nested payload inside a handler ``fingerprint()``.
    """
    tokenizer = getattr(processor, "tokenizer", None)
    image_processor = getattr(processor, "image_processor", None)
    return {
        "processor_type": type(processor).__name__,
        "tokenizer": _tokenizer_fingerprint(tokenizer),
        "chat_template": getattr(processor, "chat_template", None) or getattr(tokenizer, "chat_template", None),
        "image_token": getattr(processor, "image_token", None),
        "min_image_size": getattr(processor, "min_image_size", None),
        "max_image_size": getattr(processor, "max_image_size", None),
        "image_processor": _image_processor_fingerprint(image_processor),
    }


def stable_hash(payload: Any) -> str:
    """Hash a JSON-serializable payload into a stable fingerprint string."""
    return stable_fingerprint(payload)
