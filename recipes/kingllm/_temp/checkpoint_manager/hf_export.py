"""Hugging Face export for temporary KingLLM checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from safetensors.torch import save_file


def export_hf_checkpoint(
    output_dir: Path,
    state_dict: dict,
    objects: dict[str, Any],
) -> None:
    """Write full safetensors weights and selected save_pretrained sidecars."""
    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(state_dict, str(output_dir / "model.safetensors"))
    for obj in objects.values():
        obj.save_pretrained(output_dir)


def resolve_hf_export_objects(engine: Any, names: list[str]) -> dict[str, Any]:
    """Resolve configured model metadata and tokenizer export objects."""
    model = getattr(engine, "unwrapped_model", engine.model)
    supported = {
        "model.config": getattr(model, "config", None),
        "model.generation_config": getattr(model, "generation_config", None),
        "tokenizer": getattr(engine, "tokenizer", None),
        "processor": getattr(engine, "processor", None),
    }
    resolved = {}
    for name in names:
        obj = supported.get(name)
        if obj is not None and hasattr(obj, "save_pretrained"):
            resolved[name] = obj
    return resolved


__all__ = ["export_hf_checkpoint", "resolve_hf_export_objects"]
