"""Machine-readable KingLLM evaluation result artifacts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def write_evaluation_result(
    destination: str | Path,
    *,
    run_id: str,
    step: int,
    metrics: Mapping[str, float | int],
    config: Mapping[str, Any],
) -> None:
    """Atomically write evaluation metrics and resolved config."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "run_id": run_id,
        "step": int(step),
        "metrics": dict(metrics),
        "config": dict(config),
    }
    temporary = destination.with_name(f".{destination.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


__all__ = ["write_evaluation_result"]
