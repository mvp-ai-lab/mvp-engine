"""Distributed evaluation balancing helpers."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from mvp_dataset.core import RuntimeContext

from mvp_engine.distributed import ParallelMesh
from mvp_engine.kit.llm.data import LLMModelInputGuard
from mvp_engine.kit.llm.data.types import LLM_METADATA_SCHEMA_VERSION

from .collator import KingllmBatchCollator


def _build_eval_dummy_batch(
    _context: RuntimeContext,
    *,
    collator: KingllmBatchCollator,
    pad_token_id: int,
    include_position_ids: bool,
) -> dict[str, Any]:
    """Build one collated batch used only to keep distributed forwards aligned."""
    sample = {
        "input_ids": torch.tensor([pad_token_id, pad_token_id], dtype=torch.long),
        "attention_mask": torch.ones(2, dtype=torch.long),
        "labels": torch.tensor([pad_token_id, pad_token_id], dtype=torch.long),
        "metadata": {
            "schema_version": LLM_METADATA_SCHEMA_VERSION,
            "attention_segment_ids": torch.ones(2, dtype=torch.long),
            "isolate_samples": include_position_ids,
            "sample_count": 1,
            "sample_records": [],
            "sample_spans": [],
            "token_source_ids": torch.zeros(2, dtype=torch.long),
        },
    }
    if include_position_ids:
        sample["position_ids"] = torch.arange(2, dtype=torch.long)
    list(
        LLMModelInputGuard(
            mode="failfast",
            ignore_index=collator.ignore_index,
            source_count=collator.source_count,
            verbose=False,
        ).push(sample)
    )
    batch = collator([sample])
    batch["metadata"]["is_dummy_batch"] = True
    return batch


def build_kingllm_eval_balance_group(parallel_mesh: ParallelMesh):
    """Build a CPU-capable process group over data-parallel ranks."""
    if not (dist.is_available() and dist.is_initialized()):
        return parallel_mesh.dp.group

    dp_group = parallel_mesh.dp.group
    if parallel_mesh.dp.world_size == 1:
        ranks = [dist.get_rank()]
    else:
        ranks = dist.get_process_group_ranks(dp_group) if dp_group is not None else list(range(dist.get_world_size()))
    return dist.new_group(
        ranks=ranks,
        backend="gloo",
        use_local_synchronization=True,
    )
