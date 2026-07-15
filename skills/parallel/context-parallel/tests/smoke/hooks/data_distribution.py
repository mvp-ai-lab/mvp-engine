"""Runtime context-group logical-sample replication assertions.

Test metadata:
- id: cp.smoke.data_distribution.replicated_samples
- layer: smoke
- applies_when:
  - every CP-on runtime smoke test
- resources:
  gpu: true
- installs_to:
  copy to recipes/<recipe>/tests/skills/context-parallel/smoke/data_distribution.py

Anti-gaming:
- Identity is extracted at ``train_pre_step_start``, before CP slicing.
- Rank ids, local slices, and synthetic constants are not logical sample ids.
"""

from __future__ import annotations

import hashlib
import json

import torch
import torch.distributed as dist

from common import apply_recipe_config
from mvp_engine.testing.smoke import smoke_assertion


LOGICAL_SAMPLE_EXTRACTOR = None


@smoke_assertion(
    id="cp.smoke.data_distribution.replicated_samples",
    phase="train_pre_step_start",
    checks="Every rank in one context group receives the same non-empty pre-slice logical sample identity.",
    failure_means="The dataloader may be sharding samples across context ranks instead of data-parallel ranks.",
    repair=(
        "Build dataloader distribution from the complete parallel mesh and configure LOGICAL_SAMPLE_EXTRACTOR "
        "to return stable sample ids or a stable digestible view of the raw batch."
    ),
)
def assert_train_pre_step_start(engine, ctx) -> None:
    """Compare a stable pre-slice sample identity across the active context group."""
    assert engine.parallel_mesh.cp.active, "The CP runtime smoke must use context > 1."
    local_success = False
    local_error = ""
    digest_bytes = bytes(32)
    try:
        if not callable(LOGICAL_SAMPLE_EXTRACTOR):
            raise TypeError("Fill LOGICAL_SAMPLE_EXTRACTOR for the recipe's raw batch.")
        identity = LOGICAL_SAMPLE_EXTRACTOR(engine=engine, ctx=ctx)
        if identity is None:
            raise ValueError("LOGICAL_SAMPLE_EXTRACTOR returned no identity.")
        if isinstance(identity, (str, bytes, tuple, list, dict)) and not identity:
            raise ValueError("LOGICAL_SAMPLE_EXTRACTOR returned an empty identity.")
        payload = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        digest_bytes = hashlib.sha256(payload).digest()
        local_success = True
    except Exception as exc:  # noqa: BLE001 - every rank must enter the diagnostic collective.
        local_error = f"{type(exc).__name__}: {exc}"

    status_and_digest = torch.tensor(
        [1 if local_success else 0, *digest_bytes],
        dtype=torch.uint8,
        device=engine.device,
    )
    gathered = [torch.empty_like(status_and_digest) for _ in range(engine.parallel_mesh.cp.world_size)]
    dist.all_gather(gathered, status_and_digest, group=engine.parallel_mesh.cp.group)

    statuses = [int(item[0].item()) for item in gathered]
    assert all(statuses), local_error or "A context peer could not produce a logical-sample identity."
    reference = gathered[0][1:]
    assert all(torch.equal(reference, item[1:]) for item in gathered[1:]), (
        "Context ranks received different logical samples before CP slicing."
    )

    if engine.parallel_mesh.dp.world_size > 1:
        dp_gathered = [torch.empty_like(status_and_digest) for _ in range(engine.parallel_mesh.dp.world_size)]
        dist.all_gather(dp_gathered, status_and_digest, group=engine.parallel_mesh.dp.group)
        dp_digests = {bytes(item[1:].detach().cpu().tolist()) for item in dp_gathered}
        assert len(dp_digests) > 1, (
            "All data-parallel ranks reported the same identity. Do not use a constant as logical-sample evidence."
        )


apply_recipe_config(globals())
