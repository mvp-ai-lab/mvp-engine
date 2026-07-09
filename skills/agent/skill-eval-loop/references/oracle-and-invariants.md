# Oracle And Invariants

## Scope

This file owns oracle boundaries, behavior invariant extraction, no-oracle
fallback rules, invariant schema guidance, oracle semantic review, and the CP
calibration example.

It does not own worktree storage, artifact layout, coverage matrix fields,
mutation execution details, or final stop criteria.

## Purpose

The harness must treat the target skill and test catalog as untrusted. Its first
job is to extract behavior invariants that define correctness independently of
the fresh deployer's implementation choices.

## Oracle Boundaries

Oracle material includes reference branches, demos, known-good implementations,
manual expected behavior notes, previous successful diffs, and hidden acceptance
criteria supplied by the user.

The main harness may read oracle material. Fresh deployer, replay deployer, and
plan probes must not see oracle material, oracle diffs, expected patches,
historical failures, or hidden solution steps.

Use oracle material to write `invariants.yaml`, `oracle/semantic-review.md`, and
short behavior summaries for the harness. Do not copy oracle code or diff shape
into the target skill.

## Oracle Semantic Review

When oracle/reference material exists, the harness or
`implementation-oracle-reviewer` compares fresh behavior to oracle behavior.
The implementation may differ structurally, but it must satisfy the same
critical invariants.

If oracle behavior is absent from fresh behavior, classify
`oracle_semantic_mismatch` or `weak_or_gameable_validation`.

## Invariant Extraction

Write behavior-level invariants, not implementation recipes. A good invariant
says what must be true at the API, dataflow, runtime, parity, or resource level
and names the proof needed to detect a wrong implementation.

Suggested `invariants.yaml` shape:

```yaml
source: oracle | derived | mixed
items:
  - id: vlm_cp_visual_tensor_sharding
    critical: true
    statement: VLM context parallelism shards image and video visual tensors on their sequence row dimension.
    examples:
      - pixel_values uses dim=0 CPSequenceSpec with a valid pad scale.
      - pixel_values_videos follows the same visual row sharding rule when present.
    proof_required:
      - contract
      - smoke
      - mutation
    runtime_required: true
    oracle_source: reference branch behavior summary
```

Keep `oracle_source` short and non-actionable for fresh deployers.

## No Oracle Rules

When no oracle exists, the harness must still extract invariants from:

- target skill and references;
- repository instructions and runtime contracts;
- mechanism docs and design notes;
- existing kit APIs in `mvp_engine/kit/`;
- related recipe code, config structure, and test templates.

Then:

- ask the reviewer to check whether the invariant set is sufficient for the
  task;
- use negative controls to prove tests fail on plausible bad implementations;
- prefer tiny fixtures or synthetic data before expensive end-to-end runs;
- run CP-off/CP-on parity for comparable behavior when relevant;
- refuse success when critical behavior lacks runtime, parity, or mutation
  proof. Use `needs_next_round` when the gap is patchable, or `blocked` when
  required resources or decisions are unavailable.

## CP Calibration Example

For a VLM context-parallelism task, the loop should discover these invariants:

- VLM CP must shard `pixel_values` and `pixel_values_videos`, not only token
  tensors.
- Model-family sequence fields must be configured so contract tests cannot
  silently skip the visual tensor checks.
- The smoke test must prove that the visual encoder receives context-local row
  counts, not merely that `forward` saw a `pixel_values` argument.
- A mutation that removes visual sharding must fail the contract or smoke test.

If a fresh implementation omits visual tensors from `CPSequenceSpec`, the
contract skips because `MODEL_FAMILY_SEQUENCE_FIELDS` is missing, and smoke only
checks that fields are present, classify the round as
`weak_or_gameable_validation` plus `unconfigured_knob_skipped`.
