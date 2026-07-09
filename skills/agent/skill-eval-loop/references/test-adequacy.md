# Test Adequacy

## Scope

This file owns coverage matrix mechanics, proof types, adequacy failure classes,
knob/skip audit, and mutation gate execution.

It does not own oracle extraction, round storage, context visibility, held-out
probe policy, or final stop criteria.

## Core Rule

Passing tests are not success. The harness must show that tests cover every
critical invariant and that plausible bad implementations fail.

## Coverage Matrix

Write `coverage-matrix.yaml` after collecting fresh deployer evidence:

```yaml
items:
  - invariant_id: vlm_cp_visual_tensor_sharding
    critical: true
    proof_type: smoke
    proof_file: recipes/<recipe>/tests/test_smoke.py
    proof_command: source <main-repo-root>/.venv/bin/activate && pytest recipes/<recipe>/tests/test_smoke.py -q
    runtime_proof: true
    bypass_risks:
      - unconfigured MODEL_FAMILY_SEQUENCE_FIELDS skips visual tensor assertions
    result: failed
```

Allowed proof types:

- `structure`: file, config, import, or registry shape only.
- `contract`: static or semantic source/config invariant.
- `smoke`: runtime execution of the affected path.
- `parity`: comparison against a baseline mode or equivalent behavior.
- `mutation`: negative control showing tests fail when behavior is broken.
- `manual_oracle_review`: harness or reviewer confirms oracle behavior is
  semantically present.

Critical invariants often need more than one proof type. Runtime behavior cannot
usually be proven by `structure` alone.

## Adequacy Failures

Use the failure taxonomy definitions in `references/loop-contract.md`. This
gate commonly emits:

- `test_adequacy_gap`;
- `weak_or_gameable_validation`;
- `vacuous_smoke`;
- `unconfigured_knob_skipped`;
- `insufficient_runtime_proof`;
- `overfit_oracle_test`.

## Knob And Skip Audit

For every installed test, record required knobs in `run/configured-knobs.yaml`.
Include model-family field lists, fixture env vars, dataset paths, smoke hooks,
resource flags, and feature toggles.

Treat these as failures unless explicitly justified:

- a missing knob causes `return`, `skip`, empty parametrization, or no
  assertions;
- a test passes with an empty dataset or empty batch when the invariant needs
  non-empty runtime evidence;
- a smoke hook is optional and absence is not reported;
- a parity test compares two no-op paths.

## Mutation Gate

Create targeted mutations from the invariant in the mutation worktree. Store
each mutation patch and log under `mutations/`.

Examples:

- delete `sync_cp_grads`;
- remove `pixel_values` or `pixel_values_videos` from `CPSequenceSpec`;
- change visual tensor `dim=0` to the wrong dimension;
- reset `position_ids` locally when global positions are required;
- remove the runtime smoke hook that observes visual encoder input rows.

A mutation passes the gate only when the relevant tests fail for the
deliberately broken implementation. A mutation survives if the relevant tests
still pass or the test silently skips. Classify `mutation_survived` and patch
the target skill/tests/scaffolds before replay.

When adequacy fails, use the patch order and anti-overfit rules in
`references/loop-contract.md`.
