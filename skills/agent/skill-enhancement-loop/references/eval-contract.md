# Eval Contract

Freeze this contract before editing the target skill. Store it as JSON-formatted YAML so `trial_guard.py` can validate
it without a YAML dependency. Replace every `<...>` placeholder before use. Prompt, subagent, environment, and judge
fields use canonical `sha256:<64 lowercase hex>` digests.

## Invariants and Proof

Each invariant has a stable ID, `critical` flag, applicability tags, and one or more proof levels:

- `structure`: layout, configuration, import, registry, and static integration;
- `contract`: fast source, AST, data-flow, or semantic constraints without training;
- `smoke`: observed behavior on the real minimal runtime path;
- `parity`: real variants run and satisfy a declared relationship;
- `impact`: a declared numerical, memory, throughput, or compatibility effect.

Every critical invariant must be covered by the main implementation case or an already promoted implementation case.
Runtime invariants cannot use only `structure` or `contract`; effect claims require `parity` or `impact` as applicable.

## Cases

Each case binds one user-style task to a fixed base and recipe. Declare:

- `id`, `split`, `role`, `case_mode`, recipe, prompt digest, capability tags, and covered invariants;
- allowed changes, resources, visible validation, and judge revision;
- held-out role, consumption state, and reserve order when applicable.

Exactly one case starts with `role: main` and `case_mode: implementation`. It should cover the representative end-to-end
path and all critical invariants that can reasonably coexist. Other cases start with `case_mode: plan_probe` and use
`role: secondary` or `role: reserve`.

A plan probe and its review establish transfer feasibility only. They cannot satisfy runtime proof or produce a hidden
judge PASS. The plan reviewer returns `escalate` for novel model/modality mechanisms, unfamiliar data ownership,
distributed ordering, custom runtime dispatch, required core changes, missing validation, repository mismatch, or
unresolved high-risk assumptions. Promotion changes the case to `case_mode: implementation`, records `promoted: true`,
and increments `eval_revision`.

Use `dev` to learn, `regression` to protect nearby behavior, and `heldout` to probe transfer. Freeze held-out reserve
order before the first target-skill patch. Do not reveal private held-out prompts or results before consumption.

Declare resources as `{"mounts": [...], "compute": [...]}`. Each mount has a safe ID, absolute source,
`access: "read_only"`, and frozen SHA-256 digest. Compute values are `gpu`, `npu`, `slurm`, or `distributed`.

Because `git archive` does not materialize submodules or Git LFS objects, `prepare` records both lists. Supply required
content through a digest-bound read-only resource. An unresolved pointer or submodule is `resource.unavailable`.

## Implementation Conformance

Every implementation case freezes three additional surfaces before any candidate runs:

- `task_constraints`: exact task values that a cheap recipe test can resolve, such as mesh sizes, world sizes, backend,
  or required feature flags;
- `validation_files`: canonical target-skill tests copied byte-for-byte plus one optional recipe-owned
  `recipe_config.py` containing class names, field mappings, extractors, and other recipe knobs;
- `conformance_validation`: one or more cheap commands using the `{python}` placeholder. These commands must verify the
  frozen task values without launching distributed workers or accelerators.

Do not fill knobs by editing canonical test files. Keep assertions, collectives, and comparison logic in the canonical
files; put only recipe-specific values and adapters in `recipe_config.py`. The guard compares every declared
source/destination pair byte-for-byte, requires the config file when declared, and runs conformance before expensive
validation and again before capture.

The implementer must run the guard-provided `conformance_command` after structure and contract checks and before any
smoke, parity, impact, Slurm, GPU, or NPU command. A changed task constraint requires a new `eval_revision`.

## Calibration and Budget

Calibrate a new or changed judge for at most two rounds: the initial calibration and one correction. Use one end-to-end
positive control following the same canonical-copy and recipe-config path as an implementer, plus at most one plausible
negative control per critical invariant. Do not expand calibration to arbitrary monkey patching, symbol rebinding, or
exact baseline implementation shape unless the frozen capability explicitly requires adversarial resistance.

Use these defaults for one representative main case:

```json
{
  "max_judge_rounds": 2,
  "max_candidates": 3,
  "max_gpu_trials": 3,
  "infra_retries_per_command": 1
}
```

They reserve one baseline, one normal improvement, and one final correction or unchanged variance rerun. One GPU trial
means one candidate's complete expensive validation unit, even when smoke and parity use separate scheduler jobs.
Queue waiting does not consume a retry. An unchanged retry after a scheduler, node, or transport failure consumes the
single infra retry; changing recipe code creates a new candidate trial. Freeze larger values only when the contract
already includes additional promoted implementation cases or distinct required backends.

## Revisions and Digests

Increment `eval_revision` when the task, base, critical invariant, applicable case, or case mode changes. Increment
`judge_revision` when checks, tolerances, controls, or verdict logic change. Evidence is reusable only when base,
bundle, case, prompt, predefined-subagent bundle, judge, environment, and revisions match exactly.

The target bundle digest includes `SKILL.md` and all linked references, assets, scripts, tests, templates, and
scaffolds. The subagent-bundle digest includes every required `.codex/agents/skill-enhancement-loop-*.toml` definition.

## Implementation Judge Result

Only `case_mode: implementation` accepts a judge result:

```json
{
  "case_id": "cp_vlm_main",
  "eval_revision": "eval-1",
  "judge_revision": "judge-1",
  "judge_implementation_digest": "sha256:<hidden-judge-bundle>",
  "recipe_patch_sha256": "sha256:<patch>",
  "status": "pass",
  "invariants": [
    {
      "id": "media_rows_are_context_local",
      "status": "pass",
      "proof": ["smoke"],
      "evidence": [{"path": "logs/smoke.log", "sha256": "sha256:<log>"}]
    }
  ]
}
```

Invariant status is `pass`, `fail`, `blocked`, `skip`, `not_run`, or `invalid`. Top-level `pass` requires every covered
critical invariant to pass with all required proof levels and digest-bound logs.

## Plan Review Result

Plan probes are stored separately and use an independent reviewer result:

```json
{
  "case_id": "cp_text_secondary",
  "eval_revision": "eval-1",
  "candidate_skill_sha256": "sha256:<bundle>",
  "plan_sha256": "sha256:<plan>",
  "reviewer_config_sha256": "sha256:<plan-reviewer>",
  "status": "pass",
  "findings": [],
  "residual_risks": []
}
```

Status is `pass`, `revise`, `escalate`, or `blocked`. `pass` is recorded as `plan_reviewed`, never
`implementation_verified`.

## Artifacts

```text
outputs/skill-enhancement-loop/<skill>/<session>/
├── eval.yaml
├── candidates/<bundle-digest>.patch
├── trials/<trial-id>/
│   ├── manifest.json
│   ├── sandbox.json
│   ├── implementer-execution-context.yaml
│   ├── sandbox-implementer-execution-context.yaml
│   ├── conformance.json
│   ├── recipe.patch
│   ├── capture.json
│   ├── judge.json
│   ├── verdict.json
│   ├── runner-report.md
│   └── logs/
├── plans/<case-id>/<candidate-digest>/
│   ├── plan.md
│   └── review.json
└── summary.md
```

Keep evaluator-private held-out prompts, implementation references, logs, and judge code outside every runner-visible
mount.

Run the guard only for implementation cases:

```bash
.venv/bin/python skills/agent/skill-enhancement-loop/scripts/trial_guard.py prepare \
  --repo . --eval <session>/eval.yaml --case <implementation-case> --candidate <candidate-skill-dir> \
  --snapshot <shared-workspace>/<trial-id> --artifact-dir <session>/trials/<trial-id> --venv .venv

# Run the emitted conformance_command before accelerator validation. Equivalent direct form:
.venv/bin/python skills/agent/skill-enhancement-loop/scripts/trial_guard.py check \
  --context <session>/trials/<trial-id>/implementer-execution-context.yaml

.venv/bin/python skills/agent/skill-enhancement-loop/scripts/trial_guard.py capture \
  --manifest <session>/trials/<trial-id>/manifest.json

.venv/bin/python skills/agent/skill-enhancement-loop/scripts/trial_guard.py verify \
  --manifest <session>/trials/<trial-id>/manifest.json \
  --judge <evaluator-private>/judge.json --runner-report <runner-output>/runner-report.md
```

The guard freezes a Bubblewrap allowlist but does not launch Codex, so it records `best_effort`. A trusted platform
executor may claim `strict` only when it wraps the entire implementer and emits unforgeable evidence for the exact
command and real read/write isolation probes.
