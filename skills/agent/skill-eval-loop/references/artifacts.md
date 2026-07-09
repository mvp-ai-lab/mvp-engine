# Artifacts And Acceptance

## Scope

This file owns acceptance command selection, linked resources, code/worktree
storage, durable artifact layout, and `round.yaml` schema.

It does not decide semantic success, classify failures, define invariant
content, or describe reviewer/probe policy.

## Acceptance Commands

`acceptance commands` are the main harness's external pass/fail checks. A fresh
`skill-deployer` may run them, but final acceptance must not rely only on the
subagent saying the task is complete.

Choose commands from the target skill's validation guidance, repository test
templates, or user-provided criteria. If the target skill needs validation but
does not explain how to install or run it, classify the issue as
`missing_test_guidance`.

Common commands:

```bash
source <main-repo-root>/.venv/bin/activate && pytest recipes/<recipe>/tests/test_structure.py -q
source <main-repo-root>/.venv/bin/activate && pytest recipes/<recipe>/tests/test_contract.py -q
source <main-repo-root>/.venv/bin/activate && pytest recipes/<recipe>/tests/test_smoke.py -q
source <main-repo-root>/.venv/bin/activate && pytest recipes/<recipe>/tests/test_parity.py -q
```

Use the main repository root's existing `.venv` for Python execution. Do this
even when the command runs from a round worktree; do not create, sync, or
activate a separate worktree `.venv`.

## Linked Resources

Each new round worktree must receive links to local resources needed to run the
task. Link resources after creating the worktree and before handing it to a
subagent.

Common linked resources:

- `CUSTOM.md` when it exists in the main repository root;
- `data/` when configs or resource instructions refer to repository-local data;
- caches, pretrained model directories, checkpoint directories, or external
  datasets named by the task, config, or resource instructions.

Do not link `.venv`, copy `.venv`, create a new `.venv`, or run dependency sync
inside a worktree. All worktrees must use the main repository root's existing
`.venv` for Python commands.

Prefer filesystem links or symlinks over copies so large datasets and model
artifacts are not duplicated. Treat linked resources as execution-only state:
record their mapping in `round.yaml`, but do not include resource links or
resource contents in task diffs.

## Storage Model

Use separate directories for durable evidence and executable code state:

```text
outputs/skill-eval-loop/<skill-id>/
├── index.yaml
├── rounds/
│   └── <round-id>/
│       ├── round.yaml
│       ├── invariants.yaml
│       ├── coverage-matrix.yaml
│       ├── adequacy-report.md
│       ├── run/
│       │   ├── diff.patch
│       │   ├── acceptance.log
│       │   ├── smoke.log
│       │   ├── parity.log
│       │   ├── installed-tests.yaml
│       │   ├── configured-knobs.yaml
│       │   ├── fixtures/
│       │   └── skill-deployer-run-report.md
│       ├── oracle/
│       │   ├── semantic-review.md
│       │   └── oracle-diff-summary.md
│       ├── mutations/
│       │   ├── <mutation-id>.patch
│       │   ├── <mutation-id>.log
│       │   └── mutation-summary.yaml
│       ├── review/
│       │   └── skill-patch-reviewer-report.md
│       ├── replay/
│       │   ├── diff.patch
│       │   ├── acceptance.log
│       │   ├── smoke.log
│       │   ├── parity.log
│       │   ├── installed-tests.yaml
│       │   ├── configured-knobs.yaml
│       │   ├── fixtures/
│       │   └── skill-deployer-replay-report.md
│       └── probes/
│           └── skill-plan-prober-<probe-id>.md
└── worktrees/
    ├── <round-id>-run/
    ├── <round-id>-mutation/
    └── <round-id>-replay/
```

`rounds/` stores records. `worktrees/` stores the code execution state used by
subagents. Do not store the only copy of a report, diff, log, or probe result in
a worktree.

`round.yaml` is the authoritative round index. `index.yaml` is an optional
skill-level index for listing rounds and their final status.

Create a separate Git worktree for the fresh run and another one for replay.
The replay worktree must start from the updated skill state and must not reuse
the run worktree. Unaccepted deployer task code remains only in its worktree and
captured `diff.patch`; it is not promoted to the main skill state.

Use a separate mutation worktree for negative controls. Treat it as disposable
execution state; durable mutation evidence lives under `mutations/`.

Worktrees must live on storage visible to any required scheduler or compute
node. Do not use `/tmp` for replay, smoke, or distributed validation worktrees.

## Artifact Files

Name subagent report files after the Codex agent name. When one agent is reused
for multiple phases, add the phase after the agent name, such as
`skill-deployer-run-report.md` and `skill-deployer-replay-report.md`.

Store run and replay evidence separately. Put fresh run files under `run/`,
oracle review under `oracle/`, mutation evidence under `mutations/`, reviewer
files under `review/`, replay files under `replay/`, and held-out probe outputs
under `probes/`.

Save `installed-tests.yaml` and `configured-knobs.yaml` whenever the deployer
adds tests, selects templates, sets model-family fields, configures smoke hooks,
or chooses task-specific validation flags. These files let the harness detect
tests that passed only because a required knob was missing and the test silently
skipped.

Save smoke logs, parity logs, and generated fixtures when produced by the run or
replay. Do not rely on terminal scrollback as the only record.

`oracle-diff-summary.md` is for the harness only. Summarize behavior-level
differences; do not paste full oracle diffs into reusable skill files or fresh
deployer prompts.

## Report Schema

```yaml
status: success | needs_next_round | blocked | stopped_budget
target_skill: skills/<category>/<skill>/SKILL.md
task: <short summary>
round_id: <stable id>
baseline_revision: <git rev>
skill_revision_before: <git rev or diff id>
skill_revision_after: <git rev or diff id>
paths:
  artifact_dir: outputs/skill-eval-loop/<skill-id>/rounds/<round-id>
  run_worktree: outputs/skill-eval-loop/<skill-id>/worktrees/<round-id>-run
  mutation_worktree: outputs/skill-eval-loop/<skill-id>/worktrees/<round-id>-mutation
  replay_worktree: outputs/skill-eval-loop/<skill-id>/worktrees/<round-id>-replay
linked_resources:
  - worktree_path: CUSTOM.md
    source_path: <main-repo-root>/CUSTOM.md
    required: true
  - worktree_path: data
    source_path: <main-repo-root>/data
    required: false
invariants:
  source: oracle | derived | mixed
  file: invariants.yaml
test_adequacy:
  result: passed | failed | blocked
  report: adequacy-report.md
  uncovered_invariants: []
oracle_review:
  result: passed | failed | not_run
  report: oracle/semantic-review.md
mutations:
  result: passed | failed | not_run
  survived: []
fresh_user:
  result: passed | failed | blocked
  changed_files: []
  commands: []
  blockers: []
evidence:
  run_diff: run/diff.patch
  replay_diff: replay/diff.patch
  diff_summary: []
  test_output_summary: []
  acceptance: passed | failed | blocked
failure:
  class: <failure taxonomy item or none>
  skill_caused: true | false
  detail: <concise finding>
skill_patch:
  files: []
  rationale: <why this is general>
fresh_reviewer:
  run: true | false
  result: passed | failed | blocked
  findings: []
replay:
  result: passed | failed | blocked | not_run
  commands: []
held_out_probes:
  - id: <probe-id>
    level: L0 | L1 | L2 | L3 | L4
    result: passed | failed | blocked | not_run
    findings: []
next_action: stop | another_round | fix_resources | escalate_to_code_or_kit
```
