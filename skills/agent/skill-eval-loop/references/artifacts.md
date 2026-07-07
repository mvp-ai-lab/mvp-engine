# Artifacts And Acceptance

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
even when the active round directory is a Git worktree; do not create, sync, or
activate a separate worktree `.venv`.

## Artifact Directory

Store each round in a fixed directory. Do not use conversation history as the
only record.

```text
outputs/skill-eval-loop/<skill-id>/<round-id>/
├── round.yaml
├── skill-deployer-run-report.md
├── skill-patch-reviewer-report.md
├── skill-deployer-replay-report.md
├── diff.patch
├── acceptance.log
└── probes/
    └── skill-plan-prober-<probe-id>.md
```

`round.yaml` is the authoritative index. Other files hold detailed subagent
reports, diffs, validation logs, and probe output.

Name subagent report files after the Codex agent name. When one agent is reused
for multiple phases, add the phase after the agent name, such as
`skill-deployer-run-report.md` and `skill-deployer-replay-report.md`.

## Report Schema

```yaml
status: success | needs_next_round | blocked | stopped_budget
target_skill: skills/<category>/<skill>/SKILL.md
task: <short summary>
round_id: <stable id>
baseline_revision: <git rev>
skill_revision_before: <git rev or diff id>
skill_revision_after: <git rev or diff id>
fresh_user:
  result: passed | failed | blocked
  changed_files: []
  commands: []
  blockers: []
evidence:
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
