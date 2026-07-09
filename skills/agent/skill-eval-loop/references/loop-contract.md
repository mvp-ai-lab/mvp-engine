# Loop Contract

## Scope

This file owns context boundaries, round ordering, metadata definitions, failure
taxonomy, and target skill patch rules.

It does not own artifact layout, resource linking details, invariant schemas,
adequacy proof mechanics, mutation examples, reviewer probes, or stop criteria;
those live in the other reference files.

## Context Boundaries

The main agent is the harness. It may read prior rounds, oracle material,
reference branches, demos, known-good implementations, and reviewer findings,
but it must not pass those directly to fresh user or replay subagents.

Fresh user and replay subagents may see only:

- user task;
- repository instructions;
- target skill and explicitly linked references;
- their assigned round worktree (`run` or `replay`);
- resource instructions, including the main repository root path needed to
  activate the main checkout's `.venv`;
- the allowed execution context manifest or excerpt for their assigned
  worktree.

They must not see:

- oracle or reference solution;
- oracle-derived invariants that reveal expected diffs or implementation steps;
- previous round reports;
- reviewer findings;
- skill patch rationale;
- hidden acceptance criteria;
- historical transcripts.

## Round Flow

1. Select target skill and task.
2. Record `baseline_revision` and `target_skill_revision`.
3. Resolve execution context and write `execution-context.yaml` according to
   `references/artifacts.md`.
4. Prepare artifact directories, run/replay worktrees, linked resources,
   acceptance commands, and environment handling according to
   `references/artifacts.md`.
5. Extract behavior-level invariants into `invariants.yaml` according to
   `references/oracle-and-invariants.md`.
6. Run fresh `skill-deployer` in the run worktree with the allowed subset of
   `execution-context.yaml`.
7. Collect run diff, installed tests, configured knobs, smoke/parity logs,
   validation output, acceptance output, and deployer report under
   `rounds/<round-id>/run/`.
8. Build `coverage-matrix.yaml` and `adequacy-report.md` according to
   `references/test-adequacy.md`.
9. Run oracle semantic review when oracle/reference material exists.
10. Run negative controls or mutations in the mutation worktree according to
   `references/test-adequacy.md`.
11. Classify the result with the failure taxonomy below.
12. Patch the skill if the failure is skill-caused.
13. Gate the patch and run held-out probes according to
    `references/gates-and-probes.md`.
14. Create or refresh the replay worktree from the updated skill state.
15. Run replay with a new fresh `skill-deployer` in the replay worktree with
    the allowed subset of `execution-context.yaml`.
16. Collect replay diff, logs, validation output, acceptance output, and report
    under `rounds/<round-id>/replay/`.
17. Re-run adequacy, mutation, and oracle semantic review gates against replay
    evidence when applicable.
18. Accept, iterate, block, or stop budget according to
    `references/gates-and-probes.md`.

## Metadata

`baseline_revision` is the repository revision at round start, usually
`git rev-parse HEAD` or the worktree start commit.

`target_skill_revision` is the target skill revision at round start. It can be
the same commit plus a target skill directory diff id or file hash.

Record both because repository code and skill files can change independently.

`run_worktree`, `mutation_worktree`, and `replay_worktree` are execution state.
`round.yaml`, `execution-context.yaml`, reports, logs, and patch files are
durable evidence. Do not rely on a worktree as the only record of a round.

`invariants.yaml`, `coverage-matrix.yaml`, `adequacy-report.md`, oracle review
notes, and mutation results are durable evidence. A round cannot be marked
successful if these artifacts show a critical uncovered invariant.

## Failure Taxonomy

- `skill_not_triggered`: the fresh agent did not find or use the relevant skill.
- `wrong_file_or_layer`: the agent changed the wrong recipe, layer, or module.
- `missing_repo_capability_lookup`: the skill failed to route the agent to an
  existing kit, helper, test template, or repository capability.
- `missing_test_guidance`: the skill did not describe which validation to
  install or run.
- `execution_context_unresolved`: the harness did not resolve a usable
  artifact root, Python environment, required resource link, or worktree
  strategy before delegating to a deployer.
- `weak_or_gameable_validation`: tests can pass while the real invariant is not
  satisfied.
- `test_adequacy_gap`: a critical invariant has no proof in the installed test
  catalog or acceptance evidence.
- `oracle_semantic_mismatch`: fresh implementation passes visible tests but
  lacks a critical behavior present in oracle/reference behavior.
- `mutation_survived`: a deliberate bad implementation still passes the
  relevant tests or acceptance commands.
- `vacuous_smoke`: smoke proves only that code ran, not that the intended
  semantic behavior happened.
- `unconfigured_knob_skipped`: validation depends on a recipe-local knob,
  model-family field, fixture flag, or config path that was not configured, and
  the test silently skipped, returned, or asserted nothing.
- `insufficient_runtime_proof`: static or structural checks pass, but the
  invariant requires runtime, parity, distributed, or resource-backed proof.
- `overfit_oracle_test`: a new test copies oracle diff shape or current branch
  details instead of encoding a reusable behavior invariant.
- `runtime_semantics_wrong`: static checks pass, but runtime behavior is wrong.
- `resource_instructions_missing`: required data, model, scheduler, credential,
  cache, or resource setup is not documented well enough.
- `overfit_skill_patch`: a skill patch encodes the current case instead of a
  reusable invariant.
- `not_skill_issue`: the failure is caused by unrelated repository code, a
  missing user decision, unavailable resources, or task scope.

## Skill Patch Rules

Prefer changes in this order:

1. executable tests, assertions, smoke hooks, parity probes, or scaffolds;
2. activation rules for tests, references, or scaffolds;
3. reference material for mechanism details, model-family variation, or
   resource setup;
4. short `SKILL.md` routing, non-goals, or workflow text.

Avoid:

- recording round history;
- copying oracle or implementation code into the skill;
- promoting recipe-only details to generic guidance;
- adding tests that only match current file names or diffs;
- replacing runtime evidence with static presence checks;
- weakening validation because resources are inconvenient;
- hiding a failed adequacy, oracle, or mutation gate behind a passing test suite.
