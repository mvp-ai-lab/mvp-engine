# Loop Contract

## Scope

This file owns context boundaries, round ordering, loop state machine, metadata
definitions, failure taxonomy, and target skill patch rules.

It does not own artifact layout, execution context mechanics, resource linking
details, invariant schemas, adequacy proof mechanics, mutation examples,
reviewer probes, or stop criteria; those live in the other reference files.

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
- `deployer-execution-context.yaml` for their assigned worktree.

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
3. Run `scripts/init_round.py` and `scripts/prepare_execution_context.py`
   according to `references/execution-context.md`.
4. Prepare run/replay/mutation worktrees, run `scripts/link_round_resources.py`,
   and validate handoff structure with `scripts/validate_round_artifacts.py`.
5. Extract behavior-level invariants into `invariants.yaml` according to
   `references/oracle-and-invariants.md`.
6. Run fresh `skill-deployer` in the run worktree with
   `run/deployer-execution-context.yaml`.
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
14. Create or refresh the replay worktree from the updated skill state, then
    re-run resource linking and artifact validation.
15. Run replay with a new fresh `skill-deployer` in the replay worktree with
    `replay/deployer-execution-context.yaml`.
16. Collect replay diff, logs, validation output, acceptance output, and report
    under `rounds/<round-id>/replay/`.
17. Re-run adequacy, mutation, and oracle semantic review gates against replay
    evidence when applicable.
18. Accept, iterate, block, or stop budget according to
    `references/gates-and-probes.md`.

## Loop State Machine

The loop may finish only in a terminal state:

- `success`: all required success criteria pass.
- `blocked`: progress requires unavailable resources, a user decision, or a
  non-skill code/kit change outside the target skill scope.
- `stopped_budget`: the round budget is exhausted before success or a concrete
  blocker is resolved.

These states are non-terminal and must not be returned as the final loop status
while budget remains:

- `needs_next_round`: the current round exposed a reusable skill/test/reference
  gap that can be patched and replayed.
- `review_failed`: reviewer rejected the skill patch; return to harness patch
  repair, then review again.
- `stale_run`: evidence was invalidated by a later skill patch, reviewer
  finding, or task/context correction.
- `resource_pending`: a resource path, Slurm/GPU execution, data link, or
  environment decision is still being resolved by the harness.

`needs_next_round` is an iteration decision, not a stop condition. If the round
budget is not exhausted and the issue is patchable, start the next fresh round
instead of producing a final answer.

Reviewer failures do not consume a new fresh-deployer round by themselves.
Treat them as the current round's harness repair phase: patch, re-run reviewer,
and only then start or restart a fresh deployer when the skill patch is stable.

If a deployer, replay, probe, smoke, or mutation run starts before the current
skill patch is reviewer-approved and that patch later changes materially, mark
the run `stale_run`. Keep its logs as evidence, but do not use stale evidence
for success, adequacy, oracle review, mutation, replay, or stop decisions.

When a run becomes stale and budget remains, create or refresh the affected
worktree and restart the fresh run with the updated skill and execution
context. Do not continue from stale worktree state.

Final reports are allowed only for terminal states. If the newest state is
non-terminal, continue the loop or ask the user only for the specific input
needed to resolve a blocker.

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
- `execution_context_unresolved`: `execution-context.yaml` was not formed
  before deployer handoff, or a usable artifact root, main `.venv`, worktree
  strategy, scratch path, or required handoff excerpt was unresolved.
- `compute_resource_unverified`: GPU/NPU/Slurm validation was required, but
  the harness did not probe local devices, scheduler instructions, and
  available escalated Slurm retry before declaring a blocker or continuing.
- `required_resource_missing`: required data, model, cache, checkpoint, config,
  or `CUSTOM.md` resource was known but could not be found, read, or linked
  into every required run/mutation/replay worktree.
- `stale_run_invalidated`: a run produced evidence after or during a skill
  patch, reviewer finding, or context change that invalidates that evidence.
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
- `resource_instructions_missing`: the target skill, repository instructions,
  task config, or visible resource notes do not describe required data, model,
  scheduler, credential, cache, or resource setup well enough for the harness
  to resolve it.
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
