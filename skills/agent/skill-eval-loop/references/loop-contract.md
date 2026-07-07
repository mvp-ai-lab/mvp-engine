# Loop Contract

## Context Boundaries

The main agent is the harness. It may read prior rounds, oracle material, and
reviewer findings, but it must not pass those directly to fresh user or replay
subagents.

Fresh user and replay subagents may see only:

- user task;
- repository instructions;
- target skill and explicitly linked references;
- current round worktree;
- resource instructions, including the main repository root path needed to
  activate the main checkout's `.venv`.

They must not see:

- oracle or reference solution;
- previous round reports;
- reviewer findings;
- skill patch rationale;
- hidden acceptance criteria;
- historical transcripts.

## Round Flow

1. Select target skill and task.
2. Record `baseline_revision` and `target_skill_revision`.
3. Use the current directory when it is already a Git worktree; otherwise
   create a fresh worktree and link required local resources.
4. Activate and use the main repository root's existing `.venv` for every
   Python command, regardless of whether the command runs from the main checkout
   or a Git worktree.
5. Run fresh `skill-deployer`.
6. Collect diff, logs, validation output, and report.
7. Run external acceptance commands.
8. Classify the result.
9. Patch the skill if the failure is skill-caused.
10. Gate the patch with `skill-patch-reviewer` when material.
11. Run replay with a new fresh `skill-deployer`.
12. Run held-out probes when needed.
13. Accept, iterate, block, or stop budget.

## Metadata

`baseline_revision` is the repository revision at round start, usually
`git rev-parse HEAD` or the worktree start commit.

`target_skill_revision` is the target skill revision at round start. It can be
the same commit plus a target skill directory diff id or file hash.

Record both because repository code and skill files can change independently.

## Failure Taxonomy

- `skill_not_triggered`: the fresh agent did not find or use the relevant skill.
- `wrong_file_or_layer`: the agent changed the wrong recipe, layer, or module.
- `missing_repo_capability_lookup`: the skill failed to route the agent to an
  existing kit, helper, test template, or repository capability.
- `missing_test_guidance`: the skill did not describe which validation to
  install or run.
- `weak_or_gameable_validation`: tests can pass while the real invariant is not
  satisfied.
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
- weakening validation because resources are inconvenient.
