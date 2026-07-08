# Loop Contract

## Context Boundaries

The main agent is the harness. It may read prior rounds, oracle material, and
reviewer findings, but it must not pass those directly to fresh user or replay
subagents.

Fresh user and replay subagents may see only:

- user task;
- repository instructions;
- target skill and explicitly linked references;
- their assigned round worktree (`run` or `replay`);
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
3. Create a round artifact directory under
   `outputs/skill-eval-loop/<skill-id>/rounds/<round-id>/`.
4. Create separate run and replay Git worktrees under
   `outputs/skill-eval-loop/<skill-id>/worktrees/`.
5. Link required local resources into each new worktree before handing it to a
   subagent. Typical resources include `CUSTOM.md`, `data/`, caches, pretrained
   model directories, checkpoints, and other paths named by resource
   instructions or configs.
6. Do not link, copy, create, sync, or activate a worktree-local `.venv`.
   Every Python command must use the main repository root's existing `.venv`.
7. Keep artifacts out of the worktrees except for normal repository outputs
   produced by commands; copy durable evidence into the round artifact
   directory.
8. Activate and use the main repository root's existing `.venv` for every
   Python command, regardless of whether the command runs from the main checkout
   or a Git worktree.
9. Run fresh `skill-deployer` in the run worktree.
10. Collect run diff, logs, validation output, and report under `rounds/<round-id>/run/`.
11. Run external acceptance commands.
12. Classify the result.
13. Patch the skill if the failure is skill-caused.
14. Gate the patch with `skill-patch-reviewer` when material.
15. Create or refresh the replay worktree from the updated skill state, then
    link the same required local resources into it.
16. Run replay with a new fresh `skill-deployer` in the replay worktree.
17. Collect replay diff, logs, validation output, and report under `rounds/<round-id>/replay/`.
18. Run held-out probes when needed.
19. Accept, iterate, block, or stop budget.

## Metadata

`baseline_revision` is the repository revision at round start, usually
`git rev-parse HEAD` or the worktree start commit.

`target_skill_revision` is the target skill revision at round start. It can be
the same commit plus a target skill directory diff id or file hash.

Record both because repository code and skill files can change independently.

`run_worktree` and `replay_worktree` are execution state. `round.yaml`, reports,
logs, and patch files are durable evidence. Do not rely on a worktree as the
only record of a round.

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
