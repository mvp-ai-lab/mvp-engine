---
name: skill-eval-loop
description: Run a fresh-subagent evaluation loop to improve repository skills until future agents can use them to produce correct code. Use when the user asks to optimize, validate, harden, forward-test, or iterate on a skill using isolated subagents, replay, evidence artifacts, held-out probes, skill patch review, or stable Codex subagent prompts such as skill-deployer.
---

# Skill Eval Loop

## Goal

Improve a target repository skill until a fresh agent can use it to complete the
declared coding task without seeing previous rounds, oracle solutions, hidden
acceptance criteria, or prompt memory.

Treat the skill as the durable interface. A lesson may reach the next fresh
agent only through skill files, references, tests, scaffolds, or visible
validation docs.

## Inputs

Identify these before starting:

- target skill path, such as `skills/<category>/<skill>/SKILL.md`;
- task prompt the fresh skill user should perform;
- acceptance commands or review checks;
- optional oracle/reference material, held only by the main harness;
- round budget and stop criteria;
- resource instructions, including `CUSTOM.md`, data paths, caches, scheduler
  constraints, and model paths.

If any required input is unclear and cannot be inferred from repository context,
ask the user before starting the loop.

## Subagent Identities

Use the repository Codex subagent configs when available:

- `.codex/agents/skill-deployer.toml`: fresh user run and replay. This is also
  the stable identity future users can reuse when actually applying a skill.
- `.codex/agents/skill-patch-reviewer.toml`: read-only gate for skill patch
  generality, test integrity, and prompt-leakage safety.
- `.codex/agents/skill-plan-prober.toml`: read-only L0 held-out probe for an
  unseen recipe.

The main agent is the harness and must not pretend to be the fresh user. It
owns state, artifacts, failure classification, skill edits, and final accept or
block decisions.

## Workflow

1. Prepare a round.
   - Read `references/loop-contract.md`.
   - Read `references/artifacts.md`.
   - Create the round artifact directory and separate run/replay worktrees under
     `outputs/skill-eval-loop/<skill-id>/`.
   - Link required local resources into each new round worktree, such as
     `CUSTOM.md`, `data/`, caches, model paths, or other resource paths named
     by the task or repository-local instructions.
   - Do not link, copy, create, or sync `.venv` inside round worktrees.
   - For all Python execution, activate and use the main repository root's
     existing `.venv`, whether the command runs from the main checkout or a
     round worktree.
   - Record `baseline_revision` and `target_skill_revision`.
   - Define acceptance commands from the target skill's validation guidance,
     repository templates, or user-provided criteria.

2. Run `skill-deployer` as a fresh user.
   - Give it only the user task, repository instructions, target skill, linked
     skill references, the run worktree, and resource instructions.
   - Tell it to source the main repository root's `.venv` for Python commands,
     including when its working directory is a Git worktree.
   - Do not give it oracle material, previous round reports, reviewer findings,
     patch rationale, hidden acceptance criteria, or expected diffs.
   - Require it to select, instantiate, install, or run tests from the target
     skill's validation guidance. If the guidance is missing, it must report
     `missing_test_guidance`.

3. Collect evidence.
   - Save run diff, logs, test output, subagent report, and `round.yaml` under
     the round artifact directory.
   - Run or collect acceptance commands; do not rely only on the deployer's
     self-report.

4. Classify the result.
   - Use the taxonomy in `references/loop-contract.md`.
   - Decide whether the failure is skill-caused, resource-caused, repository
     code-caused, out of scope, or already passing.

5. Patch the skill if needed.
   - Edit only the target skill and explicitly related skill assets.
   - Prefer executable tests, assertion templates, activation rules,
     references, and scaffolds before changing `SKILL.md` prose.
   - Do not paste round implementations, oracle diffs, or round history into
     the skill.

6. Gate and probe.
   - Read `references/gates-and-probes.md`.
   - Run `skill-patch-reviewer` for material skill patches.
   - Run `skill-plan-prober` as a cheap held-out check when generality risk is
     low or when the patch changes tests, activation rules, references,
     scaffolds, or generic workflow text.

7. Replay.
   - Run a new fresh `skill-deployer` in the replay worktree with the updated
     skill and normal task context.
   - Do not give it failure summaries, reviewer briefs, or patch rationale.
   - Save replay diff, logs, test output, and report separately from run
     evidence.
   - Accept the patch only if replay and required gates/probes pass.

8. Stop or iterate.
   - Stop on success, budget exhaustion, hard blockers, or repeated unresolved
     failure classes.
   - Otherwise start another round with fresh subagents and updated skill files.

## Output

Return a concise summary with:

- status: `success`, `needs_next_round`, `blocked`, or `stopped_budget`;
- target skill and task;
- round artifact directory and run/replay worktree paths;
- skill files changed and why the change is general;
- acceptance commands and results;
- reviewer/probe/replay results;
- unresolved findings and next action.

## Read On Demand

- `references/loop-contract.md`: context boundaries, round flow, metadata, and
  failure taxonomy.
- `references/artifacts.md`: code/worktree storage, artifact directory layout,
  acceptance commands, and `round.yaml` schema.
- `references/gates-and-probes.md`: reviewer gate, L0 plan probe, equivalence
  classes, and stop criteria.
