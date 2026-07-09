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

Default to distrust: the target skill, its references, and its test catalog are
all under evaluation. A passing test suite is not success unless the harness can
show that the tests cover the key behavior invariants and reject plausible bad
implementations.

## Operating Principles

- The main agent is the harness. It owns state, artifacts, failure
  classification, skill edits, and final accept/block decisions.
- Enforce the fresh-context visibility rules in
  `references/loop-contract.md`.
- Correctness is defined by behavior invariants. Tests are accepted only when
  they prove those invariants and fail on plausible bad implementations.
- Skill patches must encode reusable guidance in target skill files,
  references, tests, scaffolds, or validation docs. Do not encode oracle diffs,
  round history, or current-recipe answers.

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
- `.codex/agents/implementation-oracle-reviewer.toml` when available:
  read-only semantic reviewer for comparing fresh behavior against oracle or
  reference behavior without requiring identical diffs.
- `.codex/agents/skill-test-adversary.toml` when available: adversarial
  reviewer for adequacy gaps, gameable tests, and negative controls.

## File Map

- `references/loop-contract.md`: context boundaries, exact round flow,
  metadata, failure taxonomy, and skill patch rules.
- `references/artifacts.md`: acceptance commands, linked resources, worktree
  storage, execution context preflight, artifact layout, and `round.yaml`
  schema.
- `references/oracle-and-invariants.md`: oracle handling, invariant extraction,
  no-oracle fallback rules, invariant schema, and CP calibration example.
- `references/test-adequacy.md`: coverage matrix, proof types, knob/skip audit,
  mutation gate, and adequacy failure handling.
- `references/gates-and-probes.md`: reviewer gate, held-out probes,
  equivalence classes, and stop criteria.

Read the relevant reference before executing that phase. Do not duplicate
reference details in prompts to fresh deployers; pass only the context allowed
by `references/loop-contract.md`.

## Workflow Map

Run the detailed flow in `references/loop-contract.md`. The phase map is:

1. Preflight execution context. Main harness only.
   Resolve `execution-context.yaml` before creating or handing off any
   worktree, including the main `.venv` path. Do not let fresh deployers infer
   `.venv`, `CUSTOM.md`, artifact roots, resource links, or worktree strategy.

2. Prepare a round. Main harness only.
   Create round artifacts and isolated worktrees using the storage/resource
   rules in `references/artifacts.md`.

3. Extract invariants. Main harness only.
   Write `invariants.yaml` from oracle material when available, otherwise from
   the target skill, repository mechanisms, kits, contracts, and code structure.

4. Run `.codex/agents/skill-deployer.toml` as a fresh user.
   Give only allowed task, repository, skill, assigned worktree, resource
   context, and the preflight execution manifest. Require it to use visible
   skill validation or report `missing_test_guidance`.

5. Collect evidence. Main harness only.
   Save fresh diffs, installed tests, configured knobs, logs, validation output,
   smoke/parity evidence, deployer reports, and acceptance results.

6. Run the test adequacy gate. Main harness, optionally with
   `.codex/agents/skill-test-adversary.toml`.
   Build `coverage-matrix.yaml` and `adequacy-report.md` using
   `references/test-adequacy.md`.

7. Run oracle semantic review when oracle exists. Main harness, optionally with
   `.codex/agents/implementation-oracle-reviewer.toml`.
   Compare behavior against oracle/reference material without requiring
   identical implementation shape.

8. Run negative control and mutation gate. Main harness, optionally with
   `.codex/agents/skill-test-adversary.toml`.
   Apply targeted bad implementations in the mutation worktree and require the
   relevant tests to fail.

9. Classify the result. Main harness only.
   Use the taxonomy in `references/loop-contract.md`.

10. Patch the target skill if needed. Main harness only.
   Edit only the target skill and explicitly related skill assets, following
   the patch order in `references/loop-contract.md`.

11. Gate and probe. Use `.codex/agents/skill-patch-reviewer.toml` for material
    skill patches, and `.codex/agents/skill-plan-prober.toml` for held-out plan
    probes when required by `references/gates-and-probes.md`.

12. Replay. Run a new `.codex/agents/skill-deployer.toml` as the replay fresh
    user in the replay worktree with the updated skill and normal task context.
    Keep replay evidence separate from run evidence.

13. Stop or iterate. Main harness only.
   Apply the stop criteria in `references/gates-and-probes.md`.

## Output

Return a concise summary with:

- status: `success`, `needs_next_round`, `blocked`, or `stopped_budget`;
- target skill and task;
- round artifact directory and run/replay worktree paths;
- execution context manifest, including Python env, artifact root, resource
  links, worktree strategy, and any storage deviation;
- skill files changed and why the change is general;
- acceptance commands and results;
- invariant, adequacy, mutation, oracle review, reviewer, probe, and replay
  results;
- unresolved findings and next action.
