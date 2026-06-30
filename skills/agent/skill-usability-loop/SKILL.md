---
name: skill-usability-loop
description: Run a test-catalog convergence loop for improving an incomplete
  repository skill until fresh agents can use it to produce correct code. Use
  when a user provides a target skill, coding task, optional reference oracle,
  and round budget. The loop makes the skill itself remember lessons through
  SKILL.md, reusable test cases, assertion templates, test docs, and scaffolds,
  while each round uses fresh agents with no cross-round prompt leakage.
---

# Skill Usability Loop

## Goal

Improve an incomplete target skill until a fresh agent can use it to generate
correct code for the declared task scope.

The target skill must become the memory of the loop. Round experience may flow
forward only through files inside the target skill, such as:

- `SKILL.md` introduction and routing;
- reusable test cases and assertion templates;
- test documentation, activation rules, and resource requirements;
- scaffolds, runners, hooks, and blocked-validation schemas.

Do not make convergence depend on the orchestrator prompt remembering previous
rounds.

## Core Model

There is one validation surface: the tests installed for the coder. Do not keep
a separate hidden validation set as the long-term authority. If a reviewer finds
a bug that future coders should learn from, turn it into a visible reusable
test, assertion, scaffold, or skill instruction.

Reference/demo/oracle material may help reviewers understand correctness, but
it must not become hidden acceptance that the coder never sees.

## Target Skill Requirements

Expect every target skill to grow toward this structure:

- `SKILL.md`: short entry document with goal, non-goals, workflow, and routing.
- test catalog: reusable tests/assertions grouped by invariant or mechanism.
- test docs: what each test checks, when to enable it, required resources, and
  how failures guide repair.
- scaffolds/templates: optional glue for installing tests into recipes.

Each catalog test should declare:

- invariant checked;
- activation conditions;
- expected layer: structure, contract, smoke, parity, or impact;
- required resources;
- command or integration point;
- failure meaning and repair direction;
- what counts as weakening or gaming the test.

## Roles

Use fresh custom agents from `.codex/agents/`:

- `test-generator`: selects and installs applicable tests from the target
  skill's catalog.
- `coder`: implements the task and must pass the installed tests.
- `code-reviewer`: reviews the implementation and test integrity, then writes
  skill/test improvement requests.
- `skill-editor`: edits the target skill so the next fresh round receives the
  lesson through files, not prompt memory.
- `writing-supervisor`: gates the edited skill for generality, clarity, and
  test-catalog quality.

Spawn each role with a clean context. Keep role prompts stable across rounds.

## Round Setup

For each round:

1. Freeze the baseline code, target skill revision, user task, optional oracle,
   round budget, and stop criteria.
2. Create a fresh git worktree on a shared filesystem, not under `/tmp`.
   Prefer:
   `<main-parent>/.skill-usability-worktrees/<repo-name>/<round-id>`.
3. Link required local resources into the worktree. Do not copy large or mutable
   resources. Link instruction files such as `CUSTOM.md`, data directories,
   model/cache directories, credential mounts, scheduler paths, and any resource
   path required by the user or target skill.
4. Use the main checkout's existing `uv` virtual environment for commands run
   from the worktree. Do not create or sync a worktree-local environment unless
   the user explicitly asks.
5. Give round agents the worktree path, target skill path, task, linked
   resources, and command environment.

If required instructions or resources are missing from the worktree, fix setup
before starting agents.

Do not give test-generator or coder previous round summaries, reviewer
findings, demo diffs, reference implementations, or expected solutions.

## Round Flow

### 1. Generate Tests First

Spawn `test-generator`.

It reads only:

- user task;
- repository and recipe/model overview;
- target skill `SKILL.md`;
- target skill test catalog, docs, and scaffolds;
- linked resource instructions.

It installs all applicable target-skill tests into the recipe/worktree test
surface. It may write recipe-local glue or fill documented knobs, but it should
not invent one-off invariant tests outside the catalog. If an obvious necessary
test is missing from the catalog, it reports `missing_catalog_test`.

Installed tests are the feedback mechanism for the coder. They may include
structure, contract, smoke, parity, impact, or resource-backed tests. If a test
requires GPU, scheduler, data, model weights, or another hard resource and the
resource instructions exist, the test command must attempt the real resource.
Failure or resource blockage is a test failure/blocker, not a pass.

### 2. Code Against The Tests

Spawn `coder`.

It reads only:

- user task;
- target skill;
- installed tests and test docs;
- repository instructions and linked resources.

It edits only the round worktree. It must run the installed tests and self-repair
until they pass or a concrete blocker is recorded.

Coder must not delete, weaken, skip, fake, or rewrite installed tests. Temporary
debug tests are allowed only if they do not replace the installed tests and are
removed or clearly marked as non-authoritative before the final report.

### 3. Review Code And Test Integrity

Spawn `code-reviewer`.

Reviewer may use reference/demo/oracle material if supplied. It checks:

- final implementation correctness;
- whether the coder gamed, weakened, or bypassed tests;
- whether installed tests were too weak, missing, over-specific, or misleading;
- whether skill instructions routed the coder correctly.

Reviewer does not create hidden long-lived tests. Every actionable finding must
state how it should flow back into the target skill:

- instruction change;
- catalog test or assertion;
- activation rule or test doc;
- scaffold/hook/runner;
- recipe-local-only note;
- out-of-scope or external blocker.

### 4. Edit The Skill Memory

Spawn `skill-editor` with the reviewer edit brief.

Edit only the target skill and explicitly related skill assets. Prefer changes
in this order:

1. reusable test cases, assertion templates, and activation metadata;
2. test documentation and failure repair guidance;
3. scaffold, hook, runner, or blocked-resource schema;
4. concise `SKILL.md` introduction/routing updates.

Do not record round history. Do not paste demo implementation code. Convert
demo-specific findings into general invariants, conditional model-family tests,
or recipe-local knobs.

### 5. Gate The Skill Edit

Run `writing-supervisor` and `code-reviewer` on the edited target skill.

Writing supervisor checks:

- generic skill text is not demo-specific;
- tests encode invariants rather than branch diffs;
- test docs explain activation, resources, and failure meaning;
- file identity and routing are clear;
- hard validation is not downgraded when resources exist;
- agents can use the skill without round-summary prompt leakage.

Reviewer checks whether the edit would have exposed the previous round's
failure to a fresh test-generator/coder.

If either gate fails, return to the same `skill-editor` with only the gate
findings. Repeat edit and gate until both pass or the round budget is blocked.

### 6. Start A Fresh Round

After gates pass, delete the round worktree. Create a new worktree and restart
from round setup with fresh agents and the updated target skill.

The next round prompt must stay the same except for paths and round identifiers.
All learning must come from files in the target skill.

## Parallelism

Allowed:

- local syntax/format checks while writing-supervisor reviews;
- independent post-edit reviewer and writing-supervisor gates.

Not allowed:

- coder before test-generator finishes installing tests;
- skill-editor before reviewer produces an edit brief;
- new round before edit gates pass;
- passing round history to test-generator or coder prompts.

## Stop Criteria

Default success requires two consecutive fresh rounds where:

- test-generator installs a complete applicable test set with no
  `missing_catalog_test`;
- coder passes all installed tests or only hits user-accepted resource blockers;
- code-reviewer finds no unresolved correctness, test-integrity, or skill-caused
  findings;
- post-edit gates are unnecessary because no skill/test changes are required;
- no hidden reference implementation detail is needed for the coder to succeed.

Budget stop reports unresolved findings grouped as:

- instruction still unclear;
- catalog tests missing or weak;
- test docs/activation unclear;
- scaffold or hook missing;
- hard resource blocked;
- task needs code/kit support;
- proposed edit would be too demo-specific.

## Output

Return:

- per-round agent reports;
- installed tests and why each was selected;
- coder first-pass failures and self-repair path;
- reviewer correctness and test-integrity findings;
- skill edits and why they are general;
- gates passed or failed;
- unresolved findings;
- recommendation: stop, another round, or escalate to code/kit changes.

## File Map

- `.codex/agents/test-generator.toml`: select and install target-skill tests.
- `.codex/agents/coder.toml`: implement task and pass installed tests.
- `.codex/agents/code-reviewer.toml`: review code, tests, and edit resolution.
- `.codex/agents/skill-editor.toml`: update target skill memory.
- `.codex/agents/writing-supervisor.toml`: gate generic writing and tests.
