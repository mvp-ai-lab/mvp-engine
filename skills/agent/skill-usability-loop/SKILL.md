---
name: skill-usability-loop
description: Run a test-driven convergence loop for improving a repository skill
  until fresh agents can use it to produce correct code. Use when a user
  provides a target skill, a novice coding task, optional demo/reference oracle,
  and a round budget or correctness goal. The loop isolates novice code in
  temporary shared git worktrees, derives public validation before coding,
  requires resource-backed hard validation when available, and edits the skill
  only through general reusable instructions, scaffolds, and tests.
---

# Skill Usability Loop

## Goal

Make a skill usable enough that a fresh agent can run it and converge to
correct code within the declared task scope.

Optimize three surfaces together:

- **Instruction quality:** the skill routes the agent toward the right design.
- **Validation quality:** public tests catch wrong code and guide self-repair.
- **Generality:** edits apply to suitable future recipes, not only the demo.

Treat the skill as a small development system: workflow plus reusable
validation plus diagnosis. Do not solve convergence by only adding prose.

## Inputs

Require or derive:

- target skill path;
- one-sentence novice task;
- optional demo/reference oracle for evaluator roles only;
- round budget or stop criteria;
- main checkout path and existing virtual environment;
- shared worktree root;
- local resource instructions and resource paths, such as `CUSTOM.md`, `data/`,
  model caches, credentials, checkpoints, or scheduler requirements;
- correctness scope, including static, runtime, parity, and blocked-validation
  rules.

Ask only when the target skill, novice task, resource path, or correctness
standard cannot be derived from repository context or the user request.

## Roles

Use the six project custom agents in `.codex/agents/`:

- `tester`: derives public/private validation, then runs acceptance.
- `novice-coder`: uses the skill and public validation to implement and
  self-repair.
- `code-reviewer`: independently reviews novice output for correctness.
- `skill-diagnoser`: converts round evidence into edit taxonomy.
- `skill-writer`: edits only the target skill and related skill assets.
- `writing-supervisor`: gates skill/config/reference changes for generality.

Spawn every subagent fresh with `fork_context=false`. Close agents after their
reports are captured.

## Round Setup

For every round that may produce code:

1. Create a fresh git worktree on a shared filesystem, not under `/tmp`.
   Prefer:
   `<main-parent>/.skill-usability-worktrees/<repo-name>/<round-id>`.
2. Put the baseline code plus the current target skill revision in that
   worktree.
3. Link required local resources into the worktree. Do not copy large or mutable
   resources. Include local instruction files such as `CUSTOM.md`, data
   directories, model/cache directories, credential mounts, and any resource
   paths required by the user, repository, target skill, public tests, smoke, or
   parity commands.
4. Record the main checkout path, worktree path, target skill revision, novice
   task, oracle visibility, resources linked, public/private validation scope,
   and stop criteria.
5. Use the main checkout's existing `uv` virtual environment for commands run
   from the worktree. Do not create or sync a worktree-local environment unless
   the user explicitly asks.

If required local instructions or resources are absent from the worktree, stop
round setup and fix the links before spawning agents.

Do not expose demo/reference implementation details, expected diffs, private
acceptance checks, or solution walkthroughs to the novice.

## Round Flow

### 1. Derive Validation Before Coding

Spawn `tester` first.

Tester produces:

- **public validation:** visible tests/checks the novice can run and use for
  self-repair;
- **private acceptance:** hidden evaluator checks for reviewer/tester use.

Public validation must encode invariants, not demo-specific diffs. For code
generation skills, prefer layered checks:

- structure for files/imports/config;
- contract for cheap semantic invariants;
- smoke for a real small runtime path;
- parity/impact for real metrics when correctness depends on runtime behavior.

If the target skill or user/repository instructions define GPU, distributed,
runtime, parity, or end-to-end validation, tester must make that hard validation
part of acceptance. If a resource path or local GPU exists, tester must attempt
the real validation. A failed resource attempt is blocked/failed validation, not
a pass. Only when no resource path exists may tester add surrogate static or CPU
checks, and those do not satisfy hard validation.

### 2. Novice Implementation And Self-Repair

Spawn `novice-coder` with only:

- the novice task;
- target skill path/name;
- main checkout path for `.venv`;
- round worktree path for all edits;
- public validation from step 1.

Novice implements in the worktree, runs public validation, and self-repairs
until public validation passes or a concrete blocker is recorded.

Novice must not delete, weaken, skip, or fake validation.

Novice reports:

- files changed;
- first-pass failures or uncertainty;
- validation commands and final results;
- self-repair changes caused by failures;
- skill guidance used;
- unresolved blockers or guesses.

### 3. Review And Acceptance In Parallel

After novice output, run `code-reviewer` and post-coding `tester` on the same
worktree. They may run in parallel.

Reviewer:

- evaluates final code correctness;
- may use demo/reference oracle;
- classifies findings with the taxonomy below.

Tester:

- reruns public validation;
- runs private acceptance;
- attempts required hard validation through linked resource instructions;
- reports exact commands, artifacts, pass/fail, and resource blockers.

Do not run reviewer/tester on later skill edits. They validate only the novice
output for this round.

### 4. Diagnose

Spawn `skill-diagnoser` with the validation plan, novice report, reviewer
report, and tester report.

Use this taxonomy:

- `instruction_gap`: the skill did not route the agent clearly enough.
- `validation_gap`: public validation missed a cheap or required catchable
  issue.
- `debug_guidance_gap`: validation failed but gave poor repair direction.
- `missing_scaffold`: a reusable hook, template, script, or schema is missing.
- `misleading_example`: an example caused wrong generalization.
- `over_specific_to_demo`: the fix would encode demo-specific details.
- `implementation_bug`: novice code is wrong, but not yet proven skill-caused.
- `not_skill_issue`: outside scope, unrelated dirty state, or external resource
  failure after exact blocked command is recorded.

Rules:

- If public validation missed a cheap catchable correctness issue, prefer
  `validation_gap`.
- If public validation caught the issue but novice could not repair it, prefer
  `instruction_gap`, `debug_guidance_gap`, or `missing_scaffold`.
- If only demo-specific details would fix it, classify
  `over_specific_to_demo` and require a general invariant before editing.
- Only `instruction_gap`, `validation_gap`, `debug_guidance_gap`,
  `missing_scaffold`, `misleading_example`, and `over_specific_to_demo` may
  drive skill edits.

### 5. Edit Skill

Spawn `skill-writer` only after diagnosis.

Edit priority:

1. public validation or assertion templates;
2. scaffold, hook, runner, blocked-validation schema, or test template;
3. debug guidance tied to observed failures;
4. concise prose.

Generalization rules:

- Keep `SKILL.md` short and route-map-like.
- Put mechanism, model-family, framework, or validation details in the skill's
  bundled files, gated by applicability.
- Do not write round history into the skill.
- Do not paste demo implementation code into the generic skill.
- Convert demo failures into general invariants, reusable tests, conditional
  guidance, or recipe-local knobs.
- Keep one-recipe fixes recipe-local.
- Promote only cross-recipe invariants to the generic skill or canonical
  validation assets.

### 6. Writing Gate

Spawn `writing-supervisor` after skill edits.

Supervisor reviews only skill files, references/resources, validation templates,
and custom-agent configuration changes. It rejects:

- demo-specific edits;
- prose-only fixes for testable failures;
- branch-specific expected diffs;
- unclear file identity or read-on-demand routing;
- public tests that cannot help future recipe authors;
- resource-blocked hard validation treated as pass.

If writing fails, return once to `skill-writer` with the supervisor findings.
Do not start a new novice round until writing passes.

### 7. Continue Or Stop

If writing passes and stop criteria are not met, delete the round worktree,
create a new clean worktree, and restart from round setup with a fresh tester
and fresh novice.

Never reuse novice context across rounds. Do not only rerun novice after a
failed round; run the full review, acceptance, diagnosis, edit, and writing gate
sequence.

## Parallelism

Allowed parallel work:

- reviewer and post-coding tester after novice completes;
- local diff/format checks while writing-supervisor reviews;
- independent static checks after file edits.

Do not parallelize steps that depend on each other:

- tester public validation must precede novice coding;
- skill edits must wait for diagnosis;
- regression must wait for writing gate pass.

## Stop Criteria

Default success requires two consecutive fresh novice rounds with:

- public validation passing;
- private acceptance passing;
- required real hard validation passing when resources or resource instructions
  exist;
- no unresolved reviewer/tester correctness findings;
- no hidden demo implementation dependency;
- latest skill edits remaining general and reusable.

If hard validation is resource-blocked after following the prescribed resource
path, stop as blocked/failed unless the user explicitly defined that blocked
hard validation may remain unresolved.

Budget stop:

- stop after the user's round budget;
- report unresolved findings grouped as instruction unclear, validation weak,
  scaffold missing, debug guidance weak, runtime resource blocked, task needs
  code/kit support, or edit would be too demo-specific.

## Output

Return:

- per-round subagent reports;
- first-pass correctness vs self-repair correctness;
- public validation coverage;
- private acceptance and hard-validation result;
- skill changes and why each is general;
- unresolved findings;
- recommendation: stop, another round, or escalate to code/kit changes.

## File Map

- `.codex/agents/tester.toml`: validation design and acceptance.
- `.codex/agents/novice-coder.toml`: first-time skill user implementation.
- `.codex/agents/code-reviewer.toml`: independent correctness review.
- `.codex/agents/skill-diagnoser.toml`: round evidence taxonomy.
- `.codex/agents/skill-writer.toml`: general-first skill edits.
- `.codex/agents/writing-supervisor.toml`: writing and generality gate.
