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

Use `skills/parallel/context-parallel/` as the canonical target-skill catalog
shape. A converged target skill should follow this layout when the corresponding
layer or mechanism applies:

```text
<skill-id>/
├── SKILL.md
├── runtime/
│   └── contract.md
├── mechanisms/
│   └── <mechanism>.md
└── tests/
    ├── index.md
    ├── common.py
    ├── structure/
    │   ├── file.py
    │   ├── config.py
    │   └── engine.py
    ├── contract/
    │   └── <invariant>.py
    ├── smoke/
    │   └── hooks/
    │       └── <runtime_boundary>.py
    └── parity/
        └── <expected_relationship>.py
```

Keep `SKILL.md` as the short workflow and routing entry. Put stable runtime or
kit facts in `runtime/contract.md`, optional mechanism contracts in
`mechanisms/*.md`, test selection rules in `tests/index.md`, shared helpers in
`tests/common.py`, and executable catalog tests in the layer-specific test
directories.

For repository recipe tests, keep layer identity explicit:

- structure tests use the fixed runner sections `file`, `config`, and `engine`;
- skill-specific structure assertions live in section files such as
  `tests/skills/<skill-id>/structure/file.py`,
  `tests/skills/<skill-id>/structure/config.py`, and
  `tests/skills/<skill-id>/structure/engine.py`;
- structure assertions check only file surfaces, config parse/field exposure,
  imports, registry, abstract method coverage, and hook presence;
- structure assertions may use `@structure_assertion(...)` metadata; the runner
  injects the active section (`file`, `config`, or `engine`) into failure
  output, so do not duplicate section in the decorator;
- semantic skill requirements belong in contract modules under
  `tests/skills/<skill-id>/contract/*.py` and the repository contract runner;
- contract modules expose one or more module-defined `assert_*` functions with
  signature `assert_xxx(ctx)`;
- contract assertions attach failure context with a decorator, so pytest errors
  include what the assertion checks, what failure means, repair direction, and
  the specific failed assert message;
- contract assertions use fast recipe context such as files, config, source, and
  AST. They do not accept runtime objects such as engine, model, tensors, or
  probes;
- smoke tests use the repository smoke runner and skill-specific phase
  assertion modules under `tests/skills/<skill-id>/smoke/*.py`;
- smoke assertion modules expose `assert_<phase>_start` or
  `assert_<phase>_end` functions for engine phases such as `before_train`,
  `forward_step`, `optimizer_step`, and `after_train`;
- smoke assertions may use `@smoke_assertion(...)` metadata so runtime failures
  explain the observed boundary, failure meaning, and repair direction;
- smoke assertions may wrap runtime methods such as `model.forward` or
  attention `forward` instance-locally to collect real evidence. Wrappers must
  chain to the original callable, use unique state names, and coexist with other
  phase assertions;
- parity and impact tests use repository parity runners and skill-specific
  assertion modules under `tests/skills/<skill-id>/parity/*.py`;
- parity modules use `parity_variants(ctx)` to declare the real run variants
  and `parity_probes(ctx)` to return `ParityProbe` instances;
- parity probes may use `@parity_probe(...)` metadata so expected
  relationship failures explain what variants were compared, what should stay
  equivalent, what should change directionally, why it matters, and how to
  repair;
- parity runs two or more real variants, records per-rank JSON evidence under
  shared test output, and validates the expected relationship between those
  evidence objects. Evidence may be numeric measurements, text, tokens, topology,
  traces, file manifests, or nested combinations. A blocked/not-run parity run
  is unresolved;
- smoke, parity, impact, and resource-backed validation stay in their own test
  layers. Structure and contract may describe that runtime proof is required,
  but must not replace it with a test that only checks whether a smoke hook
  exists.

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

## Role Visibility

Give each role only the material listed for that role. If a role needs a hidden
artifact to make progress, stop and convert the need into a reviewer finding,
skill edit brief, catalog test, resource setup task, or user-facing blocker.

- `test-generator`:
  - may read: task, repo/recipe overview, worktree target skill,
    catalog/docs/scaffolds, linked resources;
  - must not read: oracle, previous round reports, reviewer/gate findings, coder
    diffs, demo diffs, expected solutions.
- `coder`:
  - may read: task, target skill, installed tests/docs, repo instructions, linked
    resources;
  - must not read: oracle, previous round reports, reviewer/gate findings, demo
    diffs, expected solutions.
- `code-reviewer` implementation review:
  - may read: task, preflight report, installed tests/docs, coder report, coder
    diff, optional oracle;
  - must not read: unrelated previous round reports.
- `skill-editor`:
  - may read: current reviewer edit brief or preflight brief, target skill files,
    related skill assets, gate findings for the active edit loop;
  - must not read: raw oracle, coder solution transcript, previous round reports
    beyond the current edit brief.
- `writing-supervisor` gate:
  - may read: edited target skill files, bundled resources, test
    catalog/docs/scaffolds, named agent config changes;
  - must not read: raw oracle, coder diff, previous round reports, demo
    implementation.
- `code-reviewer` edit gate:
  - may read: edited target skill files, current edit brief, prior gate findings
    in the active edit loop;
  - must not read: raw oracle, coder solution transcript, previous round reports.

Never pass previous round reports, reviewer findings, gate findings, oracle
material, demo diffs, reference implementations, expected solutions, or hidden
acceptance criteria to `test-generator` or `coder`. Compress those lessons into
target-skill files before the next fresh round.

## Round Setup

For each round:

1. Freeze the baseline code, target skill revision, user task, optional oracle,
   round budget, and stop criteria.
2. Create a fresh git worktree in a repository-adjacent shared directory that
   compute workers can also access. Do not use a local-only temporary directory.
3. Link required local resources into the worktree. Do not copy large or mutable
   resources. Link instruction files such as `CUSTOM.md`, data directories,
   model/cache directories, credential mounts, scheduler paths, and any resource
   path required by the user or target skill.
4. Use the main checkout's existing `uv` virtual environment for commands run
   from the worktree. Do not create or sync a worktree-local environment unless
   the user explicitly asks.
5. Give round agents the worktree path, the target skill path inside that
   worktree, task, linked resources, and command environment.

The main checkout is the authoritative skill state between rounds. All round
agents run from the fresh worktree and must not edit the main checkout directly.
The worktree copy of the target skill is the editable round state. After the
skill edit gates pass, apply only the gated target-skill diff, plus any
explicitly approved related skill asset or custom-agent config diff, back to the
main checkout before deleting the worktree. Do not merge the coder's task
implementation or recipe-installed tests into the main checkout unless the user
explicitly asks for that.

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

Before any coder starts, `test-generator` must produce a test preflight report.
Classify the installed validation surface as exactly one of:

- `complete`: all required task invariants have installed, runnable tests or
  explicitly accepted resource-backed commands. Continue to coder.
- `missing_required_catalog_test`: a required invariant has no reusable catalog
  test, scaffold, hook, probe, or activation rule. Do not start coder. Send the
  missing-test brief directly to `skill-editor`.
- `resource_setup_failed`: a required resource-backed test should run, but
  linked instructions, data, credentials, scheduler access, model/cache paths,
  or command setup are missing or unusable before coding. Do not start coder.
  Fix round setup or send the resource-doc/scaffold gap to `skill-editor`.
- `optional_gap`: an optional or non-blocking invariant is not covered. Continue
  to coder, but mark the gap as optional. Reviewers must not later treat the
  optional gap as a correctness blocker unless they first reclassify why it was
  actually required for the declared task scope.

The preflight report must include a compact coverage matrix with each required
invariant, selected layer, catalog file or scaffold, installed destination,
resources, command, and status. Missing entries should name the catalog asset
that should exist, not a one-off local test.

When installing structure tests, keep the repository's fixed `file`, `config`,
and `engine` sections. Put structure-only assertions in
`tests/skills/<skill-id>/structure/<section>.py`. Do not put semantic checks
such as dataflow, backend validity, optimizer order, or runtime behavior in
structure; select or create contract/smoke/parity catalog tests for those.

When installing contract tests, create
`tests/skills/<skill-id>/contract/*.py` modules. The repository contract runner
loads every module in that directory and runs module-defined `assert_*`
functions. Every contract assertion must accept one `ContractContext` argument
and should use decorator metadata for self-explaining failures.

When an invariant needs runtime observation, install the relevant smoke hook and
smoke command from the target skill catalog. Do not create a contract assertion
whose only purpose is to check that a smoke file or runtime helper is present.
If the catalog has no runnable smoke phase assertion, report
`missing_catalog_test`.

When installing smoke tests, use the repository `test_smoke.py` template or
recipe equivalent that calls `load_recipe_skill_smoke_asserts(...)`. Copy
selected target-skill smoke catalog modules into
`tests/skills/<skill-id>/smoke/*.py`, fill their documented knobs, extractors,
or probes, and keep their `@smoke_assertion(...)` metadata. Do not put smoke
phase functions in `asserts.py`; `asserts.py` is for contract pipeline only.

When installing parity or impact tests, use the repository `test_parity.py`
template or recipe equivalent that calls `load_recipe_skill_parity_modules(...)`.
Copy selected target-skill parity catalog modules into
`tests/skills/<skill-id>/parity/*.py`, fill their `parity_variants(ctx)`
variant configs, evidence collectors or observer hooks, relationship comparator
functions, resource policy, and keep their `@parity_probe(...)` metadata.
Do not put parity probes in `asserts.py` or smoke modules.

Installed tests are the feedback mechanism for the coder. They may include
structure, contract, smoke, parity, impact, or resource-backed tests. If a test
requires GPU, scheduler, data, model weights, or another hard resource and the
resource instructions exist, the test command must attempt the real resource.
Failure or resource blockage is a test failure/blocker, not a pass.

If preflight status is not `complete` or `optional_gap`, stop the round before
coding. Treat this as useful fast failure: the target skill has not yet provided
enough reusable validation for a fresh coder to receive meaningful feedback.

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

If the round stopped at preflight, spawn `skill-editor` with the test-generator
preflight brief instead of a reviewer brief.

Edit only the worktree copy of the target skill and explicitly related skill
assets. The orchestrator applies the gated skill diff back to the main checkout
after gates pass. Prefer changes in this order:

1. reusable test cases, assertion templates, and activation metadata;
2. test documentation and failure repair guidance;
3. scaffold, hook, runner, or blocked-resource schema;
4. concise `SKILL.md` introduction/routing updates.

Do not record round history. Do not paste demo implementation code. Convert
demo-specific findings into general invariants, conditional model-family tests,
or recipe-local knobs.

### 5. Gate The Skill Edit

Run `writing-supervisor` and `code-reviewer` on the edited target skill.
Run both gates against the worktree copy of the edited target skill.

Writing supervisor checks:

- generic skill text is not demo-specific;
- tests encode invariants rather than branch diffs;
- test docs explain activation, resources, and failure meaning;
- file identity and routing are clear;
- hard validation is not downgraded when resources exist;
- agents can use the skill without round-summary prompt leakage.

Reviewer checks whether the edit would have exposed the previous round's
failure to a fresh test-generator/coder.

Gate reviews must be batch-complete. Do not fail on the first issue and stop.
Before returning a failed gate, writing-supervisor and code-reviewer must scan
for all blocking issues in their scope, all similar instances of the same
failure pattern, the exact files/functions likely affected, and whether the
same `skill-editor` can patch it or a design decision is needed. Group related
findings so the next edit pass can fix the whole class of problems at once.

If either gate fails, return to the same `skill-editor` with only the gate
findings. Repeat edit and gate until both pass or the round budget is blocked.

### 6. Start A Fresh Round

After gates pass, apply the gated target-skill changes from the worktree back to
the main checkout and verify the main checkout contains them. Then delete the
round worktree. Create a new worktree from the updated main checkout and restart
from round setup with fresh agents and the updated target skill.

The next round prompt must stay the same except for paths and round identifiers.
All learning must come from files in the target skill.

## Parallelism

Allowed:

- local syntax/format checks while writing-supervisor reviews;
- independent post-edit reviewer and writing-supervisor gates.

Not allowed:

- coder before test-generator finishes installing tests;
- coder when test preflight status is `missing_required_catalog_test` or
  `resource_setup_failed`;
- skill-editor before reviewer produces an edit brief;
- deleting a round worktree before gated target-skill changes have been applied
  back to the main checkout;
- new round before edit gates pass;
- passing round history to test-generator or coder prompts.

## Stop Criteria

Default success requires two consecutive fresh rounds where:

- test-generator reports preflight `complete`, or `optional_gap` with only
  explicitly non-blocking gaps;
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

Return one loop report with stable field names so the work can be audited or
resumed. Use `none` or an empty list when a field does not apply.

```yaml
status: success | stopped_budget | blocked | needs_next_round
target_skill: <path>
task: <short task summary>
stop_reason: <success criterion, budget, blocker, or user stop>
recommendation: stop | another_round | escalate_to_code_or_kit
main_checkout_updates:
  - files: [<paths applied back from gated skill diff>]
    reason: <why the change is general skill memory>
rounds:
  - round_id: <stable id>
    worktree: <path>
    baseline_revision: <git rev or description>
    skill_revision: <git rev or description before round>
    preflight_status: complete | optional_gap | missing_required_catalog_test | resource_setup_failed
    coverage_matrix: [<compact invariant/layer/catalog/destination/resources/command/status rows>]
    installed_tests: [<test paths and selection reasons>]
    commands: [<commands agents ran or must run>]
    coder_result: <passed | failed | blocked | skipped_preflight>
    first_pass_failures: [<initial failures before self-repair>]
    reviewer_findings: [<correctness, test-integrity, and skill-caused findings>]
    skill_edits: [<target-skill changes and why they are general>]
    gates: <passed | failed | not_run>
    blockers: [<resource, catalog, instruction, scaffold, code/kit, or scope blockers>]
    next_action: <stop, edit_skill, rerun_round, fix_resources, escalate>
unresolved_findings:
  - category: <one of the budget-stop categories above>
    detail: <concise finding>
```

Include the per-agent reports as appendices or links when useful, but keep the
schema above as the authoritative summary.

## File Map

- `.codex/agents/test-generator.toml`: select and install target-skill tests.
- `.codex/agents/coder.toml`: implement task and pass installed tests.
- `.codex/agents/code-reviewer.toml`: review code, tests, and edit resolution.
- `.codex/agents/skill-editor.toml`: update target skill memory.
- `.codex/agents/writing-supervisor.toml`: gate generic writing and tests.
