# Gates And Probes

## Scope

This file owns reviewer gates, held-out probe levels, equivalence classes, and
stop criteria.

It does not define artifact layout, context visibility, invariant extraction,
coverage matrix fields, or mutation examples.

## Fresh Reviewer Gate

Run `.codex/agents/skill-patch-reviewer.toml` for material skill patches,
especially when a patch changes:

- `SKILL.md` routing or workflow;
- activation rules;
- test catalog entries;
- references;
- scaffolds;
- resource guidance.

Reviewer checks:

- patch is not overfit to the current case;
- tests encode reusable invariants rather than branch-specific diffs;
- tests cover the critical invariants recorded in `invariants.yaml`;
- tests do not silently pass when required knobs, model-family fields, fixtures,
  or smoke hooks are unconfigured;
- runtime, parity, distributed, or resource claims are not downgraded to static
  existence checks;
- new tests do not copy oracle diff shape or current branch-specific answers;
- missing validation is reported as `missing_test_guidance`;
- skill files remain discoverable to a fresh `skill-deployer`.

## Required Gates

Before applying stop criteria, run the gates owned by the relevant references:

- test adequacy and mutation gates: `references/test-adequacy.md`;
- oracle semantic gate: `references/oracle-and-invariants.md`;
- reviewer gate and held-out probes: this file.

## Held-Out Probe Levels

Keep held-out validation cheap by default.

- L0 plan probe: fresh subagent reads updated skill and writes file map,
  implementation plan, and validation plan for an unseen recipe without editing
  files.
- L1 static contract probe: run structure, AST, config, import, or contract
  checks on an unseen or fixture recipe without training.
- L2 minimal fixture probe: exercise the skill on a toy or fixture recipe.
- L3 representative smoke: run one-step smoke on one representative recipe per
  equivalence class.
- L4 full parity or resource test: run only for high-risk changes, releases, or
  skills where runtime equivalence is the claim.

Default policy:

- always run a fresh reviewer gate for material skill patches;
- run one L0 plan probe when generality risk is low;
- run L1 or L2 when the patch changes tests, activation rules, or scaffolds;
- run L3 or L4 only for high-risk runtime, distributed, parity, or resource
  claims.

## L0 Plan Probe Prompt Shape

Use `.codex/agents/skill-plan-prober.toml`. The probe must not edit files.

```yaml
id: <probe-id>
target_skill: skills/<category>/<skill>/SKILL.md
unseen_recipe: recipes/<recipe>
task: >
  Read the target skill and write the file map, implementation plan, and
  validation plan you would use for this recipe. Do not edit files.
expected_output:
  - files_to_inspect
  - files_to_change
  - repo_capabilities_or_kits_to_reuse
  - tests_or_probes_to_install
  - commands_to_run
  - missing_test_guidance
  - blockers_or_resource_needs
review_checks:
  - plan uses the target skill rather than generic guessing
  - plan stays recipe-local unless core changes are explicitly justified
  - plan selects validation from the skill or repository templates
  - plan reports missing_test_guidance instead of inventing hidden tests
  - plan does not depend on the previous failed case
```

## Equivalence Classes

Choose held-out probes by behavior class, not by recipe count.

Examples:

- text-only recipe;
- VLM recipe;
- packed data recipe;
- distributed or FSDP recipe;
- custom model-family recipe;
- resource-backed recipe.

## Stop Criteria

Apply the loop state machine in `references/loop-contract.md` before producing
a final report. `needs_next_round`, `review_failed`, `stale_run`, and
`resource_pending` are non-terminal states defined there and are not stop
criteria while budget remains.

Success:

- fresh deployer completes the implementation;
- visible tests pass;
- test adequacy gate passes;
- oracle semantic review passes when oracle/reference material exists;
- mutation gate passes for critical negative controls;
- fresh reviewer has no unresolved skill-caused finding when a skill patch
  exists;
- replay fresh subagent passes visible tests, adequacy gate, mutation gate, and
  oracle semantic review when applicable;
- required cheap held-out probes pass or only expose accepted non-blocking
  issues;
- no critical invariant remains uncovered;
- user and replay subagents did not need hidden oracle detail.

Blocked:

- required resources are unavailable or undocumented;
- the task needs a user decision;
- the fix requires core or kit changes outside the target skill;
- the same failure class repeats without a viable skill patch.

Stopped budget:

- round budget is exhausted before success or a concrete blocker is resolved.
