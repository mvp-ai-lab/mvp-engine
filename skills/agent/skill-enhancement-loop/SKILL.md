---
name: skill-enhancement-loop
description: >-
  Improve a functional repository skill until a fresh agent can implement its capability correctly in a real recipe
  and its guidance transfers to other recipes. Use for skills about training, models, data, parallelism, checkpointing,
  kernels, loss, optimizers, or instrumentation; not for PR, Git, review, reporting, or other workflow skills.
---

# Skill Enhancement Loop

## Scope

Use this loop only for a functional skill that guides recipe code, configuration, and necessary tests onto a real
execution path. Return `not_applicable` for PR/Git, review, reporting, documentation, orchestration, service operation,
scaffolding, or other workflow skills.

Search `mvp_engine/kit/`, `mvp_engine/`, related skills, and the target recipes before designing cases. Prefer existing
kit APIs. Trial implementation is normally limited to `recipes/<experiment>/`. If success requires changing
`mvp_engine/`, stop with `repo.capability` and request approval.

## Predefined Subagents

Use the repository definitions below by exact name. Do not replace them with a generic subagent prompt.

- `skill-enhancement-loop-implementer` (`.codex/agents/skill-enhancement-loop-implementer.toml`): required for the main
  implementation case and every case promoted from planning to implementation.
- `skill-enhancement-loop-plan-prober` (`.codex/agents/skill-enhancement-loop-plan-prober.toml`): required once per
  secondary plan case, each in fresh context.
- `skill-enhancement-loop-plan-reviewer` (`.codex/agents/skill-enhancement-loop-plan-reviewer.toml`): required to review
  each plan probe independently and return `pass`, `revise`, `escalate`, or `blocked`.
- `skill-enhancement-loop-judge-calibrator` (`.codex/agents/skill-enhancement-loop-judge-calibrator.toml`): required
  only when a judge is created or its revision changes.
- `skill-enhancement-loop-implementation-reviewer`
  (`.codex/agents/skill-enhancement-loop-implementation-reviewer.toml`): optional when deterministic evidence cannot
  resolve semantics, an oracle/reference behavior is available, or judge and implementation evidence conflict.
- `skill-enhancement-loop-patch-reviewer` (`.codex/agents/skill-enhancement-loop-patch-reviewer.toml`): required for a
  material candidate-bundle change or final promotion; skip it for trivial mechanical edits.

The controller owns the eval contract, hidden judge, target-skill edits, diagnosis, evidence, and final decision. It
never repairs an implementer's recipe patch or a prober's plan. Start every required subagent with only the inputs
allowed by its definition; do not forward the controller transcript.

## Case Policy

Freeze exactly one `role: main`, `case_mode: implementation` case by default. It must exercise the representative
end-to-end path and cover every critical invariant that can reasonably be combined in one recipe.

Other recipes start as `case_mode: plan_probe` with `role: secondary` or `role: reserve`. A plan case checks whether a
fresh agent can derive a concrete, repository-specific implementation and validation plan from the candidate skill.
Its reviewed `pass` proves transfer feasibility only. It does not prove that code runs and cannot satisfy a smoke,
parity, impact, hidden judge, or runtime-correctness requirement.

The plan reviewer must return `escalate` when planning cannot establish correctness: a new model family or modality,
unfamiliar data ownership, distributed ordering, custom runtime dispatch, a required core change, missing validation, a
repository mismatch, or any unresolved high-risk assumption. Promote that case to `case_mode: implementation`,
increment the eval revision, and run the implementer from a clean base. Keep one pre-frozen reserve plan case for
consumed held-out cases.

## Freeze the Contract

Read [references/eval-contract.md](references/eval-contract.md) and instantiate
[assets/eval.yaml](assets/eval.yaml). Freeze:

- base revision, task prompt digests, subagent-bundle digest, allowed recipe scope, capability tags, and environment;
- critical invariants and their `structure`, `contract`, `smoke`, `parity`, or `impact` proof requirements;
- the main implementation case, secondary plan cases, reserve order, resources, and budgets;
- exact implementation task constraints, byte-identical canonical test mappings, the optional recipe-owned
  `recipe_config.py`, and cheap conformance commands;
- judge revision, positive control, targeted negative controls, tolerances, and verdict rules.

Do not weaken the contract after observing a candidate. Changing the task, base, critical invariant, case mode,
applicable case, or judge increments `eval_revision` and invalidates affected evidence.

Keep validation configuration simple. Copy target-skill catalog tests unchanged. Put recipe-specific class names,
field mappings, extractors, and probes only in the declared `recipe_config.py`; never fill knobs by rewriting canonical
test files. Freeze defaults of two judge rounds, three candidates, three complete GPU trials, and one unchanged infra
retry per command. Increase them only for additional implementation cases or distinct required backends frozen before
the first candidate.

## Loop

1. **Calibrate.** For a new or changed judge, run `skill-enhancement-loop-judge-calibrator`. Allow at most two rounds:
   the initial calibration and one correction. An end-to-end known-good control must use the same canonical-copy and
   recipe-config path as an implementer. Use at most one plausible bad control per critical invariant; do not harden
   against arbitrary malicious rewriting or bind the judge to one baseline implementation shape.
2. **Baseline.** Evaluate current bundle `S0` on the main case with `skill-enhancement-loop-implementer`. Baseline
   records the starting behavior and first actionable failure; it is not a pass threshold.
3. **Prepare implementation.** Export the frozen base as an independent snapshot, overlay the candidate bundle before
   the local Git baseline, and run `scripts/trial_guard.py prepare`. Give the generated implementer context to a fresh
   `skill-enhancement-loop-implementer`.
4. **Implement and judge.** The implementer edits only the declared recipe scope, runs structure and contract checks,
   then runs the guard-provided `conformance_command`. Only after it passes may the implementer run smoke, parity,
   impact, Slurm, GPU, or NPU validation. Rerun conformance before capture; `capture` also enforces it. Then run the
   frozen external judge outside the sandbox and verify all digests, scope, logs, and evidence.
5. **Diagnose.** Assign one primary owner: `skill.trigger`, `skill.guidance`, `skill.validation`, `agent.variance`,
   `harness.judge`, `resource.unavailable`, `repo.capability`, or `diagnosis.unknown`. A judge/configuration conflict is
   `harness.judge` and does not consume a candidate. Allow at most one unchanged arbitration rerun for plausible
   `agent.variance`, and one unchanged retry per command for an infrastructure failure.
6. **Patch the bundle.** Record
   `general failure -> skill gap -> smallest bundle change -> expected evidence change`. Put routing in frontmatter,
   decisions in the short workflow, stable knowledge in references, repeated mechanics in
   scripts or templates, and self-detection in visible validation. Never encode recipe answers, oracle code, judge
   internals, or history.
7. **Review material patches.** Run `skill-enhancement-loop-patch-reviewer` after a material bundle change. Resolve its
   generality, leakage, contradiction, and validation-strength findings before evaluating the candidate.
8. **Reimplement main.** A new bundle digest requires a new snapshot and fresh implementer. Never reuse or repair the
   prior recipe patch. Repeat steps 4-7 until the main case passes or a terminal condition is reached.
9. **Probe transfer.** After the main case passes, run one fresh `skill-enhancement-loop-plan-prober` for each
   secondary case.
   Run a separate fresh `skill-enhancement-loop-plan-reviewer` on each plan. A `revise` caused by a general skill gap
   returns to step 6; a case-specific plan defect is reprobed without changing the skill.
10. **Promote uncertainty.** Convert every `escalate` plan case into an implementation case, then run steps 3-5 with
    `skill-enhancement-loop-implementer`. A promoted failure may patch the skill only when it demonstrates a general
    gap.
11. **Resolve semantic conflicts.** Use `skill-enhancement-loop-implementation-reviewer` only for ambiguity
    deterministic checks cannot settle. Its opinion supplements but never replaces required proof.
12. **Promote final.** Rerun the final candidate on the main and all promoted implementation cases, rerun affected plan
    probes and reviews, then run `skill-enhancement-loop-patch-reviewer`. Bind every result to the unchanged candidate
    digest.

## Evidence Rules

- `structure`: layout, config, imports, registry, and static integration only.
- `contract`: fast source, AST, data-flow, or semantic contract without running training.
- `smoke`: the real minimal runtime path executes and observes the target behavior.
- `parity`: real variants are run and their expected relationship is compared.
- `impact`: predeclared numerical, memory, throughput, or compatibility effect.

Static evidence cannot prove runtime behavior. `skip`, `xfail`, empty parameterization, timeout, missing logs, and two
no-op paths are not PASS. Agent-authored tests and reports support but do not determine the verdict. A plan review is
stored as
`plan_reviewed`; only a judged implementation may be stored as `implementation_verified`.

## Isolation

Strict isolation requires both an independent tree snapshot and a sandbox wrapping all implementer filesystem and shell
tools. Mount the snapshot read-only, overlay only allowed recipe roots read-write, mount the main `.venv` read-only,
provide separate scratch, clear the environment, and do not mount the main checkout, its `.git`, evaluator data, or
session artifacts.
Keep runner network only when its model service needs it; isolate local judges from the network.

The bundled guard emits a Bubblewrap allowlist but does not launch the agent, so it records `best_effort` only.
Ordinary Git worktrees, permissions, prompt restrictions, self-reported receipts, or final hashes cannot establish
`strict`. A future trusted executor must wrap the entire implementer and bind real isolation probes to the exact
command.

Use the main repository `.venv`; do not create or synchronize an environment in the snapshot. Put snapshots on storage
visible to required compute nodes, never `/tmp` for Slurm trials.

## Terminal States

- `success`: the unchanged final candidate is `implementation_verified` on the main and every promoted case, every
  remaining plan case is independently `plan_reviewed: pass`, no escalation is outstanding, and the final patch review
  passes.
- `blocked`: a required resource, user decision, or unauthorized core change prevents progress.
- `no_progress`: evidence supports no credible general skill patch within budget.
- `inconclusive`: reserve is exhausted, results remain flaky, or critical evidence is insufficient.
- `stopped_budget`: the predeclared candidate or resource budget is exhausted.
- `not_applicable`: the target is not a functional skill.

Do not report plan-only recipes as runtime verified. Report the final bundle digest, capability boundary,
implementation and plan coverage separately, validation evidence, baseline improvement, isolation level, remaining
risks, and artifact directory under `outputs/skill-enhancement-loop/<skill>/<session>/`.
