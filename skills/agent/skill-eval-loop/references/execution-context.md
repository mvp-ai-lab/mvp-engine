# Execution Context

## Scope

This file owns the rules for environment, worktree, resource, compute, and
deployer-handoff setup. The mechanical parts are scripted under
`scripts/`; do not hand-maintain parallel schemas in this reference.

It does not own artifact layout, round state, failure taxonomy, semantic
adequacy, reviewer policy, or stop criteria.

## Scripted Preflight

Use the scripts from the skill directory before any fresh deployer or replay
handoff:

```bash
python skills/agent/skill-eval-loop/scripts/init_round.py \
  --skill-id <skill-id> \
  --round-id <round-id> \
  --target-skill skills/<category>/<skill>/SKILL.md \
  --task '<task summary>'

python skills/agent/skill-eval-loop/scripts/prepare_execution_context.py \
  --skill-id <skill-id> \
  --round-id <round-id>

python skills/agent/skill-eval-loop/scripts/link_round_resources.py \
  --execution-context outputs/skill-eval-loop/<skill-id>/rounds/<round-id>/execution-context.yaml

python skills/agent/skill-eval-loop/scripts/validate_round_artifacts.py \
  --artifact-dir outputs/skill-eval-loop/<skill-id>/rounds/<round-id> \
  --require-resolved-context
```

The scripts emit JSON-formatted YAML files so they can be read and validated
with the Python standard library. The generated files are authoritative:

- `round.yaml`
- `execution-context.yaml`
- `run/deployer-execution-context.yaml`
- `replay/deployer-execution-context.yaml`

If these scripts cannot resolve a required fact, keep the loop in
`resource_pending`. If probing repository and user-provided instructions still
cannot resolve it, ask the user for the exact missing path, environment, or
resource command before running a deployer.

## Main Repo And Python

All round worktrees must use the main repository root's existing `.venv`. Do
not link `.venv`, copy `.venv`, create a worktree-local `.venv`, run dependency
sync, or use system Python unless the user explicitly allows it.

`prepare_execution_context.py` resolves the main repo in this order:

1. explicit `--main-repo-root`, if provided;
2. `git rev-parse --show-toplevel` from the harness checkout;
3. `git rev-parse --path-format=absolute --git-common-dir`, stripping a
   trailing `/.git`.

The candidate is accepted only when `<candidate>/.venv/bin/python` exists and
is executable. If resolution fails, stop and ask the user which environment to
use. Classify premature deployer handoff as `execution_context_unresolved`.

## Worktrees And Resources

Default worktree strategy is `git_worktree` with separate run, mutation, and
replay worktrees. A fallback such as `archive_copy` weakens replay equivalence
and must be recorded in `execution-context.yaml` and `round.yaml`.

Worktrees must live on storage visible to any required scheduler or compute
node. Do not use `/tmp` for replay, smoke, parity, or distributed validation
worktrees.

`prepare_execution_context.py` records resource sources; `link_round_resources.py`
links them into each worktree. Resource arguments use:

```bash
--resource worktree_path=/abs/source_path,required=true,access=read_only
```

Rules:

- `CUSTOM.md` is optional by default; if it exists, read and link it.
- `data/`, caches, models, checkpoints, and external datasets are normally
  read-only linked resources.
- Generated fixtures, logs, and temporary outputs go under the round artifact
  directory or generated scratch paths, not into linked input resources.
- `.venv` must never be linked into a worktree.
- Missing required resources are `required_resource_missing`.
- Missing or unclear resource instructions are `resource_instructions_missing`.

## Compute Resources

If validation may require GPU, NPU, distributed launch, or scheduler resources,
record the requirement with `--require-compute <kind>`.

The script performs only lightweight local probes. The harness must still use
`CUSTOM.md` and repository instructions to run the smallest relevant `srun` or
`sbatch` command when login-node validation lacks the required device. If a
Slurm command fails because the sandbox cannot access scheduler sockets, retry
with the available escalated/unsandboxed mode before declaring a blocker.

Do not mark GPU/NPU validation blocked merely because it failed on the login
node. If required compute was not probed, classify as
`compute_resource_unverified`.

## Deployer Handoff

Fresh deployers receive only their phase-specific
`deployer-execution-context.yaml`, not the full harness manifest. The handoff
file must include:

- `mode: skill_eval_loop`
- assigned worktree
- artifact write directory
- scratch directory
- Python executable and activation command
- linked resource view
- compute instructions
- forbidden context list

The handoff must not include oracle material, extracted invariants, prior round
reports, reviewer findings, or skill patch rationale. Run
`validate_round_artifacts.py` before deployer handoff, replay, and final report.
