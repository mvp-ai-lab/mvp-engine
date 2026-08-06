# `mvp-engine` Artifact Map

This skill works with two input classes: repo-native run artifacts and optional external eval artifacts.

## Canonical repo-native outputs

For a normal run, the most reliable files live under:

```text
{project.root}/{project.name}/                # experiment root (name = experiment id)
├── {run_id}/                                 # single launch
│   ├── config_{run_id}.yaml
│   ├── log_{run_id}.log
│   └── checkpoints/
│       ├── iter_{step}/
│       └── ...
└── latest                                    # pointer file: one-line relative run_id
```

Path formulas:

```text
project_dir = project.root / project.name  # Engine.project_dir
run_id      = configured value, or {YYYYMMDDHHMMSS}_{4hex}
run_dir     = project_dir / run_id         # Engine.run_dir / runtime.output_dir
```

`latest` is a plain text file (not a symlink) so local FS and S3 can share the same protocol.
It is updated after a successful checkpoint commit and points at the latest **run**.
`resume: auto` follows `latest`, then picks the max-step directory under that run's `checkpoints/`.

These come from:

- `mvp_engine/engine/engine.py` (`prepare_runtime_info`, `save`, `resolve_resume_path`)
- `mvp_engine/observability/backend/file.py`

## Input classes

Standard inputs:

- `config_{run_id}.yaml` (or discover under a run dir)
- `log_{run_id}.log`
- `checkpoints/`
- optional experiment-level `latest`

Optional external eval inputs:

- `results*.json`
- `metrics*.json`
- `samples*.jsonl`
- `predictions*.jsonl`
- `predictions*.csv`

## Useful discovery commands

Find repo-native artifacts:

```bash
rg --files outputs -g 'config_*.yaml' -g 'log_*.log' -g 'latest'
find outputs -path '*/checkpoints/*' -type d
```

Open the latest run for an experiment:

```bash
EXP=outputs/<project.name>
cd "$EXP/$(tr -d '[:space:]' < "$EXP/latest")"
```

Find external eval artifacts near a run:

```bash
rg --files outputs \
  -g 'results*.json' \
  -g 'metrics*.json' \
  -g 'samples*.jsonl' \
  -g 'predictions*.jsonl' \
  -g 'predictions*.csv'
```

Summarize one run deterministically:

```bash
python3 skills/experiment/experiment-analysis/scripts/summarize_run.py \
  --run-dir outputs/<project.name>/<run_id> \
  --output outputs/<project.name>/<run_id>/run_summary.json
```

## What the log file can support

`log_{run_id}.log` can usually support:

- latest logged metrics
- best observed min and max values
- step coverage
- warning and error counts
- runtime notes that were explicitly logged

It cannot replace grouped eval metrics or sample-level error files.

## Reporting rule

If only repo-native artifacts exist, write a **run analysis** report.

If external eval artifacts also exist, extend that into an **evaluation** report.
