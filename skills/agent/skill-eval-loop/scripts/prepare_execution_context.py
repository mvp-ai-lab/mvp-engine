#!/usr/bin/env python3
"""Resolve environment/resource facts and write execution context manifests."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Any

from _common import (
    die,
    ensure_dir,
    git_common_repo,
    git_top,
    is_writable_dir,
    parse_bool,
    read_yaml_json,
    run,
    write_yaml_json,
)


FORBIDDEN_CONTEXT = ["oracle", "invariants", "prior_rounds", "reviewer_findings"]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skill-id", required=True)
    p.add_argument("--round-id", required=True)
    p.add_argument("--artifact-root")
    p.add_argument("--main-repo-root")
    p.add_argument("--current-checkout-root")
    p.add_argument("--run-worktree")
    p.add_argument("--mutation-worktree")
    p.add_argument("--replay-worktree")
    p.add_argument(
        "--resource",
        action="append",
        default=[],
        help="worktree_path=source[,required=true][,access=read_only]",
    )
    p.add_argument(
        "--require-compute",
        action="append",
        default=[],
        choices=["gpu", "npu", "slurm", "distributed", "other"],
    )
    p.add_argument("--storage-deviation", default="none")
    return p


def resolve_main_repo(cwd: Path, explicit: str | None) -> tuple[Path | None, list[str]]:
    commands: list[str] = []
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).resolve())

    top = git_top(cwd)
    commands.append(f"git -C {cwd} rev-parse --show-toplevel")
    if top:
        candidates.append(top)

    common = git_common_repo(cwd)
    commands.append("git rev-parse --path-format=absolute --git-common-dir")
    if common:
        candidates.append(common)

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        python = candidate / ".venv" / "bin" / "python"
        if python.is_file() and os.access(python, os.X_OK):
            return candidate, commands
    return None, commands


def parse_resource(raw: str) -> dict[str, Any]:
    head, *options = raw.split(",")
    if "=" not in head:
        die(f"resource must start with worktree_path=source: {raw}")
    worktree_path, source_path = head.split("=", 1)
    resource: dict[str, Any] = {
        "worktree_path": worktree_path.strip(),
        "source_path": str(Path(source_path.strip()).expanduser().resolve()),
        "required": False,
        "access": "read_only",
    }
    for option in options:
        if not option:
            continue
        if "=" not in option:
            die(f"resource option must be key=value: {option}")
        key, value = option.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key == "required":
            resource[key] = parse_bool(value)
        elif key == "access":
            if value not in {"read_only", "read_write"}:
                die(f"resource access must be read_only or read_write: {value}")
            resource[key] = value
        else:
            die(f"unknown resource option: {key}")
    return resource


def resource_status(resource: dict[str, Any]) -> dict[str, Any]:
    source = Path(resource["source_path"])
    item = dict(resource)
    if source.exists():
        item["status"] = "linked"
    elif item["required"]:
        item["status"] = "blocked"
    else:
        item["status"] = "absent"
    return item


def compute_probe(kind: str, required: bool, python_executable: Path) -> dict[str, Any]:
    item: dict[str, Any] = {
        "kind": kind,
        "required": required,
        "status": "not_required",
        "commands": [],
        "escalated_retry_used": False,
        "notes": "",
    }
    if not required:
        return item
    if kind == "gpu":
        if shutil.which("nvidia-smi"):
            code, stdout, stderr = run(["nvidia-smi", "-L"])
            item["commands"].append(
                {"command": "nvidia-smi -L", "returncode": code, "stdout": stdout, "stderr": stderr}
            )
            item["status"] = "available" if code == 0 else "unavailable"
        else:
            item["status"] = "unavailable"
            item["notes"] = "nvidia-smi not found"
    elif kind == "slurm":
        command = shutil.which("srun") or shutil.which("sbatch")
        item["status"] = "available" if command else "unavailable"
        item["notes"] = f"found {command}" if command else "srun/sbatch not found"
    else:
        item["status"] = "blocked"
        item["notes"] = f"{kind} requires harness-specific probing"
    if kind == "gpu" and python_executable.exists():
        code, stdout, stderr = run([str(python_executable), "-c", "import torch; print(torch.cuda.is_available())"])
        item["commands"].append(
            {"command": "python torch cuda probe", "returncode": code, "stdout": stdout, "stderr": stderr}
        )
    return item


def handoff(phase: str, context: dict[str, Any]) -> dict[str, Any]:
    worktree = context["worktrees"][phase]
    artifact_write_dir = Path(context["artifact_dir"]) / phase
    return {
        "mode": "skill_eval_loop",
        "assigned_worktree": worktree,
        "artifact_write_dir": str(artifact_write_dir),
        "scratch_dir": str(artifact_write_dir / "fixtures"),
        "python": {
            "executable": context["python"]["executable"],
            "activate": context["python"]["activate"],
        },
        "linked_resources": context["linked_resources"],
        "compute_instructions": [
            {
                "kind": item["kind"],
                "command_template": "",
                "required": item["required"],
                "status": item["status"],
                "notes": item.get("notes", ""),
            }
            for item in context["compute_resources"]
        ],
        "forbidden_context": FORBIDDEN_CONTEXT,
    }


def main() -> None:
    args = parser().parse_args()
    cwd = Path.cwd().resolve()
    current_checkout = Path(args.current_checkout_root).resolve() if args.current_checkout_root else git_top(cwd)
    if current_checkout is None:
        die("could not resolve current checkout root")
    main_repo, resolution_commands = resolve_main_repo(cwd, args.main_repo_root)
    if main_repo is None:
        die("could not resolve main repo with executable .venv/bin/python; ask user which environment to use")

    python_executable = main_repo / ".venv" / "bin" / "python"
    artifact_root = Path(args.artifact_root or f"outputs/skill-eval-loop/{args.skill_id}").resolve()
    artifact_dir = artifact_root / "rounds" / args.round_id
    worktree_root = artifact_root / "worktrees"
    run_worktree = Path(args.run_worktree).resolve() if args.run_worktree else worktree_root / f"{args.round_id}-run"
    mutation_worktree = (
        Path(args.mutation_worktree).resolve()
        if args.mutation_worktree
        else worktree_root / f"{args.round_id}-mutation"
    )
    replay_worktree = (
        Path(args.replay_worktree).resolve()
        if args.replay_worktree
        else worktree_root / f"{args.round_id}-replay"
    )

    for subdir in ["run/fixtures", "replay/fixtures", "mutations"]:
        ensure_dir(artifact_dir / subdir)

    linked_resources: list[dict[str, Any]] = []
    custom_md = main_repo / "CUSTOM.md"
    if custom_md.exists():
        linked_resources.append(
            resource_status(
                {
                    "worktree_path": "CUSTOM.md",
                    "source_path": str(custom_md),
                    "required": False,
                    "access": "read_only",
                }
            )
        )
        custom_status = "linked"
    else:
        custom_status = "absent"

    data_dir = main_repo / "data"
    if data_dir.exists():
        linked_resources.append(
            resource_status(
                {
                    "worktree_path": "data",
                    "source_path": str(data_dir),
                    "required": False,
                    "access": "read_only",
                }
            )
        )
    for raw in args.resource:
        linked_resources.append(resource_status(parse_resource(raw)))

    required_missing = [
        item["worktree_path"] for item in linked_resources if item.get("required") and item.get("status") != "linked"
    ]
    compute_resources = [
        compute_probe(kind, required=True, python_executable=python_executable) for kind in args.require_compute
    ]

    context: dict[str, Any] = {
        "main_repo_root": str(main_repo),
        "current_checkout_root": str(current_checkout),
        "artifact_root": str(artifact_root),
        "artifact_dir": str(artifact_dir),
        "custom_md_status": custom_status,
        "worktrees": {
            "run": str(run_worktree),
            "mutation": str(mutation_worktree),
            "replay": str(replay_worktree),
        },
        "python": {
            "activate": f"source {main_repo}/.venv/bin/activate",
            "executable": str(python_executable),
            "status": "available",
            "system_python_allowed": False,
            "resolution_commands": resolution_commands,
        },
        "compute_resources": compute_resources,
        "storage": {
            "default_artifact_root": f"outputs/skill-eval-loop/{args.skill_id}",
            "artifact_root_writable": is_writable_dir(artifact_root),
            "fallback_used": args.storage_deviation != "none",
            "storage_deviation": args.storage_deviation,
        },
        "git": {
            "worktree_strategy": "git_worktree",
            "escalated_retry_used": False,
            "fallback_reason": "none",
        },
        "linked_resources": linked_resources,
        "scratch": {
            "run": "run/fixtures",
            "replay": "replay/fixtures",
            "mutation": "mutations",
        },
        "handoff": {
            "deployer_excerpt_files": {
                "run": "run/deployer-execution-context.yaml",
                "replay": "replay/deployer-execution-context.yaml",
            },
            "hidden_from_deployer": FORBIDDEN_CONTEXT,
        },
    }

    write_yaml_json(artifact_dir / "execution-context.yaml", context)
    write_yaml_json(artifact_dir / "run" / "deployer-execution-context.yaml", handoff("run", context))
    write_yaml_json(artifact_dir / "replay" / "deployer-execution-context.yaml", handoff("replay", context))

    round_file = artifact_dir / "round.yaml"
    if round_file.exists():
        round_data = read_yaml_json(round_file)
        round_data.setdefault("paths", {})
        round_data["paths"].update(
            {
                "main_repo_root": str(main_repo),
                "current_checkout_root": str(current_checkout),
                "artifact_root": str(artifact_root),
                "artifact_dir": str(artifact_dir),
                "run_worktree": str(run_worktree),
                "mutation_worktree": str(mutation_worktree),
                "replay_worktree": str(replay_worktree),
            }
        )
        round_data["execution_context"] = {
            "file": "execution-context.yaml",
            "resolved": not required_missing,
            "run_deployer_excerpt": "run/deployer-execution-context.yaml",
            "replay_deployer_excerpt": "replay/deployer-execution-context.yaml",
            "required_resources_missing": required_missing,
            "storage_deviation": args.storage_deviation,
        }
        round_data["round_state"] = (
            "resource_pending" if required_missing else round_data.get("round_state", "resource_pending")
        )
        write_yaml_json(round_file, round_data)

    if required_missing:
        die(f"required resources missing: {', '.join(required_missing)}")
    print(artifact_dir / "execution-context.yaml")


if __name__ == "__main__":
    main()
