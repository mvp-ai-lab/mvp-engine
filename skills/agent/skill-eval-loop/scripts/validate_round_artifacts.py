#!/usr/bin/env python3
"""Validate mechanical skill-eval-loop round artifacts before handoff or final report."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from _common import die, read_yaml_json


ROUND_STATES = {
    "success",
    "needs_next_round",
    "review_failed",
    "stale_run",
    "resource_pending",
    "blocked",
    "stopped_budget",
}
FORBIDDEN_KEYS = {"oracle", "invariants", "prior_rounds", "reviewer_findings"}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact-dir", required=True)
    p.add_argument("--require-resolved-context", action="store_true")
    p.add_argument("--allow-missing-required-resources", action="store_true")
    return p


def require_mapping(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key)
    if not isinstance(value, dict):
        die(f"{key} must be a mapping")
    return value


def validate_handoff(path: Path) -> None:
    data = read_yaml_json(path)
    if data.get("mode") != "skill_eval_loop":
        die(f"{path} must set mode: skill_eval_loop")
    for key in ["assigned_worktree", "artifact_write_dir", "scratch_dir", "python", "forbidden_context"]:
        if key not in data:
            die(f"{path} missing required key: {key}")
    python = require_mapping(data, "python")
    if not python.get("executable"):
        die(f"{path} missing python.executable")
    forbidden = set(data.get("forbidden_context", []))
    missing_forbidden = FORBIDDEN_KEYS - forbidden
    if missing_forbidden:
        die(f"{path} forbidden_context missing: {sorted(missing_forbidden)}")
    leaked = FORBIDDEN_KEYS.intersection(data.keys())
    if leaked:
        die(f"{path} contains forbidden top-level context keys: {sorted(leaked)}")
    for resource in data.get("linked_resources", []):
        if ".venv" in Path(resource.get("worktree_path", "")).parts:
            die(f"{path} tries to link .venv")


def main() -> None:
    args = parser().parse_args()
    artifact_dir = Path(args.artifact_dir).resolve()
    round_file = artifact_dir / "round.yaml"
    context_file = artifact_dir / "execution-context.yaml"
    round_data = read_yaml_json(round_file)
    context = read_yaml_json(context_file)

    state = round_data.get("round_state")
    if state not in ROUND_STATES:
        die(f"invalid round_state: {state}")
    execution_context = require_mapping(round_data, "execution_context")
    if args.require_resolved_context and not execution_context.get("resolved"):
        die("execution_context.resolved is false")
    missing_resources = execution_context.get("required_resources_missing", [])
    if missing_resources and not args.allow_missing_required_resources:
        die(f"required resources missing: {missing_resources}")

    for key in ["main_repo_root", "artifact_dir", "worktrees", "python", "linked_resources", "handoff"]:
        if key not in context:
            die(f"execution-context.yaml missing required key: {key}")
    if context.get("python", {}).get("system_python_allowed") is not False:
        die("execution-context.yaml must set python.system_python_allowed: false")
    for resource in context.get("linked_resources", []):
        if ".venv" in Path(resource.get("worktree_path", "")).parts:
            die("execution-context.yaml tries to link .venv")

    validate_handoff(artifact_dir / "run" / "deployer-execution-context.yaml")
    validate_handoff(artifact_dir / "replay" / "deployer-execution-context.yaml")
    print("round artifacts ok")


if __name__ == "__main__":
    main()
