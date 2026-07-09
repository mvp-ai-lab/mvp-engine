#!/usr/bin/env python3
"""Create the durable artifact skeleton for one skill-eval-loop round."""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import die, ensure_dir, git_head, git_top, write_yaml_json


ROUND_SUBDIRS = [
    "run/fixtures",
    "oracle",
    "mutations",
    "review",
    "replay/fixtures",
    "probes",
]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skill-id", required=True)
    p.add_argument("--round-id", required=True)
    p.add_argument("--target-skill", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--artifact-root")
    p.add_argument("--main-repo-root")
    p.add_argument("--current-checkout-root")
    p.add_argument("--force", action="store_true", help="overwrite an existing round.yaml")
    return p


def main() -> None:
    args = parser().parse_args()
    cwd = Path.cwd().resolve()
    current_checkout = Path(args.current_checkout_root).resolve() if args.current_checkout_root else git_top(cwd)
    if current_checkout is None:
        die("could not resolve current checkout root")
    main_repo = Path(args.main_repo_root).resolve() if args.main_repo_root else current_checkout
    artifact_root = Path(args.artifact_root or f"outputs/skill-eval-loop/{args.skill_id}")
    artifact_root = artifact_root.resolve()
    artifact_dir = artifact_root / "rounds" / args.round_id
    worktree_root = artifact_root / "worktrees"

    ensure_dir(artifact_dir)
    ensure_dir(worktree_root)
    for subdir in ROUND_SUBDIRS:
        ensure_dir(artifact_dir / subdir)

    round_file = artifact_dir / "round.yaml"
    if round_file.exists() and not args.force:
        die(f"{round_file} already exists; use --force to overwrite")

    round_data = {
        "round_state": "resource_pending",
        "target_skill": args.target_skill,
        "task": args.task,
        "round_id": args.round_id,
        "baseline_revision": git_head(current_checkout),
        "skill_revision_before": "",
        "skill_revision_after": "",
        "paths": {
            "main_repo_root": str(main_repo),
            "current_checkout_root": str(current_checkout),
            "artifact_root": str(artifact_root),
            "artifact_dir": str(artifact_dir),
            "run_worktree": str(worktree_root / f"{args.round_id}-run"),
            "mutation_worktree": str(worktree_root / f"{args.round_id}-mutation"),
            "replay_worktree": str(worktree_root / f"{args.round_id}-replay"),
        },
        "execution_context": {
            "file": "execution-context.yaml",
            "resolved": False,
            "run_deployer_excerpt": "run/deployer-execution-context.yaml",
            "replay_deployer_excerpt": "replay/deployer-execution-context.yaml",
            "required_resources_missing": [],
            "storage_deviation": "none",
        },
        "invariants": {"source": "", "file": "invariants.yaml"},
        "test_adequacy": {"result": "blocked", "report": "adequacy-report.md", "uncovered_invariants": []},
        "oracle_review": {"result": "not_run", "report": "oracle/semantic-review.md"},
        "mutations": {"result": "not_run", "survived": []},
        "fresh_user": {"result": "blocked", "changed_files": [], "commands": [], "blockers": []},
        "evidence": {
            "run_diff": "run/diff.patch",
            "replay_diff": "replay/diff.patch",
            "diff_summary": [],
            "test_output_summary": [],
            "acceptance": "blocked",
            "stale_evidence": [],
        },
        "failure": {"class": "", "skill_caused": False, "detail": ""},
        "skill_patch": {"files": [], "rationale": ""},
        "fresh_reviewer": {"run": False, "result": "blocked", "findings": []},
        "replay": {"result": "not_run", "commands": []},
        "held_out_probes": [],
        "next_action": "fix_resources",
    }
    write_yaml_json(round_file, round_data)
    print(artifact_dir)


if __name__ == "__main__":
    main()
