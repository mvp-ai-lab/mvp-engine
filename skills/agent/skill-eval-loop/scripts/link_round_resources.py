#!/usr/bin/env python3
"""Link execution resources into run, mutation, and replay worktrees."""

from __future__ import annotations

import argparse
from pathlib import Path

from _common import die, read_yaml_json, symlink_or_check


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execution-context", required=True)
    p.add_argument("--phase", choices=["all", "run", "mutation", "replay"], default="all")
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-missing-worktrees", action="store_true")
    return p


def main() -> None:
    args = parser().parse_args()
    context = read_yaml_json(Path(args.execution_context))
    phases = ["run", "mutation", "replay"] if args.phase == "all" else [args.phase]
    linked = 0
    for phase in phases:
        worktree = Path(context["worktrees"][phase])
        if not worktree.is_dir():
            if args.skip_missing_worktrees:
                continue
            die(f"missing worktree for {phase}: {worktree}")
        for resource in context.get("linked_resources", []):
            worktree_path = resource.get("worktree_path", "")
            if ".venv" in Path(worktree_path).parts:
                die("refusing to link .venv into a round worktree")
            if resource.get("status") != "linked":
                continue
            source = Path(resource["source_path"])
            if not source.exists():
                if resource.get("required"):
                    die(f"required resource source is missing: {source}")
                continue
            symlink_or_check(source, worktree / worktree_path, force=args.force)
            linked += 1
    print(f"linked {linked} resource view(s)")


if __name__ == "__main__":
    main()
