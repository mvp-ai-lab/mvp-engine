#!/usr/bin/env python3
"""Shared helpers for skill-eval-loop scripts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def die(message: str, code: int = 2) -> None:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(code)


def run(cmd: list[str], cwd: Path | None = None) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=False)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def git_value(args: list[str], cwd: Path) -> str | None:
    code, stdout, _ = run(["git", *args], cwd=cwd)
    if code != 0 or not stdout:
        return None
    return stdout.splitlines()[0].strip()


def git_top(cwd: Path) -> Path | None:
    value = git_value(["rev-parse", "--show-toplevel"], cwd)
    return Path(value).resolve() if value else None


def git_head(cwd: Path) -> str:
    return git_value(["rev-parse", "HEAD"], cwd) or "unknown"


def git_common_repo(cwd: Path) -> Path | None:
    value = git_value(["rev-parse", "--path-format=absolute", "--git-common-dir"], cwd)
    if not value:
        return None
    common_dir = Path(value).resolve()
    if common_dir.name == ".git":
        return common_dir.parent
    return common_dir


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_yaml_json(path: Path, data: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def read_yaml_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        die(f"missing file: {path}")
    except json.JSONDecodeError as exc:
        die(f"{path} is not JSON-formatted YAML emitted by these scripts: {exc}")
    if not isinstance(data, dict):
        die(f"{path} must contain a mapping")
    return data


def is_writable_dir(path: Path) -> bool:
    try:
        ensure_dir(path)
        probe = path / ".write-probe"
        probe.write_text("ok\n", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    die(f"expected boolean value, got {value!r}")


def symlink_or_check(source: Path, target: Path, force: bool = False) -> None:
    if target.exists() or target.is_symlink():
        if target.is_symlink() and Path(os.readlink(target)).resolve() == source.resolve():
            return
        if not force:
            die(f"target exists and is not the expected link: {target}")
        if target.is_dir() and not target.is_symlink():
            die(f"refusing to replace directory without a symlink: {target}")
        target.unlink()
    ensure_dir(target.parent)
    target.symlink_to(source)
