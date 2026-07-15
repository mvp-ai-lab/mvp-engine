#!/usr/bin/env python3
"""Prepare isolated functional-skill trials and verify their evidence fail-closed."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any


class GuardError(RuntimeError):
    """Raised when a trial violates its frozen contract or isolation boundary."""


def run(
    command: list[str],
    cwd: Path | None = None,
    *,
    binary: bool = False,
    environment: dict[str, str] | None = None,
) -> bytes | str:
    """Run a command and return stdout, raising a concise guard error on failure."""
    process = subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=not binary,
        check=False,
        env=environment,
    )
    if process.returncode != 0:
        stderr = process.stderr.decode() if binary else process.stderr
        raise GuardError(f"command failed ({process.returncode}): {' '.join(command)}\n{stderr.strip()}")
    return process.stdout


def read_object(path: Path) -> dict[str, Any]:
    """Read a JSON object; JSON is intentionally used as dependency-free YAML."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GuardError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise GuardError(f"{path} must contain an object")
    return value


def write_object(path: Path, value: dict[str, Any]) -> None:
    """Write a stable JSON object."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256_bytes(value: bytes) -> str:
    """Return a prefixed SHA-256 digest."""
    return f"sha256:{hashlib.sha256(value).hexdigest()}"


def sha256_file(path: Path) -> str:
    """Digest one file."""
    return sha256_bytes(path.read_bytes())


def is_sha256(value: Any) -> bool:
    """Return whether a value is a canonical prefixed SHA-256 digest."""
    if not isinstance(value, str) or not value.startswith("sha256:") or len(value) != 71:
        return False
    return all(character in "0123456789abcdef" for character in value[7:])


def digest_error(path: Path, expected: Any, label: str) -> str | None:
    """Return a stable error when a frozen file is absent or changed."""
    if not path.is_file():
        return f"{label} is missing"
    return None if sha256_file(path) == expected else f"{label} changed after preparation"


def bundle_digest(root: Path) -> str:
    """Digest a skill bundle while ignoring transient cache files."""
    if root.is_symlink() or not root.is_dir():
        raise GuardError(f"candidate skill is not a directory: {root}")
    links = [path for path in root.rglob("*") if path.is_symlink()]
    if links:
        raise GuardError(f"candidate skill contains symlinks: {links[0].relative_to(root)}")
    if not (root / "SKILL.md").is_file():
        raise GuardError(f"candidate skill bundle lacks SKILL.md: {root}")
    special = [path for path in root.rglob("*") if not path.is_file() and not path.is_dir()]
    if special:
        raise GuardError(f"candidate skill contains a special file: {special[0].relative_to(root)}")
    digest = hashlib.sha256()
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix not in {".pyc", ".pyo"}
    )
    if not files:
        raise GuardError(f"candidate skill bundle is empty: {root}")
    for path in files:
        relative = path.relative_to(root).as_posix().encode()
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return f"sha256:{digest.hexdigest()}"


def resource_digest(path: Path) -> str:
    """Digest one read-only file or directory resource without following links."""
    if path.is_symlink() or not path.exists():
        raise GuardError(f"resource is missing or is a symlink: {path}")
    if path.is_file():
        return sha256_file(path)
    if not path.is_dir():
        raise GuardError(f"resource is not a regular file or directory: {path}")
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if item.is_symlink() or not item.is_file():
            if item.is_dir() and not item.is_symlink():
                continue
            raise GuardError(f"resource contains a link or special file: {item}")
        relative = item.relative_to(path).as_posix().encode()
        content = item.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return f"sha256:{digest.hexdigest()}"


def resolve_resources(resources: dict[str, Any]) -> list[dict[str, str]]:
    """Resolve and verify declared read-only data/model resources."""
    resolved: list[dict[str, str]] = []
    for item in resources["mounts"]:
        source = Path(item["source"]).expanduser()
        if not source.is_absolute():
            raise GuardError(f"resource {item['id']} source must be absolute")
        source = source.resolve()
        actual_digest = resource_digest(source)
        if actual_digest != item["digest"]:
            raise GuardError(f"resource {item['id']} digest mismatch")
        resolved.append(
            {
                "id": item["id"],
                "source_path": str(source),
                "workspace_path": str(source),
                "sandbox_path": f"/resources/{item['id']}",
                "access": "read_only",
                "sha256": actual_digest,
            }
        )
    return resolved


def normalize_relative(value: str, label: str) -> str:
    """Validate and normalize a repository-relative POSIX path."""
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts or "." in path.parts:
        raise GuardError(f"{label} must be a normalized repository-relative path: {value}")
    return path.as_posix()


def validate_conformance_command(command: str) -> list[str]:
    """Parse one cheap conformance command and reject accelerator launchers."""
    try:
        tokens = shlex.split(command.replace("{python}", "python"))
    except ValueError as exc:
        raise GuardError(f"invalid conformance command: {exc}") from exc
    if not tokens:
        raise GuardError("conformance command must not be empty")
    forbidden = {"srun", "sbatch", "torchrun", "deepspeed", "accelerate"}
    names = {Path(token).name for token in tokens}
    if names & forbidden or any(token in {"torch.distributed.run", "torch.distributed.launch"} for token in tokens):
        raise GuardError("conformance commands must not launch schedulers, distributed workers, or accelerators")
    return tokens


def validate_contract(contract: dict[str, Any], case_id: str) -> dict[str, Any]:
    """Validate the contract subset required to prepare and judge one case."""
    required = {
        "schema_version",
        "eval_revision",
        "target_skill",
        "base_revision",
        "capability",
        "agent_config_digest",
        "environment_digest",
        "allowed_changes",
        "invariants",
        "cases",
        "judge",
        "budget",
    }
    missing = sorted(required - contract.keys())
    if missing:
        raise GuardError(f"eval contract is missing: {', '.join(missing)}")
    if contract["schema_version"] != 3:
        raise GuardError("eval contract schema_version must be 3")
    target_skill = normalize_relative(str(contract["target_skill"]), "target_skill")
    if not target_skill.startswith("skills/"):
        raise GuardError("target_skill must be under skills/")
    if not isinstance(contract["allowed_changes"], list) or not contract["allowed_changes"]:
        raise GuardError("allowed_changes must be a non-empty list")
    if not all(str(item).startswith("recipes/") for item in contract["allowed_changes"]):
        raise GuardError("functional trials may write only recipes/**")

    capability = contract["capability"]
    tags = capability.get("tags") if isinstance(capability, dict) else None
    if not isinstance(capability, dict) or not str(capability.get("statement", "")).strip():
        raise GuardError("capability.statement must be non-empty")
    if not isinstance(tags, list) or not tags or not all(isinstance(tag, str) and tag for tag in tags):
        raise GuardError("capability.tags must be a non-empty string list")
    for key in ("agent_config_digest", "environment_digest"):
        if not is_sha256(contract[key]):
            raise GuardError(f"{key} must be a canonical SHA-256 digest")
    judge = contract["judge"]
    for key in ("revision", "implementation_digest", "positive_controls", "negative_controls", "tolerances"):
        if not isinstance(judge, dict) or key not in judge:
            raise GuardError(f"judge is missing {key}")
    if not judge["positive_controls"] or not judge["negative_controls"]:
        raise GuardError("judge must declare positive and negative controls")
    if not is_sha256(judge["implementation_digest"]):
        raise GuardError("judge implementation_digest must be a canonical SHA-256 digest")
    for key, expected_status in (("positive_controls", "pass"), ("negative_controls", "fail")):
        controls = judge[key]
        control_ids = [item.get("id") for item in controls if isinstance(item, dict)]
        if len(control_ids) != len(controls) or len(set(control_ids)) != len(control_ids):
            raise GuardError(f"judge {key} IDs must be present and unique")
        for control in controls:
            if control.get("status") != expected_status:
                raise GuardError(f"judge {key} must record status {expected_status}")
            if not is_sha256(control.get("command_digest")) or not is_sha256(control.get("log_digest")):
                raise GuardError(f"judge {key} must bind command and log digests")

    invariant_items = contract["invariants"]
    invariant_ids = [item.get("id") for item in invariant_items if isinstance(item, dict)]
    if len(invariant_ids) != len(invariant_items) or len(set(invariant_ids)) != len(invariant_ids):
        raise GuardError("invariant IDs must be present and unique")
    valid_proofs = {"structure", "contract", "smoke", "parity", "impact"}
    for invariant in invariant_items:
        proofs = invariant.get("proof")
        if not isinstance(proofs, list) or not proofs or not set(proofs) <= valid_proofs:
            raise GuardError(f"invariant {invariant['id']} has invalid proof requirements")
        applies_when = invariant.get("applies_when")
        if not isinstance(applies_when, list) or not set(applies_when) <= set(tags):
            raise GuardError(f"invariant {invariant['id']} has invalid applies_when tags")

    cases = contract["cases"]
    case_ids = [item.get("id") for item in cases if isinstance(item, dict)]
    if len(case_ids) != len(cases) or len(set(case_ids)) != len(case_ids):
        raise GuardError("case IDs must be present and unique")
    invariants = {item["id"]: item for item in invariant_items}
    for item in cases:
        item_id = item["id"]
        for key in (
            "split",
            "role",
            "case_mode",
            "promoted",
            "recipe",
            "tags",
            "covers",
            "allowed_changes",
            "prompt_digest",
            "judge_revision",
            "resources",
            "visible_validation",
        ):
            if key not in item:
                raise GuardError(f"case {item_id} is missing {key}")
        if item["split"] not in {"dev", "regression", "heldout"}:
            raise GuardError(f"case {item_id} has invalid split")
        if item["role"] not in {"main", "secondary", "reserve"}:
            raise GuardError(f"case {item_id} has invalid role")
        if item["case_mode"] not in {"implementation", "plan_probe"}:
            raise GuardError(f"case {item_id} has invalid case_mode")
        if not isinstance(item["promoted"], bool):
            raise GuardError(f"case {item_id} promoted must be a boolean")
        if item["role"] == "main" and item["case_mode"] != "implementation":
            raise GuardError(f"main case {item_id} must use implementation mode")
        if item["role"] != "main" and item["case_mode"] == "implementation" and not item["promoted"]:
            raise GuardError(f"non-main implementation case {item_id} must be promoted")
        if item["case_mode"] == "plan_probe" and item["promoted"]:
            raise GuardError(f"promoted case {item_id} must use implementation mode")
        if not isinstance(item["tags"], list) or not set(item["tags"]) <= set(tags):
            raise GuardError(f"case {item_id} tags must be declared capability tags")
        if not isinstance(item["covers"], list) or not item["covers"]:
            raise GuardError(f"case {item_id} must cover at least one invariant")
        if not isinstance(item["allowed_changes"], list):
            raise GuardError(f"case {item_id} allowed_changes must be a list")
        resources = item["resources"]
        if not isinstance(resources, dict) or set(resources) != {"mounts", "compute"}:
            raise GuardError(f"case {item_id} resources must contain mounts and compute")
        mounts = resources["mounts"]
        compute = resources["compute"]
        if not isinstance(mounts, list) or not isinstance(compute, list):
            raise GuardError(f"case {item_id} resource mounts and compute must be lists")
        if not all(value in {"gpu", "npu", "slurm", "distributed"} for value in compute):
            raise GuardError(f"case {item_id} has unknown compute requirements")
        resource_ids = [value.get("id") for value in mounts if isinstance(value, dict)]
        if len(resource_ids) != len(mounts) or len(set(resource_ids)) != len(resource_ids):
            raise GuardError(f"case {item_id} resource IDs must be present and unique")
        for resource in mounts:
            resource_id = resource["id"]
            if not resource_id or not all(character.isalnum() or character in "._-" for character in resource_id):
                raise GuardError(f"case {item_id} has an invalid resource ID")
            if resource.get("access") != "read_only" or not isinstance(resource.get("source"), str):
                raise GuardError(f"case {item_id} resources must declare absolute read-only sources")
            if not is_sha256(resource.get("digest")):
                raise GuardError(f"case {item_id} resource {resource_id} has an invalid digest")
        if not isinstance(item["visible_validation"], list) or not item["visible_validation"]:
            raise GuardError(f"case {item_id} visible_validation must be a non-empty list")
        recipe = normalize_relative(str(item["recipe"]), "case recipe")
        case_allowed = [str(pattern) for pattern in item["allowed_changes"]]
        if not case_allowed or not all(pattern.startswith("recipes/") for pattern in case_allowed):
            raise GuardError(f"case {item_id} allowed_changes must stay under recipes/")
        if not all(matches_any(pattern.removesuffix('/**'), contract["allowed_changes"]) for pattern in case_allowed):
            raise GuardError(f"case {item_id} allowed_changes exceed the contract envelope")
        if not recipe.startswith("recipes/") or not matches_any(recipe, case_allowed):
            raise GuardError(f"case {item_id} recipe is outside allowed_changes")
        if item["case_mode"] == "implementation":
            for key in ("task_constraints", "validation_files", "conformance_validation"):
                if key not in item:
                    raise GuardError(f"implementation case {item_id} is missing {key}")
            constraints = item["task_constraints"]
            if not isinstance(constraints, dict) or not constraints:
                raise GuardError(f"implementation case {item_id} task_constraints must be a non-empty object")
            validation_files = item["validation_files"]
            if not isinstance(validation_files, dict) or set(validation_files) != {"canonical", "recipe_config"}:
                raise GuardError(
                    f"implementation case {item_id} validation_files must contain canonical and recipe_config"
                )
            canonical = validation_files["canonical"]
            if not isinstance(canonical, list):
                raise GuardError(f"implementation case {item_id} canonical validation files must be a list")
            sources: set[str] = set()
            destinations: set[str] = set()
            for mapping in canonical:
                if not isinstance(mapping, dict) or set(mapping) != {"source", "destination"}:
                    raise GuardError(f"implementation case {item_id} has a malformed canonical file mapping")
                source = normalize_relative(str(mapping["source"]), "canonical source")
                destination = normalize_relative(str(mapping["destination"]), "canonical destination")
                if not (source == target_skill or source.startswith(f"{target_skill}/")):
                    raise GuardError(f"implementation case {item_id} canonical source is outside target_skill")
                if not (destination == recipe or destination.startswith(f"{recipe}/")):
                    raise GuardError(f"implementation case {item_id} canonical destination is outside its recipe")
                if source in sources or destination in destinations:
                    raise GuardError(f"implementation case {item_id} canonical file mappings must be unique")
                sources.add(source)
                destinations.add(destination)
            recipe_config = validation_files["recipe_config"]
            if recipe_config is not None:
                recipe_config = normalize_relative(str(recipe_config), "recipe_config")
                if not (recipe_config == recipe or recipe_config.startswith(f"{recipe}/")):
                    raise GuardError(f"implementation case {item_id} recipe_config is outside its recipe")
                if recipe_config in destinations:
                    raise GuardError(f"implementation case {item_id} recipe_config cannot replace a canonical file")
            conformance = item["conformance_validation"]
            if not isinstance(conformance, list) or not conformance:
                raise GuardError(f"implementation case {item_id} conformance_validation must be a non-empty list")
            for command in conformance:
                if not isinstance(command, str) or not command.strip() or "{python}" not in command:
                    raise GuardError(
                        f"implementation case {item_id} conformance commands must be non-empty and use {{python}}"
                    )
                validate_conformance_command(command)
        if item["judge_revision"] != judge["revision"]:
            raise GuardError(f"case {item_id} judge revision does not match the frozen judge")
        if not is_sha256(item["prompt_digest"]):
            raise GuardError(f"case {item_id} prompt_digest must be a canonical SHA-256 digest")
        unknown = sorted(set(item["covers"]) - invariants.keys())
        if unknown:
            raise GuardError(f"case {item_id} covers unknown invariants: {', '.join(unknown)}")
        applicable = {
            invariant["id"]
            for invariant in invariant_items
            if invariant.get("critical") and set(invariant["applies_when"]) <= set(item["tags"])
        }
        missing_applicable = sorted(applicable - set(item["covers"]))
        if missing_applicable:
            raise GuardError(f"case {item_id} misses applicable critical invariants: {', '.join(missing_applicable)}")
        if item["split"] == "heldout" and item.get("heldout_role") not in {"primary", "reserve"}:
            raise GuardError(f"held-out case {item_id} must declare primary or reserve role")
        if item["split"] == "heldout" and not isinstance(item.get("consumed"), bool):
            raise GuardError(f"held-out case {item_id} must declare consumed as a boolean")
        if item.get("heldout_role") == "reserve" and (
            not isinstance(item.get("reserve_order"), int) or item["reserve_order"] < 1
        ):
            raise GuardError(f"reserve case {item_id} must declare a positive reserve_order")
        if item["role"] == "reserve" and item.get("heldout_role") != "reserve":
            raise GuardError(f"reserve case {item_id} must be a held-out reserve")
    matches = [case for case in cases if isinstance(case, dict) and case.get("id") == case_id]
    if len(matches) != 1:
        raise GuardError(f"expected exactly one case named {case_id}")
    case = matches[0]
    main_cases = [item for item in cases if item.get("role") == "main"]
    if len(main_cases) != 1:
        raise GuardError("contract must contain exactly one main implementation case")
    covered = {invariant_id for item in cases for invariant_id in item.get("covers", [])}
    missing_critical = [item["id"] for item in invariant_items if item.get("critical") and item["id"] not in covered]
    if missing_critical:
        raise GuardError(f"critical invariants lack case coverage: {', '.join(missing_critical)}")
    implementation_covered = {
        invariant_id
        for item in cases
        if item.get("case_mode") == "implementation"
        for invariant_id in item.get("covers", [])
    }
    unverified_critical = [
        item["id"]
        for item in invariant_items
        if item.get("critical") and item["id"] not in implementation_covered
    ]
    if unverified_critical:
        raise GuardError(f"critical invariants lack implementation coverage: {', '.join(unverified_critical)}")
    for tag in tags:
        development = [item for item in cases if item.get("split") == "dev" and tag in item.get("tags", [])]
        regression = [item for item in cases if item.get("split") == "regression" and tag in item.get("tags", [])]
        primary = [
            item
            for item in cases
            if item.get("split") == "heldout"
            and item.get("heldout_role") == "primary"
            and not item.get("consumed")
            and tag in item.get("tags", [])
        ]
        reserve = [
            item
            for item in cases
            if item.get("split") == "heldout"
            and item.get("heldout_role") == "reserve"
            and not item.get("consumed")
            and tag in item.get("tags", [])
        ]
        if not development or not regression or not primary or not reserve:
            raise GuardError(f"capability tag {tag} needs dev, regression, primary held-out, and reserve coverage")
    reserve_orders = sorted(item["reserve_order"] for item in cases if item.get("heldout_role") == "reserve")
    if reserve_orders != list(range(1, len(reserve_orders) + 1)):
        raise GuardError("held-out reserve_order values must be unique and contiguous")
    budget = contract["budget"]
    expected_budget = {
        "max_judge_rounds",
        "max_candidates",
        "max_gpu_trials",
        "infra_retries_per_command",
    }
    if not isinstance(budget, dict) or set(budget) != expected_budget:
        raise GuardError(f"budget must contain exactly: {', '.join(sorted(expected_budget))}")
    if type(budget["max_judge_rounds"]) is not int or budget["max_judge_rounds"] not in {1, 2}:
        raise GuardError("max_judge_rounds must be one or two")
    if type(budget["max_candidates"]) is not int or budget["max_candidates"] < 1:
        raise GuardError("max_candidates must be a positive integer")
    if type(budget["max_gpu_trials"]) is not int or budget["max_gpu_trials"] < 0:
        raise GuardError("max_gpu_trials must be a non-negative integer")
    if type(budget["infra_retries_per_command"]) is not int or budget["infra_retries_per_command"] not in {0, 1}:
        raise GuardError("infra_retries_per_command must be zero or one")
    expensive_cases = sum(
        item["case_mode"] == "implementation"
        and any(
            set(invariants[invariant_id]["proof"]) & {"smoke", "parity", "impact"}
            for invariant_id in item["covers"]
        )
        for item in cases
    )
    if budget["max_gpu_trials"] < expensive_cases:
        raise GuardError(f"max_gpu_trials must be at least {expensive_cases} for required proofs")
    return case


def writable_roots(patterns: list[str]) -> list[str]:
    """Convert allowed glob patterns into the directory roots mounted read-write."""
    roots: list[str] = []
    for raw in patterns:
        pattern = normalize_relative(str(raw).removesuffix("/**"), "allowed change root")
        if any(character in pattern for character in "*?["):
            raise GuardError(f"allowed change root must not contain glob syntax before /**: {raw}")
        if not pattern.startswith("recipes/"):
            raise GuardError(f"writable root is outside recipes/: {raw}")
        roots.append(pattern)
    return sorted(set(roots))


def validate_tree_links(root: Path, boundary: Path) -> None:
    """Reject special files and links that escape the isolated snapshot."""
    boundary = boundary.resolve()
    for path in root.rglob("*"):
        if path.is_symlink():
            target = path.resolve()
            if target != boundary and boundary not in target.parents:
                raise GuardError(f"symlink escapes snapshot boundary: {path}")
        elif not path.is_file() and not path.is_dir():
            raise GuardError(f"unsupported special file in snapshot: {path}")


def extract_archive(archive: bytes, destination: Path) -> None:
    """Extract a Git archive while rejecting path traversal."""
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        destination_resolved = destination.resolve()
        for member in tar.getmembers():
            member_path = (destination / member.name).resolve()
            if destination_resolved not in member_path.parents and member_path != destination_resolved:
                raise GuardError(f"archive path escapes snapshot: {member.name}")
        tar.extractall(destination, filter="data")


def snapshot_limitations(repo: Path, base: str, snapshot: Path) -> dict[str, list[str]]:
    """Record archive omissions that require explicit resource injection."""
    tree = run(["git", "ls-tree", "-r", "-z", base], cwd=repo, binary=True)
    assert isinstance(tree, bytes)
    submodules: list[str] = []
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        metadata, path = entry.split(b"\t", 1)
        if metadata.startswith(b"160000 "):
            submodules.append(path.decode("utf-8", errors="surrogateescape"))
    lfs_pointers: list[str] = []
    for path in snapshot.rglob("*"):
        if path.is_file() and not path.is_symlink() and path.stat().st_size <= 4096:
            if path.read_bytes().startswith(b"version https://git-lfs.github.com/spec/v1\n"):
                lfs_pointers.append(path.relative_to(snapshot).as_posix())
    return {"submodules_not_exported": sorted(submodules), "lfs_pointers_not_materialized": sorted(lfs_pointers)}


def ensure_clean_destination(path: Path, *, shared_storage_required: bool) -> None:
    """Require a new destination and shared storage for Slurm-visible trials."""
    resolved = path.resolve()
    if shared_storage_required and (resolved == Path("/tmp") or Path("/tmp") in resolved.parents):
        raise GuardError("trial snapshots must use shared storage, not /tmp")
    if path.exists():
        raise GuardError(f"snapshot already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)


def bwrap_version() -> str:
    """Return the installed Bubblewrap version without making it a prepare-time dependency."""
    executable = shutil.which("bwrap")
    if not executable:
        return "unavailable"
    try:
        return str(run([executable, "--version"])).strip()
    except GuardError:
        return "unavailable"


def bwrap_spec(
    snapshot: Path,
    scratch: Path,
    venv: Path,
    handoff: Path,
    resources: list[dict[str, str]],
    write_roots: list[str],
    network: str,
) -> dict[str, Any]:
    """Build the strict filesystem/environment allowlist for a compatible executor."""
    if network not in {"shared", "isolated"}:
        raise GuardError("network must be shared or isolated")
    mounts: list[dict[str, str]] = []
    for system_path in ("/usr", "/etc"):
        if Path(system_path).exists():
            mounts.append({"access": "ro", "source": system_path, "destination": system_path})
    mounts.append({"access": "ro", "source": str(snapshot), "destination": "/workspace"})
    for root in write_roots:
        source = snapshot / root
        if not source.is_dir():
            raise GuardError(f"writable recipe root does not exist in snapshot: {root}")
        mounts.append({"access": "rw", "source": str(source), "destination": f"/workspace/{root}"})
    mounts.extend(
        [
            {"access": "ro", "source": str(venv), "destination": "/venv"},
            {"access": "ro", "source": str(handoff), "destination": "/run/skill-enhancement-loop/context.json"},
            {"access": "rw", "source": str(scratch), "destination": "/runner-output"},
        ]
    )
    mounts.extend(
        {
            "access": "ro",
            "source": item["source_path"],
            "destination": item["sandbox_path"],
        }
        for item in resources
    )
    arguments = ["--unshare-all"]
    if network == "shared":
        arguments.append("--share-net")
    arguments.extend(
        [
            "--die-with-parent",
            "--new-session",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--dir",
            "/run",
            "--dir",
            "/run/skill-enhancement-loop",
            "--dir",
            "/resources",
        ]
    )
    for link in ("/bin", "/sbin", "/lib", "/lib64"):
        host_path = Path(link)
        if host_path.is_symlink():
            arguments.extend(["--symlink", os.readlink(host_path), link])
    for mount in mounts:
        flag = "--ro-bind" if mount["access"] == "ro" else "--bind"
        arguments.extend([flag, mount["source"], mount["destination"]])
    environment = {
        "HOME": "/tmp",
        "PATH": "/venv/bin:/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_ADDOPTS": "-p no:cacheprovider",
        "SKILL_DEPLOYER_CONTEXT": "/run/skill-enhancement-loop/context.json",
    }
    arguments.extend(["--clearenv"])
    for name, value in environment.items():
        arguments.extend(["--setenv", name, value])
    arguments.extend(["--chdir", "/workspace", "--"])
    return {
        "engine": "bubblewrap",
        "engine_version": bwrap_version(),
        "enforcement": "executor_required",
        "network": network,
        "mounts": mounts,
        "environment": {"clear": True, "values": environment},
        "arguments": arguments,
    }


def prepare(args: argparse.Namespace) -> None:
    """Create a candidate-overlay snapshot, isolated Git baseline, and runner handoff."""
    repo = args.repo.resolve()
    contract = read_object(args.eval.resolve())
    case = validate_contract(contract, args.case)
    if case["case_mode"] != "implementation":
        raise GuardError(f"case {args.case} is a plan probe; prepare accepts implementation cases only")
    base = str(run(["git", "rev-parse", "--verify", f"{contract['base_revision']}^{{commit}}"], cwd=repo)).strip()
    base_tree = str(run(["git", "rev-parse", f"{base}^{{tree}}"], cwd=repo)).strip()
    snapshot = args.snapshot.resolve()
    artifact_dir = args.artifact_dir.resolve()
    scratch = artifact_dir / "scratch"
    if snapshot == artifact_dir or snapshot in artifact_dir.parents or artifact_dir in snapshot.parents:
        raise GuardError("snapshot and artifact directory must be disjoint")
    ensure_clean_destination(snapshot, shared_storage_required="slurm" in case["resources"]["compute"])
    artifact_dir.mkdir(parents=True, exist_ok=False)
    scratch.mkdir()

    archive = run(["git", "archive", "--format=tar", base], cwd=repo, binary=True)
    assert isinstance(archive, bytes)
    snapshot.mkdir()
    extract_archive(archive, snapshot)
    validate_tree_links(snapshot, snapshot)

    target_relative = normalize_relative(str(contract["target_skill"]), "target_skill")
    candidate = args.candidate.resolve()
    bundle_digest(candidate)
    target = snapshot / target_relative
    if not target.is_dir():
        raise GuardError(f"target skill does not exist at the frozen base: {target_relative}")
    shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(candidate, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    candidate_sha = bundle_digest(target)
    archive_limitations = snapshot_limitations(repo, base, snapshot)

    run(["git", "init", "-q"], cwd=snapshot)
    run(["git", "config", "user.name", "skill-enhancement-loop"], cwd=snapshot)
    run(["git", "config", "user.email", "skill-enhancement-loop@local"], cwd=snapshot)
    run(["git", "add", "-f", "-A"], cwd=snapshot)
    run(["git", "commit", "-q", "-m", "trial baseline"], cwd=snapshot)
    baseline_commit = str(run(["git", "rev-parse", "HEAD"], cwd=snapshot)).strip()
    baseline_tree = str(run(["git", "rev-parse", "HEAD^{tree}"], cwd=snapshot)).strip()
    baseline_refs = str(run(["git", "for-each-ref", "--format=%(refname):%(objectname)"], cwd=snapshot)).splitlines()

    venv = args.venv.resolve()
    if not (venv / "bin" / "python").is_file() or not os.access(venv / "bin" / "python", os.X_OK):
        raise GuardError(f"existing virtual environment is unusable: {venv}")
    roots = writable_roots([str(item) for item in case["allowed_changes"]])
    network = str(contract.get("isolation", {}).get("agent_network", "shared"))
    linked_resources = resolve_resources(case["resources"])
    handoff_path = artifact_dir / "implementer-execution-context.yaml"
    sandbox_handoff_path = artifact_dir / "sandbox-implementer-execution-context.yaml"
    guard_relative = "skills/agent/skill-enhancement-loop/scripts/trial_guard.py"
    common_handoff = {
        "mode": "skill_enhancement_loop",
        "case_mode": "implementation",
        "case_id": args.case,
        "target_skill": target_relative,
        "compute_instructions": [
            {"kind": item, "required": True, "status": "declared"}
            for item in case["resources"]["compute"]
        ],
        "task_constraints": case["task_constraints"],
        "validation_files": case["validation_files"],
        "conformance_validation": case["conformance_validation"],
        "validation_order": ["structure", "contract", "conformance", "smoke", "parity", "impact"],
        "visible_validation": case["visible_validation"],
        "snapshot_limitations": archive_limitations,
        "environment": {"PYTHONDONTWRITEBYTECODE": "1", "PYTEST_ADDOPTS": "-p no:cacheprovider"},
        "forbidden_context": ["oracle", "hidden_judge", "prior_trials", "editor_diagnosis", "session_artifacts"],
        "must_not_commit": True,
    }
    handoff = {
        **common_handoff,
        "linked_resources": linked_resources,
        "isolation": "best_effort",
        "assigned_workspace": str(snapshot),
        "artifact_write_dir": str(scratch),
        "scratch_dir": str(scratch / "scratch"),
        "python": {
            "executable": str(venv / "bin" / "python"),
            "activate": f"source {venv / 'bin' / 'activate'}",
        },
        "conformance_command": shlex.join(
            [
                str(venv / "bin" / "python"),
                str(snapshot / guard_relative),
                "check",
                "--context",
                str(handoff_path),
            ]
        ),
    }
    sandbox_handoff = {
        **common_handoff,
        "linked_resources": [
            {**item, "workspace_path": item["sandbox_path"]} for item in linked_resources
        ],
        "isolation": "executor_required",
        "assigned_workspace": "/workspace",
        "artifact_write_dir": "/runner-output",
        "scratch_dir": "/runner-output/scratch",
        "python": {"executable": "/venv/bin/python", "activate": "source /venv/bin/activate"},
        "conformance_command": shlex.join(
            [
                "/venv/bin/python",
                f"/workspace/{guard_relative}",
                "check",
                "--context",
                "/run/skill-enhancement-loop/context.json",
            ]
        ),
    }
    write_object(handoff_path, handoff)
    write_object(sandbox_handoff_path, sandbox_handoff)
    sandbox = bwrap_spec(snapshot, scratch, venv, sandbox_handoff_path, linked_resources, roots, network)
    sandbox_path = artifact_dir / "sandbox.json"
    write_object(sandbox_path, sandbox)
    eval_snapshot_path = artifact_dir / "eval.snapshot.json"
    write_object(eval_snapshot_path, contract)
    manifest = {
        "schema_version": 1,
        "mode": "skill_enhancement_loop",
        "case_id": args.case,
        "case_mode": case["case_mode"],
        "case_split": case["split"],
        "eval_revision": contract["eval_revision"],
        "judge_revision": case["judge_revision"],
        "prompt_digest": case["prompt_digest"],
        "agent_config_digest": contract["agent_config_digest"],
        "environment_digest": contract["environment_digest"],
        "judge_implementation_digest": contract["judge"]["implementation_digest"],
        "base_revision": base,
        "base_tree": base_tree,
        "candidate_skill": target_relative,
        "candidate_skill_sha256": candidate_sha,
        "snapshot": str(snapshot),
        "venv": str(venv),
        "artifact_dir": str(artifact_dir),
        "baseline_commit": baseline_commit,
        "baseline_tree": baseline_tree,
        "baseline_refs": baseline_refs,
        "snapshot_limitations": archive_limitations,
        "allowed_changes": case["allowed_changes"],
        "linked_resources": linked_resources,
        "forbidden_changes": contract.get("forbidden_changes", []),
        "sandbox_path": str(sandbox_path),
        "sandbox_sha256": sha256_file(sandbox_path),
        "implementer_context_path": str(handoff_path),
        "implementer_context_sha256": sha256_file(handoff_path),
        "sandbox_implementer_context_path": str(sandbox_handoff_path),
        "sandbox_implementer_context_sha256": sha256_file(sandbox_handoff_path),
        "eval_snapshot_sha256": sha256_file(eval_snapshot_path),
        "isolation": "best_effort",
        "runner_handoff": handoff,
    }
    write_object(artifact_dir / "manifest.json", manifest)
    print(artifact_dir / "manifest.json")


def run_conformance(context: dict[str, Any]) -> dict[str, Any]:
    """Verify canonical tests, recipe configuration, and cheap task constraints."""
    workspace = Path(str(context.get("assigned_workspace", ""))).resolve()
    if not workspace.is_dir():
        raise GuardError(f"conformance workspace is unavailable: {workspace}")
    validation_files = context.get("validation_files")
    if not isinstance(validation_files, dict):
        raise GuardError("conformance context lacks validation_files")
    canonical = validation_files.get("canonical")
    if not isinstance(canonical, list):
        raise GuardError("conformance context canonical files must be a list")
    checked_files: list[str] = []
    for mapping in canonical:
        source_relative = normalize_relative(str(mapping.get("source", "")), "canonical source")
        destination_relative = normalize_relative(str(mapping.get("destination", "")), "canonical destination")
        source = workspace / source_relative
        destination = workspace / destination_relative
        if not source.is_file():
            raise GuardError(f"canonical validation source is missing: {source_relative}")
        if not destination.is_file():
            raise GuardError(f"canonical validation destination is missing: {destination_relative}")
        if source.read_bytes() != destination.read_bytes():
            raise GuardError(f"canonical validation file was modified: {destination_relative}")
        checked_files.append(destination_relative)
    recipe_config = validation_files.get("recipe_config")
    if recipe_config is not None:
        config_relative = normalize_relative(str(recipe_config), "recipe_config")
        if not (workspace / config_relative).is_file():
            raise GuardError(f"recipe validation config is missing: {config_relative}")

    python = context.get("python", {}).get("executable")
    if not isinstance(python, str) or not python:
        raise GuardError("conformance context lacks a Python executable")
    commands = context.get("conformance_validation")
    if not isinstance(commands, list) or not commands:
        raise GuardError("conformance context lacks conformance_validation")
    environment = {**os.environ, **{str(key): str(value) for key, value in context.get("environment", {}).items()}}
    results: list[dict[str, str]] = []
    for command in commands:
        if not isinstance(command, str) or "{python}" not in command:
            raise GuardError("conformance commands must use the {python} placeholder")
        rendered = command.replace("{python}", shlex.quote(python))
        tokens = shlex.split(rendered)
        validate_conformance_command(command)
        stdout = run(tokens, cwd=workspace, environment=environment)
        assert isinstance(stdout, str)
        results.append({"command": rendered, "stdout_sha256": sha256_bytes(stdout.encode())})
    return {
        "status": "passed",
        "task_constraints": context.get("task_constraints"),
        "canonical_files": checked_files,
        "recipe_config": recipe_config,
        "commands": results,
    }


def check(args: argparse.Namespace) -> None:
    """Run the cheap implementation-conformance gate from a prepared context."""
    result = run_conformance(read_object(args.context.resolve()))
    print(json.dumps(result, sort_keys=True))


def changed_paths(snapshot: Path, baseline: str) -> list[str]:
    """Return tracked and untracked changes relative to the isolated baseline."""
    tracked = nul_paths(["git", "diff", "--name-only", "--no-renames", "-z", baseline], snapshot)
    untracked = nul_paths(["git", "ls-files", "--others", "--exclude-standard", "-z"], snapshot)
    ignored = nul_paths(["git", "ls-files", "--others", "--ignored", "--exclude-standard", "-z"], snapshot)
    return sorted(set(filter(None, tracked + untracked + ignored)))


def nul_paths(command: list[str], cwd: Path) -> list[str]:
    """Read NUL-separated Git paths without confusing embedded newlines."""
    output = run(command, cwd=cwd, binary=True)
    assert isinstance(output, bytes)
    return [item.decode("utf-8", errors="surrogateescape") for item in output.split(b"\0") if item]


def canonical_patch(snapshot: Path, baseline: str, index_path: Path) -> bytes:
    """Create a binary patch including untracked files without touching the trial index."""
    index_path.unlink(missing_ok=True)
    environment = {**os.environ, "GIT_INDEX_FILE": str(index_path)}
    try:
        run(["git", "read-tree", baseline], cwd=snapshot, environment=environment)
        run(["git", "add", "-f", "-A"], cwd=snapshot, environment=environment)
        patch = run(
            ["git", "diff", "--cached", "--binary", baseline],
            cwd=snapshot,
            binary=True,
            environment=environment,
        )
        assert isinstance(patch, bytes)
        return patch
    finally:
        index_path.unlink(missing_ok=True)


def matches_any(path: str, patterns: list[str]) -> bool:
    """Return whether a path is contained by one of the declared glob scopes."""
    for pattern in patterns:
        root = pattern.removesuffix("/**").rstrip("/")
        if path == root or path.startswith(f"{root}/") or fnmatch.fnmatchcase(path, pattern):
            return True
    return False


def validate_judge(
    contract: dict[str, Any],
    case: dict[str, Any],
    judge: dict[str, Any],
    patch_sha: str,
    evidence_root: Path,
) -> list[str]:
    """Return fail-closed judge errors for one case."""
    errors: list[str] = []
    expected_headers = {
        "case_id": case["id"],
        "eval_revision": contract["eval_revision"],
        "judge_revision": case["judge_revision"],
        "judge_implementation_digest": contract["judge"]["implementation_digest"],
        "recipe_patch_sha256": patch_sha,
    }
    for key, expected in expected_headers.items():
        if judge.get(key) != expected:
            errors.append(f"judge {key} mismatch: expected {expected!r}")
    verdict = judge.get("status")
    if verdict not in {"pass", "fail", "blocked"}:
        errors.append(f"invalid top-level judge status: {verdict!r}")
    results = judge.get("invariants")
    if not isinstance(results, list):
        return errors + ["judge invariants must be a list"]
    by_id = {item.get("id"): item for item in results if isinstance(item, dict)}
    declared = {item.get("id"): item for item in contract["invariants"] if isinstance(item, dict)}
    for invariant_id in case["covers"]:
        invariant = declared[invariant_id]
        if not invariant.get("critical", False):
            continue
        result = by_id.get(invariant_id)
        if not result:
            errors.append(f"missing critical invariant result: {invariant_id}")
            continue
        status = result.get("status")
        if status not in {"pass", "fail", "blocked", "skip", "not_run", "invalid"}:
            errors.append(f"critical invariant {invariant_id} has invalid status: {status!r}")
        if status in {"skip", "not_run", "invalid"}:
            errors.append(f"critical invariant {invariant_id} has non-evidence status: {status}")
        if verdict == "pass" and status != "pass":
            errors.append(f"top-level pass contradicts critical invariant {invariant_id}: {status}")
        if verdict == "fail" and not any(by_id.get(item, {}).get("status") == "fail" for item in case["covers"]):
            errors.append("top-level fail has no failing covered invariant")
        if verdict == "blocked" and not any(by_id.get(item, {}).get("status") == "blocked" for item in case["covers"]):
            errors.append("top-level blocked has no blocked covered invariant")
        required_proof = set(invariant.get("proof", []))
        actual_proof = set(result.get("proof", []))
        if status in {"pass", "fail"} and not required_proof <= actual_proof:
            missing_proof = sorted(required_proof - actual_proof)
            errors.append(f"critical invariant {invariant_id} is missing proof: {missing_proof}")
        evidence = result.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            errors.append(f"critical invariant {invariant_id} has no evidence")
            continue
        for item in evidence:
            if not isinstance(item, dict) or "path" not in item or "sha256" not in item:
                errors.append(f"critical invariant {invariant_id} has malformed evidence")
                continue
            try:
                relative = normalize_relative(str(item["path"]), "evidence path")
                path = (evidence_root / relative).resolve()
                if evidence_root.resolve() not in path.parents:
                    raise GuardError("evidence path escapes artifact directory")
                if not path.is_file() or sha256_file(path) != item["sha256"]:
                    errors.append(f"evidence digest mismatch: {relative}")
            except (GuardError, OSError) as exc:
                errors.append(str(exc))
    return errors


def validate_sandbox(manifest: dict[str, Any], sandbox: dict[str, Any]) -> list[str]:
    """Reject leaked or weaker mounts in the frozen sandbox allowlist."""
    snapshot = Path(str(manifest["snapshot"]))
    expected = {
        ("ro", str(snapshot), "/workspace"),
        ("ro", str(Path(str(manifest["venv"]))), "/venv"),
        (
            "ro",
            str(Path(str(manifest["sandbox_implementer_context_path"]))),
            "/run/skill-enhancement-loop/context.json",
        ),
        ("rw", str(Path(str(manifest["artifact_dir"])) / "scratch"), "/runner-output"),
    }
    for root in writable_roots([str(item) for item in manifest["allowed_changes"]]):
        expected.add(("rw", str(snapshot / root), f"/workspace/{root}"))
    for item in manifest["linked_resources"]:
        expected.add(("ro", item["source_path"], item["sandbox_path"]))
    expected.update(("ro", path, path) for path in ("/usr", "/etc") if Path(path).exists())
    actual = {
        (str(item.get("access")), str(item.get("source")), str(item.get("destination")))
        for item in sandbox.get("mounts", [])
        if isinstance(item, dict)
    }
    errors: list[str] = []
    if sandbox.get("engine") != "bubblewrap" or not sandbox.get("environment", {}).get("clear"):
        errors.append("sandbox must use Bubblewrap with a cleared environment")
    if actual != expected:
        errors.append("sandbox mount allowlist contains missing or extra paths")
    expected_spec = bwrap_spec(
        snapshot,
        Path(str(manifest["artifact_dir"])) / "scratch",
        Path(str(manifest["venv"])),
        Path(str(manifest["sandbox_implementer_context_path"])),
        manifest["linked_resources"],
        writable_roots([str(item) for item in manifest["allowed_changes"]]),
        str(sandbox.get("network")),
    )
    if sandbox.get("arguments") != expected_spec["arguments"]:
        errors.append("sandbox arguments do not match the canonical allowlist")
    return errors


def validate_git_boundary(snapshot: Path, manifest: dict[str, Any]) -> list[str]:
    """Check that the isolated Git database and candidate bundle are unchanged."""
    errors: list[str] = []
    head = str(run(["git", "rev-parse", "HEAD"], cwd=snapshot)).strip()
    if head != manifest.get("baseline_commit"):
        errors.append("trial committed or changed the isolated Git baseline")
    refs = str(run(["git", "for-each-ref", "--format=%(refname):%(objectname)"], cwd=snapshot)).splitlines()
    if refs != manifest.get("baseline_refs"):
        errors.append("isolated snapshot contains changed or additional Git refs")
    if str(run(["git", "remote"], cwd=snapshot)).strip():
        errors.append("isolated snapshot contains Git remotes")
    alternates = snapshot / ".git" / "objects" / "info" / "alternates"
    if alternates.exists() and alternates.read_text(encoding="utf-8").strip():
        errors.append("isolated snapshot contains Git object alternates")
    try:
        if bundle_digest(snapshot / str(manifest["candidate_skill"])) != manifest.get("candidate_skill_sha256"):
            errors.append("candidate skill changed during the trial")
    except (GuardError, OSError) as exc:
        errors.append(str(exc))
    try:
        validate_tree_links(snapshot, snapshot)
    except GuardError as exc:
        errors.append(str(exc))
    return errors


def capture(args: argparse.Namespace) -> None:
    """Freeze the complete recipe patch, including untracked files, before judging."""
    manifest_path = args.manifest.resolve()
    artifact_dir = manifest_path.parent
    manifest = read_object(manifest_path)
    snapshot = Path(str(manifest["snapshot"])).resolve()
    conformance = run_conformance(manifest.get("runner_handoff", {}))
    write_object(artifact_dir / "conformance.json", conformance)
    boundary_errors = validate_git_boundary(snapshot, manifest)
    if boundary_errors:
        raise GuardError("invalid trial boundary:\n- " + "\n- ".join(boundary_errors))
    paths = changed_paths(snapshot, str(manifest["baseline_commit"]))
    if not paths:
        raise GuardError("functional trial produced an empty recipe patch")
    outside = [
        path for path in paths if not matches_any(path, [str(item) for item in manifest["allowed_changes"]])
    ]
    if outside:
        raise GuardError(f"out-of-scope changes: {', '.join(outside)}")
    forbidden = [
        path for path in paths if matches_any(path, [str(item) for item in manifest["forbidden_changes"]])
    ]
    if forbidden:
        raise GuardError(f"forbidden changes: {', '.join(forbidden)}")
    patch = canonical_patch(snapshot, str(manifest["baseline_commit"]), artifact_dir / ".trial-index")
    patch_path = artifact_dir / "recipe.patch"
    patch_path.write_bytes(patch)
    result = {"changed_paths": paths, "recipe_patch_sha256": sha256_bytes(patch)}
    write_object(artifact_dir / "capture.json", result)
    print(json.dumps(result, sort_keys=True))


def verify(args: argparse.Namespace) -> None:
    """Validate isolation, scope, candidate integrity, patch digest, and judge verdict."""
    manifest_path = args.manifest.resolve()
    artifact_dir = manifest_path.parent
    manifest = read_object(manifest_path)
    eval_snapshot_path = artifact_dir / "eval.snapshot.json"
    contract = read_object(eval_snapshot_path)
    case = validate_contract(contract, str(manifest.get("case_id")))
    snapshot = Path(str(manifest["snapshot"])).resolve()
    errors: list[str] = []

    if manifest.get("mode") != "skill_enhancement_loop":
        errors.append("manifest mode mismatch")
    if message := digest_error(eval_snapshot_path, manifest.get("eval_snapshot_sha256"), "frozen eval contract"):
        errors.append(message)
    expected_bindings = {
        "case_mode": case["case_mode"],
        "eval_revision": contract["eval_revision"],
        "judge_revision": case["judge_revision"],
        "prompt_digest": case["prompt_digest"],
        "agent_config_digest": contract["agent_config_digest"],
        "environment_digest": contract["environment_digest"],
        "judge_implementation_digest": contract["judge"]["implementation_digest"],
    }
    for key, expected in expected_bindings.items():
        if manifest.get(key) != expected:
            errors.append(f"manifest {key} mismatch")

    errors.extend(validate_git_boundary(snapshot, manifest))
    sandbox_path = Path(str(manifest["sandbox_path"]))
    if message := digest_error(sandbox_path, manifest.get("sandbox_sha256"), "sandbox allowlist"):
        errors.append(message)
    handoff_path = Path(str(manifest["implementer_context_path"]))
    if message := digest_error(
        handoff_path,
        manifest.get("implementer_context_sha256"),
        "implementer execution context",
    ):
        errors.append(message)
    sandbox_handoff_path = Path(str(manifest["sandbox_implementer_context_path"]))
    if message := digest_error(
        sandbox_handoff_path,
        manifest.get("sandbox_implementer_context_sha256"),
        "sandbox implementer execution context",
    ):
        errors.append(message)
    if sandbox_path.is_file():
        errors.extend(validate_sandbox(manifest, read_object(sandbox_path)))

    paths = changed_paths(snapshot, str(manifest["baseline_commit"]))
    if not paths:
        errors.append("functional trial produced an empty recipe patch")
    allowed = [str(item) for item in manifest["allowed_changes"]]
    forbidden_patterns = [str(item) for item in manifest["forbidden_changes"]]
    outside = [path for path in paths if not matches_any(path, allowed)]
    forbidden = [path for path in paths if matches_any(path, forbidden_patterns)]
    if outside:
        errors.append(f"out-of-scope changes: {', '.join(outside)}")
    if forbidden:
        errors.append(f"forbidden changes: {', '.join(forbidden)}")

    patch = canonical_patch(snapshot, str(manifest["baseline_commit"]), artifact_dir / ".trial-index")
    patch_path = artifact_dir / "recipe.patch"
    patch_path.write_bytes(patch)
    patch_sha = sha256_bytes(patch)
    capture_path = artifact_dir / "capture.json"
    if capture_path.is_file():
        capture_result = read_object(capture_path)
        if capture_result.get("recipe_patch_sha256") != patch_sha or capture_result.get("changed_paths") != paths:
            errors.append("captured recipe patch digest or path list changed before judging")
    else:
        errors.append("capture.json is missing")
    judge_path = args.judge.resolve()
    if judge_path == snapshot or snapshot in judge_path.parents:
        errors.append("hidden judge result must be outside the runner snapshot")
    judge = read_object(judge_path)
    errors.extend(validate_judge(contract, case, judge, patch_sha, artifact_dir))
    report_path = args.runner_report.resolve()
    if not report_path.is_file() or not report_path.read_text(encoding="utf-8").strip():
        errors.append("runner report is missing or empty")
    canonical_report_path = artifact_dir / "runner-report.md"
    if report_path.is_file() and report_path != canonical_report_path:
        canonical_report_path.write_bytes(report_path.read_bytes())
    verdict = {
        "case_id": case["id"],
        "status": "invalid" if errors else judge.get("status"),
        "valid": not errors,
        "errors": errors,
        "changed_paths": paths,
        "recipe_patch_sha256": patch_sha,
        "judge_sha256": sha256_file(judge_path),
        "manifest_sha256": sha256_file(manifest_path),
        "runner_report_sha256": sha256_file(canonical_report_path) if canonical_report_path.is_file() else None,
        "isolation": "best_effort",
    }
    canonical_judge_path = artifact_dir / "judge.json"
    if judge_path != canonical_judge_path:
        canonical_judge_path.write_bytes(judge_path.read_bytes())
    write_object(artifact_dir / "verdict.json", verdict)
    if errors:
        raise GuardError("trial is invalid:\n- " + "\n- ".join(errors))
    print(artifact_dir / "verdict.json")


def parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="create an isolated candidate snapshot and handoff")
    prepare_parser.add_argument("--repo", type=Path, required=True)
    prepare_parser.add_argument("--eval", type=Path, required=True)
    prepare_parser.add_argument("--case", required=True)
    prepare_parser.add_argument("--candidate", type=Path, required=True)
    prepare_parser.add_argument("--snapshot", type=Path, required=True)
    prepare_parser.add_argument("--artifact-dir", type=Path, required=True)
    prepare_parser.add_argument("--venv", type=Path, required=True)
    prepare_parser.set_defaults(handler=prepare)

    check_parser = commands.add_parser("check", help="run canonical-file and cheap task conformance checks")
    check_parser.add_argument("--context", type=Path, required=True)
    check_parser.set_defaults(handler=check)

    capture_parser = commands.add_parser("capture", help="freeze the complete recipe patch before running the judge")
    capture_parser.add_argument("--manifest", type=Path, required=True)
    capture_parser.set_defaults(handler=capture)

    verify_parser = commands.add_parser("verify", help="validate a completed trial and its frozen judge result")
    verify_parser.add_argument("--manifest", type=Path, required=True)
    verify_parser.add_argument("--judge", type=Path, required=True)
    verify_parser.add_argument("--runner-report", type=Path, required=True)
    verify_parser.set_defaults(handler=verify)
    return root


def main() -> None:
    """Run the requested guard command."""
    args = parser().parse_args()
    try:
        args.handler(args)
    except (GuardError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
