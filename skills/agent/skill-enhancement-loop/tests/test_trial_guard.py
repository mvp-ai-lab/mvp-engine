from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "trial_guard.py"
SPEC = importlib.util.spec_from_file_location("trial_guard", SCRIPT)
assert SPEC and SPEC.loader
trial_guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trial_guard)


def digest(value: str) -> str:
    return f"sha256:{hashlib.sha256(value.encode()).hexdigest()}"


def contract() -> dict:
    return {
        "schema_version": 3,
        "eval_revision": "eval-1",
        "target_skill": "skills/parallel/cp",
        "base_revision": "abc123",
        "agent_config_digest": digest("agent"),
        "environment_digest": digest("environment"),
        "capability": {"statement": "context parallel", "tags": ["distributed"]},
        "allowed_changes": ["recipes/demo/**"],
        "forbidden_changes": ["mvp_engine/**", "skills/**"],
        "invariants": [
            {"id": "runtime_path", "critical": True, "applies_when": ["distributed"], "proof": ["smoke"]}
        ],
        "judge": {
            "revision": "judge-1",
            "implementation_digest": digest("judge"),
            "positive_controls": [
                {
                    "id": "known_good",
                    "status": "pass",
                    "command_digest": digest("positive-command"),
                    "log_digest": digest("positive-log"),
                }
            ],
            "negative_controls": [
                {
                    "id": "known_bad",
                    "status": "fail",
                    "command_digest": digest("negative-command"),
                    "log_digest": digest("negative-log"),
                }
            ],
            "tolerances": {"loss": "1e-5"},
        },
        "cases": [
            {
                "id": "dev",
                "split": "dev",
                "role": "main",
                "case_mode": "implementation",
                "promoted": False,
                "recipe": "recipes/demo",
                "allowed_changes": ["recipes/demo/**"],
                "tags": ["distributed"],
                "covers": ["runtime_path"],
                "prompt_digest": digest("prompt"),
                "judge_revision": "judge-1",
                "resources": {"mounts": [], "compute": []},
                "task_constraints": {"mesh": {"context": 2, "shard": 2, "tensor": 1}},
                "validation_files": {"canonical": [], "recipe_config": None},
                "conformance_validation": ["{python} -c \"raise SystemExit(0)\""],
                "visible_validation": ["pytest test_smoke.py"],
            },
            {
                "id": "heldout",
                "split": "heldout",
                "role": "secondary",
                "case_mode": "plan_probe",
                "promoted": False,
                "heldout_role": "primary",
                "consumed": False,
                "recipe": "recipes/demo",
                "allowed_changes": ["recipes/demo/**"],
                "tags": ["distributed"],
                "covers": ["runtime_path"],
                "prompt_digest": digest("heldout"),
                "judge_revision": "judge-1",
                "resources": {"mounts": [], "compute": []},
                "visible_validation": ["pytest test_smoke.py"],
            },
            {
                "id": "regression",
                "split": "regression",
                "role": "secondary",
                "case_mode": "plan_probe",
                "promoted": False,
                "recipe": "recipes/demo",
                "allowed_changes": ["recipes/demo/**"],
                "tags": ["distributed"],
                "covers": ["runtime_path"],
                "prompt_digest": digest("regression"),
                "judge_revision": "judge-1",
                "resources": {"mounts": [], "compute": []},
                "visible_validation": ["pytest test_smoke.py"],
            },
            {
                "id": "reserve",
                "split": "heldout",
                "role": "reserve",
                "case_mode": "plan_probe",
                "promoted": False,
                "heldout_role": "reserve",
                "reserve_order": 1,
                "consumed": False,
                "recipe": "recipes/demo",
                "allowed_changes": ["recipes/demo/**"],
                "tags": ["distributed"],
                "covers": ["runtime_path"],
                "prompt_digest": digest("reserve"),
                "judge_revision": "judge-1",
                "resources": {"mounts": [], "compute": []},
                "visible_validation": ["pytest test_smoke.py"],
            },
        ],
        "budget": {
            "max_judge_rounds": 2,
            "max_candidates": 3,
            "max_gpu_trials": 3,
            "infra_retries_per_command": 1,
        },
    }


def test_contract_rejects_non_recipe_write_scope() -> None:
    value = contract()
    value["allowed_changes"] = ["mvp_engine/**"]
    with pytest.raises(trial_guard.GuardError, match="only recipes"):
        trial_guard.validate_contract(value, "dev")


def test_contract_requires_one_main_implementation_case() -> None:
    value = contract()
    value["cases"][0]["case_mode"] = "plan_probe"
    with pytest.raises(trial_guard.GuardError, match="main case"):
        trial_guard.validate_contract(value, "dev")


def test_contract_requires_simple_implementation_conformance() -> None:
    value = contract()
    del value["cases"][0]["task_constraints"]
    with pytest.raises(trial_guard.GuardError, match="task_constraints"):
        trial_guard.validate_contract(value, "dev")


def test_contract_keeps_canonical_tests_and_recipe_config_separate() -> None:
    value = contract()
    value["cases"][0]["validation_files"] = {
        "canonical": [
            {
                "source": "skills/parallel/cp/tests/check.py",
                "destination": "recipes/demo/tests/skills/cp/check.py",
            }
        ],
        "recipe_config": "recipes/demo/tests/skills/cp/check.py",
    }
    with pytest.raises(trial_guard.GuardError, match="cannot replace a canonical file"):
        trial_guard.validate_contract(value, "dev")


def test_contract_limits_judge_calibration_to_two_rounds() -> None:
    value = contract()
    value["budget"]["max_judge_rounds"] = 3
    with pytest.raises(trial_guard.GuardError, match="one or two"):
        trial_guard.validate_contract(value, "dev")


def test_contract_rejects_expensive_conformance_command() -> None:
    value = contract()
    value["cases"][0]["conformance_validation"] = ["{python} -m torch.distributed.run train.py"]
    with pytest.raises(trial_guard.GuardError, match="must not launch"):
        trial_guard.validate_contract(value, "dev")


def test_contract_requires_implementation_coverage_for_critical_invariants() -> None:
    value = contract()
    value["capability"]["tags"].append("secondary")
    value["invariants"].append(
        {"id": "secondary_only", "critical": True, "applies_when": ["secondary"], "proof": ["contract"]}
    )
    for case in value["cases"][1:]:
        case["tags"].append("secondary")
        case["covers"].append("secondary_only")
    value["cases"].append(
        {
            **value["cases"][2],
            "id": "secondary_dev",
            "split": "dev",
            "tags": ["secondary"],
            "covers": ["secondary_only"],
            "prompt_digest": digest("secondary-dev"),
        }
    )
    with pytest.raises(trial_guard.GuardError, match="lack implementation coverage"):
        trial_guard.validate_contract(value, "dev")


def test_prepare_rejects_plan_probe_before_writing(tmp_path: Path) -> None:
    value = contract()
    eval_path = tmp_path / "eval.yaml"
    eval_path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(trial_guard.GuardError, match="plan probe"):
        trial_guard.prepare(
            argparse.Namespace(
                repo=tmp_path,
                eval=eval_path,
                case="regression",
                candidate=tmp_path / "candidate",
                snapshot=tmp_path / "snapshot",
                artifact_dir=tmp_path / "artifacts",
                venv=tmp_path / ".venv",
            )
        )


@pytest.mark.parametrize("path", ["skills/parallel/cp/SKILL.md", "mvp_engine/kit/cp.py", "recipes/other/engine.py"])
def test_scope_rejects_skill_core_and_other_recipe(path: str) -> None:
    assert not trial_guard.matches_any(path, ["recipes/demo/**"])


@pytest.mark.parametrize("status", ["fail", "blocked", "skip", "not_run", "invalid"])
def test_judge_never_accepts_non_pass_critical_status(tmp_path: Path, status: str) -> None:
    value = contract()
    case = trial_guard.validate_contract(value, "dev")
    log = tmp_path / "logs" / "smoke.log"
    log.parent.mkdir()
    log.write_text("observed\n", encoding="utf-8")
    judge = {
        "case_id": "dev",
        "eval_revision": "eval-1",
        "judge_revision": "judge-1",
        "judge_implementation_digest": digest("judge"),
        "recipe_patch_sha256": "sha256:patch",
        "status": "pass",
        "invariants": [
            {
                "id": "runtime_path",
                "status": status,
                "proof": ["smoke"],
                "evidence": [{"path": "logs/smoke.log", "sha256": trial_guard.sha256_file(log)}],
            }
        ],
    }
    errors = trial_guard.validate_judge(value, case, judge, "sha256:patch", tmp_path)
    assert any("contradicts" in error or "non-evidence" in error for error in errors)


def test_judge_rejects_revision_and_evidence_digest_mismatch(tmp_path: Path) -> None:
    value = contract()
    case = trial_guard.validate_contract(value, "dev")
    log = tmp_path / "logs" / "smoke.log"
    log.parent.mkdir()
    log.write_text("observed\n", encoding="utf-8")
    judge = {
        "case_id": "dev",
        "eval_revision": "eval-old",
        "judge_revision": "judge-old",
        "judge_implementation_digest": digest("judge"),
        "recipe_patch_sha256": "sha256:old",
        "status": "pass",
        "invariants": [
            {
                "id": "runtime_path",
                "status": "pass",
                "proof": ["smoke"],
                "evidence": [{"path": "logs/smoke.log", "sha256": "sha256:wrong"}],
            }
        ],
    }
    errors = trial_guard.validate_judge(value, case, judge, "sha256:patch", tmp_path)
    assert any("eval_revision mismatch" in error for error in errors)
    assert any("judge_revision mismatch" in error for error in errors)
    assert any("patch_sha256 mismatch" in error for error in errors)
    assert any("evidence digest mismatch" in error for error in errors)


def test_judge_accepts_bound_pass_evidence(tmp_path: Path) -> None:
    value = contract()
    case = trial_guard.validate_contract(value, "dev")
    log = tmp_path / "logs" / "smoke.log"
    log.parent.mkdir()
    log.write_text("observed\n", encoding="utf-8")
    judge = {
        "case_id": "dev",
        "eval_revision": "eval-1",
        "judge_revision": "judge-1",
        "judge_implementation_digest": digest("judge"),
        "recipe_patch_sha256": "sha256:patch",
        "status": "pass",
        "invariants": [
            {
                "id": "runtime_path",
                "status": "pass",
                "proof": ["smoke"],
                "evidence": [{"path": "logs/smoke.log", "sha256": trial_guard.sha256_file(log)}],
            }
        ],
    }
    assert not trial_guard.validate_judge(value, case, judge, "sha256:patch", tmp_path)


def test_bundle_digest_detects_skill_change(tmp_path: Path) -> None:
    skill = tmp_path / "skill"
    skill.mkdir()
    file = skill / "SKILL.md"
    file.write_text("first\n", encoding="utf-8")
    before = trial_guard.bundle_digest(skill)
    file.write_text("second\n", encoding="utf-8")
    assert trial_guard.bundle_digest(skill) != before


def test_bundle_digest_rejects_symlink(tmp_path: Path) -> None:
    skill = tmp_path / "skill"
    skill.mkdir()
    (skill / "SKILL.md").symlink_to(tmp_path / "outside")
    with pytest.raises(trial_guard.GuardError, match="symlinks"):
        trial_guard.bundle_digest(skill)


def test_canonical_patch_includes_untracked_binary_file(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    (repo / "tracked.txt").write_text("base\n", encoding="utf-8")
    (repo / ".gitignore").write_text("*.bin\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, check=True)
    baseline = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    (repo / "new.bin").write_bytes(b"\x00\x01new")
    patch = trial_guard.canonical_patch(repo, baseline, tmp_path / "index")
    assert b"new.bin" in patch
    assert b"GIT binary patch" in patch


def test_git_boundary_rejects_remote_alternates_refs_and_skill_writes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    skill = repo / "skills" / "parallel" / "cp"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("candidate\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, check=True)
    baseline = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    refs = subprocess.run(
        ["git", "for-each-ref", "--format=%(refname):%(objectname)"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    manifest = {
        "baseline_commit": baseline,
        "baseline_refs": refs,
        "candidate_skill": "skills/parallel/cp",
        "candidate_skill_sha256": trial_guard.bundle_digest(skill),
    }
    assert not trial_guard.validate_git_boundary(repo, manifest)

    subprocess.run(["git", "remote", "add", "origin", "https://example.invalid/repo"], cwd=repo, check=True)
    assert any("remotes" in error for error in trial_guard.validate_git_boundary(repo, manifest))
    subprocess.run(["git", "remote", "remove", "origin"], cwd=repo, check=True)

    alternate = tmp_path / "alternate.git"
    subprocess.run(["git", "init", "--bare", "-q", str(alternate)], check=True)
    alternates = repo / ".git" / "objects" / "info" / "alternates"
    alternates.write_text(str(alternate / "objects") + "\n", encoding="utf-8")
    assert any("alternates" in error for error in trial_guard.validate_git_boundary(repo, manifest))
    alternates.unlink()

    subprocess.run(["git", "tag", "oracle"], cwd=repo, check=True)
    assert any("refs" in error for error in trial_guard.validate_git_boundary(repo, manifest))
    subprocess.run(["git", "tag", "-d", "oracle"], cwd=repo, check=True, capture_output=True)

    (skill / "SKILL.md").write_text("tampered\n", encoding="utf-8")
    assert any("candidate skill" in error for error in trial_guard.validate_git_boundary(repo, manifest))


def test_sandbox_mount_allowlist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = tmp_path / "snapshot"
    (snapshot / "recipes" / "demo").mkdir(parents=True)
    venv = tmp_path / "main" / ".venv"
    scratch = tmp_path / "artifacts" / "scratch"
    handoff = tmp_path / "artifacts" / "implementer-execution-context.yaml"
    venv.mkdir(parents=True)
    scratch.mkdir(parents=True)
    handoff.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(trial_guard, "bwrap_version", lambda: "bwrap 1.0")
    spec = trial_guard.bwrap_spec(snapshot, scratch, venv, handoff, [], ["recipes/demo"], "shared")
    destinations = {mount["destination"] for mount in spec["mounts"]}
    assert {
        "/workspace",
        "/workspace/recipes/demo",
        "/venv",
        "/run/skill-enhancement-loop/context.json",
        "/runner-output",
    } <= destinations
    assert str(tmp_path / "main") not in {mount["source"] for mount in spec["mounts"]}
    assert "--clearenv" in spec["arguments"]
    assert "--share-net" in spec["arguments"]
    manifest = {
        "snapshot": str(snapshot),
        "venv": str(venv),
        "artifact_dir": str(tmp_path / "artifacts"),
        "sandbox_implementer_context_path": str(handoff),
        "allowed_changes": ["recipes/demo/**"],
        "linked_resources": [],
    }
    assert not trial_guard.validate_sandbox(manifest, spec)
    spec["mounts"].append({"access": "ro", "source": str(tmp_path / "main"), "destination": "/main"})
    assert trial_guard.validate_sandbox(manifest, spec)


def test_json_template_is_parseable() -> None:
    template = Path(__file__).parents[1] / "assets" / "eval.yaml"
    value = json.loads(template.read_text(encoding="utf-8"))
    assert value["schema_version"] == 3
    assert {case["split"] for case in value["cases"]} == {"dev", "regression", "heldout"}
    assert [case["id"] for case in value["cases"] if case["role"] == "main"] == ["<dev_case>"]
    assert {case["case_mode"] for case in value["cases"]} == {"implementation", "plan_probe"}
    main = next(case for case in value["cases"] if case["role"] == "main")
    assert set(main["validation_files"]) == {"canonical", "recipe_config"}
    assert main["conformance_validation"]
    assert value["budget"] == {
        "max_judge_rounds": 2,
        "max_candidates": 3,
        "max_gpu_trials": 3,
        "infra_retries_per_command": 1,
    }


def test_skill_references_every_predefined_loop_agent() -> None:
    repo = Path(__file__).parents[4]
    skill_text = (Path(__file__).parents[1] / "SKILL.md").read_text(encoding="utf-8")
    agents = sorted((repo / ".codex" / "agents").glob("skill-enhancement-loop-*.toml"))
    assert len(agents) == 6
    for path in agents:
        value = tomllib.loads(path.read_text(encoding="utf-8"))
        assert value["name"] == path.stem
        assert path.as_posix().removeprefix(f"{repo.as_posix()}/") in skill_text


def test_conformance_checks_canonical_files_config_and_commands(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    source = workspace / "skills" / "parallel" / "cp" / "tests" / "check.py"
    destination = workspace / "recipes" / "demo" / "tests" / "skills" / "cp" / "check.py"
    config = destination.with_name("recipe_config.py")
    source.parent.mkdir(parents=True)
    destination.parent.mkdir(parents=True)
    source.write_text("ASSERTION = True\n", encoding="utf-8")
    destination.write_bytes(source.read_bytes())
    config.write_text("ATTENTION_CLASS_NAMES = ('DemoAttention',)\n", encoding="utf-8")
    context = {
        "assigned_workspace": str(workspace),
        "task_constraints": {"mesh": {"context": 2, "shard": 2}},
        "validation_files": {
            "canonical": [
                {
                    "source": "skills/parallel/cp/tests/check.py",
                    "destination": "recipes/demo/tests/skills/cp/check.py",
                }
            ],
            "recipe_config": "recipes/demo/tests/skills/cp/recipe_config.py",
        },
        "conformance_validation": ["{python} -c \"raise SystemExit(0)\""],
        "environment": {"PYTHONDONTWRITEBYTECODE": "1"},
        "python": {"executable": sys.executable},
    }
    result = trial_guard.run_conformance(context)
    assert result["status"] == "passed"
    assert result["canonical_files"] == ["recipes/demo/tests/skills/cp/check.py"]

    destination.write_text("ASSERTION = False\n", encoding="utf-8")
    with pytest.raises(trial_guard.GuardError, match="canonical validation file was modified"):
        trial_guard.run_conformance(context)


def test_prepare_capture_verify_happy_path(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    recipe = repo / "recipes" / "demo"
    target_skill = repo / "skills" / "parallel" / "cp"
    recipe.mkdir(parents=True)
    target_skill.mkdir(parents=True)
    (recipe / "engine.py").write_text("ENABLED = False\n", encoding="utf-8")
    (target_skill / "SKILL.md").write_text("draft\n", encoding="utf-8")
    (repo / ".gitignore").write_text("*.bin\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repo, check=True)
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()

    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "SKILL.md").write_text("improved\n", encoding="utf-8")
    (candidate / "__pycache__").mkdir()
    (candidate / "__pycache__" / "stale.pyc").write_bytes(b"unbound bytecode")
    data_resource = tmp_path / "dataset.bin"
    data_resource.write_bytes(b"frozen data")
    venv = tmp_path / "main-venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(Path(sys.executable).resolve())
    value = contract()
    value["cases"][0]["resources"] = {
        "mounts": [
            {
                "id": "dataset",
                "source": str(data_resource),
                "access": "read_only",
                "digest": trial_guard.resource_digest(data_resource),
            }
        ],
        "compute": ["slurm"],
    }
    eval_path = tmp_path / "eval.yaml"
    value["base_revision"] = "missing-base"
    eval_path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(trial_guard.GuardError, match="rev-parse"):
        trial_guard.prepare(
            argparse.Namespace(
                repo=repo,
                eval=eval_path,
                case="dev",
                candidate=candidate,
                snapshot=tmp_path / "wrong-snapshot",
                artifact_dir=tmp_path / "wrong-artifacts",
                venv=venv,
            )
        )
    value["base_revision"] = base
    eval_path.write_text(json.dumps(value), encoding="utf-8")
    snapshot = tmp_path / "snapshot"
    artifacts = tmp_path / "artifacts"
    trial_guard.prepare(
        argparse.Namespace(
            repo=repo,
            eval=eval_path,
            case="dev",
            candidate=candidate,
            snapshot=snapshot,
            artifact_dir=artifacts,
            venv=venv,
        )
    )
    handoff = json.loads((artifacts / "implementer-execution-context.yaml").read_text(encoding="utf-8"))
    assert handoff["mode"] == "skill_enhancement_loop"
    assert handoff["case_mode"] == "implementation"
    assert handoff["assigned_workspace"] == str(snapshot)
    assert handoff["artifact_write_dir"] == str(artifacts / "scratch")
    assert handoff["python"]["executable"] == str(venv / "bin" / "python")
    assert handoff["linked_resources"][0]["source_path"] == str(data_resource)
    assert handoff["compute_instructions"][0]["kind"] == "slurm"
    assert handoff["task_constraints"] == {"mesh": {"context": 2, "shard": 2, "tensor": 1}}
    assert "trial_guard.py check" in handoff["conformance_command"]
    assert not (snapshot / "skills" / "parallel" / "cp" / "__pycache__").exists()
    sandbox = json.loads((artifacts / "sandbox.json").read_text(encoding="utf-8"))
    assert any(mount["destination"] == "/resources/dataset" for mount in sandbox["mounts"])

    (snapshot / "recipes" / "demo" / "engine.py").write_text("ENABLED = True\n", encoding="utf-8")
    (snapshot / "recipes" / "demo" / "new.bin").write_bytes(b"\x00feature")
    manifest_path = artifacts / "manifest.json"
    trial_guard.capture(argparse.Namespace(manifest=manifest_path))
    capture = json.loads((artifacts / "capture.json").read_text(encoding="utf-8"))
    conformance = json.loads((artifacts / "conformance.json").read_text(encoding="utf-8"))
    assert conformance["status"] == "passed"
    log = artifacts / "logs" / "smoke.log"
    log.parent.mkdir()
    log.write_text("runtime path observed\n", encoding="utf-8")
    judge = {
        "case_id": "dev",
        "eval_revision": "eval-1",
        "judge_revision": "judge-1",
        "judge_implementation_digest": digest("judge"),
        "recipe_patch_sha256": capture["recipe_patch_sha256"],
        "status": "pass",
        "invariants": [
            {
                "id": "runtime_path",
                "status": "pass",
                "proof": ["smoke"],
                "evidence": [{"path": "logs/smoke.log", "sha256": trial_guard.sha256_file(log)}],
            }
        ],
    }
    judge_path = tmp_path / "judge.json"
    judge_path.write_text(json.dumps(judge), encoding="utf-8")
    runner_report = tmp_path / "runner-report.md"
    runner_report.write_text("implemented and validated the runtime path\n", encoding="utf-8")
    trial_guard.verify(
        argparse.Namespace(
            manifest=manifest_path,
            judge=judge_path,
            runner_report=runner_report,
        )
    )
    verdict = json.loads((artifacts / "verdict.json").read_text(encoding="utf-8"))
    assert verdict["status"] == "pass"
    assert b"new.bin" in (artifacts / "recipe.patch").read_bytes()
