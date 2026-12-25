"""Audited replay of Pi pass@1 decisions made by the retired mean screen."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .evolution import CandidateOutcome, CommandResult, ValidationResult


class Pass1PolicyResumeError(RuntimeError):
    """The completed attempt is not safe to reopen at the policy boundary."""


@dataclass(frozen=True)
class Pass1ReplayPlan:
    boundary: int
    through_round: int
    target_generation: int
    target_accepted_commit: str
    candidate_source_commit: str
    candidate_outcome: CandidateOutcome


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Pass1PolicyResumeError(f"invalid recovery artifact {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise Pass1PolicyResumeError(f"recovery artifact is not an object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _git(git_dir: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "--git-dir", str(git_dir), *args],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode:
        detail = (completed.stderr or completed.stdout).strip()
        raise Pass1PolicyResumeError(
            f"pass1-policy recovery git command failed: {' '.join(args)}: {detail}"
        )
    return completed.stdout.strip()


def _screening_evidence(decision: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    selection = decision.get("meta_selection")
    gate = selection.get("performance_gate") if isinstance(selection, dict) else None
    reference = gate.get("evidence_ref") if isinstance(gate, dict) else None
    if not reference:
        return {}
    path = Path(str(reference)).resolve()
    try:
        path.relative_to(run_dir)
    except ValueError as exc:
        raise Pass1PolicyResumeError("pass1 evidence is outside the attempt") from exc
    return _json(path)


def _is_retired_mean_rejection(decision: dict[str, Any], run_dir: Path) -> bool:
    if decision.get("decision_reason") != "direct_full_training_pass1_screen_rejected":
        return False
    screening = _screening_evidence(decision, run_dir).get("screening")
    if not isinstance(screening, dict):
        return False
    regressions = screening.get("pass1_regression_task_ids")
    return (
        screening.get("screen_rejected") is True
        and screening.get("strict_total_improvement") is False
        and isinstance(regressions, list)
        and len(regressions) < 3
    )


def _load_validation(record_root: Path, candidate_id: str, source_commit: str) -> ValidationResult:
    values: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(record_root.glob("validation-attempt-*/validation.json")):
        value = _json(path)
        if value.get("passed") is True and value.get("source_commit") == source_commit:
            values.append((path, value))
    if not values:
        raise Pass1PolicyResumeError("affected candidate has no matching passed source validation")
    path, value = values[-1]
    commands = tuple(
        CommandResult(
            phase=str(row.get("phase") or ""),
            name=str(row.get("name") or ""),
            argv=tuple(str(item) for item in row.get("argv") or []),
            returncode=row.get("returncode"),
            timed_out=bool(row.get("timed_out")),
            duration_seconds=float(row.get("duration_seconds") or 0.0),
            stdout_tail=str(row.get("stdout_tail") or ""),
            stderr_tail=str(row.get("stderr_tail") or ""),
        )
        for row in value.get("commands") or []
    )
    validation = ValidationResult(
        candidate_id=candidate_id,
        attempt=int(value.get("attempt") or 0),
        source_commit=source_commit,
        passed=True,
        failed_phase=None,
        commands=commands,
        changed_paths=tuple(str(item) for item in value.get("changed_paths") or []),
        patch_path=Path(str(value.get("patch_path") or "")),
        report_path=path,
        feedback_path=None,
        artifact_path=Path(str(value.get("artifact_path"))) if value.get("artifact_path") else None,
        artifact_sha256=str(value.get("artifact_sha256")) if value.get("artifact_sha256") else None,
        manifest_path=Path(str(value.get("manifest_path"))) if value.get("manifest_path") else None,
        modules=tuple(str(item) for item in value.get("modules") or []),
    )
    package = record_root.parents[1] / "worktrees" / "build" / candidate_id / f"attempt-{validation.attempt:02d}" / "packages/coding-agent/dist/cli.js"
    if not package.is_file():
        raise Pass1PolicyResumeError(f"affected candidate runtime package is missing: {package}")
    return validation


def pass1_policy_replay_plan(run_dir: Path, *, expected_steps: int) -> Pass1ReplayPlan:
    """Validate the exact candidate and clean accepted boundary without mutation."""

    run_dir = Path(run_dir).resolve()
    decisions = [
        (path, _json(path))
        for path in sorted((run_dir / "pi-source-evolution/rounds").glob("round-*/decision.json"))
    ]
    rounds = [int(value.get("round", 0)) for _path, value in decisions]
    if (
        not rounds
        or rounds != list(range(1, max(rounds) + 1))
        or max(rounds) > expected_steps
    ):
        raise Pass1PolicyResumeError(
            "pass1-policy recovery requires a contiguous decision prefix"
        )
    affected = [int(value["round"]) for _path, value in decisions if _is_retired_mean_rejection(value, run_dir)]
    if not affected:
        raise Pass1PolicyResumeError("no pass1 rejection caused solely by the retired mean screen")
    boundary = min(affected)
    candidate_id = f"round-{boundary:02d}"
    boundary_decision = dict(decisions[boundary - 1][1])
    selection = boundary_decision.get("meta_selection")
    if not isinstance(selection, dict) or selection.get("status") != "rejected":
        raise Pass1PolicyResumeError("affected boundary is not a rejected source candidate")
    source_commit = str(selection.get("source_commit") or "")
    controller = run_dir / "pi-source-evolution/controller"
    git_dir = controller / "source.git"
    record_root = controller / "records" / candidate_id
    candidate = _json(record_root / "candidate.json")
    base_commit = str(candidate.get("base_commit") or "")
    if not source_commit or candidate.get("source_commit") != source_commit:
        raise Pass1PolicyResumeError("affected candidate source commit is inconsistent")
    if _git(git_dir, "rev-parse", f"refs/rsibench/rejected/{candidate_id}") != source_commit:
        raise Pass1PolicyResumeError("affected rejected ref disagrees with the decision")

    previous = [value for _path, value in decisions[: boundary - 1] if value.get("accepted") is True]
    if previous:
        prior_selection = previous[-1].get("meta_selection") or {}
        target_generation = int(prior_selection.get("accepted_generation") or 0)
        target_commit = str(prior_selection.get("source_commit") or "")
    else:
        target_generation = 0
        target_commit = _git(git_dir, "rev-parse", "refs/rsibench/generations/gen-000")
    if not target_commit or base_commit != target_commit:
        raise Pass1PolicyResumeError("affected candidate was not built from the clean prior accepted checkpoint")
    if _git(git_dir, "rev-parse", f"refs/rsibench/generations/gen-{target_generation:03d}") != target_commit:
        raise Pass1PolicyResumeError("clean generation ref disagrees with the candidate base")

    validation = _load_validation(record_root, candidate_id, source_commit)
    candidate_worktree = controller / "worktrees/candidates" / candidate_id
    if not candidate_worktree.is_dir():
        raise Pass1PolicyResumeError(
            f"affected candidate worktree is missing: {candidate_worktree}"
        )
    return Pass1ReplayPlan(
        boundary=boundary,
        through_round=expected_steps,
        target_generation=target_generation,
        target_accepted_commit=target_commit,
        candidate_source_commit=source_commit,
        candidate_outcome=CandidateOutcome(
            candidate_id=candidate_id,
            source_commit=source_commit,
            validation=validation,
            attempts=validation.attempt,
            ready_for_performance_gate=True,
            reason="pass1_policy_gate_replay",
        ),
    )


def _move(source: Path, destination: Path) -> None:
    if source.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))


def archive_pass1_policy_tail(
    run_dir: Path,
    *,
    expected_steps: int,
    stored_code_sha256: str,
    resumed_code_sha256: str,
) -> Pass1ReplayPlan:
    """Archive the invalid dependent tail and reopen the exact boundary candidate."""

    run_dir = Path(run_dir).resolve()
    plan = pass1_policy_replay_plan(run_dir, expected_steps=expected_steps)
    controller = run_dir / "pi-source-evolution/controller"
    git_dir = controller / "source.git"
    current_state = _json(controller / "state.json")
    current_accepted = _git(git_dir, "rev-parse", "refs/rsibench/accepted")
    if current_state.get("accepted_commit") != current_accepted:
        raise Pass1PolicyResumeError("controller state disagrees with the accepted ref")
    if not (run_dir / f"agent_r{plan.boundary - 1}").is_dir():
        raise Pass1PolicyResumeError("clean prior harness snapshot is missing")
    for relative in ("meta_workspace/ledger.jsonl", "audit/ledger.full.jsonl"):
        if not (run_dir / relative).is_file():
            raise Pass1PolicyResumeError(f"missing resumable ledger: {run_dir / relative}")
    training = run_dir / "pi-source-evolution/training"
    current_training = _json(training / "current.json")
    clean_training_evidence = sorted(
        training.glob(
            f"gen-{plan.target_generation:03d}-{plan.target_accepted_commit[:12]}*.json"
        )
    )
    if not clean_training_evidence:
        raise Pass1PolicyResumeError("clean accepted generation training evidence is missing")
    clean_generation = controller / f"generations/gen-{plan.target_generation:03d}"
    if not (clean_generation / "generation.json").is_file():
        raise Pass1PolicyResumeError(
            f"clean accepted generation snapshot is missing: {clean_generation}"
        )
    audit_root = run_dir / "audit/pi-source-pass1-policy-resume"
    audit = audit_root / f"attempt-{1 + len(list(audit_root.glob('attempt-*'))):02d}"
    audit.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "prepared",
        "policy": "replay_exact_candidate_after_retired_pass1_mean_screen",
        "replay_from_round": plan.boundary,
        "replay_through_round": plan.through_round,
        "target_generation": plan.target_generation,
        "target_accepted_commit": plan.target_accepted_commit,
        "candidate_source_commit": plan.candidate_source_commit,
        "stored_code_sha256": stored_code_sha256,
        "resumed_code_sha256": resumed_code_sha256,
        "prior_controller_state": current_state,
        "prior_accepted_commit": current_accepted,
        "active_tail_removed": True,
        "recoverable_archive": True,
    }
    _write_json(audit / "resume.json", manifest)

    for relative in ("meta_workspace/ledger.jsonl", "audit/ledger.full.jsonl"):
        source = run_dir / relative
        destination = audit / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        kept = [
            line
            for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip() and int(json.loads(line).get("round", 0) or 0) < plan.boundary
        ]
        source.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")

    for round_no in range(plan.boundary, plan.through_round + 1):
        cid = f"round-{round_no:02d}"
        _move(run_dir / f"pi-source-evolution/rounds/{cid}", audit / f"active-tail/pi-source-evolution/rounds/{cid}")
        _move(run_dir / f"pi-source-evolution/archive/{cid}", audit / f"active-tail/pi-source-evolution/archive/{cid}")
        _move(run_dir / f"agent_r{round_no}", audit / f"active-tail/agent_r{round_no}")
        if round_no == plan.boundary:
            _move(controller / f"records/{cid}/performance-gate", audit / f"active-tail/pi-source-evolution/controller/records/{cid}/performance-gate")
        else:
            _move(controller / f"records/{cid}", audit / f"active-tail/pi-source-evolution/controller/records/{cid}")
            _move(controller / f"artifacts/{cid}", audit / f"active-tail/pi-source-evolution/controller/artifacts/{cid}")

    registered = _git(git_dir, "worktree", "list", "--porcelain")
    paths = [Path(line.removeprefix("worktree ")) for line in registered.splitlines() if line.startswith("worktree ")]
    for path in paths:
        remove = False
        for round_no in range(plan.boundary + 1, plan.through_round + 1):
            cid = f"round-{round_no:02d}"
            if controller / "worktrees/candidates" / cid == path or controller / "worktrees/build" / cid in path.parents:
                remove = True
                break
        for generation in range(plan.target_generation + 1, int(current_state.get("generation", 0)) + 1):
            if controller / f"worktrees/generation-build/gen-{generation:03d}" == path:
                remove = True
        if remove:
            _git(git_dir, "worktree", "remove", "--force", str(path))

    refs = {}
    for line in _git(git_dir, "show-ref").splitlines():
        commit, ref = line.split(maxsplit=1)
        refs[ref] = commit
    commands = ["start"]
    for round_no in range(plan.boundary, plan.through_round + 1):
        cid = f"round-{round_no:02d}"
        for prefix in ("refs/rsibench/candidates/", "refs/rsibench/rejected/"):
            ref = prefix + cid
            if ref in refs:
                archive_ref = f"refs/rsibench/resume-archive/{audit.name}/{ref.removeprefix('refs/rsibench/')}"
                commands.extend([f"create {archive_ref} {refs[ref]}", f"delete {ref} {refs[ref]}"])
    for generation in range(plan.target_generation + 1, int(current_state.get("generation", 0)) + 1):
        ref = f"refs/rsibench/generations/gen-{generation:03d}"
        if ref in refs:
            archive_ref = f"refs/rsibench/resume-archive/{audit.name}/generations/gen-{generation:03d}"
            commands.extend([f"create {archive_ref} {refs[ref]}", f"delete {ref} {refs[ref]}"])
    commands.extend(
        [
            f"update refs/rsibench/accepted {plan.target_accepted_commit} {current_accepted}",
            f"create refs/rsibench/candidates/round-{plan.boundary:02d} {plan.candidate_source_commit}",
            "prepare",
            "commit",
            "",
        ]
    )
    completed = subprocess.run(
        ["git", "--git-dir", str(git_dir), "update-ref", "--stdin"],
        input="\n".join(commands).encode("utf-8"),
        check=False,
        capture_output=True,
    )
    if completed.returncode:
        detail = (completed.stderr or completed.stdout).decode(
            "utf-8", errors="replace"
        ).strip()
        raise Pass1PolicyResumeError("failed to atomically reset Pi source refs: " + detail)

    for generation in range(plan.target_generation + 1, int(current_state.get("generation", 0)) + 1):
        gid = f"gen-{generation:03d}"
        _move(controller / f"records/generations/{gid}.json", audit / f"active-tail/pi-source-evolution/controller/records/generations/{gid}.json")
        _move(controller / f"records/generations/{gid}.patch", audit / f"active-tail/pi-source-evolution/controller/records/generations/{gid}.patch")
        _move(controller / f"generations/{gid}", audit / f"active-tail/pi-source-evolution/controller/generations/{gid}")
        for evidence in sorted(training.glob(f"{gid}-*.json")):
            _move(
                evidence,
                audit
                / "active-tail/pi-source-evolution/training"
                / evidence.name,
            )

    prior = [
        _json(path)
        for path in sorted((run_dir / "pi-source-evolution/rounds").glob("round-*/decision.json"))
        if _json(path).get("accepted") is True
    ]
    _write_json(
        controller / "state.json",
        {
            "schema_version": 1,
            "accepted_commit": plan.target_accepted_commit,
            "generation": plan.target_generation,
            "accepted_candidate": ((prior[-1].get("meta_selection") or {}).get("candidate_id") if prior else None),
            "policy_resume": str((audit / "resume.json").resolve()),
        },
    )
    candidate_path = controller / f"records/round-{plan.boundary:02d}/candidate.json"
    candidate = _json(candidate_path)
    candidate["status"] = "validated_for_pass1_policy_replay"
    candidate.pop("reason", None)
    _write_json(candidate_path, candidate)

    _move(run_dir / "agent_current", audit / "active-tail/agent_current")
    shutil.copytree(run_dir / f"agent_r{plan.boundary - 1}", run_dir / "agent_current")
    _write_json(audit / "active-tail/pi-source-evolution/training/current.json", current_training)
    provenance = dict(current_training.get("provenance") or {})
    provenance["accepted_generation"] = plan.target_generation
    canonical = json.dumps(provenance, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    _write_json(
        training / "current.json",
        {
            "schema_version": 1,
            "source_commit": plan.target_accepted_commit,
            "provenance_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
            "provenance": provenance,
            "evidence_ref": str(clean_training_evidence[-1].resolve()),
        },
    )

    for name in (
        "result.json", "result.search.json", "best_harness.json", "best_harness",
        "test-evaluation-artifacts.json", "test-evaluation-checkpoints",
        "final-pi-mechanism-probe.json", "case-study-audit.json",
        "agent-current-source-runtime.json",
    ):
        _move(run_dir / name, audit / f"active-tail/finalization/{name}")

    manifest["status"] = "committed"
    _write_json(audit / "resume.json", manifest)
    return plan
