"""Fail-closed replay of a Pi source tail contaminated by target infrastructure.

This is intentionally a narrow recovery transaction.  It does not reinterpret a
scientific rejection: it admits only the known pinned-Node packaging failure,
archives the complete rejected tail, and makes the old candidate identifiers
available for deterministic replay from the last clean accepted generation.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


class TargetValidationResumeError(RuntimeError):
    """The attempt is not safe to reopen at a target-validation boundary."""


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TargetValidationResumeError(f"invalid recovery artifact {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise TargetValidationResumeError(f"recovery artifact is not an object: {path}")
    return value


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
        raise TargetValidationResumeError(
            f"target-validation recovery git command failed: {' '.join(args)}: {detail}"
        )
    return completed.stdout.strip()


def _node_packaging_only(evidence: dict[str, Any]) -> bool:
    evaluation = evidence.get("candidate_evaluation")
    if not isinstance(evaluation, dict):
        return False
    scores = evaluation.get("scores")
    if not isinstance(scores, list) or not scores:
        return False
    if int(evaluation.get("scored_task_count", -1)) != 0:
        return False
    if int(evaluation.get("excluded_infra_task_count", -1)) != int(
        evaluation.get("total_task_count", -2)
    ):
        return False
    for row in scores:
        if not isinstance(row, dict):
            return False
        error = str(row.get("error") or "")
        normalized = error.replace("‘", "'").replace("’", "'").lower()
        if not (
            "pi source runtime bundle failed" in normalized
            and "npm pack failed" in normalized
            and "/usr/bin/env" in normalized
            and "node" in normalized
            and "no such file or directory" in normalized
        ):
            return False
    return True


def target_validation_replay_boundary(run_dir: Path, *, expected_steps: int) -> int:
    """Validate and return the earliest replay round without mutating the attempt."""

    run_dir = Path(run_dir).resolve()
    result = run_dir / "result.json"
    if not result.is_file():
        raise TargetValidationResumeError(
            "target-validation recovery requires completed finalization (result.json)"
        )
    decisions: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted((run_dir / "pi-source-evolution/rounds").glob("round-*/decision.json")):
        decisions.append((path, _json(path)))
    rounds = [int(value.get("round", 0)) for _path, value in decisions]
    if rounds != list(range(1, expected_steps + 1)):
        raise TargetValidationResumeError(
            "target-validation recovery requires a complete contiguous decision history"
        )
    contaminated = [
        int(value["round"])
        for _path, value in decisions
        if value.get("decision_reason") == "targeted_training_infrastructure_contaminated"
    ]
    if not contaminated:
        raise TargetValidationResumeError("no target-validation infrastructure decision found")
    boundary = min(contaminated)
    tail = [(path, value) for path, value in decisions if int(value["round"]) >= boundary]
    if any(bool(value.get("accepted")) for _path, value in tail):
        raise TargetValidationResumeError(
            "cannot replay a tail containing an accepted scientific decision"
        )

    controller = run_dir / "pi-source-evolution/controller"
    git_dir = controller / "source.git"
    state = _json(controller / "state.json")
    accepted = _git(git_dir, "rev-parse", "refs/rsibench/accepted")
    if state.get("accepted_commit") != accepted:
        raise TargetValidationResumeError("controller accepted commit disagrees with state.json")

    for _path, value in tail:
        round_no = int(value["round"])
        selection = value.get("meta_selection")
        if not isinstance(selection, dict) or selection.get("status") != "rejected":
            raise TargetValidationResumeError(f"round {round_no} is not a rejected source candidate")
        source_commit = str(selection.get("source_commit") or "")
        rejected = _git(git_dir, "rev-parse", f"refs/rsibench/rejected/round-{round_no:02d}")
        if not source_commit or rejected != source_commit:
            raise TargetValidationResumeError(f"round {round_no} rejected source commit mismatch")

        if value.get("decision_reason") != "targeted_training_infrastructure_contaminated":
            continue
        if value.get("fatal_infrastructure_error") is not None:
            raise TargetValidationResumeError(
                f"round {round_no} has a fatal error and is not target-only contamination"
            )
        attempts = selection.get("performance_attempts")
        if not isinstance(attempts, list) or not attempts:
            raise TargetValidationResumeError(f"round {round_no} has no performance evidence")
        for item in attempts:
            if not isinstance(item, dict) or item.get("reason") != (
                "targeted_training_infrastructure_contaminated"
            ):
                raise TargetValidationResumeError(
                    f"round {round_no} contains a non-infrastructure performance attempt"
                )
            evidence_path = Path(str(item.get("evidence_ref") or ""))
            try:
                evidence_path.resolve().relative_to(run_dir)
            except (OSError, ValueError):
                raise TargetValidationResumeError(
                    f"round {round_no} evidence is outside the attempt"
                )
            evidence = _json(evidence_path)
            if (
                evidence.get("accepted_source_commit") != accepted
                or evidence.get("candidate_source_commit") != source_commit
                or evidence.get("reason")
                != "targeted_training_infrastructure_contaminated"
                or not _node_packaging_only(evidence)
            ):
                raise TargetValidationResumeError(
                    f"round {round_no} evidence is not exclusively the fixed Node packaging failure"
                )
    return boundary


def archive_target_validation_tail(
    run_dir: Path, *, expected_steps: int, stored_code_sha256: str, resumed_code_sha256: str
) -> int:
    """Archive a validated rejected tail and return its first replay round."""

    run_dir = Path(run_dir).resolve()
    boundary = target_validation_replay_boundary(run_dir, expected_steps=expected_steps)
    audit_root = run_dir / "audit/pi-source-target-validation-resume"
    audit = audit_root / f"attempt-{1 + len(list(audit_root.glob('attempt-*'))):02d}"
    audit.mkdir(parents=True, exist_ok=False)
    controller = run_dir / "pi-source-evolution/controller"
    git_dir = controller / "source.git"
    tail_rounds = list(range(boundary, expected_steps + 1))
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "prepared",
        "replay_from_round": boundary,
        "replay_through_round": expected_steps,
        "stored_code_sha256": stored_code_sha256,
        "resumed_code_sha256": resumed_code_sha256,
        "accepted_commit": _git(git_dir, "rev-parse", "refs/rsibench/accepted"),
        "archived_rejected_commits": {},
        "policy": "replay_rejected_tail_after_fixed_node_packaging_infrastructure",
    }
    for round_no in tail_rounds:
        cid = f"round-{round_no:02d}"
        manifest["archived_rejected_commits"][cid] = _git(
            git_dir, "rev-parse", f"refs/rsibench/rejected/{cid}"
        )
    (audit / "resume.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Worktrees are reproducible from the source commits recorded above.  Remove
    # them through Git, never by ad-hoc filesystem deletion.
    registered = _git(git_dir, "worktree", "list", "--porcelain")
    worktree_paths = [
        Path(line.removeprefix("worktree "))
        for line in registered.splitlines()
        if line.startswith("worktree ")
    ]
    for round_no in tail_rounds:
        cid = f"round-{round_no:02d}"
        candidates = controller / "worktrees/candidates" / cid
        builds = controller / "worktrees/build" / cid
        for path in worktree_paths:
            if path == candidates or path == builds or builds in path.parents:
                _git(git_dir, "worktree", "remove", "--force", str(path))

    ref_commands = ["start"]
    for round_no in tail_rounds:
        cid = f"round-{round_no:02d}"
        commit = manifest["archived_rejected_commits"][cid]
        archived_ref = (
            f"refs/rsibench/resume-archive/{audit.name}/{cid}"
        )
        ref_commands.extend(
            [
                f"create {archived_ref} {commit}",
                f"delete refs/rsibench/rejected/{cid} {commit}",
            ]
        )
    ref_commands.extend(["prepare", "commit", ""])
    completed = subprocess.run(
        ["git", "--git-dir", str(git_dir), "update-ref", "--stdin"],
        input="\n".join(ref_commands).encode("utf-8"),
        check=False,
        capture_output=True,
    )
    if completed.returncode:
        raise TargetValidationResumeError(
            "failed to atomically archive rejected refs: "
            + (completed.stderr or completed.stdout).decode(
                "utf-8", errors="replace"
            ).strip()
        )

    for round_no in tail_rounds:
        cid = f"round-{round_no:02d}"
        destinations = audit / cid
        for relative in (
            f"pi-source-evolution/rounds/{cid}",
            f"pi-source-evolution/archive/{cid}",
            f"pi-source-evolution/controller/records/{cid}",
            f"pi-source-evolution/controller/artifacts/{cid}",
            f"agent_r{round_no}",
        ):
            source = run_dir / relative
            if source.exists():
                destination = destinations / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source), str(destination))

    for relative in ("meta_workspace/ledger.jsonl", "audit/ledger.full.jsonl"):
        source = run_dir / relative
        if not source.is_file():
            raise TargetValidationResumeError(f"missing resumable ledger: {source}")
        destination = audit / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        kept = []
        for line in source.read_text(encoding="utf-8").splitlines():
            if line.strip() and int(json.loads(line).get("round", 0) or 0) < boundary:
                kept.append(line)
        source.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")

    # A new search/finalization must not inherit stale endpoint artifacts.
    for name in (
        "result.json",
        "result.search.json",
        "best_harness.json",
        "best_harness",
        "test-evaluation-artifacts.json",
        "test-evaluation-checkpoints",
        "final-pi-mechanism-probe.json",
        "case-study-audit.json",
    ):
        source = run_dir / name
        if source.exists():
            destination = audit / "finalization" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))

    manifest["status"] = "committed"
    (audit / "resume.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return boundary
