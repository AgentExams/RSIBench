"""Immutable, train-only evidence archive for Pi source evolution."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Mapping

from ..artifacts import copy_trial_trajectory
from ..types import Evaluation


def _safe(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")
    return cleaned or "item"


def _copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def archive_candidate_source(
    candidate_worktree: Path | str,
    destination: Path | str,
    *,
    patch_source: Path | str | None = None,
) -> dict[str, Any]:
    """Freeze the exact candidate source without dependencies or build output."""

    source = Path(candidate_worktree).resolve()
    root = Path(destination).resolve()
    snapshot = root / "snapshot"
    if snapshot.exists():
        shutil.rmtree(snapshot)
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        source,
        snapshot,
        symlinks=True,
        ignore=shutil.ignore_patterns(".git", "node_modules", "dist", ".cache"),
    )
    patch = Path(patch_source).resolve() if patch_source is not None else None
    archived_patch = root / "source.patch"
    if patch is not None and patch.is_file():
        _copy_file(patch, archived_patch)
    return {
        "snapshot_root": str(snapshot),
        "source_patch": str(archived_patch) if archived_patch.is_file() else None,
        "excluded": [".git", "node_modules", "dist", ".cache"],
    }


def archive_evaluation_rollouts(
    evaluation: Evaluation | None, destination: Path | str
) -> list[dict[str, Any]]:
    """Copy normalized candidate rollout traces and score metadata into archive."""

    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    archived: list[dict[str, Any]] = []
    if evaluation is None:
        return archived
    for cell in evaluation.cells:
        trial = Path(cell.artifact_ref).resolve() if cell.artifact_ref else None
        cell_root = root / _safe(cell.task_id) / f"repeat_{cell.repeat_index:02d}"
        cell_root.mkdir(parents=True, exist_ok=True)
        trajectory = None
        if trial is not None and trial.is_dir():
            trajectory = copy_trial_trajectory(trial, cell_root / "trajectory.jsonl")
        score = cell_root / "score.json"
        score.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "task_id": cell.task_id,
                    "repeat_index": cell.repeat_index,
                    "reward": cell.reward,
                    "error": cell.error,
                    "source_artifact_ref": str(trial) if trial is not None else None,
                    "trajectory": str(trajectory.resolve()) if trajectory else None,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        archived.append(
            {
                "task_id": cell.task_id,
                "repeat_index": cell.repeat_index,
                "reward": cell.reward,
                "error": cell.error,
                "score_path": str(score.resolve()),
                "trajectory_path": (
                    str(trajectory.resolve()) if trajectory is not None else None
                ),
            }
        )
    return archived


def write_round_archive_index(
    archive_root: Path | str,
    *,
    round_no: int,
    baseline_paths: Mapping[str, Any],
) -> Path:
    root = Path(archive_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / "archive-index.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "round": round_no,
                "evidence_scope": "training_only",
                "test_evidence_archived_or_mounted": False,
                "layout": {
                    "baseline": "baseline/",
                    "candidate_attempts": "candidates/<candidate_id>/attempt-XX/",
                    "candidate_source": "candidates/<candidate_id>/attempt-XX/source/",
                    "candidate_target_validation": "candidates/<candidate_id>/attempt-XX/target-validation/",
                    "post_review": "candidates/<candidate_id>/attempt-XX/post-review/",
                },
                "baseline_paths": dict(baseline_paths),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def archive_protocol_records(
    controller_record_root: Path | str,
    attempt_root: Path | str,
    *,
    meta_attempt: int,
) -> dict[str, str]:
    """Freeze controller-owned submission and validation records for an attempt."""

    records = Path(controller_record_root).resolve()
    destination = Path(attempt_root).resolve() / "submission"
    destination.mkdir(parents=True, exist_ok=True)
    sources = {
        "meta_agent_response": records / f"meta-attempt-{meta_attempt:02d}" / "response.json",
        "meta_agent_request": records / f"meta-attempt-{meta_attempt:02d}" / "request.json",
        "counterfactual_findings": records / f"meta-attempt-{meta_attempt:02d}" / "counterfactual-findings.json",
        "declared_manifest": records / "meta-agent-manifest.json",
        "resolved_manifest": records / "change-manifest.json",
        "module_resolution": records / "module-resolution.json",
        "source_validation": records / f"validation-attempt-{meta_attempt:02d}" / "validation.json",
    }
    result: dict[str, str] = {}
    for label, source in sources.items():
        if not source.is_file():
            continue
        target = destination / source.name
        if target.exists():
            target = destination / f"{label}-{source.name}"
        _copy_file(source, target)
        result[label] = str(target.resolve())
    return result


def write_reflection_files(
    destination: Path | str,
    *,
    request: Mapping[str, Any],
    response: Mapping[str, Any],
) -> tuple[Path, Path]:
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    request_path = root / "request.json"
    response_path = root / "reflection.json"
    request_path.write_text(
        json.dumps(dict(request), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    response_path.write_text(
        json.dumps(dict(response), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown = root / "reflection.md"
    markdown.write_text(
        "# Meta-agent post-validation self-review\n\n"
        f"- decision: `{response.get('decision')}`\n"
        f"- source loading/trigger: `{response.get('implementation_judgment')}`\n"
        f"- predicted rollout behavior: `{response.get('behavior_judgment')}`\n"
        f"- score attribution: `{response.get('score_judgment')}`\n"
        f"- failure disposition: `{response.get('failure_disposition')}`\n\n"
        "## Runtime trigger evidence\n\n"
        f"```json\n{json.dumps(response.get('runtime_trigger_evidence') or [], ensure_ascii=False, indent=2)}\n```\n\n"
        f"## Rationale\n\n{response.get('rationale', '')}\n\n"
        f"## Next direction\n\n{response.get('next_direction', '')}\n",
        encoding="utf-8",
    )
    return response_path, markdown
