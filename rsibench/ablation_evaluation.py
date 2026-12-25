"""Resume-safe evaluation helpers for changed-module variants."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from .config import RunConfig
from .evaluator import (
    evaluate_harness,
    infrastructure_attempt_summary,
    reaggregate_evaluation,
)
from .types import Evaluation, EvaluationCell, InfrastructureAttempt, TaskScore


def _json_safe(value: Any) -> Any:
    """Convert dataclass payloads containing Paths into portable JSON values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _portable_record(value: Any, artifact_root: Path) -> dict[str, Any]:
    payload = asdict(value)
    reference = payload.get("artifact_ref")
    if reference:
        path = Path(reference)
        if path.is_absolute():
            try:
                payload["artifact_ref"] = path.relative_to(artifact_root).as_posix()
            except ValueError:
                payload["artifact_ref"] = str(path)
    return _json_safe(payload)


def _checkpoint_identity(
    *,
    variant: dict[str, Any],
    task_ids: list[str],
    repeats: int,
    cfg: RunConfig,
) -> dict[str, Any]:
    """Return the scientific identity of one ablation rollout cell."""

    return {
        "variant_id": str(variant["id"]),
        "harness_sha256": str(variant["harness_sha256"]),
        "task_ids": task_ids,
        "repeats": int(repeats),
        "model": cfg.model,
        "model_id": str(cfg.model_id),
        "agent": cfg.agent,
        "bench": cfg.bench,
        "backend": cfg.harbor_environment_type,
        "select": cfg.select,
        "condition": cfg.condition,
        "task_token_budget": cfg.task_token_budget,
        "lambda": float(cfg.lam),
        "rho": float(cfg.rho),
        "prices": _json_safe(cfg.prices),
    }


def _evaluation_to_json(evaluation: Evaluation) -> dict[str, Any]:
    return _json_safe(asdict(evaluation))


def _evaluation_from_json(payload: dict[str, Any]) -> Evaluation:
    value = dict(payload)
    value["scores"] = [TaskScore(**row) for row in value.get("scores", [])]
    value["cells"] = [EvaluationCell(**row) for row in value.get("cells", [])]
    value["infra_attempts"] = [
        InfrastructureAttempt(**row) for row in value.get("infra_attempts", [])
    ]
    return Evaluation(**value)


def load_evaluation_checkpoint(
    path: Path,
    *,
    identity: dict[str, Any],
) -> Evaluation | None:
    """Load one completed, clean ablation item or require a fresh rollout."""

    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1:
            return None
        if payload.get("identity") != identity:
            return None
        evaluation = _evaluation_from_json(payload["evaluation"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    # Infrastructure-contaminated items are deliberately not reusable.  A
    # finalization resume reruns only these items while retaining every clean
    # sibling checkpoint.
    if evaluation.infra_contaminated_tasks():
        return None
    return evaluation


def write_evaluation_checkpoint(
    path: Path,
    *,
    identity: dict[str, Any],
    evaluation: Evaluation,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "completed",
                "identity": identity,
                "evaluation": _evaluation_to_json(evaluation),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def evaluate_ablation_variants(
    variant_dir: Path | str,
    tasks: Iterable[Any],
    cfg: RunConfig,
    *,
    repeats: int = 1,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate changed-module variants and report absolute scores only."""
    root = Path(variant_dir).resolve()
    destination = (
        Path(output_path).resolve()
        if output_path
        else root / "evaluation.json"
    )
    artifact_root = destination.parent
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    task_list = list(tasks)
    task_ids = [task.task_id for task in task_list]
    checkpoint_root = artifact_root / "checkpoints"
    evaluations = []
    for variant in manifest["variants"]:
        harness = Path(variant["path"])
        if not harness.is_absolute():
            harness = root / harness
        identity = _checkpoint_identity(
            variant=variant,
            task_ids=task_ids,
            repeats=repeats,
            cfg=cfg,
        )
        checkpoint = checkpoint_root / f"{variant['id']}.json"
        evaluation = load_evaluation_checkpoint(checkpoint, identity=identity)
        if evaluation is None:
            evaluation = evaluate_harness(harness, task_list, cfg, repeats=repeats)
            write_evaluation_checkpoint(
                checkpoint,
                identity=identity,
                evaluation=evaluation,
            )
            source = "evaluated"
        else:
            source = "resumed_checkpoint"
        evaluations.append((variant, evaluation, source))

    invalid_task_ids = sorted(
        {
            task_id
            for _variant, evaluation, _source in evaluations
            for task_id in evaluation.invalid_tasks()
        }
    )
    if invalid_task_ids:
        excluded = set(invalid_task_ids)
        evaluations = [
            (
                variant,
                reaggregate_evaluation(
                    evaluation, cfg, excluded_task_ids=excluded
                ),
                source,
            )
            for variant, evaluation, source in evaluations
        ]

    rows: list[dict[str, Any]] = []
    evaluation_order: list[str] = []
    for variant, evaluation, source in evaluations:
        evaluation_order.append(variant["id"])
        rows.append(
            {
                "id": variant["id"],
                "label": variant["label"],
                "target_module": variant["target_module"],
                "target_module_changed": variant["target_module_changed"],
                "harness_sha256": variant["harness_sha256"],
                "evaluation_source": source,
                "value": evaluation.value,
                "mean_reward": evaluation.mean_reward,
                "total_tokens": evaluation.total_tokens,
                "total_usd": evaluation.total_usd,
                "actual_usd": evaluation.actual_usd,
                "actual_usd_status": evaluation.actual_usd_status,
                "scored_task_count": evaluation.scored_task_count,
                "total_task_count": evaluation.total_task_count,
                "excluded_invalid_task_count": evaluation.excluded_invalid_task_count,
                "excluded_invalid_task_ids": evaluation.invalid_tasks(),
                "infra_contaminated_tasks": evaluation.infra_contaminated_tasks(),
                **infrastructure_attempt_summary(evaluation),
                "scores": [
                    _portable_record(score, artifact_root)
                    for score in evaluation.scores
                ],
                "cells": [
                    _portable_record(cell, artifact_root)
                    for cell in evaluation.cells
                ],
            }
        )
    evaluated_rows = [
        row
        for row in rows
        if row["evaluation_source"] in {"evaluated", "resumed_checkpoint"}
    ]
    additional_actual_values = [
        row["actual_usd"] for row in evaluated_rows if row["actual_usd"] is not None
    ]
    actual_complete = len(additional_actual_values) == len(evaluated_rows)
    contaminated = sorted(
        {
            task_id
            for row in rows
            for task_id in row["infra_contaminated_tasks"]
        }
    )
    report = {
        "schema_version": 3,
        "ablation_method": "keep_one_changed_module",
        "score_reporting": "absolute_only",
        "definition": manifest["definition"],
        "baseline_harness_sha256": manifest["baseline_harness_sha256"],
        "full_harness_sha256": manifest["full_harness_sha256"],
        "changed_modules": list(manifest["changed_modules"]),
        "skipped_unchanged_modules": list(
            manifest.get("skipped_unchanged_modules", [])
        ),
        "task_ids": task_ids,
        "repeats": repeats,
        "checkpoint_policy": "reuse_clean_items_rerun_missing_or_contaminated",
        "resumed_variant_ids": [
            variant["id"]
            for variant, _evaluation, source in evaluations
            if source == "resumed_checkpoint"
        ],
        "shared_invalid_task_ids": invalid_task_ids,
        "evaluation_order": evaluation_order,
        "additional_task_agent_tokens": sum(
            int(row["total_tokens"]) for row in evaluated_rows
        ),
        "additional_task_agent_usd": sum(
            float(row["total_usd"]) for row in evaluated_rows
        ),
        "additional_actual_usd": (
            sum(float(value) for value in additional_actual_values)
            if actual_complete
            else None
        ),
        "additional_actual_usd_status": (
            "reported" if actual_complete else "missing_price"
        ),
        "infra_contaminated_task_ids": contaminated,
        "invalid": bool(contaminated),
        "invalid_reason": (
            "module ablation has infrastructure-contaminated task(s): "
            + ", ".join(contaminated)
            if contaminated
            else ""
        ),
        "variants": rows,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    csv_path = destination.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        fields = (
            "id",
            "label",
            "target_module",
            "target_module_changed",
            "evaluation_source",
            "value",
            "mean_reward",
            "total_tokens",
            "total_usd",
            "actual_usd",
            "actual_usd_status",
            "scored_task_count",
            "total_task_count",
            "excluded_invalid_task_count",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)
    return report
