"""Evaluate only net-changed Pi source-module keep-one variants."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from ..config import RunConfig
from ..ablation_evaluation import (
    _json_safe,
    load_evaluation_checkpoint,
    write_evaluation_checkpoint,
)
from ..evaluator import evaluate_harness
from ..providers.base import TaskRecord
from ..tasks import Task
from .evolution import PiSourceEvolution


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


def evaluate_pi_source_ablation(
    controller: PiSourceEvolution,
    *,
    baseline_harness_dir: Path | str,
    test_tasks: Sequence[Task | TaskRecord],
    cfg: RunConfig,
    output_path: Path | str,
) -> dict[str, Any]:
    """Build/evaluate changed keep-one modules and skip unchanged modules."""
    if controller.module_registry is None:
        raise RuntimeError("Pi source ablation requires controller.module_registry")

    ablation_repeats = cfg.test_rollouts_per_task
    core_module_ids = tuple(
        module.module_id
        for module in controller.module_registry.modules
        if module.module_id.startswith("PI_SRC_")
    )
    variants = controller.run_ablation_variants(module_ids=core_module_ids)
    rows: list[dict[str, Any]] = []
    additional_tokens = 0
    additional_usd = 0.0
    invalid_reasons: list[str] = []
    evaluated_closures: dict[tuple[str, ...], tuple[str, Any]] = {}
    for variant in variants:
        if variant.action == "skip_unchanged_module":
            rows.append(
                {
                    "module": variant.module,
                    "action": variant.action,
                    "net_changed": False,
                    "passed": True,
                    "evaluation_source": "skipped_unchanged_module",
                    "source_commit": variant.source_commit,
                    "runtime_package_root": None,
                    "omitted_change_ids": [],
                    "replayed_change_ids": [],
                    "retained_change_ids": [],
                    "retained_modules": [],
                    "independently_identifiable": True,
                    "value": None,
                    "mean_reward": None,
                    "total_tokens": 0,
                    "total_usd": 0.0,
                }
            )
            continue
        elif variant.passed and variant.worktree is not None:
            runtime_package = variant.worktree / "packages/coding-agent"
            if not (runtime_package / "dist/cli.js").is_file():
                raise RuntimeError(
                    f"source ablation runtime is missing: {runtime_package}"
                )
            closure_key = variant.retained_modules or (variant.module,)
            reused_from_module: str | None = None
            cached = evaluated_closures.get(closure_key)
            if cached is not None:
                reused_from_module, evaluation = cached
                evaluation_source = "reused_dependency_closure"
            else:
                variant_cfg = copy.copy(cfg)
                variant_cfg.pi_package_root = str(runtime_package.resolve())
                variant_cfg.pi_source_runtime_override = True
                variant_cfg.pi_source_runtime_package = True
                variant_cfg.pi_source_commit = str(variant.source_commit or "")
                # Ablations belong to the final accepted generation but carry a
                # distinct replay commit.  Keep both fields explicit so remote
                # sandbox provenance cannot inherit the controller's stale A0
                # dynamic attribute.
                variant_cfg.pi_source_generation = controller.generation()
                identity = {
                    "module": variant.module,
                    "retained_modules": list(closure_key),
                    "baseline_source_commit": controller.current_module_state()[
                        "baseline_source_commit"
                    ],
                    "full_source_commit": controller.accepted_commit(),
                    "generation": controller.generation(),
                    "task_ids": [task.task_id for task in test_tasks],
                    "repeats": ablation_repeats,
                    "model": cfg.model,
                    "model_id": str(cfg.model_id),
                    "backend": cfg.harbor_environment_type,
                    "select": cfg.select,
                    "condition": cfg.condition,
                    "task_token_budget": cfg.task_token_budget,
                    "lambda": cfg.lam,
                    "rho": cfg.rho,
                    "prices": _json_safe(cfg.prices),
                }
                checkpoint = (
                    Path(output_path).parent
                    / "checkpoints"
                    / f"{variant.module}.json"
                )
                evaluation = load_evaluation_checkpoint(
                    checkpoint,
                    identity=identity,
                )
                if evaluation is None:
                    evaluation = evaluate_harness(
                        Path(baseline_harness_dir),
                        list(test_tasks),
                        variant_cfg,
                        repeats=ablation_repeats,
                    )
                    write_evaluation_checkpoint(
                        checkpoint,
                        identity=identity,
                        evaluation=evaluation,
                    )
                    evaluation_source = "fresh_source_module_ablation"
                else:
                    evaluation_source = "resumed_checkpoint"
                evaluated_closures[closure_key] = (variant.module, evaluation)
                additional_tokens += evaluation.total_tokens
                additional_usd += evaluation.total_usd
                contaminated = evaluation.infra_contaminated_tasks()
                if contaminated:
                    invalid_reasons.append(
                        f"{variant.module}: infrastructure-contaminated tasks "
                        + ", ".join(contaminated)
                    )
        else:
            invalid_reasons.append(
                f"{variant.module}: source replay/build/smoke failed"
            )
            rows.append(
                {
                    "module": variant.module,
                    "action": variant.action,
                    "net_changed": True,
                    "passed": False,
                    "evaluation_source": "not_evaluated_build_failed",
                    "source_commit": variant.source_commit,
                    "runtime_package_root": None,
                    "omitted_change_ids": list(variant.omitted_change_ids),
                    "replayed_change_ids": list(variant.replayed_change_ids),
                    "retained_change_ids": list(variant.retained_change_ids),
                    "retained_modules": list(
                        variant.retained_modules or (variant.module,)
                    ),
                    "independently_identifiable": (
                        variant.independently_identifiable
                    ),
                    "value": None,
                    "mean_reward": None,
                    "total_tokens": 0,
                    "total_usd": 0.0,
                }
            )
            continue
        rows.append(
            {
                "module": variant.module,
                "action": variant.action,
                "net_changed": variant.action != "skip_unchanged_module",
                "passed": variant.passed,
                "evaluation_source": evaluation_source,
                "source_commit": variant.source_commit,
                "runtime_package_root": str(runtime_package.resolve()),
                "omitted_change_ids": list(variant.omitted_change_ids),
                "replayed_change_ids": list(variant.replayed_change_ids),
                "retained_change_ids": list(variant.retained_change_ids),
                "retained_modules": list(
                    variant.retained_modules or (variant.module,)
                ),
                "independently_identifiable": variant.independently_identifiable,
                "reused_from_module": reused_from_module,
                "value": evaluation.value,
                "mean_reward": evaluation.mean_reward,
                "total_tokens": evaluation.total_tokens,
                "total_usd": evaluation.total_usd,
                "scores": [
                    _portable_record(score, Path(output_path).parent)
                    for score in evaluation.scores
                ],
                "cells": [
                    _portable_record(cell, Path(output_path).parent)
                    for cell in evaluation.cells
                ],
            }
        )
    report = {
        "schema_version": 3,
        "ablation_method": "keep_one_changed_module",
        "dependency_policy": "accepted_change_atomic_closure",
        "score_reporting": "absolute_only",
        "repeats": ablation_repeats,
        "checkpoint_policy": "reuse_clean_items_rerun_missing_or_contaminated",
        "resumed_modules": [
            row["module"]
            for row in rows
            if row.get("evaluation_source") == "resumed_checkpoint"
        ],
        "definition": (
            "A0 source with one net-changed PI_SRC_* target copied from A*. "
            "When an accepted change atomically spans physical modules, its "
            "transitive dependency closure is retained and reported as a "
            "coalition; such modules are not claimed to be independently "
            "identifiable. Every other editable module remains A0, and "
            "unchanged modules are skipped without a rollout."
        ),
        "baseline_source_commit": controller.current_module_state()[
            "baseline_source_commit"
        ],
        "full_source_commit": controller.accepted_commit(),
        "changed_modules": [row["module"] for row in rows if row["net_changed"]],
        "skipped_unchanged_modules": [
            row["module"] for row in rows if not row["net_changed"]
        ],
        # Retained as an empty compatibility field for older result readers.
        "reused_full_modules": [],
        "non_independently_identifiable_modules": [
            row["module"]
            for row in rows
            if row["net_changed"] and not row["independently_identifiable"]
        ],
        "variants": rows,
        "additional_task_agent_tokens": additional_tokens,
        "additional_task_agent_usd": additional_usd,
        "invalid": bool(invalid_reasons),
        "invalid_reason": "; ".join(invalid_reasons),
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return report
