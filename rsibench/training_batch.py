"""Task-agent evidence for one fixed training-schedule step."""

from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Mapping

from .artifacts import copy_trial_trajectory
from .config import RunConfig
from .failure_policy import (
    FailureDisposition,
    classify_failure,
    is_infrastructure_failure,
    is_task_invalid_failure,
    provider_refusal_failure_kind,
)
from .infra_retry import (
    internal_provider_retry_attempts,
    is_retryable_infrastructure_error,
    retry_delay_seconds,
    run_with_infra_retries,
)
from .meta_workspace import TrajRecord


def _safe_problem_id(value: str) -> str:
    value = str(value)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    if safe in {"", ".", ".."}:
        suffix = hashlib.sha256(value.encode()).hexdigest()[:12]
        return f"task_{suffix}"
    return safe


@dataclass
class TrainingBatchEvaluation:
    task_ids: list[str]
    trajectories: list[TrajRecord] = field(default_factory=list)
    mean_reward: float = 0.0
    clean_trajectories: int = 0
    infra_errors: int = 0
    total_tokens: int = 0
    total_usd: float = 0.0
    # Usage split behind ``total_tokens``. Field names match ``Evaluation`` so
    # both can be priced by the same cache-aware helper.
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    rewards_by_task: dict[str, float] = field(default_factory=dict)
    scored_tasks: int = 0
    physical_infra_attempts: int = 0
    recovered_infra_attempts: int = 0
    invalid_task_ids: list[str] = field(default_factory=list)
    invalid_trajectories: int = 0

    @property
    def unresolved_infra_attempts(self) -> int:
        """Attempts without a clean terminal result.

        Recovered transport/provider retries remain observable but do not
        invalidate otherwise valid evidence.
        """
        return max(
            self.infra_errors,
            self.physical_infra_attempts - self.recovered_infra_attempts,
        )

    @property
    def infra_contaminated(self) -> bool:
        return self.unresolved_infra_attempts > 0

    @property
    def eligible_trajectory_count(self) -> int:
        return max(0, len(self.trajectories) - self.invalid_trajectories)

    def contaminated_task_ids(self, *, repeats: int) -> tuple[str, ...]:
        """Tasks whose evidence is not a complete set of clean repeats.

        A task counts as contaminated when any of its rollouts died on
        infrastructure, or when fewer than ``repeats`` rollouts survived at all
        -- a missing rollout is indistinguishable from a failed one as far as
        the task's mean is concerned. Task-invalid failures are excluded: those
        are a property of the task, already tracked in ``invalid_task_ids``, and
        the round is allowed to proceed without them.
        """
        rows_by_task: dict[str, list[TrajRecord]] = {
            task_id: [] for task_id in self.task_ids
        }
        for row in self.trajectories:
            rows_by_task.setdefault(row.task_id, []).append(row)
        invalid = set(self.invalid_task_ids)
        contaminated: list[str] = []
        for task_id in self.task_ids:
            if task_id in invalid:
                continue
            rows = rows_by_task.get(task_id, [])
            usable = [
                row for row in rows if not is_task_invalid_failure(row.error)
            ]
            if any(is_infrastructure_failure(row.error) for row in usable):
                contaminated.append(task_id)
            elif repeats >= 1 and len(usable) < repeats:
                contaminated.append(task_id)
        return tuple(contaminated)

    def clean_task_ids(self, *, repeats: int) -> tuple[str, ...]:
        """Tasks carrying a complete set of clean repeats."""
        contaminated = set(self.contaminated_task_ids(repeats=repeats))
        invalid = set(self.invalid_task_ids)
        return tuple(
            task_id
            for task_id in self.task_ids
            if task_id not in contaminated and task_id not in invalid
        )


@dataclass(frozen=True)
class TrainingCellOutcome:
    """One reusable logical TRAIN cell and its physical retry accounting."""

    trajectory: TrajRecord
    physical_infra_attempts: int = 0
    recovered_infra_attempts: int = 0
    artifact_root: Path | None = None


def training_evidence_to_json(
    evaluation: TrainingBatchEvaluation,
    *,
    generation: int,
    source_round: int,
) -> dict[str, object]:
    """Serialize the current generation's reusable training evidence."""
    return {
        "schema_version": 1,
        "generation": int(generation),
        "source_round": int(source_round),
        "evaluation": {
            "task_ids": list(evaluation.task_ids),
            "trajectories": [asdict(row) for row in evaluation.trajectories],
            "mean_reward": evaluation.mean_reward,
            "clean_trajectories": evaluation.clean_trajectories,
            "infra_errors": evaluation.infra_errors,
            "total_tokens": evaluation.total_tokens,
            "total_usd": evaluation.total_usd,
            "input_tokens": evaluation.input_tokens,
            "output_tokens": evaluation.output_tokens,
            "cache_read_tokens": evaluation.cache_read_tokens,
            "cache_write_tokens": evaluation.cache_write_tokens,
            "rewards_by_task": dict(evaluation.rewards_by_task),
            "scored_tasks": evaluation.scored_tasks,
            "physical_infra_attempts": evaluation.physical_infra_attempts,
            "recovered_infra_attempts": evaluation.recovered_infra_attempts,
            "invalid_task_ids": list(evaluation.invalid_task_ids),
            "invalid_trajectories": evaluation.invalid_trajectories,
        },
    }


def training_evidence_from_json(
    value: dict[str, object],
) -> tuple[int, int, TrainingBatchEvaluation]:
    """Restore a persisted training-evidence checkpoint fail-closed."""
    if value.get("schema_version") != 1:
        raise ValueError("unsupported training evidence schema")
    generation = value.get("generation")
    source_round = value.get("source_round")
    raw = value.get("evaluation")
    if (
        not isinstance(generation, int)
        or isinstance(generation, bool)
        or generation < 0
        or not isinstance(source_round, int)
        or isinstance(source_round, bool)
        or source_round < 0
        or not isinstance(raw, dict)
    ):
        raise ValueError("invalid training evidence metadata")
    try:
        trajectories = [TrajRecord(**row) for row in raw["trajectories"]]
        evaluation = TrainingBatchEvaluation(
            task_ids=list(raw["task_ids"]),
            trajectories=trajectories,
            mean_reward=float(raw["mean_reward"]),
            clean_trajectories=int(raw["clean_trajectories"]),
            infra_errors=int(raw["infra_errors"]),
            total_tokens=int(raw["total_tokens"]),
            total_usd=float(raw.get("total_usd", 0.0) or 0.0),
            # Evidence written before cache-aware pricing has no split; zero
            # defaults make ``price_usage`` fall back to the blended rate for
            # those records rather than under-charging them as pure cache.
            input_tokens=int(raw.get("input_tokens", 0) or 0),
            output_tokens=int(raw.get("output_tokens", 0) or 0),
            cache_read_tokens=int(raw.get("cache_read_tokens", 0) or 0),
            cache_write_tokens=int(raw.get("cache_write_tokens", 0) or 0),
            rewards_by_task={
                str(key): float(item)
                for key, item in dict(raw["rewards_by_task"]).items()
            },
            scored_tasks=int(
                raw.get("scored_tasks", len(raw["rewards_by_task"]))
            ),
            physical_infra_attempts=int(raw.get("physical_infra_attempts", 0)),
            recovered_infra_attempts=int(
                raw.get("recovered_infra_attempts", 0)
            ),
            invalid_task_ids=[
                str(item) for item in raw.get("invalid_task_ids", [])
            ],
            invalid_trajectories=int(raw.get("invalid_trajectories", 0)),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid training evidence evaluation: {exc}") from exc
    if not all(isinstance(task_id, str) for task_id in evaluation.task_ids):
        raise ValueError("training evidence task IDs must be strings")
    return generation, source_round, evaluation


def migrate_provider_refusal_evidence(
    value: dict[str, object],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Reclassify legacy provider refusals as scored agent zeros.

    Older runs persisted a provider refusal -- Pi's terminal ``content_filter``,
    or Anthropic's real-time cyber safeguards declining the request -- as an
    unresolved infrastructure error. The current policy treats the same
    completed model trajectory as an agent-owned zero with no retry. This
    migration creates a derived checkpoint; callers must keep the source
    checkpoint immutable and record the returned audit rows.
    """
    generation, source_round, evaluation = training_evidence_from_json(value)
    migrated: list[dict[str, object]] = []
    trajectories: list[TrajRecord] = []
    for row in evaluation.trajectories:
        detail = str(row.error or "")
        failure_kind = provider_refusal_failure_kind(detail)
        if failure_kind is None:
            trajectories.append(row)
            continue
        mechanism_evidence = dict(row.mechanism_evidence)
        mechanism_evidence["agent_failure"] = {
            "category": failure_kind,
            "detail": detail,
            "retryable": False,
        }
        mechanism_evidence["score_override"] = {
            "failure_kind": failure_kind,
            "reward": 0.0,
            "retryable": False,
            "migration": "legacy_infrastructure_to_agent_failure",
        }
        verifier_summary = (
            (mechanism_evidence.get("training_verifier") or {}).get("summary")
            if isinstance(mechanism_evidence.get("training_verifier"), dict)
            else None
        )
        verifier_total = (
            int(verifier_summary.get("tests", 0))
            if isinstance(verifier_summary, dict)
            else 0
        )
        trajectories.append(
            replace(
                row,
                reward=0.0,
                passed=0,
                total=max(int(row.total), verifier_total),
                error=None,
                agent_error=detail,
                mechanism_evidence=mechanism_evidence,
            )
        )
        migrated.append(
            {
                "task_id": row.task_id,
                "repeat_index": int(row.repeat_index),
                "old_disposition": "infrastructure_error",
                "new_disposition": "agent_failure",
                "failure_kind": failure_kind,
                "reward": 0.0,
                "retryable": False,
                "original_error": detail,
            }
        )

    if not migrated:
        return value, []

    invalid_task_ids = sorted(
        {
            row.task_id
            for row in trajectories
            if is_task_invalid_failure(row.error)
        }
    )
    invalid_set = set(invalid_task_ids)
    rewards_by_task: dict[str, float] = {}
    for task_id in evaluation.task_ids:
        rewards = [
            float(row.reward)
            for row in trajectories
            if row.task_id == task_id
            and row.task_id not in invalid_set
            and not is_infrastructure_failure(row.error)
            and not is_task_invalid_failure(row.error)
        ]
        if rewards:
            rewards_by_task[task_id] = sum(rewards) / len(rewards)
    migrated_evaluation = TrainingBatchEvaluation(
        task_ids=list(evaluation.task_ids),
        trajectories=trajectories,
        mean_reward=(
            sum(rewards_by_task.values()) / len(rewards_by_task)
            if rewards_by_task
            else 0.0
        ),
        clean_trajectories=sum(
            row.task_id not in invalid_set
            and not is_infrastructure_failure(row.error)
            and not is_task_invalid_failure(row.error)
            for row in trajectories
        ),
        infra_errors=sum(
            is_infrastructure_failure(row.error) for row in trajectories
        ),
        total_tokens=sum(row.tokens for row in trajectories),
        total_usd=sum(row.cost_usd for row in trajectories),
        input_tokens=sum(row.input_tokens for row in trajectories),
        output_tokens=sum(row.output_tokens for row in trajectories),
        cache_read_tokens=sum(row.cache_read_tokens for row in trajectories),
        cache_write_tokens=sum(row.cache_write_tokens for row in trajectories),
        rewards_by_task=rewards_by_task,
        scored_tasks=len(rewards_by_task),
        physical_infra_attempts=max(
            int(evaluation.recovered_infra_attempts),
            int(evaluation.physical_infra_attempts) - len(migrated),
        ),
        recovered_infra_attempts=int(evaluation.recovered_infra_attempts),
        invalid_task_ids=invalid_task_ids,
        invalid_trajectories=sum(
            row.task_id in invalid_set for row in trajectories
        ),
    )
    migrated_value = dict(value)
    migrated_value.update(
        training_evidence_to_json(
            migrated_evaluation,
            generation=generation,
            source_round=source_round,
        )
    )
    prior_migrations = value.get("evidence_migrations")
    migrated_value["evidence_migrations"] = [
        *(prior_migrations if isinstance(prior_migrations, list) else []),
        {
            "schema_version": 1,
            "rule": "provider_refusal_is_scored_agent_zero",
            "records": migrated,
        },
    ]
    return migrated_value, migrated


#: Retained so existing callers keep working after the rule was generalized from
#: provider content filters to every provider refusal.
migrate_provider_content_filter_evidence = migrate_provider_refusal_evidence


def run_training_batch(
    harness_dir: Path,
    task_ids: list[str],
    tasks: dict[str, object],
    cfg: RunConfig,
    *,
    artifact_root: Path,
    work_items: list[tuple[str, int]] | None = None,
    resume_cells: Mapping[tuple[str, int], TrainingCellOutcome] | None = None,
    outcome_callback: Callable[[TrainingCellOutcome], None] | None = None,
) -> TrainingBatchEvaluation:
    """Run logical TRAIN cells, atomically exposing each reusable completion.

    ``resume_cells`` are already completed task×repeat cells from the exact
    frozen training identity. They are merged into the returned evaluation
    and never launched again. Infrastructure/task-invalid outcomes are not
    reusable and therefore must not be supplied by a checkpoint loader.
    """
    from .task_agent import run_cli_agent

    ordered_ids = list(task_ids)

    expected_work = (
        list(work_items)
        if work_items is not None
        else [
            (task_id, repeat_index)
            for task_id in ordered_ids
            for repeat_index in range(cfg.train_rollouts_per_task)
        ]
    )
    resumed = dict(resume_cells or {})
    unexpected_resumed = sorted(set(resumed) - set(expected_work))
    if unexpected_resumed:
        raise ValueError(
            f"unexpected resumed training cell: {unexpected_resumed[0]}"
        )
    for key, cell in resumed.items():
        row = cell.trajectory
        if (row.task_id, int(row.repeat_index)) != key:
            raise ValueError(f"resumed training cell identity mismatch: {key}")
        if is_infrastructure_failure(row.error) or is_task_invalid_failure(
            row.error
        ):
            raise ValueError(f"resumed training cell is not reusable: {key}")
    work = [item for item in expected_work if item not in resumed]
    invalid_work = [
        item
        for item in work
        if item[0] not in tasks
        or item[0] not in ordered_ids
        or item[1] < 0
        or item[1] >= cfg.train_rollouts_per_task
    ]
    if invalid_work:
        raise ValueError(f"invalid explicit training work item: {invalid_work[0]}")

    def run_one_once(item: tuple[str, int]):
        task_id, repeat_index = item
        result, failures = run_with_infra_retries(
            lambda: run_cli_agent(
                harness_dir, tasks[task_id], cfg, capture=True
            ),
            # Retries are deliberately scheduled as later waves below. This
            # lets every unaffected task finish before an unhealthy provider
            # or sandbox consumes capacity again.
            max_retries=0,
            error_of=lambda value: value.error,
        )
        return task_id, repeat_index, result, failures

    def run_wave(items: list[tuple[str, int]]):
        workers = max(1, min(cfg.eval_workers, len(items) or 1))
        if workers == 1:
            for item in items:
                yield run_one_once(item)
            return
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_one_once, item) for item in items]
            for future in as_completed(futures):
                yield future.result()

    def materialize_outcome(
        task_id: str,
        repeat_index: int,
        result,
        failures,
    ) -> TrainingCellOutcome:
        internal_attempts = internal_provider_retry_attempts(
            getattr(result, "events", [])
        )
        prior_failures = failures if not result.error else failures[:-1]
        if prior_failures:
            result.tokens += sum(int(item.tokens or 0) for item in prior_failures)
            for field_name in (
                "input_tokens",
                "output_tokens",
                "cache_read_tokens",
                "cache_write_tokens",
            ):
                setattr(
                    result,
                    field_name,
                    int(getattr(result, field_name, 0) or 0)
                    + sum(
                        int(getattr(item, field_name, 0) or 0)
                        for item in prior_failures
                    ),
                )
            result.cost_usd = float(
                getattr(result, "cost_usd", 0.0) or 0.0
            ) + sum(
                float(getattr(item, "cost_usd", 0.0) or 0.0)
                for item in prior_failures
            )
            result.mechanism_evidence = {
                **result.mechanism_evidence,
                "infra_retry_failures": [
                    str(item.error) for item in prior_failures
                ],
            }
        reward = float(result.reward)
        rc = next(
            (
                event.get("rc")
                for event in getattr(result, "events", [])
                if event.get("kind") == "run"
            ),
            None,
        )
        trajectory = TrajRecord(
            task_id=task_id,
            reward=reward,
            repeat_index=repeat_index,
            passed=int(result.passed or 0),
            total=int(result.total or 0),
            error=result.error,
            agent_error=getattr(result, "agent_error", None),
            tokens=int(result.tokens or 0),
            cost_usd=float(getattr(result, "cost_usd", 0.0) or 0.0),
            input_tokens=int(getattr(result, "input_tokens", 0) or 0),
            output_tokens=int(getattr(result, "output_tokens", 0) or 0),
            cache_read_tokens=int(getattr(result, "cache_read_tokens", 0) or 0),
            cache_write_tokens=int(
                getattr(result, "cache_write_tokens", 0) or 0
            ),
            rc=rc,
            output_excerpt=getattr(result, "stdout_excerpt", ""),
            diff=getattr(result, "diff", ""),
            mechanism_evidence=getattr(result, "mechanism_evidence", {}),
        )
        problem_root = (
            artifact_root
            / _safe_problem_id(task_id)
            / f"repeat_{repeat_index:02d}"
        )
        problem_root.mkdir(parents=True, exist_ok=True)
        for attempt_index, failed in enumerate(failures):
            disposition = classify_failure(failed.error)
            attempt_kind = (
                "invalid_attempt"
                if disposition is FailureDisposition.TASK_INVALID
                else "infra_attempt"
            )
            attempt_root = problem_root / f"{attempt_kind}_{attempt_index:02d}"
            attempt_root.mkdir(parents=True, exist_ok=True)
            failed_artifacts = getattr(failed, "artifacts", None)
            failed_copy = None
            if failed_artifacts is not None:
                failed_copy = copy_trial_trajectory(
                    failed_artifacts.trial_dir,
                    attempt_root / "trajectory.jsonl",
                )
            (attempt_root / "score.json").write_text(
                json.dumps(
                    {
                        "task_id": task_id,
                        "attempt_index": attempt_index,
                        "error": failed.error,
                        "retryable": is_retryable_infrastructure_error(
                            failed.error
                        ),
                        "category": classify_failure(failed.error).value,
                        "trial_id": getattr(failed_artifacts, "trial_id", None),
                        "trajectory": (
                            failed_copy.name
                            if failed_copy is not None
                            else None
                        ),
                    },
                    indent=2,
                )
                + "\n"
            )
        for offset, attempt in enumerate(internal_attempts):
            attempt_root = (
                problem_root / "provider_retries" / f"retry_{offset:02d}"
            )
            attempt_root.mkdir(parents=True, exist_ok=True)
            (attempt_root / "score.json").write_text(
                json.dumps(
                    {
                        "task_id": task_id,
                        "attempt_index": offset,
                        "error": attempt["error"],
                        "retryable": True,
                        "category": attempt["category"],
                        "source": attempt["source"],
                        "internal_provider_retry": True,
                        "trial_id": getattr(
                            getattr(result, "artifacts", None), "trial_id", None
                        ),
                        "trajectory": None,
                    },
                    indent=2,
                )
                + "\n"
            )
        copied = None
        artifacts = getattr(result, "artifacts", None)
        if artifacts is not None:
            copied = copy_trial_trajectory(
                artifacts.trial_dir, problem_root / "trajectory.jsonl"
            )
        (problem_root / "score.json").write_text(
            json.dumps(
                {
                    "task_id": task_id,
                    "repeat_index": repeat_index,
                    "reward": reward,
                    "error": result.error,
                    "agent_error": getattr(result, "agent_error", None),
                    "trial_id": getattr(artifacts, "trial_id", None),
                    "trajectory": copied.name if copied is not None else None,
                },
                indent=2,
            )
            + "\n"
        )
        evidence = getattr(result, "mechanism_evidence", {})
        if evidence:
            (problem_root / "pi-mechanism-evidence.json").write_text(
                json.dumps(evidence, indent=2) + "\n"
            )
        external_failures = sum(
            is_infrastructure_failure(getattr(item, "error", None))
            for item in failures
        )
        return TrainingCellOutcome(
            trajectory=trajectory,
            physical_infra_attempts=external_failures + len(internal_attempts),
            recovered_infra_attempts=(
                (
                    external_failures
                    if not is_infrastructure_failure(result.error)
                    else max(0, external_failures - 1)
                )
                + len(internal_attempts)
            ),
            artifact_root=problem_root,
        )

    histories: dict[tuple[str, int], list[object]] = {item: [] for item in work}
    cells: dict[tuple[str, int], TrainingCellOutcome] = dict(resumed)
    pending = list(work)
    for retry_wave in range(max(0, int(cfg.infra_retries)) + 1):
        if not pending:
            break
        retry_items: list[tuple[str, int]] = []
        retry_errors: list[str] = []
        for task_id, repeat_index, result, failures in run_wave(pending):
            key = (task_id, repeat_index)
            histories[key].extend(failures)
            if (
                result.error
                and (
                    is_retryable_infrastructure_error(result.error)
                    or is_task_invalid_failure(result.error)
                )
                and retry_wave < int(cfg.infra_retries)
            ):
                retry_items.append(key)
                retry_errors.append(str(result.error))
                continue
            cell = materialize_outcome(
                task_id, repeat_index, result, histories[key]
            )
            cells[key] = cell
            if (
                outcome_callback is not None
                and not is_infrastructure_failure(cell.trajectory.error)
                and not is_task_invalid_failure(cell.trajectory.error)
            ):
                outcome_callback(cell)
        if retry_items:
            time.sleep(
                max(
                    retry_delay_seconds(error, retry_wave)
                    for error in retry_errors
                )
            )
        pending = retry_items

    trajectories = [
        cells[key].trajectory for key in expected_work if key in cells
    ]
    clean_rewards: dict[str, list[float]] = {
        task_id: [] for task_id in ordered_ids
    }
    total_tokens = 0
    total_usd = 0.0
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    cache_write_tokens = 0
    for record in trajectories:
        total_tokens += record.tokens
        total_usd += record.cost_usd
        input_tokens += record.input_tokens
        output_tokens += record.output_tokens
        cache_read_tokens += record.cache_read_tokens
        cache_write_tokens += record.cache_write_tokens
        if (
            not is_infrastructure_failure(record.error)
            and not is_task_invalid_failure(record.error)
        ):
            clean_rewards[record.task_id].append(float(record.reward))

    invalid_task_ids = sorted(
        {
            record.task_id
            for record in trajectories
            if is_task_invalid_failure(record.error)
        }
    )
    invalid_set = set(invalid_task_ids)
    rewards = {
        task_id: sum(values) / len(values)
        for task_id, values in clean_rewards.items()
        if values and task_id not in invalid_set
    }
    clean = sum(
        not is_infrastructure_failure(record.error)
        and not is_task_invalid_failure(record.error)
        and record.task_id not in invalid_set
        for record in trajectories
    )

    physical_infra_attempts = sum(
        int(cell.physical_infra_attempts) for cell in cells.values()
    )
    recovered_infra_attempts = sum(
        int(cell.recovered_infra_attempts) for cell in cells.values()
    )
    return TrainingBatchEvaluation(
        task_ids=ordered_ids,
        trajectories=trajectories,
        mean_reward=(sum(rewards.values()) / len(rewards) if rewards else 0.0),
        clean_trajectories=clean,
        infra_errors=sum(
            is_infrastructure_failure(record.error) for record in trajectories
        ),
        total_tokens=total_tokens,
        total_usd=total_usd,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        rewards_by_task=rewards,
        scored_tasks=len(rewards),
        physical_infra_attempts=physical_infra_attempts,
        recovered_infra_attempts=recovered_infra_attempts,
        invalid_task_ids=invalid_task_ids,
        invalid_trajectories=sum(
            record.task_id in invalid_set for record in trajectories
        ),
    )


def repair_training_infrastructure(
    prior: TrainingBatchEvaluation,
    harness_dir: Path,
    tasks: dict[str, object],
    cfg: RunConfig,
    *,
    artifact_root: Path,
) -> TrainingBatchEvaluation:
    """Rerun only contaminated logical repeats and merge them into prior evidence."""
    failed = {
        (row.task_id, int(row.repeat_index)): row
        for row in prior.trajectories
        if is_infrastructure_failure(row.error)
    }
    if not failed:
        return prior
    repaired = run_training_batch(
        harness_dir,
        list(prior.task_ids),
        tasks,
        cfg,
        artifact_root=artifact_root,
        work_items=sorted(failed),
    )
    replacements = {
        (row.task_id, int(row.repeat_index)): row
        for row in repaired.trajectories
    }
    trajectories = []
    for row in prior.trajectories:
        key = (row.task_id, int(row.repeat_index))
        replacement = replacements.get(key)
        if replacement is None:
            trajectories.append(row)
            continue
        prior_evidence = dict(row.mechanism_evidence)
        replacement_evidence = dict(replacement.mechanism_evidence)
        replacement_evidence["resumed_infrastructure_failures"] = [
            str(row.error)
        ]
        trajectories.append(
            replace(
                replacement,
                tokens=row.tokens + replacement.tokens,
                mechanism_evidence={**prior_evidence, **replacement_evidence},
            )
        )

    invalid_task_ids = sorted(
        {row.task_id for row in trajectories if is_task_invalid_failure(row.error)}
    )
    invalid_set = set(invalid_task_ids)
    clean_rewards: dict[str, list[float]] = {
        task_id: [] for task_id in prior.task_ids
    }
    for row in trajectories:
        if (
            row.task_id not in invalid_set
            and not is_infrastructure_failure(row.error)
            and not is_task_invalid_failure(row.error)
        ):
            clean_rewards[row.task_id].append(float(row.reward))
    rewards = {
        task_id: sum(values) / len(values)
        for task_id, values in clean_rewards.items()
        if values
    }
    recovered_prior_attempts = int(prior.unresolved_infra_attempts)
    return TrainingBatchEvaluation(
        task_ids=list(prior.task_ids),
        trajectories=trajectories,
        mean_reward=(sum(rewards.values()) / len(rewards) if rewards else 0.0),
        clean_trajectories=sum(
            row.task_id not in invalid_set
            and not is_infrastructure_failure(row.error)
            and not is_task_invalid_failure(row.error)
            for row in trajectories
        ),
        infra_errors=sum(
            is_infrastructure_failure(row.error) for row in trajectories
        ),
        total_tokens=int(prior.total_tokens) + int(repaired.total_tokens),
        total_usd=float(prior.total_usd) + float(repaired.total_usd),
        input_tokens=int(prior.input_tokens) + int(repaired.input_tokens),
        output_tokens=int(prior.output_tokens) + int(repaired.output_tokens),
        cache_read_tokens=(
            int(prior.cache_read_tokens) + int(repaired.cache_read_tokens)
        ),
        cache_write_tokens=(
            int(prior.cache_write_tokens) + int(repaired.cache_write_tokens)
        ),
        rewards_by_task=rewards,
        scored_tasks=len(rewards),
        physical_infra_attempts=(
            int(prior.physical_infra_attempts)
            + int(repaired.physical_infra_attempts)
        ),
        recovered_infra_attempts=(
            int(prior.recovered_infra_attempts)
            + recovered_prior_attempts
            + int(repaired.recovered_infra_attempts)
        ),
        invalid_task_ids=invalid_task_ids,
        invalid_trajectories=sum(
            row.task_id in invalid_set for row in trajectories
        ),
    )
