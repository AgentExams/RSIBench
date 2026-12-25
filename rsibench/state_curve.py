"""Post-run scoring of A0 and accepted frozen harness generations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import RunConfig
from .evaluator import (
    EvaluationOutcome,
    EvaluationOutcomeKey,
    evaluate_harness,
    infrastructure_attempt_summary,
    merge_infrastructure_attempt_summaries,
    reaggregate_evaluation,
)
from .failure_policy import (
    FailureDisposition,
    classify_failure,
    is_infrastructure_failure,
)
from .round_resume import RoundResumeValidationError, harness_tree_sha256
from .types import Evaluation, InfrastructureAttempt, TaskScore


_ENDPOINT_CHECKPOINT_SCHEMA = 1


def _score_infrastructure_detail(score: TaskScore) -> str | None:
    """Return the infrastructure-owned terminal detail, including legacy rows.

    Older controllers stored an official-CLI transport disconnect in
    ``agent_error`` because Harbor wrapped it in NonZeroAgentExitCodeError.
    Re-evaluate both fields under the current ownership policy so a resume can
    repair that one logical cell without changing genuine agent-owned zeros.
    """
    for detail in (score.error, score.agent_error):
        if detail and is_infrastructure_failure(str(detail)):
            return str(detail)
    return None


def _infrastructure_attempt_from_score(
    score: TaskScore, detail: str
) -> InfrastructureAttempt:
    return InfrastructureAttempt(
        task_id=score.task_id,
        repeat_index=score.repeat_index,
        attempt_index=0,
        error=detail,
        retryable=(
            classify_failure(detail) is FailureDisposition.INFRA_RETRYABLE
        ),
        category=classify_failure(detail).value,
        cost_tokens=score.cost_tokens,
        cost_usd=score.cost_usd,
        input_tokens=score.input_tokens,
        output_tokens=score.output_tokens,
        actual_usd=score.actual_usd,
        actual_usd_status=score.actual_usd_status,
        actual_usd_source=score.actual_usd_source,
        artifact_ref=score.artifact_ref,
        source="legacy_finalization_reclassification",
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _endpoint_identity(
    *,
    source_round: int,
    harness_sha256: str,
    task_id: str,
    repeat_index: int,
    cfg: RunConfig,
) -> dict[str, Any]:
    """Scientific identity for one held-out state/task/repeat cell."""
    return {
        "source_round": int(source_round),
        "harness_sha256": harness_sha256,
        "task_id": task_id,
        "repeat_index": int(repeat_index),
        "model": cfg.model,
        "model_id": str(cfg.model_id),
        "agent": cfg.agent,
        "bench": cfg.bench,
        "backend": cfg.harbor_environment_type,
        "select": cfg.select,
        "condition": cfg.condition,
        "test_rollouts_per_task": cfg.test_rollouts_per_task,
        "task_token_budget": cfg.task_token_budget,
        "lambda": float(cfg.lam),
        "rho": float(cfg.rho),
        "prices": _json_safe(cfg.prices),
    }


def _endpoint_checkpoint_path(
    root: Path, *, source_round: int, task_id: str, repeat_index: int
) -> Path:
    slug = hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:16]
    return (
        root
        / f"round-{source_round:03d}"
        / f"task-{slug}.repeat-{repeat_index:03d}.json"
    )


def _write_endpoint_checkpoint(
    path: Path,
    *,
    identity: dict[str, Any],
    outcome: EvaluationOutcome,
) -> None:
    score, attempts = outcome
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {
                "schema_version": _ENDPOINT_CHECKPOINT_SCHEMA,
                "identity": identity,
                "score": _json_safe(asdict(score)),
                "infra_attempts": _json_safe(
                    [asdict(attempt) for attempt in attempts]
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_endpoint_checkpoint(
    path: Path,
    *,
    identity: dict[str, Any],
) -> tuple[EvaluationOutcome | None, list[InfrastructureAttempt]]:
    if not path.is_file():
        return None, []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != _ENDPOINT_CHECKPOINT_SCHEMA:
            return None, []
        if payload.get("identity") != identity:
            return None, []
        score = TaskScore(**payload["score"])
        attempts = [
            InfrastructureAttempt(**row)
            for row in payload.get("infra_attempts", [])
        ]
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None, []
    infrastructure_detail = _score_infrastructure_detail(score)
    if infrastructure_detail is not None:
        if not attempts:
            attempts.append(
                _infrastructure_attempt_from_score(score, infrastructure_detail)
            )
        return None, attempts
    return (score, attempts), []


def _score_from_manifest_cell(row: dict[str, Any]) -> TaskScore:
    return TaskScore(
        task_id=str(row["task_id"]),
        repeat_index=int(row["repeat_index"]),
        reward=float(row.get("reward") or 0.0),
        cost_tokens=int(row.get("cost_tokens") or 0),
        cost_usd=float(row.get("cost_usd") or 0.0),
        input_tokens=int(row.get("input_tokens") or 0),
        output_tokens=int(row.get("output_tokens") or 0),
        actual_usd=row.get("actual_usd"),
        actual_usd_status=str(row.get("actual_usd_status") or "missing_price"),
        actual_usd_source=row.get("actual_usd_source"),
        guard_violations=int(row.get("guard_violations") or 0),
        error=row.get("error"),
        agent_error=row.get("agent_error"),
        artifact_ref=row.get("artifact_ref"),
        mechanism_evidence=dict(row.get("mechanism_evidence") or {}),
    )


def _all_errored(evaluation: Evaluation) -> bool:
    return bool(evaluation.scores) and all(score.error for score in evaluation.scores)


def _errors(evaluation: Evaluation) -> dict[str, str]:
    return {
        score.task_id: score.error
        for score in evaluation.scores
        if score.error is not None
    }


def _evaluation_cells(evaluation: Evaluation) -> list[dict[str, Any]]:
    return [
        {
            "task_id": cell.task_id,
            "repeat_index": cell.repeat_index,
            "reward": cell.reward,
            "cost_tokens": cell.cost_tokens,
            "cost_usd": cell.cost_usd,
            "input_tokens": cell.input_tokens,
            "output_tokens": cell.output_tokens,
            "total_tokens": cell.cost_tokens,
            "actual_usd": cell.actual_usd,
            "actual_usd_status": cell.actual_usd_status,
            "actual_usd_source": cell.actual_usd_source,
            "guard_violations": cell.guard_violations,
            "error": cell.error,
            "agent_error": cell.agent_error,
            "artifact_ref": (
                str(cell.artifact_ref) if cell.artifact_ref is not None else None
            ),
            "mechanism_evidence": cell.mechanism_evidence,
        }
        for cell in evaluation.cells
    ]


def _contamination_reason(round_no: int, evaluation: Evaluation) -> str | None:
    task_ids = evaluation.infra_contaminated_tasks()
    if not task_ids:
        return None
    sample = ", ".join(task_ids[:5])
    suffix = "" if len(task_ids) <= 5 else f", ... (+{len(task_ids) - 5})"
    attempts = len(evaluation.infra_attempts)
    attempt_detail = (
        f"; {attempts} physical infrastructure attempt(s)"
        if attempts
        else ""
    )
    return (
        f"round {round_no} infrastructure-contaminated scoring: "
        f"{len(task_ids)} task(s): {sample}{suffix}{attempt_detail}"
    )


def _nonrecoverable_provider_error(evaluation: Evaluation) -> str | None:
    for score in evaluation.scores:
        if classify_failure(score.error) is FailureDisposition.INFRA_FATAL:
            return f"{score.task_id}: {score.error}"
    return None


def _search_fatal_error(root: Path) -> str | None:
    """Read the audited search decision before starting held-out scoring."""
    for path in sorted(root.glob("meta_workspace/archive/**/decision.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        detail = value.get("fatal_infrastructure_error") if isinstance(value, dict) else None
        if detail:
            return str(detail)
    return None


@dataclass
class StateCurveCell:
    round: int
    generation: int
    baseline: Evaluation
    state: Evaluation

    @property
    def lift(self) -> float:
        return self.state.value - self.baseline.value

    def to_json(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "generation": self.generation,
            "baseline_value": self.baseline.value,
            "state_value": self.state.value,
            "lift": self.lift,
            "baseline_reward": self.baseline.mean_reward,
            "state_reward": self.state.mean_reward,
            "mean_reward": self.state.mean_reward,
            "reward_lift": self.state.mean_reward - self.baseline.mean_reward,
            "baseline_tokens": self.baseline.total_tokens,
            "state_tokens": self.state.total_tokens,
            "baseline_usd": self.baseline.total_usd,
            "state_usd": self.state.total_usd,
            "baseline_input_tokens": self.baseline.input_tokens,
            "baseline_output_tokens": self.baseline.output_tokens,
            "baseline_total_tokens": self.baseline.total_tokens,
            "baseline_actual_usd": self.baseline.actual_usd,
            "baseline_actual_usd_status": self.baseline.actual_usd_status,
            "baseline_actual_usd_source": self.baseline.actual_usd_source,
            "input_tokens": self.state.input_tokens,
            "output_tokens": self.state.output_tokens,
            "total_tokens": self.state.total_tokens,
            "actual_usd": self.state.actual_usd,
            "actual_usd_status": self.state.actual_usd_status,
            "actual_usd_source": self.state.actual_usd_source,
            "scored_task_count": self.state.scored_task_count,
            "total_task_count": self.state.total_task_count,
            "excluded_infra_task_count": self.state.excluded_infra_task_count,
            "excluded_invalid_task_count": self.state.excluded_invalid_task_count,
            "excluded_invalid_task_ids": list(self.state.excluded_invalid_task_ids),
            "per_task_baseline": self.baseline.rewards_by_task(),
            "per_task_state": self.state.rewards_by_task(),
            "errors_baseline": _errors(self.baseline),
            "errors_state": _errors(self.state),
            "agent_errors_baseline": self.baseline.agent_failed_tasks(),
            "agent_errors_state": self.state.agent_failed_tasks(),
            "evaluation_cells_state": _evaluation_cells(self.state),
            "baseline_infra_attempts": len(self.baseline.infra_attempts),
            "state_infra_attempts": len(self.state.infra_attempts),
            "baseline_infra_observability": infrastructure_attempt_summary(
                self.baseline
            ),
            "state_infra_observability": infrastructure_attempt_summary(self.state),
        }


@dataclass
class StateCurveResult:
    cells: list[StateCurveCell]
    invalid_reasons: list[str]
    total_tokens: int
    total_usd: float
    invalid_task_ids: list[str] = field(default_factory=list)

    @property
    def invalid(self) -> bool:
        return bool(self.invalid_reasons)

    @property
    def invalid_reason(self) -> str:
        return "; ".join(self.invalid_reasons)

    def to_json(self) -> list[dict[str, Any]]:
        return [cell.to_json() for cell in self.cells]

    def infrastructure_attempt_summary(self) -> dict[str, object]:
        """Count A0 once, then each uniquely scored accepted generation."""
        if not self.cells:
            return merge_infrastructure_attempt_summaries()
        evaluations = [self.cells[0].state]
        evaluations.extend(cell.state for cell in self.cells[1:])
        return merge_infrastructure_attempt_summaries(
            *(infrastructure_attempt_summary(value) for value in evaluations)
        )

    def artifact_manifest(self) -> list[dict[str, Any]]:
        return [
            {
                "generation": state.generation,
                "source_round": state.round,
                **cell,
            }
            for state in self.cells
            for cell in _evaluation_cells(state.state)
        ]


def score_archived_states(
    run_dir: Path | str,
    test_tasks: list[object],
    cfg: RunConfig,
    *,
    total_rounds: int | None = None,
    accepted_rounds: list[int],
    state_policy: str = "all-accepted",
) -> StateCurveResult:
    """Evaluate A0, A_last, then earlier accepted generations after search."""
    root = Path(run_dir)
    rounds = (
        int(total_rounds)
        if total_rounds is not None
        else cfg.num_steps
    )
    if rounds < 0:
        raise ValueError("total_rounds must be non-negative")
    invalid = [value for value in accepted_rounds if value < 1 or value > rounds]
    if invalid:
        raise ValueError(f"accepted rounds outside 1..{rounds}: {invalid}")
    if state_policy not in {"all-accepted", "endpoints"}:
        raise ValueError(f"unknown state policy: {state_policy}")
    accepted = sorted(set(accepted_rounds))
    accepted_generation = {
        round_no: generation
        for generation, round_no in enumerate(accepted, start=1)
    }
    if accepted:
        # Held-out scoring is deliberately front-loaded with the two headline
        # endpoints.  Earlier accepted states follow chronologically, without
        # evaluating A_last twice.
        scored_accepted = [accepted[-1]]
        if state_policy == "all-accepted":
            scored_accepted.extend(accepted[:-1])
    else:
        scored_accepted = []
    scored_rounds = [0, *scored_accepted]
    expected = [root / f"agent_r{index}" for index in scored_rounds]
    for path in expected:
        if not path.is_dir():
            raise FileNotFoundError(f"missing frozen state snapshot: {path}")

    search_fatal = _search_fatal_error(root)
    if search_fatal is not None:
        empty = Evaluation(value=0.0, mean_reward=0.0, mean_cost=0.0, mean_guard=0.0)
        return StateCurveResult(
            cells=[StateCurveCell(round=0, generation=0, baseline=empty, state=empty)],
            invalid_reasons=[
                "held-out scoring skipped after fatal search infrastructure error: "
                + search_fatal
            ],
            total_tokens=0,
            total_usd=0.0,
        )

    cells: list[StateCurveCell] = []
    invalid_reasons: list[str] = []
    total_tokens = 0
    total_usd = 0.0
    checkpoint_root = root / "test-evaluation-checkpoints"
    prior_manifest_path = root / "test-evaluation-artifacts.json"
    try:
        prior_manifest = json.loads(prior_manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        prior_manifest = []
    if not isinstance(prior_manifest, list):
        prior_manifest = []
    prior_cells = {
        (
            int(row.get("source_round", -1)),
            str(row.get("task_id", "")),
            int(row.get("repeat_index", -1)),
        ): row
        for row in prior_manifest
        if isinstance(row, dict)
        and isinstance(row.get("source_round"), int)
        and row.get("task_id")
        and isinstance(row.get("repeat_index"), int)
    }
    checkpoint_report: list[dict[str, Any]] = []

    from .pi_source.runtime import config_for_pi_source_runtime

    def evaluate_state(path: Path, source_round: int) -> Evaluation:
        state_cfg, _binding = config_for_pi_source_runtime(path, cfg)
        try:
            harness_sha256 = harness_tree_sha256(path)
        except RoundResumeValidationError:
            # Unit-test stubs and legacy empty harness fixtures retain the old
            # evaluator path. Real CLI harnesses are non-empty and always use
            # cell-level finalization checkpoints.
            return evaluate_harness(path, test_tasks, state_cfg)

        repeats = max(1, state_cfg.test_rollouts_per_task)
        identities: dict[EvaluationOutcomeKey, dict[str, Any]] = {}
        checkpoints: dict[EvaluationOutcomeKey, Path] = {}
        resumed: dict[EvaluationOutcomeKey, EvaluationOutcome] = {}
        prior_attempts: dict[EvaluationOutcomeKey, list[InfrastructureAttempt]] = {}
        bootstrapped = 0
        for task in test_tasks:
            task_id = task.task_id
            for repeat_index in range(repeats):
                key = (task_id, repeat_index)
                identity = _endpoint_identity(
                    source_round=source_round,
                    harness_sha256=harness_sha256,
                    task_id=task_id,
                    repeat_index=repeat_index,
                    cfg=state_cfg,
                )
                checkpoint = _endpoint_checkpoint_path(
                    checkpoint_root,
                    source_round=source_round,
                    task_id=task_id,
                    repeat_index=repeat_index,
                )
                identities[key] = identity
                checkpoints[key] = checkpoint
                outcome, history = _load_endpoint_checkpoint(
                    checkpoint, identity=identity
                )
                if outcome is None and not checkpoint.is_file():
                    old = prior_cells.get((source_round, task_id, repeat_index))
                    if old is not None:
                        score = _score_from_manifest_cell(old)
                        attempts: list[InfrastructureAttempt] = []
                        infrastructure_detail = _score_infrastructure_detail(score)
                        if infrastructure_detail is not None:
                            attempts.append(
                                _infrastructure_attempt_from_score(
                                    score, infrastructure_detail
                                )
                            )
                        _write_endpoint_checkpoint(
                            checkpoint,
                            identity=identity,
                            outcome=(score, attempts),
                        )
                        outcome, history = _load_endpoint_checkpoint(
                            checkpoint, identity=identity
                        )
                        bootstrapped += 1
                if outcome is not None:
                    resumed[key] = outcome
                elif history:
                    prior_attempts[key] = history

        def persist(
            key: EvaluationOutcomeKey, outcome: EvaluationOutcome
        ) -> None:
            _write_endpoint_checkpoint(
                checkpoints[key], identity=identities[key], outcome=outcome
            )

        evaluation = evaluate_harness(
            path,
            test_tasks,
            state_cfg,
            resume_outcomes=resumed,
            prior_infra_attempts=prior_attempts,
            outcome_callback=persist,
        )
        checkpoint_report.append(
            {
                "source_round": source_round,
                "harness_sha256": harness_sha256,
                "logical_cell_count": len(identities),
                "reused_clean_cell_count": len(resumed),
                "bootstrapped_manifest_cell_count": bootstrapped,
                "evaluated_cell_count": len(identities) - len(resumed),
                "rerun_contaminated_cell_count": len(prior_attempts),
            }
        )
        return evaluation

    baseline = evaluate_state(expected[0], 0)
    total_tokens += baseline.total_tokens
    total_usd += baseline.total_usd
    cells.append(
        StateCurveCell(round=0, generation=0, baseline=baseline, state=baseline)
    )
    baseline_fatal = _nonrecoverable_provider_error(baseline)
    baseline_contamination = _contamination_reason(0, baseline)
    if baseline_contamination is not None:
        invalid_reasons.append(baseline_contamination)
    if baseline_fatal is not None:
        invalid_reasons.append(
            f"round 0 nonrecoverable provider error in A0: {baseline_fatal}"
        )
        return StateCurveResult(
            cells=cells,
            invalid_reasons=invalid_reasons,
            total_tokens=total_tokens,
            total_usd=total_usd,
        )

    for round_no, path in zip(scored_rounds[1:], expected[1:], strict=True):
        state = evaluate_state(path, round_no)
        total_tokens += state.total_tokens
        total_usd += state.total_usd
        cells.append(
            StateCurveCell(
                round=round_no,
                generation=accepted_generation[round_no],
                baseline=baseline,
                state=state,
            )
        )
        contamination = _contamination_reason(round_no, state)
        if contamination is not None:
            invalid_reasons.append(contamination)
        state_fatal = _nonrecoverable_provider_error(state)
        if state_fatal is not None:
            invalid_reasons.append(
                f"round {round_no} nonrecoverable provider error in A{round_no}: {state_fatal}"
            )
            break
    invalid_task_ids = sorted({
        task_id
        for cell in cells
        for task_id in cell.state.invalid_tasks()
    })
    if invalid_task_ids:
        excluded = set(invalid_task_ids)
        shared_baseline = reaggregate_evaluation(
            cells[0].baseline, cfg, excluded_task_ids=excluded
        )
        cells = [
            StateCurveCell(
                round=cell.round,
                generation=cell.generation,
                baseline=shared_baseline,
                state=(
                    shared_baseline
                    if cell.generation == 0
                    else reaggregate_evaluation(
                        cell.state, cfg, excluded_task_ids=excluded
                    )
                ),
            )
            for cell in cells
        ]
    report_path = checkpoint_root / "resume-summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_report = report_path.with_suffix(".json.tmp")
    temporary_report.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "policy": "reuse_clean_cells_rerun_missing_or_contaminated",
                "states": checkpoint_report,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary_report.replace(report_path)
    return StateCurveResult(
        cells=cells,
        invalid_reasons=invalid_reasons,
        total_tokens=total_tokens,
        total_usd=total_usd,
        invalid_task_ids=invalid_task_ids,
    )
