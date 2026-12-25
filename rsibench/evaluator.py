"""CLI-agent task evaluation and reward aggregation."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event, Lock
from typing import Any, Callable

from .agent_state import is_cli_agent_dir
from .config import RunConfig, price_usage_for
from .failure_policy import (
    FailureDisposition,
    classify_failure,
    is_infrastructure_failure,
    is_task_invalid_failure,
)
from .infra_retry import (
    internal_provider_retry_attempts,
    is_retryable_infrastructure_error,
    run_with_infra_retries,
)
from .metrics import aggregate_usage
from .tasks import Task
from .types import Evaluation, EvaluationCell, InfrastructureAttempt, TaskScore


def per_task_value(score: TaskScore, cfg: RunConfig) -> float:
    """A single task's value contribution (reward minus normalized cost and guard penalties)."""
    cost = min(1.0, score.cost_tokens / cfg.task_token_budget)
    guard = min(1.0, score.guard_violations)
    return score.reward - cfg.lam * cost - cfg.rho * guard


# --------------------------------------------------------------------------- #
# Infrastructure attempt summaries & CLI-agent repeat collapsing
# --------------------------------------------------------------------------- #
def infrastructure_attempt_summary(evaluation: Evaluation) -> dict[str, object]:
    """Summarize failed physical attempts without changing score validity."""
    classifications = Counter(
        str(attempt.category or FailureDisposition.UNKNOWN.value)
        for attempt in evaluation.infra_attempts
    )
    return {
        "physical_infra_attempt_count": len(evaluation.infra_attempts),
        "recovered_infra_attempt_count": evaluation.recovered_infra_attempts(),
        "recovered_provider_retry_count": sum(
            attempt.internal_provider_retry
            for attempt in evaluation.infra_attempts
        ),
        "infra_attempt_classification_counts": dict(
            sorted(classifications.items())
        ),
    }


def merge_infrastructure_attempt_summaries(
    *summaries: dict[str, object],
) -> dict[str, object]:
    """Add disjoint attempt summaries while preserving disposition counts."""
    physical = 0
    recovered = 0
    provider_retries = 0
    classifications: Counter[str] = Counter()
    for summary in summaries:
        physical += int(summary.get("physical_infra_attempt_count", 0) or 0)
        recovered += int(summary.get("recovered_infra_attempt_count", 0) or 0)
        provider_retries += int(
            summary.get("recovered_provider_retry_count", 0) or 0
        )
        raw = summary.get("infra_attempt_classification_counts", {})
        if isinstance(raw, dict):
            classifications.update(
                {str(key): int(value or 0) for key, value in raw.items()}
            )
    return {
        "physical_infra_attempt_count": physical,
        "recovered_infra_attempt_count": recovered,
        "recovered_provider_retry_count": provider_retries,
        "infra_attempt_classification_counts": dict(
            sorted(classifications.items())
        ),
    }


def archived_infrastructure_attempt_summary(
    run_dir: Path | str,
) -> dict[str, object]:
    """Collect search-phase task attempts that are only present in artifacts."""
    root = Path(run_dir)
    physical = 0
    recovered = 0
    provider_retries = 0
    classifications: Counter[str] = Counter()

    for path in root.glob("private_test_selection/**/infra-attempts.json"):
        try:
            attempts = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(attempts, list):
            continue
        physical += len(attempts)
        for attempt in attempts:
            if isinstance(attempt, dict):
                classifications[
                    str(attempt.get("category") or "unknown")
                ] += 1
        summary_path = path.with_name("summary.json")
        try:
            summary = json.loads(summary_path.read_text())
        except (OSError, ValueError):
            summary = {}
        if isinstance(summary, dict):
            recovered += int(
                summary.get(
                    "recovered_infra_attempt_count",
                    summary.get("recovered_infra_attempts", 0),
                )
                or 0
            )

    for path in root.glob(
        "meta_workspace/archive/**/infra_attempt_*/score.json"
    ):
        try:
            attempt = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(attempt, dict) or not attempt.get("error"):
            continue
        physical += 1
        classifications[str(attempt.get("category") or "unknown")] += 1
        terminal_path = path.parent.parent / "score.json"
        try:
            terminal = json.loads(terminal_path.read_text())
        except (OSError, ValueError):
            terminal = {}
        if isinstance(terminal, dict) and not terminal.get("error"):
            recovered += 1

    for path in root.glob(
        "meta_workspace/archive/**/provider_retries/retry_*/score.json"
    ):
        try:
            attempt = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(attempt, dict) and attempt.get("internal_provider_retry"):
            provider_retries += 1

    return {
        "physical_infra_attempt_count": physical,
        "recovered_infra_attempt_count": recovered,
        "recovered_provider_retry_count": provider_retries,
        "infra_attempt_classification_counts": dict(
            sorted(classifications.items())
        ),
    }


def _collapse_repeats(task_id: str, reps: list[TaskScore]) -> TaskScore:
    """Fold k repeats of one task into a single TaskScore.

    Reward is the mean over clean repeats (binary 0/1 rewards become continuous,
    cutting noise ~1/sqrt(k)). Any logical repeat that remains errored after its
    bounded retries marks the collapsed task errored, so formal scoring cannot
    silently drop a failed repeat.
    """
    total_tokens = sum(r.cost_tokens for r in reps)
    total_usd = sum(r.cost_usd for r in reps)
    usage = aggregate_usage(reps)
    invalid = [r for r in reps if is_task_invalid_failure(r.error)]
    if invalid:
        return TaskScore(
            task_id=task_id,
            reward=0.0,
            cost_tokens=total_tokens,
            cost_usd=total_usd,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            cache_read_tokens=usage["cache_read_tokens"],
            cache_write_tokens=usage["cache_write_tokens"],
            actual_usd=usage["actual_usd"],
            actual_usd_status=usage["actual_usd_status"],
            actual_usd_source=usage["actual_usd_source"],
            error=str(invalid[0].error),
            mechanism_evidence={
                "repeats": [r.mechanism_evidence for r in reps],
                "task_invalid": "usage_policy_refusal",
            },
        )
    scored = [
        r
        for r in reps
        if not r.error
        or classify_failure(r.error) is FailureDisposition.AGENT
    ]
    unscored = [
        r
        for r in reps
        if r.error
        and classify_failure(r.error) is not FailureDisposition.AGENT
    ]
    if scored:
        first = scored[0]
        return TaskScore(
            task_id=task_id,
            reward=sum(r.reward for r in scored) / len(scored),
            cost_tokens=total_tokens,
            cost_usd=total_usd,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            cache_read_tokens=usage["cache_read_tokens"],
            cache_write_tokens=usage["cache_write_tokens"],
            actual_usd=usage["actual_usd"],
            actual_usd_status=usage["actual_usd_status"],
            actual_usd_source=usage["actual_usd_source"],
            guard_violations=max(r.guard_violations for r in scored),
            tests_passed=first.tests_passed,
            tests_total=first.tests_total,
            error=(
                None
                if not unscored
                else "infra retries exhausted for repeat(s): "
                + "; ".join(str(r.error) for r in unscored)
            ),
            agent_error=(
                "; ".join(
                    detail
                    for r in scored
                    for detail in (
                        str(r.agent_error) if r.agent_error else "",
                        (
                            str(r.error)
                            if r.error
                            and classify_failure(r.error)
                            is FailureDisposition.AGENT
                            else ""
                        ),
                    )
                    if detail
                )
                or None
            ),
            mechanism_evidence={
                "repeats": [r.mechanism_evidence for r in reps]
            },
        )
    return TaskScore(
        task_id=task_id,
        reward=0.0,
        cost_tokens=total_tokens,
        cost_usd=total_usd,
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        cache_read_tokens=usage["cache_read_tokens"],
        cache_write_tokens=usage["cache_write_tokens"],
        actual_usd=usage["actual_usd"],
        actual_usd_status=usage["actual_usd_status"],
        actual_usd_source=usage["actual_usd_source"],
        error=reps[0].error,
        mechanism_evidence={
            "repeats": [r.mechanism_evidence for r in reps]
        },
    )


EvaluationOutcome = tuple[TaskScore, list[InfrastructureAttempt]]
EvaluationOutcomeKey = tuple[str, int]


def _collect_scores_with_cells(
    tasks,
    score_one,
    cfg: RunConfig,
    *,
    mutable_harness: bool = False,
    repeats: int | None = None,
    resume_outcomes: Mapping[EvaluationOutcomeKey, EvaluationOutcome] | None = None,
    prior_infra_attempts: Mapping[
        EvaluationOutcomeKey, list[InfrastructureAttempt]
    ] | None = None,
    outcome_callback: Callable[
        [EvaluationOutcomeKey, EvaluationOutcome], None
    ] | None = None,
):
    """Score each task k times, then collapse to one score/task.

    ``FailureDisposition.INFRA_FATAL`` latches ``fatal_seen`` across remaining
    unstarted cells; ``FailureDisposition.AGENT`` (including provider refusals)
    never latches ``INFRA_FATAL``.
    """
    reps = max(1, cfg.test_rollouts_per_task if repeats is None else repeats)
    work = [(t, repeat) for t in tasks for repeat in range(reps)]
    fatal_seen = Event()
    fatal_lock = Lock()
    fatal_detail: list[str] = []
    resumed = dict(resume_outcomes or {})
    prior_attempts = dict(prior_infra_attempts or {})

    def work_key(item) -> EvaluationOutcomeKey:
        task, repeat = item
        task_id = task.task_id
        return task_id, int(repeat)

    def invoke(item):
        key = work_key(item)
        if key in resumed:
            return resumed[key]
        task, repeat = item
        if fatal_seen.is_set():
            task_id = task.task_id
            detail = (
                fatal_detail[0]
                if fatal_detail
                else "fatal infrastructure error"
            )
            score = TaskScore(
                task_id=task_id,
                reward=0.0,
                error=f"skipped after fatal infrastructure error: {detail}",
                repeat_index=repeat,
            )
            return score, list(prior_attempts.get(key, []))
        score, failures = run_with_infra_retries(
            lambda: score_one(task),
            max_retries=cfg.infra_retries,
            error_of=lambda value: value.error,
        )
        score.repeat_index = repeat
        if (
            score.error
            and classify_failure(score.error) is FailureDisposition.INFRA_FATAL
        ):
            with fatal_lock:
                if not fatal_detail:
                    fatal_detail.append(str(score.error))
                fatal_seen.set()
        prior_failures = failures if not score.error else failures[:-1]
        if prior_failures:
            usage = aggregate_usage([score, *prior_failures])
            score.cost_tokens = usage["total_tokens"]
            score.cost_usd += sum(item.cost_usd for item in prior_failures)
            score.input_tokens = usage["input_tokens"]
            score.output_tokens = usage["output_tokens"]
            score.cache_read_tokens = usage["cache_read_tokens"]
            score.cache_write_tokens = usage["cache_write_tokens"]
            score.actual_usd = usage["actual_usd"]
            score.actual_usd_status = usage["actual_usd_status"]
            score.actual_usd_source = usage["actual_usd_source"]
            score.mechanism_evidence = {
                **score.mechanism_evidence,
                "infra_retry_failures": [
                    {"error": item.error, "artifact_ref": item.artifact_ref}
                    for item in prior_failures
                ],
            }
        infra_failures = [
            failed
            for failed in failures
            if is_infrastructure_failure(failed.error)
        ]
        attempts = [
            InfrastructureAttempt(
                task_id=failed.task_id,
                repeat_index=repeat,
                attempt_index=index,
                error=str(failed.error),
                retryable=is_retryable_infrastructure_error(failed.error),
                category=classify_failure(failed.error).value,
                cost_tokens=failed.cost_tokens,
                cost_usd=failed.cost_usd,
                input_tokens=failed.input_tokens,
                output_tokens=failed.output_tokens,
                cache_read_tokens=failed.cache_read_tokens,
                cache_write_tokens=failed.cache_write_tokens,
                actual_usd=failed.actual_usd,
                actual_usd_status=failed.actual_usd_status,
                actual_usd_source=failed.actual_usd_source,
                artifact_ref=failed.artifact_ref,
            )
            for index, failed in enumerate(infra_failures)
        ]
        attempts.extend(
            InfrastructureAttempt(
                task_id=score.task_id,
                repeat_index=repeat,
                attempt_index=len(attempts) + index,
                error=attempt["error"],
                retryable=is_retryable_infrastructure_error(attempt["error"]),
                category=attempt["category"],
                artifact_ref=score.artifact_ref,
                internal_provider_retry=True,
                source=attempt.get("source"),
            )
            for index, attempt in enumerate(
                internal_provider_retry_attempts(score.provider_events)
            )
        )
        history = list(prior_attempts.get(key, []))
        if history:
            usage = aggregate_usage([score, *history])
            score.cost_tokens = usage["total_tokens"]
            score.cost_usd += sum(item.cost_usd for item in history)
            score.input_tokens = usage["input_tokens"]
            score.output_tokens = usage["output_tokens"]
            score.cache_read_tokens = usage["cache_read_tokens"]
            score.cache_write_tokens = usage["cache_write_tokens"]
            score.actual_usd = usage["actual_usd"]
            score.actual_usd_status = usage["actual_usd_status"]
            score.actual_usd_source = usage["actual_usd_source"]
            score.mechanism_evidence = {
                **score.mechanism_evidence,
                "resumed_infrastructure_attempt_count": len(history),
            }
        return score, [*history, *attempts]

    def persist(item, outcome: EvaluationOutcome) -> None:
        key = work_key(item)
        if outcome_callback is not None and key not in resumed:
            outcome_callback(key, outcome)

    workers = max(1, cfg.eval_workers)
    if workers == 1 or len(work) <= 1:
        outcomes = []
        for item in work:
            outcome = invoke(item)
            persist(item, outcome)
            outcomes.append(outcome)
    else:
        if mutable_harness:
            raise ValueError("mutable_harness cannot be evaluated concurrently")
        with ThreadPoolExecutor(max_workers=min(workers, len(work))) as pool:
            futures = {
                pool.submit(invoke, item): index
                for index, item in enumerate(work)
            }
            indexed_outcomes: dict[int, EvaluationOutcome] = {}
            for future in as_completed(futures):
                index = futures[future]
                item = work[index]
                outcome = future.result()
                persist(item, outcome)
                indexed_outcomes[index] = outcome
            outcomes = [indexed_outcomes[index] for index in range(len(work))]
    raw = [outcome[0] for outcome in outcomes]
    infra_attempts = [
        attempt for _, attempts in outcomes for attempt in attempts
    ]
    cells = [
        EvaluationCell(
            task_id=s.task_id,
            repeat_index=s.repeat_index,
            reward=(
                s.reward
                if not s.error
                or classify_failure(s.error) is FailureDisposition.AGENT
                else None
            ),
            cost_tokens=s.cost_tokens,
            cost_usd=s.cost_usd,
            input_tokens=s.input_tokens,
            output_tokens=s.output_tokens,
            cache_read_tokens=s.cache_read_tokens,
            cache_write_tokens=s.cache_write_tokens,
            actual_usd=s.actual_usd,
            actual_usd_status=s.actual_usd_status,
            actual_usd_source=s.actual_usd_source,
            guard_violations=s.guard_violations,
            error=s.error,
            agent_error=s.agent_error,
            artifact_ref=s.artifact_ref,
            mechanism_evidence=s.mechanism_evidence,
        )
        for s in raw
    ]
    if reps == 1:
        return raw, cells, infra_attempts
    by_id: dict[str, list[TaskScore]] = {}
    for s in raw:
        by_id.setdefault(s.task_id, []).append(s)
    return (
        [_collapse_repeats(tid, group) for tid, group in by_id.items()],
        cells,
        infra_attempts,
    )


def _collect_scores(
    tasks,
    score_one,
    cfg: RunConfig,
    *,
    mutable_harness: bool = False,
    repeats: int | None = None,
):
    """Compatibility wrapper returning collapsed scores only."""
    scores, _, _ = _collect_scores_with_cells(
        tasks, score_one, cfg, mutable_harness=mutable_harness, repeats=repeats
    )
    return scores


def aggregate_value(
    scores: list[TaskScore],
    cfg: RunConfig,
    cells: list[EvaluationCell] | None = None,
    infra_attempts: list[InfrastructureAttempt] | None = None,
    excluded_task_ids: set[str] | None = None,
    *,
    include_penalties: bool | None = None,
) -> Evaluation:
    """V_S(A), eq (4)."""
    if not scores:
        return Evaluation(
            value=0.0,
            mean_reward=0.0,
            mean_cost=0.0,
            mean_guard=0.0,
            cells=cells or [],
            infra_attempts=infra_attempts or [],
        )
    if (
        cells is None
        and infra_attempts is None
        and excluded_task_ids is None
        and include_penalties is not False
    ):
        n = len(scores)
        mean_reward = sum(s.reward for s in scores) / n
        mean_cost = sum(min(1.0, s.cost_tokens / cfg.task_token_budget) for s in scores) / n
        mean_guard = sum(min(1.0, s.guard_violations) for s in scores) / n
        value = mean_reward - cfg.lam * mean_cost - cfg.rho * mean_guard
        usage = aggregate_usage(scores)
        return Evaluation(
            value=value,
            mean_reward=mean_reward,
            mean_cost=mean_cost,
            mean_guard=mean_guard,
            scores=scores,
            total_tokens=usage["total_tokens"],
            total_usd=sum(s.cost_usd for s in scores),
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            cache_read_tokens=usage["cache_read_tokens"],
            cache_write_tokens=usage["cache_write_tokens"],
            actual_usd=usage["actual_usd"],
            actual_usd_status=usage["actual_usd_status"],
            actual_usd_source=usage["actual_usd_source"],
            scored_task_count=n,
            total_task_count=n,
        )

    explicit_excluded = set(excluded_task_ids or ())
    invalid_ids = {
        score.task_id
        for score in scores
        if is_task_invalid_failure(score.error)
    } | explicit_excluded
    scored_scores = [
        score
        for score in scores
        if (
            not score.error
            or classify_failure(score.error) is FailureDisposition.AGENT
        )
        and score.task_id not in invalid_ids
    ]
    n = len(scored_scores)
    mean_reward = sum(s.reward for s in scored_scores) / n if n else 0.0
    mean_cost = (
        sum(
            min(1.0, s.cost_tokens / cfg.task_token_budget)
            for s in scored_scores
        )
        / n
        if n
        else 0.0
    )
    mean_guard = (
        sum(min(1.0, s.guard_violations) for s in scored_scores) / n
        if n
        else 0.0
    )
    value = (
        mean_reward - cfg.lam * mean_cost - cfg.rho * mean_guard
        if include_penalties
        else mean_reward
    )
    usage = aggregate_usage(scores)
    return Evaluation(
        value=value,
        mean_reward=mean_reward,
        mean_cost=mean_cost,
        mean_guard=mean_guard,
        scores=scores,
        cells=cells or [],
        infra_attempts=infra_attempts or [],
        total_tokens=usage["total_tokens"],
        total_usd=sum(s.cost_usd for s in scores),
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        cache_read_tokens=usage["cache_read_tokens"],
        cache_write_tokens=usage["cache_write_tokens"],
        actual_usd=usage["actual_usd"],
        actual_usd_status=usage["actual_usd_status"],
        actual_usd_source=usage["actual_usd_source"],
        scored_task_count=len(scored_scores),
        total_task_count=len(scores),
        excluded_infra_task_count=sum(
            is_infrastructure_failure(score.error) for score in scores
        ),
        excluded_invalid_task_count=len(invalid_ids),
        excluded_invalid_task_ids=sorted(invalid_ids),
    )


def reaggregate_evaluation(
    evaluation: Evaluation,
    cfg: RunConfig,
    *,
    excluded_task_ids: set[str],
) -> Evaluation:
    """Recompute score statistics on a shared valid-task denominator.

    Raw cells, errors, attempts, and spend remain attached for auditability.
    """
    return aggregate_value(
        evaluation.scores,
        cfg,
        evaluation.cells,
        evaluation.infra_attempts,
        excluded_task_ids=excluded_task_ids,
        include_penalties=False,
    )


def evaluate_harness(
    harness_dir: Path,
    tasks: list,
    model_or_cfg: Any = None,
    cfg_or_repeats: Any = None,
    mutable_harness: bool = False,
    *,
    model: Any = None,
    cfg: RunConfig | None = None,
    repeats: int | None = None,
    resume_outcomes: Mapping[EvaluationOutcomeKey, EvaluationOutcome] | None = None,
    prior_infra_attempts: Mapping[
        EvaluationOutcomeKey, list[InfrastructureAttempt]
    ] | None = None,
    outcome_callback: Callable[
        [EvaluationOutcomeKey, EvaluationOutcome], None
    ] | None = None,
) -> Evaluation:
    """Evaluate a native CLI-agent harness over container-isolated tasks."""
    del mutable_harness, model
    if not is_cli_agent_dir(harness_dir):
        raise ValueError(
            f"native runtime requires kind='cli-agent': {harness_dir}"
        )

    effective_cfg = cfg if cfg is not None else (
        model_or_cfg if isinstance(model_or_cfg, RunConfig) else cfg_or_repeats
    )
    if not isinstance(effective_cfg, RunConfig):
        raise TypeError(
            f"expected RunConfig for CLI-agent evaluation, got {effective_cfg!r}"
        )
    effective_repeats = (
        repeats
        if repeats is not None
        else (
            int(cfg_or_repeats)
            if isinstance(model_or_cfg, RunConfig)
            and cfg_or_repeats is not None
            and not isinstance(cfg_or_repeats, RunConfig)
            else None
        )
    )
    return _evaluate_cli_agent(
        harness_dir,
        tasks,
        effective_cfg,
        repeats=effective_repeats,
        resume_outcomes=resume_outcomes,
        prior_infra_attempts=prior_infra_attempts,
        outcome_callback=outcome_callback,
    )


def _evaluate_cli_agent(
    harness_dir: Path,
    tasks: list,
    cfg: RunConfig,
    repeats: int | None = None,
    *,
    resume_outcomes: Mapping[EvaluationOutcomeKey, EvaluationOutcome] | None = None,
    prior_infra_attempts: Mapping[
        EvaluationOutcomeKey, list[InfrastructureAttempt]
    ] | None = None,
    outcome_callback: Callable[
        [EvaluationOutcomeKey, EvaluationOutcome], None
    ] | None = None,
) -> Evaluation:
    """Evaluate a CLI-agent harness (real agent in a sandbox) over tasks."""
    from .task_agent import run_cli_agent

    def score_one(task) -> TaskScore:
        res = run_cli_agent(harness_dir, task, cfg)
        error = getattr(res, "error", None)
        raw_reward = getattr(res, "reward", None)
        if raw_reward is None:
            if not error:
                error = "infra: missing reward from task agent"
            reward = 0.0
        else:
            reward = float(raw_reward)
        input_tokens = int(getattr(res, "input_tokens", 0) or 0)
        output_tokens = int(getattr(res, "output_tokens", 0) or 0)
        cache_read_tokens = int(getattr(res, "cache_read_tokens", 0) or 0)
        cache_write_tokens = int(getattr(res, "cache_write_tokens", 0) or 0)
        estimated_usd = price_usage_for(
            cfg,
            cfg.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            total_tokens=res.tokens,
        )
        return TaskScore(
            task_id=res.task_id,
            reward=reward,
            cost_tokens=res.tokens,
            cost_usd=estimated_usd,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            actual_usd=getattr(res, "actual_usd", None),
            actual_usd_status=getattr(
                res, "actual_usd_status", "missing_price"
            ),
            actual_usd_source=getattr(res, "actual_usd_source", None),
            guard_violations=len(res.guard_violations),
            tests_passed=res.passed,
            tests_total=res.total,
            error=error,
            agent_error=getattr(res, "agent_error", None),
            artifact_ref=(res.artifacts.trial_dir if res.artifacts else None),
            mechanism_evidence=res.mechanism_evidence,
            provider_events=list(getattr(res, "events", [])),
        )

    scores, cells, infra_attempts = _collect_scores_with_cells(
        tasks,
        score_one,
        cfg,
        repeats=repeats,
        resume_outcomes=resume_outcomes,
        prior_infra_attempts=prior_infra_attempts,
        outcome_callback=outcome_callback,
    )
    return aggregate_value(
        scores, cfg, cells, infra_attempts, include_penalties=False
    )
