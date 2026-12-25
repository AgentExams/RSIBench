"""Shared dataclasses and enums for RSIBench."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from .failure_policy import (
    FailureDisposition,
    classify_failure,
    is_infrastructure_failure,
    is_task_invalid_failure,
)


class StartingState(str, Enum):
    """Paper section 1, "Starting states"."""

    ZERO = "zero"
    OPEN = "open"


class FeedbackCondition(str, Enum):
    """Paper appendix A.3, eqs (12)-(14)."""

    NO_UPDATE = "no_update"
    ACCEPTED_ONLY = "accepted_only"
    ACCEPTED_LEDGER = "accepted_ledger"


#: Harness decomposition H_t = (P_t, T_t, S_t, R_t, O_t, V_t, Q_t), eq (2).
MECHANISMS: tuple[str, ...] = (
    "planner",        # P: planning / orchestration
    "tools",          # T: tool wrappers
    "skills",         # S: skills / templates
    "memory",         # R: memory / retrieval
    "observation",    # O: observation and state management
    "verifier",       # V: verifier / test-selection logic
    "update_policy",  # Q: update / rollback policy
)


class BudgetExhausted(Exception):
    """Raised when the interaction budget B_t reaches zero."""


@dataclass
class Completion:
    """One model response with token usage.

    `truncated` is set when the provider stopped at the token cap. Reasoning
    models can spend the entire cap on hidden reasoning and return empty
    text; distinguishing that from a malformed reply keeps the guard
    taxonomy honest.
    """

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    truncated: bool = False


@dataclass
class RunResult:
    """Result of a sandboxed subprocess."""

    stdout: str
    stderr: str
    returncode: int
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


@dataclass
class GuardReport:
    """Outcome of the guard checks Gamma(A*_t, S_t), eq (9)."""

    passed: bool
    violations: list[str] = field(default_factory=list)

    @classmethod
    def ok(cls) -> "GuardReport":
        return cls(passed=True)

    @classmethod
    def fail(cls, *violations: str) -> "GuardReport":
        return cls(passed=False, violations=list(violations))


@dataclass
class TaskScore:
    """Score r_i(A) = e_i(tau_i(A)) for one task trajectory, eq (3)."""

    task_id: str
    reward: float                 # in [0, 1]
    cost_tokens: int = 0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    # Subsets of ``input_tokens``, never additive.
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    actual_usd: float | None = None
    actual_usd_status: str = "missing_price"
    actual_usd_source: str | None = None
    guard_violations: int = 0
    tests_passed: int = 0
    tests_total: int = 0
    error: str | None = None
    agent_error: str | None = None
    repeat_index: int = 0
    artifact_ref: str | None = None
    mechanism_evidence: dict[str, Any] = field(default_factory=dict)
    provider_events: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class EvaluationCell:
    """Uncollapsed task-by-repeat observation used for statistical replay."""

    task_id: str
    repeat_index: int
    reward: float | None
    cost_tokens: int = 0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    # Subsets of ``input_tokens``, never additive.
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    actual_usd: float | None = None
    actual_usd_status: str = "missing_price"
    actual_usd_source: str | None = None
    guard_violations: int = 0
    error: str | None = None
    agent_error: str | None = None
    artifact_ref: str | None = None
    mechanism_evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class InfrastructureAttempt:
    """Failed physical attempt excluded from the logical scored repeat."""

    task_id: str
    repeat_index: int
    attempt_index: int
    error: str
    retryable: bool
    category: str = "unknown"
    cost_tokens: int = 0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    # Subsets of ``input_tokens``, never additive.
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    actual_usd: float | None = None
    actual_usd_status: str = "missing_price"
    actual_usd_source: str | None = None
    artifact_ref: str | None = None
    internal_provider_retry: bool = False
    source: str | None = None


@dataclass
class Evaluation:
    """Measured value V_S(A) of an agent on a task set S, eq (4)."""

    value: float
    mean_reward: float
    mean_cost: float      # normalized cost term C-bar_S(A)
    mean_guard: float     # guard failure term G-bar_S(A)
    scores: list[TaskScore] = field(default_factory=list)
    cells: list[EvaluationCell] = field(default_factory=list)
    infra_attempts: list[InfrastructureAttempt] = field(default_factory=list)
    total_tokens: int = 0
    total_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    # Subsets of ``input_tokens``, never additive.
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    actual_usd: float | None = None
    actual_usd_status: str = "missing_price"
    actual_usd_source: str | None = None
    scored_task_count: int = 0
    total_task_count: int = 0
    excluded_infra_task_count: int = 0
    excluded_invalid_task_count: int = 0
    excluded_invalid_task_ids: list[str] = field(default_factory=list)

    def rewards_by_task(self) -> dict[str, float]:
        return {
            s.task_id: s.reward
            for s in self.scores
            if not s.error
            or classify_failure(s.error) is FailureDisposition.AGENT
        }

    def scores_by_task(self) -> dict[str, "TaskScore"]:
        return {s.task_id: s for s in self.scores}

    def errored_tasks(self) -> list[str]:
        """task_ids whose trajectory failed due to non-agent errors."""
        return [
            s.task_id for s in self.scores
            if s.error
            and not is_task_invalid_failure(s.error)
            and classify_failure(s.error) is not FailureDisposition.AGENT
        ]

    def invalid_tasks(self) -> list[str]:
        """Tasks excluded by an explicit benchmark-invalid failure."""
        task_ids = set(self.excluded_invalid_task_ids)
        task_ids.update(
            score.task_id
            for score in self.scores
            if is_task_invalid_failure(score.error)
        )
        task_ids.update(
            cell.task_id
            for cell in self.cells
            if is_task_invalid_failure(cell.error)
        )
        return sorted(task_ids)

    def agent_failed_tasks(self) -> dict[str, str]:
        """Scored low outcomes caused by agent/harness behavior, not infra."""
        return {
            score.task_id: str(score.agent_error or score.error)
            for score in self.scores
            if score.agent_error
            or (
                score.error
                and classify_failure(score.error) is FailureDisposition.AGENT
            )
        }

    def infra_contaminated_tasks(self) -> list[str]:
        """Tasks whose terminal logical repeat has no valid score."""
        task_ids = {
            cell.task_id
            for cell in self.cells
            if is_infrastructure_failure(cell.error)
        }
        task_ids.update(
            s.task_id for s in self.scores if is_infrastructure_failure(s.error)
        )
        return sorted(task_ids)

    def infra_error_rate(self) -> float:
        eligible = [
            cell for cell in self.cells
            if not is_task_invalid_failure(cell.error)
        ]
        if not eligible:
            return 0.0
        return sum(is_infrastructure_failure(cell.error) for cell in eligible) / len(eligible)

    def recovered_infra_attempts(self) -> int:
        terminal = {
            (cell.task_id, cell.repeat_index)
            for cell in self.cells
            if is_infrastructure_failure(cell.error)
        }
        return sum(
            (attempt.task_id, attempt.repeat_index) not in terminal
            for attempt in self.infra_attempts
        )


@dataclass
class Proposal:
    """A parsed self-improvement proposal Delta_t^(k), eq (6)."""

    round: int
    index: int                            # k within the group of K proposals
    raw_text: str
    files: dict[str, str] = field(default_factory=dict)
    deletes: list[str] = field(default_factory=list)
    renames: dict[str, str] = field(default_factory=dict)
    summary: str = ""
    mechanisms: list[str] = field(default_factory=list)
    parse_error: str | None = None
    causal_findings: dict[str, Any] | None = None
    causal_manifest: dict[str, Any] | None = None

    @property
    def valid(self) -> bool:
        return self.parse_error is None and bool(self.files or self.deletes or self.renames)


@dataclass
class ProposalOutcome:
    """Ledger entry (Delta_t, d_t, alpha_t), eqs (13)-(14)."""

    round: int
    index: int
    summary: str
    mechanisms: list[str]
    diff_stat: str
    d_t: float | None            # None when guards reject before validation
    accepted: bool
    guard: GuardReport
    advantage: float | None = None   # GRPO-style a_t^(k), eq (18)
    decision_reason: str = ""
    statistics: dict[str, Any] = field(default_factory=dict)
    artifact_refs: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> "ProposalOutcome":
        data = dict(value)
        guard = data.get("guard")
        if not isinstance(guard, dict):
            raise ValueError("proposal outcome guard must be an object")
        data["guard"] = GuardReport(**guard)
        return cls(**data)


@dataclass
class CandidateTrainingRecord:
    proposal_index: int
    task_ids: list[str] = field(default_factory=list)
    mean_reward: float = 0.0
    clean_trajectories: int = 0
    infra_errors: int = 0
    physical_infra_attempts: int = 0
    recovered_infra_attempts: int = 0
    total_tokens: int = 0
    per_task_rewards: dict[str, float] = field(default_factory=dict)
    invalid_task_ids: list[str] = field(default_factory=list)

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> "CandidateTrainingRecord":
        return cls(**value)


@dataclass
class RoundRecord:
    """Everything measured during one RSI round t."""

    round: int
    train_task_ids: list[str] = field(default_factory=list)
    train_mean_reward: float = 0.0
    train_clean_trajectories: int = 0
    train_infra_errors: int = 0
    train_physical_infra_attempts: int = 0
    train_recovered_infra_attempts: int = 0
    train_invalid_task_ids: list[str] = field(default_factory=list)
    train_contamination_salvage: dict[str, Any] | None = None
    train_evidence_reused: bool = False
    train_evidence_ref: str | None = None
    physical_train_rollouts: int = 0
    select: str = "test"
    provenance: dict[str, Any] = field(default_factory=dict)
    candidate_training: list[CandidateTrainingRecord] = field(default_factory=list)
    meta_attempts: list[dict[str, Any]] = field(default_factory=list)
    meta_infra_contaminated: bool = False
    meta_summary: str = ""
    meta_selection: dict[str, Any] = field(default_factory=dict)
    selection_source: str = ""
    selection_task_ids: list[str] = field(default_factory=list)
    selection_invalid_task_ids: list[str] = field(default_factory=list)
    selection_current_cached: bool = False
    selection_current: float | None = None
    selection_candidate: float | None = None
    validation_score: float | None = None
    # Legacy alias fields kept for existing synthetic validation logs.
    val_task_ids: list[str] = field(default_factory=list)
    val_current: float | None = None
    val_candidate: float | None = None
    d_t: float | None = None               # eq (8)
    accepted: bool = False                 # alpha_t, eq (9)
    acceptance_rule: str = ""
    decision_reason: str = ""
    threshold: float | None = None
    statistical_decision: dict[str, Any] = field(default_factory=dict)
    outcomes: list[ProposalOutcome] = field(default_factory=list)
    tokens_spent: int = 0
    usd_spent: float = 0.0
    task_agent_tokens: int = 0
    task_agent_usd: float = 0.0
    task_agent_input_tokens: int = 0
    task_agent_output_tokens: int = 0
    task_agent_cache_read_tokens: int = 0
    task_agent_cache_write_tokens: int = 0
    budget_remaining: int = 0
    test_value: float | None = None        # V_Dtest(A_{t+1}) when curve enabled
    fatal_infrastructure_error: str | None = None
    note: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> "RoundRecord":
        data = dict(value)
        candidates = data.get("candidate_training", [])
        outcomes = data.get("outcomes", [])
        if not isinstance(candidates, list) or not isinstance(outcomes, list):
            raise ValueError("round candidate_training/outcomes must be lists")
        data["candidate_training"] = [
            CandidateTrainingRecord.from_json(item) for item in candidates
        ]
        data["outcomes"] = [ProposalOutcome.from_json(item) for item in outcomes]
        return cls(**data)

    def to_ledger_json(self) -> dict[str, Any]:
        """Agent-visible round feedback without held-out task identities."""
        value = self.to_json()
        value.pop("selection_task_ids", None)
        return value
