"""End-to-end orchestration for one evidence-driven Pi source candidate."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from ..failure_policy import is_meta_budget_exhaustion
from .evolution import (
    CandidateEditContext,
    CandidateOutcome,
    PiSourceEvolution,
)
from ..counterfactual_gate import (
    CounterfactualGateError,
    build_incremental_counterfactual_contract,
    validate_candidate_uses_findings,
    validate_counterfactual_findings,
)
from .learning import (
    validate_causal_admission,
    validate_strategy_against_history,
)
from .meta_protocol import (
    MetaSourcePostReviewRequest,
    MetaSourcePostReviewResponse,
    MetaSourceSubmissionError,
    MetaSourceEditRequest,
    MetaSourceEditResponse,
    build_post_review_request,
    build_request,
    post_review_response_json_schema,
    write_protocol_bundle,
)
from .archive import archive_protocol_records, write_reflection_files


MetaAdapter = Callable[[MetaSourceEditRequest, Path], Mapping[str, Any]]


@runtime_checkable
class MeteredMetaAdapter(Protocol):
    """Edit adapters that report model spend, including failed submissions."""

    last_tokens: int
    last_cost_usd: float


@runtime_checkable
class CausalReviewAdapter(MeteredMetaAdapter, Protocol):
    last_duration_seconds: float

    def review_candidate(
        self, request: MetaSourcePostReviewRequest, review_root: Path, /
    ) -> Mapping[str, Any]: ...


def _candidate_order(value: str) -> tuple[int, str]:
    match = re.search(r"(?:round|candidate)[-_]?(\d+)", value)
    return (int(match.group(1)) if match else 10**9, value)


def _prior_counterfactual_state(
    records: Path, current_candidate_id: str
) -> tuple[Mapping[str, Any] | None, tuple[str, ...]]:
    """Return the latest archived findings and tasks whose evidence changed."""

    roots = [
        item
        for item in records.iterdir()
        if item.is_dir()
        and item.name != current_candidate_id
        and (item / "candidate.json").is_file()
    ] if records.is_dir() else []
    for root in sorted(roots, key=lambda item: _candidate_order(item.name), reverse=True):
        findings_paths = sorted(
            root.glob("meta-attempt-*/counterfactual-findings.json"),
            key=lambda item: _candidate_order(item.parent.name),
            reverse=True,
        )
        findings: Mapping[str, Any] | None = None
        for path in findings_paths:
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, TypeError, ValueError):
                continue
            if isinstance(loaded, Mapping):
                findings = loaded
                break
        if findings is None:
            continue
        refresh: set[str] = set()
        try:
            candidate = json.loads(
                (root / "candidate.json").read_text(encoding="utf-8")
            )
        except (OSError, TypeError, ValueError):
            candidate = {}
        # Rejection leaves both the accepted runtime and its training evidence
        # unchanged.  The gate/review becomes hypothesis feedback for the next
        # round, while the expensive per-task findings remain valid.  Only an
        # accepted candidate invalidates findings for tasks rescored under the
        # newly accepted runtime.
        if isinstance(candidate, Mapping) and candidate.get("status") == "accepted":
            for decision_path in root.glob(
                "performance-gate/attempt-*/decision.json"
            ):
                try:
                    decision = json.loads(
                        decision_path.read_text(encoding="utf-8")
                    )
                except (OSError, TypeError, ValueError):
                    continue
                if not isinstance(decision, Mapping):
                    continue
                refresh.update(
                    str(item) for item in decision.get("target_task_ids") or []
                )
        return findings, tuple(sorted(refresh))
    return None, ()


@dataclass(frozen=True)
class PerformanceGateDecision:
    passed: bool
    evidence_ref: str
    reason: str
    feedback_ref: str | None = None
    target_task_ids: tuple[str, ...] = ()
    eligible_target_task_ids: tuple[str, ...] = ()
    anchor_task_ids: tuple[str, ...] = ()
    evaluated_task_ids: tuple[str, ...] = ()
    candidate_iteration: int = 0
    physical_gate_attempt: int = 1
    total_tokens: int = 0
    total_usd: float = 0.0
    candidate_rollouts: int = 0
    archive_root: str | None = None
    incumbent_score: float | None = None
    candidate_score: float | None = None
    incumbent_cached: bool = False
    task_agent_tokens: int = 0
    task_agent_usd: float = 0.0


PerformanceGate = Callable[[CandidateOutcome, Path], PerformanceGateDecision]


_NON_TRIGGER_EVIDENCE_PREFIXES = (
    "pi_source_runtime",
    "shared_module_activation",
    "session_path",
    "session_paths",
    "extensions_loaded",
    "skills_loaded",
    "load_errors",
)
_GENERIC_TRIGGER_WORDS = {
    "call",
    "calls",
    "event",
    "events",
    "evidence",
    "runtime",
    "successful",
    "verified",
}


def _nested_mechanism_value(
    evidence: Mapping[str, Any], dotted_key: str
) -> tuple[bool, Any]:
    value: Any = evidence
    for segment in dotted_key.split("."):
        if not segment or not isinstance(value, Mapping) or segment not in value:
            return False, None
        value = value[segment]
    return True, value


def _is_observed_trigger_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value > 0
    if isinstance(value, (str, list, tuple, dict)):
        return bool(value)
    return False


def _runtime_trigger_gate_errors(
    response: MetaSourcePostReviewResponse,
    *,
    evidence: Mapping[str, Any],
    target_task_ids: Sequence[str],
    manifest: Mapping[str, Any],
) -> tuple[str, ...]:
    """Validate claimed runtime-trigger citations against controller evidence."""

    if response.decision != "accept" and response.score_judgment != "causal_improvement":
        return ()
    evaluation = evidence.get("candidate_evaluation")
    cells = evaluation.get("cells") if isinstance(evaluation, Mapping) else None
    if not isinstance(cells, list):
        return ("candidate evaluation has no controller-owned rollout cells",)
    indexed_cells: dict[tuple[str, int], Mapping[str, Any]] = {}
    for cell in cells:
        if not isinstance(cell, Mapping):
            continue
        task_id = cell.get("task_id")
        repeat_index = cell.get("repeat_index")
        if isinstance(task_id, str) and isinstance(repeat_index, int):
            indexed_cells[(task_id, repeat_index)] = cell

    mechanism_text = " ".join(
        str(manifest.get(field) or "")
        for field in ("root_cause", "mechanism", "why_this_component")
    ).lower()
    mechanism_words = set(re.findall(r"[a-z0-9]+", mechanism_text))
    targets = set(target_task_ids)
    errors: list[str] = []
    valid_citations = 0
    for index, citation in enumerate(response.runtime_trigger_evidence):
        task_id = str(citation["task_id"])
        repeat_index = int(citation["repeat_index"])
        key = str(citation["mechanism_evidence_key"])
        label = f"runtime_trigger_evidence[{index}]"
        if task_id not in targets:
            errors.append(f"{label} cites undeclared target task {task_id}")
            continue
        cell = indexed_cells.get((task_id, repeat_index))
        if cell is None:
            errors.append(f"{label} cites missing candidate rollout {task_id}/{repeat_index}")
            continue
        if key.startswith(_NON_TRIGGER_EVIDENCE_PREFIXES):
            errors.append(f"{label} key {key} proves loading, not runtime triggering")
            continue
        mechanism_evidence = cell.get("mechanism_evidence")
        if not isinstance(mechanism_evidence, Mapping):
            errors.append(f"{label} rollout has no mechanism_evidence")
            continue
        found, value = _nested_mechanism_value(mechanism_evidence, key)
        if not found:
            errors.append(f"{label} key {key} is absent from controller evidence")
            continue
        if not _is_observed_trigger_value(value):
            errors.append(f"{label} key {key} has non-trigger value {value!r}")
            continue
        key_words = set(re.findall(r"[a-z0-9]+", key.lower())) - _GENERIC_TRIGGER_WORDS
        if key_words and mechanism_words.isdisjoint(key_words):
            errors.append(
                f"{label} key {key} is not linked to the declared mechanism text"
            )
            continue
        valid_citations += 1
    if valid_citations == 0 and not errors:
        errors.append("causal acceptance requires at least one observed runtime trigger")
    return tuple(errors)


def _candidate_source_load_gate_errors(
    *,
    evidence: Mapping[str, Any],
    target_task_ids: Sequence[str],
    candidate_commit: str,
) -> tuple[str, ...]:
    """Prove that target rollouts loaded the exact compiled source candidate."""

    evaluation = evidence.get("candidate_evaluation")
    cells = evaluation.get("cells") if isinstance(evaluation, Mapping) else None
    if not isinstance(cells, list):
        return ("candidate evaluation has no controller-owned rollout cells",)
    targets = set(target_task_ids)
    relevant = [
        cell
        for cell in cells
        if isinstance(cell, Mapping) and cell.get("task_id") in targets
    ]
    if not relevant:
        return ("candidate evaluation has no declared target rollout cells",)
    errors: list[str] = []
    for cell in relevant:
        task_id = str(cell.get("task_id"))
        repeat_index = cell.get("repeat_index")
        label = f"candidate rollout {task_id}/{repeat_index}"
        mechanism_evidence = cell.get("mechanism_evidence")
        runtime = (
            mechanism_evidence.get("pi_source_runtime")
            if isinstance(mechanism_evidence, Mapping)
            else None
        )
        if not isinstance(runtime, Mapping):
            errors.append(f"{label} has no pi_source_runtime load evidence")
            continue
        if runtime.get("verified") is not True:
            errors.append(f"{label} did not verify the Pi source runtime")
        observed_commit = runtime.get("source_commit")
        if observed_commit != candidate_commit:
            errors.append(
                f"{label} loaded source commit {observed_commit!r}, expected "
                f"{candidate_commit!r}"
            )
    return tuple(errors)


@dataclass(frozen=True)
class PostValidationReviewDecision:
    decision: str
    implementation_judgment: str
    behavior_judgment: str
    score_judgment: str
    failure_disposition: str
    runtime_trigger_evidence: tuple[Mapping[str, Any], ...]
    rationale: str
    next_direction: str
    reflection_ref: str
    total_tokens: int = 0
    total_usd: float = 0.0
    duration_seconds: float = 0.0


@dataclass(frozen=True)
class CandidateSelfTestResult:
    task_id: str
    reward: float | None
    error: str | None
    evidence_ref: str
    feedback_ref: str
    total_tokens: int
    total_usd: float


CandidateSelfTest = Callable[[CandidateOutcome, Path], CandidateSelfTestResult]


class CandidateSelfTestExecutionError(RuntimeError):
    """The fixed training-task diagnostic could not be executed or recorded."""


@dataclass(frozen=True)
class SourceEvolutionRoundResult:
    candidate_id: str
    status: str
    reason: str
    source_commit: str | None
    generation: int | None
    runtime_package_root: Path | None
    gate: PerformanceGateDecision | None
    # A source/build/smoke validation failure is a zero-scored invalid
    # modification.  It is deliberately distinct from a valid build rejected
    # later by the paired benchmark performance gate.
    validation_score: float | None = None
    rejection_owner: str | None = None
    modules: tuple[str, ...] = ()
    self_test: CandidateSelfTestResult | None = None
    performance_attempts: tuple[PerformanceGateDecision, ...] = ()
    post_validation_reviews: tuple[PostValidationReviewDecision, ...] = ()


class PiSourceMetaRunner:
    """Connect a model adapter to the Git/build/gate controller.

    The adapter receives a request plus an output directory.  It may modify the
    request's candidate worktree and must return a protocol response mapping.
    It never receives authority to commit, accept, reject, or run ablations.
    """

    def __init__(self, controller: PiSourceEvolution, adapter: MetaAdapter) -> None:
        if controller.module_registry is None:
            raise ValueError("Pi source Meta runner requires a module registry")
        self.controller = controller
        self.adapter = adapter
        self.meta_tokens_spent = 0
        self.meta_usd_spent = 0.0

    def run_candidate(
        self,
        candidate_id: str,
        *,
        failure_evidence: Sequence[str],
        counterfactual_refresh_task_ids: Sequence[str] = (),
        performance_gate: PerformanceGate,
        max_repair_attempts: int = 3,
        qualification_task: Mapping[str, Any] | None = None,
        candidate_self_test: CandidateSelfTest | None = None,
        accept_on_gate_pass: bool = True,
        wall_clock_seconds: int | None = None,
        max_performance_attempts: int = 1,
        post_validation_review: bool = True,
        direct_mode: bool = False,
        causal_findings: bool | None = None,
        full_training_gate: bool | None = None,
        replay_candidate: CandidateOutcome | None = None,
    ) -> SourceEvolutionRoundResult:
        if max_performance_attempts < 1:
            raise ValueError("max_performance_attempts must be positive")
        # Component ablation: `direct_mode` remains the legacy all-or-nothing
        # switch; the explicit flags override it so direct mode can adopt
        # individual causal treatments (see rsibench/causal_components.py).
        use_findings = (
            (not direct_mode) if causal_findings is None else bool(causal_findings)
        )
        full_train_gate = (
            bool(direct_mode) if full_training_gate is None else bool(full_training_gate)
        )
        candidate_record = self.controller.records / candidate_id / "candidate.json"
        if replay_candidate is None and candidate_record.is_file():
            try:
                interrupted = json.loads(candidate_record.read_text(encoding="utf-8"))
            except (OSError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"cannot inspect existing candidate record {candidate_record}: {exc}"
                ) from exc
            if interrupted.get("status") == "editing":
                # A process may be stopped after the Meta-agent consumed its shared
                # deadline but before the round decision was checkpointed.  Starting
                # a fresh worktree or replaying the edit would create a second
                # scientific candidate in the same round.  Fail the interrupted
                # candidate closed, keep the accepted source unchanged, and let the
                # outer round controller persist the rejection and advance.
                failure_path = (
                    self.controller.records
                    / candidate_id
                    / "meta-runtime-failure.json"
                )
                failure_path.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "failure_owner": "meta_runtime",
                            "error_type": "InterruptedMetaCandidate",
                            "error": (
                                "candidate was interrupted before its round decision; "
                                "resume rejects it without replaying the Meta edit"
                            ),
                            "accepted_commit_unchanged": self.controller.accepted_commit(),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                rejected_commit = self.controller.reject(
                    candidate_id, reason="meta_runtime_interrupted"
                )
                return SourceEvolutionRoundResult(
                    candidate_id,
                    "meta_runtime_failed",
                    "InterruptedMetaCandidate: prior Meta edit was stopped before checkpoint",
                    rejected_commit,
                    None,
                    None,
                    None,
                    None,
                    "meta_runtime",
                )
        begin_candidate = getattr(self.adapter, "begin_candidate", None)
        end_candidate = getattr(self.adapter, "end_candidate", None)
        deadline_started = False
        budget = int(
            wall_clock_seconds
            or getattr(self.adapter, "timeout_seconds", 1200)
            or 1200
        )
        if replay_candidate is None:
            self.controller.create_candidate(candidate_id)
        elif not self.controller.candidate_worktree(candidate_id).is_dir():
            raise RuntimeError("replayed candidate worktree is missing")
        baseline = json.loads(
            (self.controller.root / "baseline.json").read_text(encoding="utf-8")
        )
        effective_failure_evidence = tuple(str(item) for item in failure_evidence)
        supplemental_evidence: list[str] = []
        if not use_findings:
            counterfactual_contract = {
                "schema_version": 1,
                "policy": "direct_full_training_search",
                "required_tasks": [],
                "refresh_tasks": [],
                "carried_findings": [],
            }
        else:
            prior_findings, prior_refresh_task_ids = _prior_counterfactual_state(
                self.controller.records, candidate_id
            )
            refresh_task_ids = tuple(
                sorted(
                    {
                        *(str(item) for item in prior_refresh_task_ids),
                        *(str(item) for item in counterfactual_refresh_task_ids),
                    }
                )
            )
            counterfactual_contract = build_incremental_counterfactual_contract(
                effective_failure_evidence,
                prior_findings=prior_findings,
                refresh_task_ids=refresh_task_ids,
            )
        counterfactual_seed = (
            self.controller.records / candidate_id / "counterfactual-findings-seed.json"
        )
        counterfactual_seed.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "findings": counterfactual_contract.get("carried_findings", []),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        evolution_history: Mapping[str, Any] = {}
        training_analysis: Mapping[str, Any] = {}
        for item in effective_failure_evidence:
            evidence_path = Path(str(item))
            if not evidence_path.is_file():
                continue
            try:
                loaded = json.loads(evidence_path.read_text(encoding="utf-8"))
            except (OSError, TypeError, ValueError):
                continue
            if not isinstance(loaded, Mapping):
                continue
            if evidence_path.name == "evolution-history.json":
                evolution_history = loaded
            elif (
                evidence_path.name == "index.json"
                and loaded.get("analysis_method")
                and isinstance(loaded.get("task_details"), list)
            ):
                training_analysis = loaded

        def edit(context: CandidateEditContext) -> str:
            previous_submission_path = None
            if context.attempt > 1:
                previous_submission_path = (
                    self.controller.records
                    / candidate_id
                    / f"meta-attempt-{context.attempt - 1:02d}"
                    / "response.json"
                )
            request = build_request(
                candidate_id=candidate_id,
                attempt=context.attempt,
                candidate_worktree=context.worktree,
                accepted_commit=context.accepted_commit,
                baseline=baseline,
                registry=self.controller.module_registry,
                failure_evidence=(
                    effective_failure_evidence + tuple(supplemental_evidence)
                ),
                feedback_path=context.feedback_path,
                previous_submission_path=previous_submission_path,
                qualification_task=qualification_task,
            )
            attempt_root = (
                self.controller.records
                / candidate_id
                / f"meta-attempt-{context.attempt:02d}"
            )
            write_protocol_bundle(
                attempt_root,
                request=request,
                registry=self.controller.module_registry,
            )
            (attempt_root / "counterfactual-contract.json").write_text(
                json.dumps(counterfactual_contract, ensure_ascii=False, indent=2)
                + "\n",
                encoding="utf-8",
            )
            try:
                raw = self.adapter(request, attempt_root)
            finally:
                # Model usage is real spend even when protocol parsing fails.
                if isinstance(self.adapter, MeteredMetaAdapter):
                    self.meta_tokens_spent += self.adapter.last_tokens
                    self.meta_usd_spent += self.adapter.last_cost_usd
            response = MetaSourceEditResponse.from_mapping(raw)
            (attempt_root / "response.json").write_text(
                json.dumps(response.to_json(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            if response.manifest is not None:
                self.controller.record_candidate_manifest(
                    candidate_id, response.manifest
                )
                resolved_manifest = self.controller.resolve_candidate_manifest(
                    candidate_id
                )
                # Qualification proves only that the selected edit surface can
                # be changed, attributed, built, and executed.  It is discarded
                # immediately and has no performance hypothesis, so applying a
                # cross-round causal/pivot policy here would reject harmless
                # prompt/rules/skills smoke edits before TRAIN begins.
                strategy_diagnostics = (
                    ()
                    if qualification_task is not None or not use_findings
                    else validate_strategy_against_history(
                        resolved_manifest, evolution_history
                    )
                )
                if qualification_task is None and use_findings:
                    strategy_diagnostics += validate_causal_admission(
                        resolved_manifest, training_analysis
                    )
                    required_findings = counterfactual_contract.get("required_tasks")
                    if isinstance(required_findings, list) and required_findings:
                        findings_path = attempt_root / "counterfactual-findings.json"
                        try:
                            findings = json.loads(
                                findings_path.read_text(encoding="utf-8")
                            )
                        except (OSError, TypeError, ValueError):
                            strategy_diagnostics += (
                                "controller-validated counterfactual findings artifact "
                                "is missing or invalid",
                            )
                        else:
                            if not isinstance(findings, Mapping):
                                strategy_diagnostics += (
                                    "controller-validated counterfactual findings artifact "
                                    "is not a JSON object",
                                )
                            else:
                                try:
                                    normalized_findings = validate_counterfactual_findings(
                                        findings, counterfactual_contract
                                    )
                                except CounterfactualGateError as exc:
                                    strategy_diagnostics += (str(exc),)
                                else:
                                    strategy_diagnostics += validate_candidate_uses_findings(
                                        resolved_manifest.failure_evidence,
                                        resolved_manifest.evidence_basis,
                                        normalized_findings,
                                    )
                self.controller.record_candidate_strategy_validation(
                    candidate_id, strategy_diagnostics
                )
            return response.decision

        self_test_result: CandidateSelfTestResult | None = None
        gate: PerformanceGateDecision | None = None
        performance_attempts: list[PerformanceGateDecision] = []
        post_validation_reviews: list[PostValidationReviewDecision] = []
        final_review_accepted = False

        def review_performance_attempt(
            *,
            outcome: CandidateOutcome,
            gate: PerformanceGateDecision,
            performance_attempt: int,
        ) -> PostValidationReviewDecision:
            """Return frozen train evidence to the same recursive Meta-agent."""

            adapter = self.adapter
            if not isinstance(adapter, CausalReviewAdapter) or not callable(adapter.review_candidate):
                raise TypeError(
                    f"{type(self.adapter).__name__} must implement review_candidate for causal review "
                    "and report its token usage, cost and duration"
                )
            archive_root = (
                Path(gate.archive_root).resolve()
                if gate.archive_root
                else self.controller.records
                / candidate_id
                / "performance-gate"
                / f"attempt-{performance_attempt:02d}"
            )
            archive_root.mkdir(parents=True, exist_ok=True)
            protocol_paths = archive_protocol_records(
                self.controller.records / candidate_id,
                archive_root,
                meta_attempt=outcome.attempts,
            )
            evidence_path = Path(gate.evidence_ref).resolve()
            evidence: Mapping[str, Any] = {}
            if evidence_path.is_file():
                try:
                    loaded = json.loads(evidence_path.read_text(encoding="utf-8"))
                except (OSError, TypeError, ValueError):
                    loaded = None
                if isinstance(loaded, Mapping):
                    evidence = loaded
            source_archive = evidence.get("archived_candidate_source")
            archived_rollouts = evidence.get("archived_candidate_rollouts")
            archive_paths = {
                "attempt_root": str(archive_root),
                "candidate_source": source_archive,
                "baseline_rollouts": list(
                    evidence.get("archived_baseline_rollouts") or []
                ),
                "candidate_rollouts": archived_rollouts or [],
                "target_validation_result": str(evidence_path),
                "target_validation_feedback": gate.feedback_ref,
                "eligible_target_task_ids": list(
                    gate.eligible_target_task_ids
                ),
                "anchor_task_ids": list(gate.anchor_task_ids),
                "evaluated_task_ids": list(gate.evaluated_task_ids),
                "submission_records": protocol_paths,
                "post_review_output": str(archive_root / "post-review"),
            }
            manifest = self.controller.candidate_manifest(candidate_id)
            manifest_modules = set(manifest.modules if manifest is not None else ())
            source_load_gate_enforced = any(
                module.startswith("PI_SRC_") for module in manifest_modules
            )
            shared_counter_gate_enforced = any(
                module.startswith("SHARED_") for module in manifest_modules
            )
            request = build_post_review_request(
                candidate_id=candidate_id,
                performance_attempt=performance_attempt,
                candidate_worktree=self.controller.candidate_worktree(candidate_id),
                accepted_commit=self.controller.accepted_commit(),
                candidate_commit=str(outcome.source_commit or ""),
                gate_passed=gate.passed,
                gate_reason=gate.reason,
                target_task_ids=gate.target_task_ids,
                archive_paths=archive_paths,
                manifest=manifest.to_json() if manifest is not None else {},
            )
            review_root = archive_root / "post-review"
            try:
                raw_review = adapter.review_candidate(request, review_root)
            finally:
                self.meta_tokens_spent += adapter.last_tokens
                self.meta_usd_spent += adapter.last_cost_usd
            parsed = MetaSourcePostReviewResponse.from_mapping(raw_review)
            source_load_gate_errors = (
                _candidate_source_load_gate_errors(
                    evidence=evidence,
                    target_task_ids=(
                        gate.evaluated_task_ids or gate.target_task_ids
                    ),
                    candidate_commit=str(outcome.source_commit or ""),
                )
                if source_load_gate_enforced and parsed.decision == "accept"
                else ()
            )
            trigger_gate_errors = (
                _runtime_trigger_gate_errors(
                    parsed,
                    evidence=evidence,
                    target_task_ids=gate.target_task_ids,
                    manifest=manifest.to_json() if manifest is not None else {},
                )
                if shared_counter_gate_enforced
                else ()
            )
            admission_errors = source_load_gate_errors + trigger_gate_errors
            trigger_gate_report = {
                "schema_version": 1,
                "enforced": source_load_gate_enforced or shared_counter_gate_enforced,
                "policy": (
                    "shared_counter_and_source_load"
                    if shared_counter_gate_enforced and source_load_gate_enforced
                    else "shared_counter"
                    if shared_counter_gate_enforced
                    else "source_load_and_trajectory_review"
                    if source_load_gate_enforced
                    else "trajectory_review"
                ),
                "source_load_gate_enforced": source_load_gate_enforced,
                "shared_counter_gate_enforced": shared_counter_gate_enforced,
                "raw_response": parsed.to_json(),
                "passed": not admission_errors,
                "errors": list(admission_errors),
            }
            if admission_errors:
                parsed = MetaSourcePostReviewResponse.from_mapping(
                    {
                        "schema_version": 1,
                        "decision": "revise",
                        "implementation_judgment": "not_triggered",
                        "behavior_judgment": "inconclusive",
                        "score_judgment": "likely_noise",
                        "failure_disposition": "measurement_inconclusive",
                        "runtime_trigger_evidence": [],
                        "rationale": (
                            "Controller mechanism admission rejected causal acceptance: "
                            + "; ".join(admission_errors)
                            + ". The evaluated rollout must load the exact source candidate; "
                            "shared-resource changes must also provide their registered "
                            "counter evidence."
                        ),
                        "next_direction": (
                            "In the same Pi session and cumulative worktree, revert or "
                            "replace the failed mechanism and verify the exact candidate "
                            "runtime on the declared training targets."
                        ),
                    }
                )
            trigger_gate_report["effective_response"] = parsed.to_json()
            reflection, _markdown = write_reflection_files(
                review_root,
                request=request.to_json(),
                response=parsed.to_json(),
            )
            (review_root / "controller-runtime-trigger-gate.json").write_text(
                json.dumps(trigger_gate_report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            (review_root / "response.schema.json").write_text(
                json.dumps(
                    post_review_response_json_schema(),
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            return PostValidationReviewDecision(
                decision=parsed.decision,
                implementation_judgment=parsed.implementation_judgment,
                behavior_judgment=parsed.behavior_judgment,
                score_judgment=parsed.score_judgment,
                failure_disposition=parsed.failure_disposition,
                runtime_trigger_evidence=parsed.runtime_trigger_evidence,
                rationale=parsed.rationale,
                next_direction=parsed.next_direction,
                reflection_ref=str(reflection.resolve()),
                total_tokens=adapter.last_tokens,
                total_usd=adapter.last_cost_usd,
                duration_seconds=adapter.last_duration_seconds,
            )
        try:
            if replay_candidate is None:
                candidate_started_epoch_ms = int(time.time() * 1000)
                candidate_deadline = time.monotonic() + budget
                candidate_deadline_epoch_ms = candidate_started_epoch_ms + budget * 1000
                if callable(begin_candidate):
                    begin_candidate(
                        wall_clock_seconds=budget,
                        candidate_deadline=candidate_deadline,
                        candidate_started_epoch_ms=candidate_started_epoch_ms,
                        candidate_deadline_epoch_ms=candidate_deadline_epoch_ms,
                    )
                    deadline_started = True
                seed_findings = getattr(
                    self.adapter, "seed_counterfactual_findings", None
                )
                if callable(seed_findings) and use_findings:
                    seed_findings(counterfactual_seed)
                outcome = self.controller.repair_until_valid(
                    candidate_id,
                    edit,
                    max_attempts=max_repair_attempts,
                )
            else:
                if replay_candidate.candidate_id != candidate_id:
                    raise RuntimeError("replayed candidate id does not match the round")
                if (
                    not replay_candidate.ready_for_performance_gate
                    or replay_candidate.validation is None
                    or replay_candidate.source_commit is None
                ):
                    raise RuntimeError("replayed candidate is not a validated gate checkpoint")
                if self.controller.accepted_commit() != json.loads(
                    candidate_record.read_text(encoding="utf-8")
                ).get("base_commit"):
                    raise RuntimeError("replayed candidate base no longer matches accepted source")
                outcome = replay_candidate
            if (
                replay_candidate is None
                and
                candidate_self_test is not None
                and qualification_task is None
                and outcome.ready_for_performance_gate
                and outcome.validation is not None
            ):
                while True:
                    runtime_package = self.controller.runtime_package_root(
                        outcome.validation
                    )
                    try:
                        self_test_result = candidate_self_test(
                            outcome, runtime_package
                        )
                    except Exception as exc:
                        raise CandidateSelfTestExecutionError(str(exc)) from exc
                    supplemental_evidence.append(self_test_result.evidence_ref)
                    remaining_attempts = max_repair_attempts - outcome.attempts
                    if remaining_attempts < 1:
                        outcome = CandidateOutcome(
                            candidate_id=outcome.candidate_id,
                            source_commit=outcome.source_commit,
                            validation=outcome.validation,
                            attempts=outcome.attempts,
                            ready_for_performance_gate=False,
                            reason="candidate_self_test_review_attempts_exhausted",
                        )
                        break
                    tested_commit = outcome.source_commit
                    outcome = self.controller.repair_until_valid(
                        candidate_id,
                        edit,
                        max_attempts=remaining_attempts,
                        start_attempt=outcome.attempts + 1,
                        initial_feedback=Path(self_test_result.feedback_ref),
                    )
                    if (
                        not outcome.ready_for_performance_gate
                        or outcome.validation is None
                    ):
                        break
                    if outcome.source_commit == tested_commit:
                        break
                    # The resumed Meta-agent revised the cumulative candidate.
                    # The new clean build must therefore execute the same fixed
                    # training task and return to that same checkpointed session
                    # before the candidate may reach the performance gate.
            if (
                qualification_task is None
                and post_validation_review
                and outcome.ready_for_performance_gate
                and outcome.validation is not None
            ):
                # Causal search gets exactly one scientifically valid candidate
                # per evolution round.  Bounded repetitions here are reserved
                # exclusively for infrastructure-contaminated evaluation of the
                # same compiled commit; they never trigger another in-round edit.
                for physical_gate_attempt in range(1, max_performance_attempts + 1):
                    runtime_package = self.controller.runtime_package_root(
                        outcome.validation
                    )
                    gate = performance_gate(outcome, runtime_package)
                    performance_attempts.append(gate)
                    attempt_root = (
                        self.controller.records
                        / candidate_id
                        / "performance-gate"
                        / f"attempt-{physical_gate_attempt:02d}"
                    )
                    attempt_root.mkdir(parents=True, exist_ok=False)
                    (attempt_root / "decision.json").write_text(
                        json.dumps(
                            {
                                "schema_version": 1,
                                "performance_attempt": (
                                    1 if gate.candidate_iteration else 0
                                ),
                                "physical_gate_attempt": physical_gate_attempt,
                                "candidate_iteration": gate.candidate_iteration,
                                "passed": gate.passed,
                                "evidence_ref": gate.evidence_ref,
                                "feedback_ref": gate.feedback_ref,
                                "reason": gate.reason,
                                "target_task_ids": list(gate.target_task_ids),
                                "eligible_target_task_ids": list(
                                    gate.eligible_target_task_ids
                                ),
                                "anchor_task_ids": list(gate.anchor_task_ids),
                                "evaluated_task_ids": list(
                                    gate.evaluated_task_ids
                                ),
                                "source_commit": outcome.source_commit,
                                "runtime_package_root": str(runtime_package),
                                "candidate_rollouts": gate.candidate_rollouts,
                                "archive_root": gate.archive_root,
                            },
                            ensure_ascii=False,
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    if gate.reason == "targeted_training_infrastructure_contaminated":
                        if physical_gate_attempt < max_performance_attempts:
                            continue
                        break
                    begin_review = getattr(
                        self.adapter, "begin_post_review_budget", None
                    )
                    if callable(begin_review):
                        begin_review()
                    review = review_performance_attempt(
                        outcome=outcome,
                        gate=gate,
                        performance_attempt=1,
                    )
                    post_validation_reviews.append(review)
                    final_review_accepted = gate.passed and review.decision == "accept"
                    (attempt_root / "post-review.json").write_text(
                        json.dumps(
                            {
                                "schema_version": 1,
                                "budget_class": "post_review_gate",
                                "decision": review.decision,
                                "implementation_judgment": review.implementation_judgment,
                                "behavior_judgment": review.behavior_judgment,
                                "score_judgment": review.score_judgment,
                                "failure_disposition": review.failure_disposition,
                                "runtime_trigger_evidence": [
                                    dict(item)
                                    for item in review.runtime_trigger_evidence
                                ],
                                "rationale": review.rationale,
                                "next_direction": review.next_direction,
                                "reflection_ref": review.reflection_ref,
                            },
                            ensure_ascii=False,
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    # Accept or reject this evolution round now.  A rejected
                    # score/review is archived in evolution history and becomes
                    # the next round's direction; it is never an unregistered
                    # second scientific candidate inside the current round.
                    break
        except Exception as exc:
            budget_exhausted = is_meta_budget_exhaustion(
                f"{type(exc).__name__}: {exc}"
            ) and not performance_attempts
            submission_failed = isinstance(exc, MetaSourceSubmissionError)
            self_test_failed = isinstance(exc, CandidateSelfTestExecutionError)
            if budget_exhausted:
                failure_owner = "meta_budget"
                failure_status = "rejected"
            elif submission_failed:
                failure_owner = "meta_submission"
                failure_status = "meta_submission_failed"
            elif self_test_failed:
                failure_owner = "candidate_self_test"
                failure_status = "candidate_self_test_failed"
            else:
                failure_owner = "meta_runtime"
                failure_status = "meta_runtime_failed"
            failure_path = (
                self.controller.records
                / candidate_id
                / (
                    "candidate-self-test-failure.json"
                    if self_test_failed
                    else "meta-runtime-failure.json"
                )
            )
            failure_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "failure_owner": failure_owner,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "accepted_commit_unchanged": self.controller.accepted_commit(),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            rejected_commit = self.controller.reject(
                candidate_id,
                reason=(
                    "meta_budget_exhausted_no_valid_modification"
                    if budget_exhausted else failure_status
                ),
            )
            return SourceEvolutionRoundResult(
                candidate_id,
                failure_status,
                (
                    "meta_budget_exhausted_no_valid_modification"
                    if budget_exhausted else f"{type(exc).__name__}: {exc}"
                ),
                rejected_commit,
                None,
                None,
                None,
                0.0
                if submission_failed and not budget_exhausted and not performance_attempts
                else None,
                failure_owner,
                self_test=self_test_result,
                performance_attempts=tuple(performance_attempts),
                post_validation_reviews=tuple(post_validation_reviews),
            )
        finally:
            if deadline_started and callable(end_candidate):
                end_candidate()
        if not outcome.ready_for_performance_gate or outcome.validation is None:
            source_validation_failed = outcome.reason in {
                "validation_attempts_exhausted",
                "source_submission_attempts_exhausted",
                "external_validation_failed",
            }
            if outcome.reason == "external_validation_failed":
                rejection_reason = "source_validation_failed_external_verdict"
            elif source_validation_failed:
                rejection_reason = "source_validation_failed_after_repair_exhaustion"
            else:
                rejection_reason = outcome.reason
            self.controller.reject(candidate_id, reason=rejection_reason)
            if source_validation_failed:
                failure_root = self.controller.records / candidate_id
                (failure_root / "source-validation-decision.json").write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "status": "source_validation_failed",
                            "rejection_owner": "source_validation",
                            "reason": rejection_reason,
                            "validation_score": 0.0,
                            "repair_attempts": outcome.attempts,
                            "failed_phase": (
                                outcome.validation.failed_phase
                                if outcome.validation is not None
                                else None
                            ),
                            "last_validation_ref": (
                                str(outcome.validation.report_path)
                                if outcome.validation is not None
                                else None
                            ),
                            "accepted_commit_unchanged": self.controller.accepted_commit(),
                            "performance_gate_executed": False,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            return SourceEvolutionRoundResult(
                candidate_id,
                "source_validation_failed" if source_validation_failed else "rejected",
                rejection_reason,
                outcome.source_commit,
                None,
                None,
                None,
                0.0 if source_validation_failed else None,
                "source_validation" if source_validation_failed else "meta_agent",
                self_test=self_test_result,
                performance_attempts=tuple(performance_attempts),
                post_validation_reviews=tuple(post_validation_reviews),
            )

        runtime_package = self.controller.runtime_package_root(outcome.validation)
        if gate is None:
            while True:
                gate = performance_gate(outcome, runtime_package)
                performance_attempts.append(gate)
                if not (
                    full_train_gate
                    and gate.reason
                    == "targeted_training_infrastructure_contaminated"
                    and len(performance_attempts) < max_performance_attempts
                ):
                    break
            if qualification_task is not None or not post_validation_review:
                # The formal pre-training qualification proves only the real
                # edit -> clean build -> CLI smoke path.  It has no downstream
                # trajectory evidence to review and its candidate is always
                # discarded.  A meta-only behavior fork likewise produces no
                # new rollout evidence.  Invoking causal post-review in either
                # case would be meaningless.
                final_review_accepted = gate.passed
            else:
                review = review_performance_attempt(
                    outcome=outcome,
                    gate=gate,
                    performance_attempt=len(performance_attempts),
                )
                post_validation_reviews.append(review)
                final_review_accepted = gate.passed and review.decision == "accept"
        gate_root = self.controller.records / candidate_id / "performance-gate"
        gate_root.mkdir(parents=True, exist_ok=True)
        (gate_root / "decision.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "passed": gate.passed,
                    "evidence_ref": gate.evidence_ref,
                    "reason": gate.reason,
                    "feedback_ref": gate.feedback_ref,
                    "target_task_ids": list(gate.target_task_ids),
                    "eligible_target_task_ids": list(
                        gate.eligible_target_task_ids
                    ),
                    "anchor_task_ids": list(gate.anchor_task_ids),
                    "evaluated_task_ids": list(gate.evaluated_task_ids),
                    "candidate_iteration": gate.candidate_iteration,
                    "physical_gate_attempt": gate.physical_gate_attempt,
                    "performance_attempts": len(performance_attempts),
                    "source_commit": outcome.source_commit,
                    "runtime_package_root": str(runtime_package),
                    "archive_root": gate.archive_root,
                    "post_review_accepted": final_review_accepted,
                    "post_review_ref": (
                        post_validation_reviews[-1].reflection_ref
                        if post_validation_reviews
                        else None
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if not gate.passed or not final_review_accepted:
            rejection_reason = (
                gate.reason
                if not gate.passed
                else "meta_post_review_rejected_causal_lift"
            )
            self.controller.reject(candidate_id, reason=rejection_reason)
            return SourceEvolutionRoundResult(
                candidate_id,
                "rejected",
                rejection_reason,
                outcome.source_commit,
                None,
                runtime_package,
                gate,
                None,
                "performance_gate",
                self_test=self_test_result,
                performance_attempts=tuple(performance_attempts),
                post_validation_reviews=tuple(post_validation_reviews),
            )
        if not accept_on_gate_pass:
            self.controller.reject(candidate_id, reason="qualification_passed")
            return SourceEvolutionRoundResult(
                candidate_id,
                "qualified",
                gate.reason,
                outcome.source_commit,
                None,
                runtime_package,
                gate,
                modules=outcome.validation.modules,
                self_test=self_test_result,
                performance_attempts=tuple(performance_attempts),
                post_validation_reviews=tuple(post_validation_reviews),
            )
        generation = self.controller.accept(
            outcome,
            performance_gate_passed=True,
            performance_gate_ref=gate.evidence_ref,
        )
        commit_accepted = getattr(performance_gate, "commit_accepted", None)
        if callable(commit_accepted):
            commit_accepted(
                source_commit=outcome.source_commit,
                generation=generation,
            )
        return SourceEvolutionRoundResult(
            candidate_id,
            "accepted",
            gate.reason,
            outcome.source_commit,
            generation,
            runtime_package,
            gate,
            modules=outcome.validation.modules,
            self_test=self_test_result,
            performance_attempts=tuple(performance_attempts),
            post_validation_reviews=tuple(post_validation_reviews),
        )
