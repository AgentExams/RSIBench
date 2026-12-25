"""Forward completion of a Pi source round accepted but never committed.

``run_pi_source_round`` accepts a candidate in two separated steps.  First the
controller *atomically* moves ``refs/rsibench/accepted`` and rewrites
``controller/state.json``, which is what makes generation ``N`` the accepted
harness.  Only afterwards does the round runner commit the round: it promotes
the accepted target evidence, freezes ``agent_rN``, appends the ledger row, and
writes ``rounds/round-NN/decision.json``.

Anything that raises between those two steps leaves a state no resume trigger
owns:

* ``controller/state.json``          accepted at generation ``N``
* ``records/round-NN/candidate.json``  ``status: "accepted"``
* ``records/round-NN/performance-gate/decision.json``  ``passed: true``
* ``rounds/round-NN/decision.json``  **absent**
* ``agent_rN``                        **absent**
* no ledger row for ``N``
* ``training/current.json``           still naming generation ``N-1``

Measured on an earlier ``environment-learning`` cell,
where ``_promote_targeted_training_evidence`` raised on a clean-subset
acceptance (fixed in 2849a3e1) *after* ``controller.accept()`` had already
banked generation 2.  Every graceful trigger reports "nothing to resume":
there is no ``result.search.json``, no pending TRAIN journal (round ``N``
reused its predecessor's evidence, so it never wrote one), no interrupted
``editing`` candidate (the candidate is ``accepted``), and finalization never
started.  ``--retry-training-infrastructure`` therefore died in
``_prepare_pi_source_crash_resume``.

The recovery is *forward*, not a rewind.  Round ``N``'s gate spend is already
paid -- on the measured cell, three physical gate attempts totalling 105
rollouts and ~$2.09k -- and every input the commit tail needs is on disk:
the gate evidence names the promoted tasks and their archived rollouts, the
gate attempt results carry the per-attempt token/dollar/rollout totals, and
``pi-meta-process.json`` carries the Meta spend.  So this module replays the
commit tail from those artifacts rather than discarding the round and re-buying
it, and the resumed run restarts at round ``N+1``.

Rewinding is the alternative and is deliberately not what this does: it would
throw away a round the controller has already declared accepted, and the
accepted generation is what the *next* Meta round edits, so a rewind also
changes the science, not just the bill.

Membership is fail-closed.  ``commit_replay_plan`` admits only the exact
signature above, cross-checks the candidate, the gate decision and the
controller's own git refs against each other, and refuses anything that a
different trigger already owns.  The archived audit manifest under
``audit/pi-source-commit-resume/attempt-NN/`` records every reconstructed
field with the artifact it came from.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..types import RoundRecord


class CommitResumeError(RuntimeError):
    """The attempt does not carry an accepted-but-uncommitted round."""


@dataclass(frozen=True)
class CommitReplayPlan:
    """One accepted round that only needs its commit tail written."""

    round_no: int
    generation: int
    accepted_commit: str
    parent_commit: str
    candidate_id: str
    gate_evidence_ref: Path
    prior_evidence_ref: Path
    prior_rollout_root: Path
    modules: tuple[str, ...]
    train_task_ids: tuple[str, ...]
    gate_attempt_refs: tuple[Path, ...]


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CommitResumeError(f"invalid recovery artifact {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CommitResumeError(f"recovery artifact is not an object: {path}")
    return value


def _inside(path: Path, run_dir: Path, *, label: str) -> Path:
    """Resolve an artifact reference and require it to live in this attempt.

    Every reconstructed field is read out of a JSON file that stores absolute
    paths.  A reference escaping the attempt would let this recovery promote
    another run's evidence into this cell's accepted pool.
    """
    resolved = Path(str(path)).resolve()
    try:
        resolved.relative_to(run_dir.resolve())
    except ValueError as exc:
        raise CommitResumeError(f"{label} is outside the attempt: {resolved}") from exc
    return resolved


def _decision_rounds(run_dir: Path) -> list[int]:
    rounds = []
    for path in sorted((run_dir / "pi-source-evolution" / "rounds").glob("round-*/decision.json")):
        suffix = path.parent.name.removeprefix("round-")
        if not suffix.isdigit():
            raise CommitResumeError(f"unreadable Pi source round directory: {path.parent}")
        rounds.append(int(suffix))
    return rounds


def _ledger_rounds(path: Path) -> list[int]:
    if not path.is_file():
        raise CommitResumeError(f"commit recovery ledger is missing: {path}")
    rounds = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except ValueError as exc:
            raise CommitResumeError(f"invalid ledger row in {path}: {exc}") from exc
        rounds.append(int(value.get("round", 0) or 0))
    return rounds


def commit_replay_plan(run_dir: Path | str, *, expected_steps: int) -> CommitReplayPlan:
    """Validate that ``run_dir`` holds exactly one accepted, uncommitted round.

    Raises :class:`CommitResumeError` for every other shape, including the
    states the other resume triggers own.  Nothing is mutated.
    """
    root = Path(run_dir).resolve()
    source = root / "pi-source-evolution"
    controller = source / "controller"
    if not (controller / "state.json").is_file():
        raise CommitResumeError(f"not a Pi source attempt: {controller}")
    # A written result means the search already concluded; reopening it here
    # would rewrite a published verdict.  Those states belong to the
    # finalization and target-validation triggers.
    for name in ("result.json", "result.search.json"):
        if (root / name).is_file():
            raise CommitResumeError(
                f"commit recovery requires an attempt with no {name}"
            )

    decisions = _decision_rounds(root)
    if decisions != list(range(1, len(decisions) + 1)):
        raise CommitResumeError("Pi source decisions are not contiguous")
    round_no = len(decisions) + 1
    if round_no > int(expected_steps):
        raise CommitResumeError(
            f"round {round_no} is beyond the configured {expected_steps} steps"
        )

    state = _json(controller / "state.json")
    generation = int(state.get("generation") or 0)
    candidate_id = f"round-{round_no:02d}"
    # The controller records the accepted candidate by id.  Requiring it to be
    # *this* round is what separates an uncommitted acceptance from a round that
    # was rejected (accepted_candidate still names an earlier round).
    if str(state.get("accepted_candidate") or "") != candidate_id:
        raise CommitResumeError(
            "controller state does not name this round as the accepted candidate: "
            f"{state.get('accepted_candidate')!r}"
        )
    if generation != round_no:
        # Generations advance one per accepted round, and every round of this
        # cell's history so far was accepted.  A mismatch means the history has
        # rejections in it and the mapping cannot be assumed.
        raise CommitResumeError(
            f"accepted generation {generation} does not match round {round_no}"
        )
    accepted_commit = str(state.get("accepted_commit") or "")
    if not accepted_commit:
        raise CommitResumeError("controller state has no accepted commit")

    record_root = controller / "records" / candidate_id
    candidate = _json(record_root / "candidate.json")
    if candidate.get("status") != "accepted":
        raise CommitResumeError(
            f"round {round_no} candidate is not accepted: {candidate.get('status')!r}"
        )
    if str(candidate.get("source_commit") or "") != accepted_commit:
        raise CommitResumeError(
            "accepted candidate commit disagrees with controller state"
        )
    parent_commit = str(candidate.get("base_commit") or "")
    if not parent_commit:
        raise CommitResumeError("accepted candidate has no base commit")

    if (root / f"agent_r{round_no}").exists():
        raise CommitResumeError(
            f"round {round_no} already froze its harness; nothing to complete"
        )
    for relative in ("meta_workspace/ledger.jsonl", "audit/ledger.full.jsonl"):
        rows = _ledger_rounds(root / relative)
        if round_no in rows:
            raise CommitResumeError(
                f"round {round_no} already has a ledger row in {relative}"
            )
        if rows != decisions:
            raise CommitResumeError(
                f"ledger rounds {rows} disagree with committed decisions {decisions}"
            )

    gate = _json(record_root / "performance-gate" / "decision.json")
    if gate.get("passed") is not True:
        raise CommitResumeError(f"round {round_no} performance gate did not pass")
    if str(gate.get("source_commit") or "") != accepted_commit:
        raise CommitResumeError("performance gate commit disagrees with controller state")
    gate_evidence = _inside(
        Path(str(gate.get("evidence_ref") or "")), root, label="gate evidence"
    )
    if not gate_evidence.is_file():
        raise CommitResumeError(f"gate evidence is missing: {gate_evidence}")

    validation = None
    for path in sorted(record_root.glob("validation-attempt-*/validation.json")):
        value = _json(path)
        if value.get("passed") is True and value.get("source_commit") == accepted_commit:
            validation = value
    if validation is None:
        raise CommitResumeError(
            f"round {round_no} has no passed source validation for {accepted_commit[:12]}"
        )
    modules = tuple(str(item) for item in validation.get("modules") or [])
    if any(module.startswith("SHARED_") for module in modules):
        # A shared-resource acceptance materializes a harness handoff and calls
        # ``state.adopt`` rather than ``state.generation = t``.  Replaying that
        # is a different, larger reconstruction than this module performs, and
        # guessing at it would publish a harness the round never produced.
        raise CommitResumeError(
            "commit recovery does not cover shared-resource acceptances: "
            + ", ".join(modules)
        )

    # The training cache must still name the *parent* generation: that is the
    # proof the promoter never completed.  If it already names the accepted
    # commit the tail partially ran and this recovery would double-promote.
    cache = _json(source / "training" / "current.json")
    if str(cache.get("source_commit") or "") != parent_commit:
        raise CommitResumeError(
            "training cache does not name the parent generation: "
            f"{cache.get('source_commit')!r}"
        )
    prior_evidence = _inside(
        Path(str(cache.get("evidence_ref") or "")), root, label="training evidence"
    )
    if not prior_evidence.is_file():
        raise CommitResumeError(f"prior training evidence is missing: {prior_evidence}")
    prior = _json(prior_evidence)
    prior_rollouts = _inside(
        Path(str(prior.get("rollout_root") or "")), root, label="prior rollout root"
    )
    if not prior_rollouts.is_dir():
        raise CommitResumeError(f"prior rollout root is missing: {prior_rollouts}")
    accepted_training = source / "archive" / f"round-{round_no:02d}" / "accepted-training"
    if accepted_training.exists():
        # ``_promote_targeted_training_evidence`` refuses to overwrite it, and
        # its presence means the promoter got far enough to copy rollouts.
        raise CommitResumeError(
            f"accepted training archive already exists: {accepted_training}"
        )

    cache_decision = _json(source / "rounds" / f"round-{round_no:02d}" / "training-cache-decision.json")
    train_task_ids = tuple(str(item) for item in cache_decision.get("training_task_ids") or [])
    if not train_task_ids:
        raise CommitResumeError(f"round {round_no} recorded no training task ids")
    evidence_ids = tuple(
        str(item) for item in (prior.get("evaluation") or {}).get("task_ids") or []
    )
    if set(train_task_ids) != set(evidence_ids):
        raise CommitResumeError(
            "round training task ids disagree with the reused training evidence"
        )

    attempts = tuple(
        _inside(path, root, label="gate attempt result")
        for path in sorted(
            (source / "archive" / f"round-{round_no:02d}" / "candidates" / candidate_id)
            .glob("attempt-*/target-validation/result.json")
        )
    )
    if not attempts:
        raise CommitResumeError(f"round {round_no} archived no gate attempt results")
    if gate_evidence not in attempts:
        raise CommitResumeError(
            "gate evidence is not one of the archived gate attempts"
        )
    return CommitReplayPlan(
        round_no=round_no,
        generation=generation,
        accepted_commit=accepted_commit,
        parent_commit=parent_commit,
        candidate_id=candidate_id,
        gate_evidence_ref=gate_evidence,
        prior_evidence_ref=prior_evidence,
        prior_rollout_root=prior_rollouts,
        # ``evidence_ids`` is the order the training pool was evaluated in and
        # the order the promoter sorts trajectories by; the cache decision's
        # list is the gate's target order and must not be substituted.
        train_task_ids=evidence_ids,
        modules=modules,
        gate_attempt_refs=attempts,
    )


def reconstruct_round_record(
    run_dir: Path | str,
    plan: CommitReplayPlan,
    *,
    provenance: dict[str, Any],
    budget_tokens: int,
) -> tuple[RoundRecord, dict[str, Any]]:
    """Rebuild round ``N``'s :class:`RoundRecord` from its paid artifacts.

    Returns the record and a per-field provenance map naming the artifact each
    reconstructed value came from, which the audit manifest stores verbatim.

    Only the fields the round runner itself derives from artifacts are rebuilt.
    The two the runner takes from live process state are handled explicitly:
    ``tokens_spent``/``usd_spent`` come from the Meta process record (the only
    durable copy of the meter delta), and ``budget_remaining`` is recomputed the
    way :class:`~rsibench.usage.UsageMeter` clamps it.
    """
    from .round import _gate_mean_difference, _gate_scores
    from ..training_batch import training_evidence_from_json

    root = Path(run_dir).resolve()
    source = root / "pi-source-evolution"
    record_root = source / "controller" / "records" / plan.candidate_id
    gate = _json(record_root / "performance-gate" / "decision.json")
    prior = _json(plan.prior_evidence_ref)
    _generation, _source_round, training = training_evidence_from_json(prior)

    record = RoundRecord(
        round=plan.round_no,
        select="train",
        provenance=dict(provenance),
        train_task_ids=list(training.task_ids),
        selection_task_ids=[],
        selection_source="full_train",
    )
    record.train_mean_reward = training.mean_reward
    record.train_clean_trajectories = training.clean_trajectories
    record.train_infra_errors = training.unresolved_infra_attempts
    record.train_physical_infra_attempts = training.physical_infra_attempts
    record.train_recovered_infra_attempts = training.recovered_infra_attempts
    record.train_invalid_task_ids = list(training.invalid_task_ids)
    record.train_evidence_ref = str(plan.prior_evidence_ref)
    record.train_evidence_reused = True
    record.note = "reused accepted-commit training evidence"

    record.accepted = True
    record.decision_reason = "accepted"
    record.acceptance_rule = (
        "direct_full_training_pass1_screen_then_pass3_two_task_lift_no_severe_regression"
    )
    record.meta_summary = str(gate.get("reason") or "")
    record.d_t = _gate_mean_difference(str(plan.gate_evidence_ref))
    current_score, candidate_score = _gate_scores(str(plan.gate_evidence_ref))

    # Rebuild the per-attempt list from the archived gate results.  The runner
    # sums the same three quantities off the live ``PerformanceGateDecision``
    # objects, and each one is stored per attempt: ``candidate_evaluation``
    # carries the tokens and dollars, and its ``cells`` are the paid rollouts.
    attempts: list[dict[str, Any]] = []
    for path in plan.gate_attempt_refs:
        value = _json(path)
        evaluation = value.get("candidate_evaluation")
        evaluation = evaluation if isinstance(evaluation, dict) else {}
        cells = evaluation.get("cells")
        cells = cells if isinstance(cells, list) else []
        contaminated = bool(value.get("contaminated_task_ids"))
        salvage = value.get("contamination_salvage")
        salvaged = bool(
            isinstance(salvage, dict)
            and salvage.get("applied") is True
            and salvage.get("contaminated_task_ids")
        )
        attempts.append(
            {
                "passed": bool(value.get("passed")),
                "evidence_ref": str(path),
                "feedback_ref": str(path.parent / "meta-review-feedback.md"),
                "reason": str(value.get("reason") or ""),
                "target_task_ids": [str(i) for i in value.get("target_task_ids") or []],
                "eligible_target_task_ids": [
                    str(i) for i in value.get("eligible_target_task_ids") or []
                ],
                "anchor_task_ids": [str(i) for i in value.get("anchor_task_ids") or []],
                "evaluated_task_ids": [
                    str(i) for i in value.get("evaluated_task_ids") or []
                ],
                # Mirrors the gate's own expression: an attempt counts as a
                # candidate iteration when it produced a candidate evaluation
                # that was either clean or salvaged onto a clean subset.
                "candidate_iteration": (
                    1 if cells and (not contaminated or salvaged) else 0
                ),
                "physical_gate_attempt": int(value.get("physical_gate_attempt") or 0),
                "candidate_rollouts": len(cells),
                "archive_root": str(path.parent.parent),
            }
        )
        record.task_agent_tokens += int(evaluation.get("total_tokens") or 0)
        record.task_agent_usd += float(evaluation.get("total_usd") or 0.0)
        record.physical_train_rollouts += len(cells)

    final_attempt = attempts[-1]
    record.meta_selection = {
        "mode": "pi_source_direct_evolution",
        "causal_components": [],
        "treatment": "direct",
        "candidate_id": plan.candidate_id,
        "status": "accepted",
        "source_commit": plan.accepted_commit,
        "accepted_generation": plan.generation,
        "validation_score": None,
        "current_score": current_score,
        "candidate_score": candidate_score,
        "rejection_owner": None,
        "runtime_package_root": str(gate.get("runtime_package_root") or "") or None,
        "modules": list(plan.modules),
        "candidate_self_test": None,
        "performance_gate": {
            key: final_attempt[key]
            for key in (
                "passed",
                "evidence_ref",
                "reason",
                "target_task_ids",
                "eligible_target_task_ids",
                "anchor_task_ids",
                "evaluated_task_ids",
                "candidate_iteration",
                "physical_gate_attempt",
                "archive_root",
            )
        },
        "performance_gate_executed": True,
        "performance_attempts": attempts,
        "post_validation_reviews": [],
    }
    record.selection_task_ids = list(final_attempt["target_task_ids"])

    meta_tokens = 0
    meta_usd = 0.0
    meta_refs: list[str] = []
    for path in sorted(record_root.glob("meta-attempt-*/pi-meta-process.json")):
        value = _json(path)
        meta_tokens += int(value.get("total_tokens") or 0)
        meta_usd += float(value.get("cost_usd") or 0.0)
        meta_refs.append(str(path))
    if not meta_refs:
        raise CommitResumeError(
            f"round {plan.round_no} has no Meta process record to price"
        )
    record.tokens_spent = meta_tokens
    record.usd_spent = meta_usd
    # ``UsageMeter.remaining`` is ``max(0, budget_tokens - tokens_spent)`` over
    # the *whole* run, so recompute it from every committed round plus the smoke
    # gate rather than this round alone.
    spent = meta_tokens
    smoke = source / "meta-agent-smoke-gate.json"
    if smoke.is_file():
        spent += int(_json(smoke).get("meta_agent_tokens") or 0)
    for path in sorted((source / "rounds").glob("round-*/decision.json")):
        spent += int(_json(path).get("tokens_spent") or 0)
    record.budget_remaining = max(0, int(budget_tokens) - spent)

    evidence = {
        "train_evidence": str(plan.prior_evidence_ref),
        "gate_decision": str(record_root / "performance-gate" / "decision.json"),
        "gate_attempts": [str(path) for path in plan.gate_attempt_refs],
        "meta_process": meta_refs,
        "d_t": record.d_t,
        "current_score": current_score,
        "candidate_score": candidate_score,
        "task_agent_tokens": record.task_agent_tokens,
        "task_agent_usd": record.task_agent_usd,
        "physical_train_rollouts": record.physical_train_rollouts,
        "tokens_spent": record.tokens_spent,
        "usd_spent": record.usd_spent,
        "budget_remaining": record.budget_remaining,
    }
    return record, evidence


def archive_commit_replay(
    run_dir: Path | str, plan: CommitReplayPlan, *, evidence: dict[str, Any]
) -> Path:
    """Record the recovery under ``audit/pi-source-commit-resume/attempt-NN``.

    Written *before* anything is promoted, so a crash mid-completion leaves the
    intent on disk rather than an unexplained mutation.  A copy of the
    pre-recovery training cache goes beside it: that file is the one signal
    ``commit_replay_plan`` uses to prove the promoter never ran, and the
    completion rewrites it.
    """
    root = Path(run_dir).resolve()
    audit_root = root / "audit" / "pi-source-commit-resume"
    attempt = 1 + len([path for path in audit_root.glob("attempt-*") if path.is_dir()])
    audit = audit_root / f"attempt-{attempt:02d}"
    audit.mkdir(parents=True, exist_ok=False)
    cache = root / "pi-source-evolution" / "training" / "current.json"
    if cache.is_file():
        shutil.copy2(cache, audit / "training-current.before.json")
    payload = {
        "schema_version": 1,
        "kind": "accepted_round_commit_completion",
        "round": plan.round_no,
        "generation": plan.generation,
        "candidate_id": plan.candidate_id,
        "accepted_commit": plan.accepted_commit,
        "parent_commit": plan.parent_commit,
        "modules": list(plan.modules),
        "gate_evidence_ref": str(plan.gate_evidence_ref),
        "prior_evidence_ref": str(plan.prior_evidence_ref),
        "prior_rollout_root": str(plan.prior_rollout_root),
        "reconstructed_from": evidence,
        "policy": (
            "complete_accepted_round_forward_from_paid_gate_evidence_then_"
            "resume_at_next_round"
        ),
    }
    (audit / "resume.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return audit
