"""Suite-level selection policies and fail-closed self-review decisions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .training_batch import TrainingBatchEvaluation
    from .types import GuardReport, Proposal


class SelectionMode(str, Enum):
    TEST = "test"
    SELF = "self"
    TRAIN = "train"


@dataclass(frozen=True)
class MetaSelection:
    decision: Literal["accept", "reject"]
    rationale: str
    evidence_task_ids: tuple[str, ...] = ()
    regression_risk: str = ""


def parse_meta_selection(value: Any) -> MetaSelection:
    if not isinstance(value, dict):
        raise ValueError("selection must be a JSON object")
    decision = value.get("decision")
    if decision not in {"accept", "reject"}:
        raise ValueError("selection decision must be accept or reject")
    rationale = value.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("selection rationale must be non-empty")
    ids = value.get("evidence_task_ids", [])
    if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
        raise ValueError("selection evidence_task_ids must be strings")
    risk = value.get("regression_risk", "")
    if not isinstance(risk, str):
        raise ValueError("selection regression_risk must be a string")
    return MetaSelection(
        decision=decision,
        rationale=rationale.strip(),
        evidence_task_ids=tuple(ids),
        regression_risk=risk.strip(),
    )


def build_meta_review_context(
    *,
    current: "TrainingBatchEvaluation",
    candidate: "TrainingBatchEvaluation",
    proposal: "Proposal",
    guard: "GuardReport",
    ledger_rows: list[dict[str, Any]],
    excluded_task_ids: set[str] | None = None,
) -> str:
    if list(current.task_ids) != list(candidate.task_ids):
        raise ValueError(
            "self-review requires current and candidate training task IDs "
            "to match exactly"
        )

    excluded = set(excluded_task_ids or ())
    paired_task_ids = [task_id for task_id in current.task_ids if task_id not in excluded]
    if not paired_task_ids:
        raise ValueError("self-review has no valid paired training tasks")

    def training_payload(value: "TrainingBatchEvaluation") -> dict[str, Any]:
        rewards = {
            task_id: reward
            for task_id, reward in value.rewards_by_task.items()
            if task_id not in excluded
        }
        return {
            "task_ids": list(paired_task_ids),
            "rewards_by_task": rewards,
            "mean_reward": (
                sum(rewards.values()) / len(rewards) if rewards else 0.0
            ),
            "clean_trajectories": sum(
                row.task_id not in excluded and row.error is None
                for row in value.trajectories
            ),
            "infra_errors": value.unresolved_infra_attempts,
            "physical_infra_attempts": value.physical_infra_attempts,
            "recovered_infra_attempts": value.recovered_infra_attempts,
            "total_tokens": value.total_tokens,
            "trajectories": [
                {
                    "task_id": row.task_id,
                    "reward": row.reward,
                    "error": row.error,
                    "output_excerpt": row.output_excerpt,
                    "diff": row.diff,
                    "mechanism_evidence": row.mechanism_evidence,
                }
                for row in value.trajectories
                if row.task_id not in excluded
            ],
        }

    causal_mode = isinstance(proposal.causal_manifest, dict)
    payload = {
        "evidence_protocol": (
            "causal_paired_same_batch_training_post_review"
            if causal_mode
            else "paired_same_batch_training_self_review"
        ),
        "task_ids": list(paired_task_ids),
        "current_task_ids": list(paired_task_ids),
        "candidate_task_ids": list(paired_task_ids),
        "current_training": training_payload(current),
        "candidate_training": training_payload(candidate),
        "candidate_evaluation_policy": (
            "current and candidate harnesses are run on the same scheduled "
            "training instances with the same rollout count; compare their "
            "trajectories and scores without using test evidence"
        ),
        "proposal": {
            "index": proposal.index,
            "summary": proposal.summary,
            "mechanisms": list(proposal.mechanisms),
            "changed_files": sorted(proposal.files),
            "deletes": list(proposal.deletes),
            "renames": dict(proposal.renames),
            "causal_findings": proposal.causal_findings,
            "causal_manifest": proposal.causal_manifest,
        },
        "guard": {
            "passed": guard.passed,
            "violations": list(guard.violations),
        },
        "prior_ledger": ledger_rows,
        "required_outputs": {
            "summary": "/app/review-output/summary.md",
            "selection": "/app/review-output/selection.json",
        },
    }
    if causal_mode:
        payload["causal_review_contract"] = {
            "accept_only_if": [
                "the declared source/shared mechanism is present in the candidate diff",
                "the modified runtime was actually loaded in candidate trajectories",
                "the predicted decision point is visible in declared target trajectories",
                "at least one declared target task strictly improves",
                "the full paired TRAIN mean strictly improves",
                "no all-pass regression anchor decreases",
            ],
            "reject_if": [
                "the mechanism did not trigger",
                "the score change is unsupported by the before/after trajectory contrast",
                "the candidate only correlates with a noisy score change",
            ],
        }
    return json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True)
