"""Cross-round learning artifacts and strategy guards for Pi self-evolution.

The source Meta-agent should not have to rediscover previous rejected ideas from
raw controller records.  This module turns every candidate into a compact,
falsifiable history entry and derives machine-enforced pivot constraints from
performance-gate failures.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from .modules import ChangeManifest


EVIDENCE_BASES = (
    "within_task_contrast",
    "cross_task_pattern",
    "multiple_independent_objectives",
    "runtime_failure",
    "accepted_change_followup",
)

PRIOR_ATTEMPT_DISPOSITIONS = (
    "new_direction",
    "improve_accepted",
    "rollback_and_pivot",
)

_ADVISORY_MODULES = frozenset(
    {"SHARED_PROMPT", "SHARED_RULES", "SHARED_SKILLS"}
)

_EVIDENCE_EXCERPT_CHARS = 4_000
_MAX_TIMELINE_EVENTS = 80

def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _candidate_order(value: str) -> tuple[int, str]:
    match = re.search(r"(?:round|candidate)[-_]?(\d+)", value)
    return (int(match.group(1)) if match else 10**9, value)


def _evaluation_mean(value: Mapping[str, Any] | None) -> float | None:
    if not value:
        return None
    raw = value.get("mean_reward")
    if isinstance(raw, (int, float)):
        return float(raw)
    cells = value.get("cells")
    if not isinstance(cells, list):
        return None
    rewards = [
        float(cell["reward"])
        for cell in cells
        if isinstance(cell, Mapping) and isinstance(cell.get("reward"), (int, float))
    ]
    return sum(rewards) / len(rewards) if rewards else None


def _task_outcomes(value: Mapping[str, Any] | None) -> dict[str, float]:
    if not value or not isinstance(value.get("cells"), list):
        return {}
    grouped: dict[str, list[float]] = defaultdict(list)
    for cell in value["cells"]:
        if not isinstance(cell, Mapping):
            continue
        task_id = cell.get("task_id")
        reward = cell.get("reward")
        if isinstance(task_id, str) and isinstance(reward, (int, float)):
            grouped[task_id].append(float(reward))
    return {
        task_id: sum(rewards) / len(rewards)
        for task_id, rewards in grouped.items()
        if rewards
    }


def _ordered_unique_strings(values: list[Any]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if value))


def _validation_failure_feedback(
    value: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Summarize candidate-only validation failures for the next Meta-agent.

    The full gate evidence already archives every cell and infrastructure
    attempt.  Cross-round history must expose the causal boundary directly,
    though: a clean cached baseline plus a repeatedly failing candidate repeat
    is a possible candidate-induced reliability regression, not a score delta.
    """

    if not value:
        return None
    contaminated_raw = value.get("contaminated_task_ids")
    contaminated = (
        _ordered_unique_strings(contaminated_raw)
        if isinstance(contaminated_raw, list)
        else []
    )
    if not contaminated:
        return None

    try:
        repeats = max(0, int(value.get("repeats", 0) or 0))
    except (TypeError, ValueError):
        repeats = 0
    task_scores_raw = value.get("task_scores")
    task_scores = (
        {
            str(row.get("task_id")): row
            for row in task_scores_raw
            if isinstance(row, Mapping) and row.get("task_id") is not None
        }
        if isinstance(task_scores_raw, list)
        else {}
    )
    candidate = value.get("candidate_evaluation")
    candidate = candidate if isinstance(candidate, Mapping) else {}
    cells = (
        [
            cell
            for cell in candidate.get("cells", [])
            if isinstance(cell, Mapping)
        ]
        if isinstance(candidate.get("cells"), list)
        else []
    )
    infra_attempts = (
        [
            attempt
            for attempt in candidate.get("infra_attempts", [])
            if isinstance(attempt, Mapping)
        ]
        if isinstance(candidate.get("infra_attempts"), list)
        else []
    )

    task_failures: list[dict[str, Any]] = []
    regression_suspected = False
    for task_id in contaminated:
        score = task_scores.get(task_id, {})
        baseline_rewards = list(score.get("baseline_rewards") or [])
        candidate_rewards = list(score.get("candidate_rewards") or [])
        task_cells = [
            cell for cell in cells if str(cell.get("task_id")) == task_id
        ]
        task_attempts = [
            attempt
            for attempt in infra_attempts
            if str(attempt.get("task_id")) == task_id
        ]
        failed_repeats: list[dict[str, Any]] = []
        for cell in task_cells:
            error = cell.get("error")
            if not error:
                continue
            repeat_index = cell.get("repeat_index")
            repeat_attempts = [
                attempt
                for attempt in task_attempts
                if attempt.get("repeat_index") == repeat_index
            ]
            failed_repeats.append(
                {
                    "repeat_index": repeat_index,
                    "final_error": str(error),
                    "fresh_sandbox_attempts": sum(
                        not bool(attempt.get("internal_provider_retry"))
                        for attempt in repeat_attempts
                    ),
                    "internal_provider_retry_attempts": sum(
                        bool(attempt.get("internal_provider_retry"))
                        for attempt in repeat_attempts
                    ),
                    "attempt_errors": _ordered_unique_strings(
                        [attempt.get("error") for attempt in repeat_attempts]
                    ),
                    "artifact_ref": cell.get("artifact_ref"),
                }
            )
        observed_errors = _ordered_unique_strings(
            [cell.get("error") for cell in task_cells]
            + [attempt.get("error") for attempt in task_attempts]
        )
        baseline_complete = repeats > 0 and len(baseline_rewards) == repeats
        candidate_complete = repeats > 0 and len(candidate_rewards) == repeats
        repeated_candidate_failure = any(
            int(item.get("fresh_sandbox_attempts", 0) or 0) > 1
            for item in failed_repeats
        )
        task_regression_suspected = bool(
            baseline_complete
            and not candidate_complete
            and repeated_candidate_failure
        )
        regression_suspected = regression_suspected or task_regression_suspected
        task_failures.append(
            {
                "task_id": task_id,
                "required_repeats": repeats,
                "baseline_clean_repeats": len(baseline_rewards),
                "candidate_clean_repeats": len(candidate_rewards),
                "baseline_rewards": baseline_rewards,
                "candidate_rewards": candidate_rewards,
                "failed_repeats": failed_repeats,
                "observed_errors": observed_errors,
                "candidate_reliability_regression_suspected": (
                    task_regression_suspected
                ),
            }
        )

    return {
        "classification": (
            "candidate_reliability_regression_suspected"
            if regression_suspected
            else "inconclusive_infrastructure_contamination"
        ),
        "contaminated_task_ids": contaminated,
        "task_failures": task_failures,
        "causal_interpretation": (
            "A complete cached baseline plus repeated candidate-only failures in "
            "fresh sandboxes can be caused by the candidate runtime change. Inspect "
            "the source diff and exact errors before treating this as unrelated infra."
        ),
    }


def _gate_attribution(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if not value:
        return {
            "baseline_score": None,
            "candidate_score": None,
            "delta": None,
            "partial_candidate_score": None,
            "partial_delta": None,
            "fail_to_pass": [],
            "pass_to_fail": [],
            "improved_tasks": [],
            "regressed_tasks": [],
            "validation_failure": None,
        }
    task_scores = value.get("task_scores")
    if isinstance(task_scores, list):
        usable = [row for row in task_scores if isinstance(row, Mapping)]
        baseline_values = [
            float(row["baseline_mean"])
            for row in usable
            if isinstance(row.get("baseline_mean"), (int, float))
        ]
        candidate_values = [
            float(row["candidate_mean"])
            for row in usable
            if isinstance(row.get("candidate_mean"), (int, float))
        ]
        before = {
            str(row["task_id"]): float(row["baseline_mean"])
            for row in usable
            if row.get("task_id") is not None
            and isinstance(row.get("baseline_mean"), (int, float))
        }
        after = {
            str(row["task_id"]): float(row["candidate_mean"])
            for row in usable
            if row.get("task_id") is not None
            and isinstance(row.get("candidate_mean"), (int, float))
        }
        baseline_score = (
            sum(baseline_values) / len(baseline_values) if baseline_values else None
        )
        candidate_score = (
            sum(candidate_values) / len(candidate_values) if candidate_values else None
        )
    else:
        current = value.get("current_evaluation")
        candidate = value.get("candidate_evaluation")
        current = current if isinstance(current, Mapping) else None
        candidate = candidate if isinstance(candidate, Mapping) else None
        baseline_score = _evaluation_mean(current)
        candidate_score = _evaluation_mean(candidate)
        before = _task_outcomes(current)
        after = _task_outcomes(candidate)
    fail_to_pass: list[str] = []
    pass_to_fail: list[str] = []
    improved: list[str] = []
    regressed: list[str] = []
    for task_id in sorted(set(before) & set(after)):
        if after[task_id] > before[task_id]:
            improved.append(task_id)
        elif after[task_id] < before[task_id]:
            regressed.append(task_id)
        if before[task_id] <= 0.0 and after[task_id] > 0.0:
            fail_to_pass.append(task_id)
        if before[task_id] > 0.0 and after[task_id] <= 0.0:
            pass_to_fail.append(task_id)
    validation_failure = _validation_failure_feedback(value)
    partial_candidate_score = candidate_score
    partial_delta = (
        candidate_score - baseline_score
        if baseline_score is not None and candidate_score is not None
        else None
    )
    # A candidate mean that excludes contaminated tasks is not comparable with
    # the complete cached baseline. Preserve it only as an explicitly partial
    # diagnostic and never present it to the Meta-agent as a scientific lift.
    if validation_failure is not None:
        candidate_score = None
    return {
        "baseline_score": baseline_score,
        "candidate_score": candidate_score,
        "delta": (
            candidate_score - baseline_score
            if baseline_score is not None and candidate_score is not None
            else None
        ),
        "partial_candidate_score": partial_candidate_score,
        "partial_delta": partial_delta,
        "fail_to_pass": fail_to_pass,
        "pass_to_fail": pass_to_fail,
        "improved_tasks": improved,
        "regressed_tasks": regressed,
        "validation_failure": validation_failure,
    }


def collect_evolution_history(controller_root: Path | str) -> dict[str, Any]:
    """Collect accepted and rejected candidate evidence from controller records."""

    root = Path(controller_root).resolve()
    records = root / "records"
    attempts: list[dict[str, Any]] = []
    if records.is_dir():
        candidate_roots = [
            item
            for item in records.iterdir()
            if item.is_dir() and (item / "candidate.json").is_file()
        ]
        for candidate_root in sorted(
            candidate_roots, key=lambda item: _candidate_order(item.name)
        ):
            candidate = _read_json(candidate_root / "candidate.json") or {}
            manifest = _read_json(candidate_root / "change-manifest.json")
            decision = _read_json(candidate_root / "performance-gate/decision.json")
            gate = None
            if decision and isinstance(decision.get("evidence_ref"), str):
                gate = _read_json(Path(decision["evidence_ref"]))
            performance_attempts: list[dict[str, Any]] = []
            for attempt_path in sorted(
                (candidate_root / "performance-gate").glob("attempt-*/decision.json")
            ):
                attempt_decision = _read_json(attempt_path) or {}
                attempt_gate = None
                if isinstance(attempt_decision.get("evidence_ref"), str):
                    attempt_gate = _read_json(Path(attempt_decision["evidence_ref"]))
                attempt_attribution = _gate_attribution(attempt_gate)
                post_review = _read_json(attempt_path.parent / "post-review.json")
                reflection = None
                if post_review and isinstance(post_review.get("reflection_ref"), str):
                    reflection = _read_json(Path(post_review["reflection_ref"]))
                performance_attempts.append(
                    {
                        "performance_attempt": attempt_decision.get(
                            "performance_attempt"
                        ),
                        "passed": attempt_decision.get("passed"),
                        "reason": attempt_decision.get("reason"),
                        "source_commit": attempt_decision.get("source_commit"),
                        "target_task_ids": list(
                            attempt_decision.get("target_task_ids") or []
                        ),
                        "evidence_ref": attempt_decision.get("evidence_ref"),
                        "attribution": attempt_attribution,
                        "post_validation_review": post_review,
                        "reflection": reflection,
                    }
                )
            validation = _read_json(
                candidate_root / "source-validation-decision.json"
            )
            runtime = _read_json(candidate_root / "meta-runtime-failure.json")
            attribution = _gate_attribution(gate)
            status = str(candidate.get("status") or "unknown")
            reason = str(
                candidate.get("reason")
                or (decision or {}).get("reason")
                or (validation or {}).get("reason")
                or (runtime or {}).get("error")
                or ""
            )
            performance_rejected = bool(
                decision
                and decision.get("passed") is False
                and status == "rejected"
            )
            performance_feedback = None
            if performance_rejected:
                validation_failure = attribution["validation_failure"]
                performance_feedback = {
                    "delivery": "next_round_same_recursive_meta_agent",
                    "test_trajectories_withheld": True,
                    "gate_reason": str((decision or {}).get("reason") or reason),
                    "baseline_score": attribution["baseline_score"],
                    "candidate_score": attribution["candidate_score"],
                    "delta": attribution["delta"],
                    "fail_to_pass": list(attribution["fail_to_pass"]),
                    "pass_to_fail": list(attribution["pass_to_fail"]),
                    "improved_tasks": list(attribution["improved_tasks"]),
                    "regressed_tasks": list(attribution["regressed_tasks"]),
                    "candidate_changed_files": list(
                        (manifest or {}).get("files") or []
                    ),
                    "validation_failure": validation_failure,
                    "required_response": (
                        "Read validation_failure.task_failures and compare the exact "
                        "errors with candidate_changed_files. If a clean baseline "
                        "becomes incomplete repeatedly under this candidate, revert "
                        "or redesign the implicated runtime change; do not resubmit an "
                        "equivalent patch."
                        if validation_failure is not None
                        else "Explain which prediction was falsified, then improve the "
                        "mechanism only if the measured flips still support it; "
                        "otherwise rollback and pivot to a different causal hypothesis."
                    ),
                }
            attempts.append(
                {
                    "candidate_id": candidate_root.name,
                    "status": status,
                    "reason": reason,
                    "performance_rejected": performance_rejected,
                    "validation_failed": validation is not None,
                    "meta_failed": runtime is not None,
                    "manifest": manifest,
                    "attribution": attribution,
                    "performance_attempts": performance_attempts,
                    "performance_feedback": performance_feedback,
                    "controller_record": str(candidate_root),
                }
            )

    last_accepted = -1
    for index, attempt in enumerate(attempts):
        if attempt["status"] == "accepted":
            last_accepted = index
    active_attempts = attempts[last_accepted + 1 :]
    prompt_attempts: list[dict[str, Any]] = []
    prompt_rejections: list[dict[str, Any]] = []
    for attempt in attempts:
        manifest = attempt.get("manifest")
        if not isinstance(manifest, Mapping):
            continue
        modules = {
            str(manifest.get("primary_module") or ""),
            *(
                str(item)
                for item in manifest.get("compound_modules", [])
                if isinstance(item, str)
            ),
        }
        if "SHARED_PROMPT" not in modules:
            continue
        prompt_attempts.append(attempt)
        if attempt["performance_rejected"]:
            prompt_rejections.append(attempt)

    prompt_policy = {
        "performance_attempts": len(prompt_attempts),
        "performance_rejections": len(prompt_rejections),
        "blocked_after_no_lift": bool(prompt_rejections),
        "rejected_change_ids": [
            str(
                (item.get("manifest") or {}).get("change_id")
                or item["candidate_id"]
            )
            for item in prompt_rejections
        ],
        "required_action": (
            "choose_a_non_prompt_physical_module"
            if prompt_rejections
            else "prompt_remains_eligible_with_causal_evidence"
        ),
    }
    return {
        "schema_version": 2,
        "purpose": (
            "Falsifiable cross-round memory without controller-defined semantic "
            "mechanism classes. The Meta-agent owns causal interpretation."
        ),
        "attempts": attempts,
        "active_attempts_since_last_accept": [
            item["candidate_id"] for item in active_attempts
        ],
        "prompt_policy": prompt_policy,
    }


def write_evolution_history(
    controller_root: Path | str, destination: Path | str
) -> Path:
    """Write the canonical machine- and Meta-agent-readable JSON history."""

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    value = collect_evolution_history(controller_root)
    path = destination / "evolution-history.json"
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # Older versions emitted a duplicate Markdown rendering. Remove it when a
    # reused destination is refreshed so JSON remains the only source of truth.
    (destination / "evolution-history.md").unlink(missing_ok=True)
    return path


def validate_strategy_against_history(
    manifest: ChangeManifest, history: Mapping[str, Any]
) -> tuple[str, ...]:
    """Enforce structural evidence rules and the measured prompt-loss budget."""

    diagnostics: list[str] = []
    if manifest.evidence_basis not in EVIDENCE_BASES:
        diagnostics.append(
            "manifest evidence_basis must be one of " + ", ".join(EVIDENCE_BASES)
        )
    if manifest.prior_attempt_disposition not in PRIOR_ATTEMPT_DISPOSITIONS:
        diagnostics.append(
            "manifest prior_attempt_disposition must be one of "
            + ", ".join(PRIOR_ATTEMPT_DISPOSITIONS)
        )
    if manifest.primary_module in _ADVISORY_MODULES and manifest.evidence_basis not in {
        "within_task_contrast",
        "cross_task_pattern",
        "multiple_independent_objectives",
        "accepted_change_followup",
    }:
        diagnostics.append(
            "prompt/rules/skills are advisory-only and require within-task contrast, "
            "a cross-task missing-guidance pattern, or an accepted-change follow-up; "
            "a runtime failure alone is insufficient"
        )
    prompt_policy = history.get("prompt_policy")
    if (
        isinstance(prompt_policy, Mapping)
        and bool(prompt_policy.get("blocked_after_no_lift"))
        and "SHARED_PROMPT" in manifest.modules
    ):
        diagnostics.append(
            "SHARED_PROMPT already consumed its one performance attempt without "
            "a score lift; choose one of the remaining physical modules"
        )
    return tuple(diagnostics)


def _excerpt(value: Any, *, limit: int = _EVIDENCE_EXCERPT_CHARS) -> str:
    """Return a bounded, readable representation without changing its meaning."""

    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            text = str(value)
    if len(text) <= limit:
        return text
    # Verifier failures are commonly printed last, so retain both ends.
    half = max(1, (limit - 31) // 2)
    return text[:half] + "\n... [evidence truncated] ...\n" + text[-half:]


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    values: list[str] = []
    for part in content:
        if not isinstance(part, Mapping):
            continue
        if part.get("type") == "text" and part.get("text"):
            values.append(str(part["text"]))
    return "\n".join(values)


def _trajectory_causal_packet(path: Path) -> dict[str, Any]:
    """Extract auditable decisions, actions, and observations from one Pi trace.

    This deliberately does not label a root cause.  It preserves the concrete
    evidence needed for the Meta-agent to make that causal judgement.
    """

    timeline: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    task_contract = ""
    if not path.is_file():
        return {
            "trajectory_path": str(path),
            "task_contract": "",
            "timeline": [],
            "actions": [],
            "read_error": "trajectory file is missing",
        }
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(event, Mapping) or event.get("type") != "message":
            continue
        message = event.get("message")
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("role") or "")
        content = message.get("content")
        if role == "user" and not task_contract:
            task_contract = _excerpt(_message_text(content), limit=2_000)
            continue
        if role == "assistant" and isinstance(content, list):
            for part in content:
                if not isinstance(part, Mapping):
                    continue
                part_type = str(part.get("type") or "")
                if part_type == "text" and str(part.get("text") or "").strip():
                    item = {
                        "kind": "judgment",
                        "text": _excerpt(str(part["text"]), limit=1_200),
                    }
                    actions.append(item)
                    timeline.append(item)
                elif part_type in {"toolCall", "tool_call"}:
                    item = {
                        "kind": "tool_call",
                        "tool": str(part.get("name") or "unknown"),
                        "arguments": _excerpt(part.get("arguments"), limit=1_600),
                    }
                    actions.append(item)
                    timeline.append(item)
        elif role in {"toolResult", "tool"}:
            timeline.append(
                {
                    "kind": "observation",
                    "tool": str(message.get("toolName") or message.get("name") or "unknown"),
                    "is_error": bool(message.get("isError") or message.get("is_error")),
                    "content": _excerpt(_message_text(content), limit=1_600),
                }
            )
    for index, item in enumerate(actions, start=1):
        item["action_index"] = index
    if len(timeline) > _MAX_TIMELINE_EVENTS:
        keep = _MAX_TIMELINE_EVENTS // 2
        timeline = timeline[:keep] + [
            {
                "kind": "omitted",
                "count": len(timeline) - 2 * keep,
                "reason": "bounded evidence packet; inspect raw trajectory for this interval",
            }
        ] + timeline[-keep:]
    return {
        "trajectory_path": str(path.resolve()),
        "task_contract": task_contract,
        "timeline": timeline,
        "actions": actions,
    }


def _action_signature(action: Mapping[str, Any]) -> str:
    return json.dumps(
        {
            "kind": action.get("kind"),
            "tool": action.get("tool"),
            "arguments": action.get("arguments"),
            "text": action.get("text"),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _first_action_divergence(
    failed: Mapping[str, Any], passed: Mapping[str, Any]
) -> dict[str, Any]:
    failed_actions = failed.get("actions")
    passed_actions = passed.get("actions")
    failed_actions = failed_actions if isinstance(failed_actions, list) else []
    passed_actions = passed_actions if isinstance(passed_actions, list) else []
    common = 0
    for left, right in zip(failed_actions, passed_actions):
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            break
        if _action_signature(left) != _action_signature(right):
            break
        common += 1
    return {
        "common_action_prefix": common,
        "last_shared_action": failed_actions[common - 1] if common else None,
        "failed_first_different_action": (
            failed_actions[common] if common < len(failed_actions) else None
        ),
        "successful_first_different_action": (
            passed_actions[common] if common < len(passed_actions) else None
        ),
        "interpretation_guard": (
            "This is the first exact action-sequence divergence, not an inferred root "
            "cause. Use surrounding observations and verifier evidence to decide which "
            "later action or judgment was causally critical."
        ),
    }


def _verifier_packet(row: Mapping[str, Any]) -> dict[str, Any]:
    raw_path = row.get("mechanism_evidence_path")
    path = Path(str(raw_path)) if raw_path else None
    value = _read_json(path) if path is not None else None
    verifier = value.get("training_verifier") if isinstance(value, Mapping) else None
    verifier = verifier if isinstance(verifier, Mapping) else {}
    raw_failures = verifier.get("failures")
    raw_failures = raw_failures if isinstance(raw_failures, list) else []
    failures: list[Any] = []
    for failure in raw_failures[:12]:
        if isinstance(failure, Mapping):
            failures.append(
                {
                    "name": failure.get("name"),
                    "status": failure.get("status"),
                    "message": _excerpt(failure.get("message") or "", limit=600),
                    "trace": _excerpt(failure.get("trace") or "", limit=1_600),
                }
            )
        else:
            failures.append(_excerpt(failure, limit=1_600))
    return {
        "mechanism_evidence_path": str(path.resolve()) if path and path.is_file() else None,
        "summary": verifier.get("summary"),
        "failures": failures,
        "omitted_failure_count": max(0, len(raw_failures) - len(failures)),
        "stdout_excerpt": _excerpt(verifier.get("stdout") or ""),
        "record_error": row.get("error"),
        "agent_error": row.get("agent_error"),
    }


def _repeat_number(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def causal_target_task_ids(manifest: ChangeManifest) -> tuple[str, ...]:
    """Return the ordered training tasks claimed by a causal submission.

    The existing ``failure_evidence`` citation is the authoritative causal
    contract.  Keeping the task claim there avoids adding a second protocol
    field that could drift away from the evidence the Meta-agent actually
    inspected.
    """

    targets: list[str] = []
    for citation in manifest.failure_evidence:
        fields: dict[str, str] = {}
        for part in str(citation).split(";"):
            key, separator, value = part.partition("=")
            if separator:
                fields[key.strip()] = value.strip()
        task_id = fields.get("task", "")
        if task_id and task_id not in targets:
            targets.append(task_id)
    return tuple(targets)


def validate_causal_admission(
    manifest: ChangeManifest, analysis_index: Mapping[str, Any]
) -> tuple[str, ...]:
    """Require one verifier-grounded action citation without adding protocol fields."""

    task_details = analysis_index.get("task_details")
    task_details = task_details if isinstance(task_details, list) else []
    known: dict[str, Mapping[str, Any]] = {
        str(row.get("task_id")): row
        for row in task_details
        if isinstance(row, Mapping) and row.get("task_id")
    }
    if not known:
        return ()
    parsed: list[dict[str, str]] = []
    for citation in manifest.failure_evidence:
        fields: dict[str, str] = {}
        for part in str(citation).split(";"):
            key, separator, value = part.partition("=")
            if separator:
                fields[key.strip()] = value.strip()
        required = {"task", "failure_repeat", "action", "verifier", "pass_repeat"}
        if required.issubset(fields) and all(fields[key] for key in required):
            parsed.append(fields)
    if not parsed:
        return (
            "causal admission requires one failure_evidence citation in the form "
            "task=<id>; failure_repeat=<n>; action=<action_NN plus the specific "
            "action or judgment>; "
            "verifier=<observed consequence>; pass_repeat=<n|none>",
        )
    targets = causal_target_task_ids(manifest)
    if not targets:
        return ("causal admission contains no executable training-task target",)
    unknown_targets = [task_id for task_id in targets if task_id not in known]
    if unknown_targets:
        return tuple(
            f"causal citation names unknown training task {task_id!r}"
            for task_id in unknown_targets
        )
    has_contrast = any(bool(row.get("has_within_task_contrast")) for row in known.values())
    reasons: list[str] = []
    for fields in parsed:
        task_id = fields["task"]
        detail = known.get(task_id)
        if detail is None:
            reasons.append(f"causal citation names unknown training task {task_id!r}")
            continue
        failed_repeat = _repeat_number(fields["failure_repeat"])
        failed_repeats = {
            item for item in (_repeat_number(value) for value in detail.get("failed_repeats", []))
            if item is not None
        }
        if failed_repeat not in failed_repeats:
            reasons.append(
                f"causal citation for {task_id!r} does not name a recorded failed repeat"
            )
            continue
        action_match = re.search(r"\baction[_-](\d+)\b", fields["action"], re.IGNORECASE)
        if action_match is None:
            reasons.append(
                f"causal citation for {task_id!r} must identify an action_NN from the "
                "failed rollout's evidence packet"
            )
            continue
        action_counts = detail.get("rollout_action_counts")
        action_counts = action_counts if isinstance(action_counts, Mapping) else {}
        recorded_count = _repeat_number(
            action_counts.get(str(failed_repeat), action_counts.get(failed_repeat))
        )
        if recorded_count is not None and not 1 <= int(action_match.group(1)) <= recorded_count:
            reasons.append(
                f"causal citation for {task_id!r} names an action outside failed "
                f"repeat {failed_repeat}'s recorded action range 1..{recorded_count}"
            )
            continue
        passed_repeat = _repeat_number(fields["pass_repeat"])
        successful_repeats = {
            item for item in (
                _repeat_number(value) for value in detail.get("successful_repeats", [])
            )
            if item is not None
        }
        if has_contrast and not successful_repeats:
            # A zero-pass task is valid supporting evidence, but cannot satisfy the
            # mandatory partial-pass contrast while one exists elsewhere.
            continue
        if successful_repeats and passed_repeat not in successful_repeats:
            reasons.append(
                f"causal citation for {task_id!r} must name a recorded successful repeat"
            )
            continue
        return ()
    if has_contrast and not reasons:
        reasons.append(
            "at least one causal citation must use a partial-pass task and name both "
            "the failed and successful repeat"
        )
    return tuple(reasons)


def write_training_analysis(
    opportunity_index: Path | str, destination: Path | str
) -> Path:
    """Build verifier-grounded contrast packets from every rollout.

    RSIBench leaves root-cause inference to the same source Meta-agent that
    edits the candidate. This function only performs the lossless mechanical
    work in advance: label every rollout, attach the external verifier, extract
    the action/observation timeline, and align failed runs with same-task
    successes. It does not add a separate diagnosis model.
    """

    source = _read_json(Path(opportunity_index)) or {}
    destination = Path(destination)
    detail_root = destination / "detail"
    detail_root.mkdir(parents=True, exist_ok=True)
    trajectories = source.get("trajectories")
    trajectories = trajectories if isinstance(trajectories, list) else []
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    patterns: dict[str, set[str]] = defaultdict(set)
    for row in trajectories:
        if not isinstance(row, Mapping):
            continue
        task_id = str(row.get("task_id") or "unknown")
        by_task[task_id].append(row)
        if float(row.get("reward") or 0.0) >= 1.0:
            continue
        text = " ".join(
            str(row.get(key) or "") for key in ("error", "agent_error")
        ).lower()
        if "timeout" in text or "timed out" in text:
            pattern = "agent_timeout"
        elif "context" in text and ("length" in text or "limit" in text):
            pattern = "context_exhaustion"
        elif any(token in text for token in ("429", "401", "api", "network", "provider")):
            pattern = "provider_or_infrastructure"
        elif "no final" in text or "protocol" in text:
            pattern = "incomplete_delivery"
        else:
            pattern = "task_solution_failure"
        patterns[pattern].add(task_id)

    detail_paths: list[str] = []
    task_rows: list[dict[str, Any]] = []
    for task_id, rows in sorted(by_task.items()):
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", task_id).strip("_") or "task"
        detail = detail_root / f"{safe}.json"
        markdown = detail_root / f"{safe}.md"
        successes = [row for row in rows if float(row.get("reward") or 0.0) >= 1.0]
        failures = [row for row in rows if float(row.get("reward") or 0.0) < 1.0]
        packets: list[dict[str, Any]] = []
        by_repeat: dict[int, dict[str, Any]] = {}
        for row in sorted(rows, key=lambda item: int(item.get("repeat_index") or 0)):
            repeat = int(row.get("repeat_index") or 0)
            packet = {
                "repeat_index": repeat,
                "label": "PASS" if float(row.get("reward") or 0.0) >= 1.0 else "FAIL",
                "reward": float(row.get("reward") or 0.0),
                "tokens": int(row.get("tokens") or 0),
                "trace": _trajectory_causal_packet(Path(str(row.get("trajectory_path") or ""))),
                "verifier": _verifier_packet(row),
            }
            packets.append(packet)
            by_repeat[repeat] = packet

        contrast_pairs: list[dict[str, Any]] = []
        if successes and failures:
            for failed_row in failures:
                failed_repeat = int(failed_row.get("repeat_index") or 0)
                failed_packet = by_repeat[failed_repeat]
                candidates: list[tuple[int, int, dict[str, Any]]] = []
                for passed_row in successes:
                    passed_repeat = int(passed_row.get("repeat_index") or 0)
                    passed_packet = by_repeat[passed_repeat]
                    divergence = _first_action_divergence(
                        failed_packet["trace"], passed_packet["trace"]
                    )
                    candidates.append(
                        (
                            int(divergence["common_action_prefix"]),
                            -passed_repeat,
                            {
                                "failure_repeat": failed_repeat,
                                "success_repeat": passed_repeat,
                                "first_observable_action_divergence": divergence,
                                "failed_verifier": failed_packet["verifier"],
                                "causal_question": (
                                    "Which exact failed action or judgment, interpreted with "
                                    "its preceding observation and the external verifier, caused "
                                    "the outcome difference? What would the proposed harness "
                                    "change have done at that moment?"
                                ),
                            },
                        )
                    )
                # Closest exact action prefix makes the contrast less confounded.
                candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
                contrast_pairs.append(candidates[0][2])

        detail_value = {
            "schema_version": 2,
            "task_id": task_id,
            "successes": len(successes),
            "failures": len(failures),
            "successful_repeats": [int(row.get("repeat_index") or 0) for row in successes],
            "failed_repeats": [int(row.get("repeat_index") or 0) for row in failures],
            "has_within_task_contrast": bool(successes and failures),
            "diagnostic_contract": {
                "root_cause": "Infer from the external verifier plus the action/observation timeline.",
                "pass_vs_fail": "Use contrast_pairs when the task has both outcomes.",
                "critical_mistake": "Name the exact failed action or judgment, not the final symptom.",
                "general_mechanism": "Propose a task-general harness intervention and its counterfactual at that moment.",
            },
            "contrast_pairs": contrast_pairs,
            "rollouts": packets,
            "raw_rollout_index_rows": rows,
        }
        detail.write_text(
            json.dumps(detail_value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        markdown_lines = [
            f"# {task_id} — {len(successes)}/{len(rows)} pass",
            "",
            "This report contains controller-extracted evidence, not a controller-inferred root cause.",
            "The Meta-agent must cross-reference the verifier with an exact action or judgment.",
            "",
            "## Rollouts",
            "",
        ]
        for packet in packets:
            verifier = packet["verifier"]
            markdown_lines.extend(
                [
                    f"### repeat_{packet['repeat_index']:02d} — {packet['label']}",
                    "",
                    f"- trace: `{packet['trace']['trajectory_path']}`",
                    f"- verifier evidence: `{verifier.get('mechanism_evidence_path') or 'missing'}`",
                    f"- verifier summary: `{json.dumps(verifier.get('summary'), ensure_ascii=False)}`",
                    f"- recorded agent error: `{verifier.get('agent_error') or 'none'}`",
                    "",
                    "Actions and judgments:",
                    "",
                ]
            )
            for action in packet["trace"].get("actions", []):
                if action.get("kind") == "tool_call":
                    body = f"{action.get('tool')} {action.get('arguments')}"
                else:
                    body = str(action.get("text") or "")
                markdown_lines.append(
                    f"- action_{int(action.get('action_index') or 0):02d} "
                    f"[{action.get('kind')}]: {_excerpt(body, limit=800)}"
                )
            if packet["label"] == "FAIL":
                failure_text = verifier.get("failures") or verifier.get("stdout_excerpt")
                markdown_lines.extend(
                    ["", "Verifier failure evidence:", "", "```text", _excerpt(failure_text), "```", ""]
                )
        if contrast_pairs:
            markdown_lines.extend(["## Pass/fail action alignment", ""])
            for pair in contrast_pairs:
                divergence = pair["first_observable_action_divergence"]
                markdown_lines.extend(
                    [
                        f"### failed repeat_{pair['failure_repeat']:02d} vs "
                        f"passed repeat_{pair['success_repeat']:02d}",
                        "",
                        f"- exact common action prefix: {divergence['common_action_prefix']}",
                        f"- failed first different action: `{_excerpt(divergence['failed_first_different_action'], limit=1_000)}`",
                        f"- successful first different action: `{_excerpt(divergence['successful_first_different_action'], limit=1_000)}`",
                        f"- guard: {divergence['interpretation_guard']}",
                        f"- causal question: {pair['causal_question']}",
                        "",
                    ]
                )
        markdown.write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")
        detail_paths.append(str(detail.resolve()))
        task_rows.append(
            {
                "task_id": task_id,
                "successes": len(successes),
                "failures": len(failures),
                "successful_repeats": [int(row.get("repeat_index") or 0) for row in successes],
                "failed_repeats": [int(row.get("repeat_index") or 0) for row in failures],
                "rollout_action_counts": {
                    str(packet["repeat_index"]): len(packet["trace"].get("actions", []))
                    for packet in packets
                },
                "has_within_task_contrast": bool(successes and failures),
                "detail_path": str(detail.resolve()),
                "detail_markdown_path": str(markdown.resolve()),
                "contrast_pair_count": len(contrast_pairs),
            }
        )

    overview = destination / "overview.md"
    overview_lines = [
        "# Training evidence overview",
        "",
        f"Mean reward: {source.get('mean_reward')}",
        f"Trajectories: {len(trajectories)} across {len(by_task)} tasks.",
        "",
        "## Observed outcome patterns",
        "",
    ]
    if patterns:
        for name, task_ids in sorted(patterns.items(), key=lambda item: (-len(item[1]), item[0])):
            overview_lines.append(
                f"- {name}: {len(task_ids)} task(s) — {', '.join(sorted(task_ids))}"
            )
    else:
        overview_lines.append("- no failed or partial trajectories")
    overview_lines.extend(
        [
            "",
            "## Diagnostic guardrails",
            "",
            "- Outcome categories are symptoms, not root causes.",
            "- Each detail report now joins the real external verifier result to the",
            "  chronological agent judgments, tool calls, and observations.",
            "- Agent narration over-represents agent-loop explanations. Inspect observation,",
            "  context, tools, verification, provider runtime, and shared resources before choosing.",
            "- Partial-pass tasks are highest-value evidence: use the aligned failed/pass pair,",
            "  then identify the causally critical action rather than blindly trusting the first",
            "  syntactic divergence.",
            "- Prefer deterministic executable mechanisms over generic reminders.",
            "",
        ]
    )
    overview.write_text("\n".join(overview_lines), encoding="utf-8")
    index = destination / "index.json"
    index.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "analysis_method": (
                    "Verifier-grounded evidence staging: external results, per-rollout "
                    "action/observation extraction, and same-task pass/fail alignment. "
                    "Causal interpretation remains Meta-agent-owned."
                ),
                "read_order": [
                    str(overview.resolve()),
                    "every partial-pass task detail Markdown report",
                    "relevant zero-pass task detail Markdown reports",
                    str(Path(opportunity_index).resolve()),
                    "raw trajectories only for unresolved causal questions",
                ],
                "overview_path": str(overview.resolve()),
                "task_details": task_rows,
                "detail_paths": detail_paths,
                "within_task_contrast_count": sum(
                    bool(row["has_within_task_contrast"]) for row in task_rows
                ),
                "failure_patterns": {
                    key: sorted(value) for key, value in sorted(patterns.items())
                },
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return index
