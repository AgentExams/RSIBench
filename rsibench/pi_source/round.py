"""One formal evidence-driven Pi source-evolution round.

Unlike :func:`rsibench.transition.run_round`, this scheduler keeps Pi core
source and shared task-harness resources in one Git-backed candidate history.
Training evidence is an incremental accepted pool. Rejected/failed candidates
leave it unchanged. When a targeted candidate is accepted, its scored tasks are
replaced by the paired candidate rollouts and every other still-mixed task is
rerun on the new accepted harness. Solved tasks then drop out of the next
Meta-agent contract without rerunning zero-pass tasks or the full train split.
"""

from __future__ import annotations

import json
import hashlib
import math
import re
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any, Sequence

from ..config import RunConfig
from ..agent_state import AgentState
from ..artifacts import ArtifactStore
from ..ledger import Ledger
from ..failure_policy import (
    SOURCE_PATCH_LOST_MARKER,
    FailureDisposition,
    classify_failure,
    is_infrastructure_failure,
    is_task_invalid_failure,
)
from ..meta_workspace import TrajRecord
from .learning import write_evolution_history, write_training_analysis
from .evolution import CandidateOutcome, PiSourceEvolution
from .archive import write_round_archive_index
from ..causal_components import (
    describe_causal_components,
    resolve_causal_components,
)
from .meta_runner import PiSourceMetaRunner
from .performance_gate import (
    LocalPiTargetedTrainingGate,
)
from .runtime import bind_pi_source_runtime
from .shared import materialize_pi_shared_harness
from ..round_resume import (
    archive_uncheckpointed_training_cell_artifacts,
    load_pi_source_training_cell_journal,
    prepare_pi_source_training_cell_journal,
    write_training_cell_checkpoint,
)
from ..training_batch import (
    TrainingBatchEvaluation,
    repair_training_infrastructure,
    run_training_batch,
    training_evidence_from_json,
    training_evidence_to_json,
)
from ..types import RoundRecord
from ..usage import UsageMeter


# Bounded reruns of only the contaminated logical repeats in a freshly evaluated
# training pool.  Two passes plus the per-cell retry ladder in
# ``run_training_batch`` spans well past a typical sandbox control-plane
# restart; more than that spends rollout budget on a surface that a later round
# will re-evaluate anyway.
_MAX_TRAINING_REPAIR_PASSES = 2
# Fraction of the training surface that must survive contamination before the
# round is allowed to proceed on the clean subset.  Mirrors the performance
# gate's rule (see ``pi_source_performance_gate._MIN_CLEAN_TASK_FRACTION``) so
# training and validation apply one policy rather than two.
_MIN_CLEAN_TRAINING_FRACTION = 0.75
_MIN_CLEAN_TRAINING_COUNT = 2


def _min_clean_training_tasks(task_count: int) -> int:
    """Smallest surviving training surface that may still carry a round."""

    return max(
        _MIN_CLEAN_TRAINING_COUNT,
        math.ceil(_MIN_CLEAN_TRAINING_FRACTION * task_count),
    )


def _run_journaled_training_batch(
    *,
    run_dir: Path | None,
    round_no: int,
    phase: str,
    generation: int,
    harness_dir: Path,
    task_ids: Sequence[str],
    tasks: dict[str, object],
    cfg: RunConfig,
    artifact_root: Path,
    schedule_sha256: str | None,
) -> TrainingBatchEvaluation:
    """Run one source TRAIN batch, checkpointing each clean cell as it lands.

    Accounting happens on the first pass, not only once a resume is requested:
    a hard kill leaves no structured failure record, so the journal written here
    is the only thing that lets a later attempt reuse finished rollouts instead
    of paying for them twice.  Without a run directory and a ``schedule_sha256``
    there is no frozen training identity to bind a checkpoint to, so the batch
    stays unjournaled.
    """

    ids = list(task_ids)
    if run_dir is None or schedule_sha256 is None:
        return run_training_batch(
            harness_dir, ids, tasks, cfg, artifact_root=artifact_root
        )
    journal = prepare_pi_source_training_cell_journal(
        run_dir,
        round_no=round_no,
        phase=phase,
        generation=generation,
        harness_dir=harness_dir,
        task_ids=ids,
        cfg=cfg,
        schedule_sha256=schedule_sha256,
    )
    resume_cells = load_pi_source_training_cell_journal(
        journal,
        run_dir=run_dir,
        round_no=round_no,
        phase=phase,
        generation=generation,
        harness_dir=harness_dir,
        task_ids=ids,
        cfg=cfg,
        schedule_sha256=schedule_sha256,
        provenance=dict(cfg._provenance or {}),
    )
    archive_uncheckpointed_training_cell_artifacts(
        journal, run_dir=run_dir, artifact_root=artifact_root
    )
    if resume_cells:
        print(
            f"   .. TRAIN {phase} round {round_no}: reusing "
            f"{len(resume_cells)} checkpointed cell(s)",
            flush=True,
        )
    return run_training_batch(
        harness_dir,
        ids,
        tasks,
        cfg,
        artifact_root=artifact_root,
        resume_cells=resume_cells,
        outcome_callback=lambda outcome: write_training_cell_checkpoint(
            journal, run_dir=run_dir, outcome=outcome
        ),
    )


def _training_provenance(
    controller: PiSourceEvolution,
    task_ids: Sequence[str],
    cfg: RunConfig,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "accepted_generation": controller.generation(),
        # The schedule batch is evidence input, not a cache key: while the
        # accepted commit is unchanged a rejected/no-change round deliberately
        # reuses the preceding batch instead of consuming another rollout.
        "training_evidence_policy": "incremental_target_overlay_until_all_solved",
        "train_rollouts_per_task": int(cfg.train_rollouts_per_task),
        "task_model_id": str(cfg.task_model_id or cfg.model),
        "bench": str(cfg._pi_source_bench),
        "shuffle_seed": int(cfg.shuffle_seed),
    }


def _failure_evidence(
    run_dir: Path,
    *,
    round_no: int,
    training: TrainingBatchEvaluation,
    training_problem_root: Path | None = None,
    controller_root: Path | None = None,
    evidence_root: Path | None = None,
) -> tuple[str, ...]:
    path = evidence_root or (
        run_dir / "pi-source-evolution" / "rounds" / f"round-{round_no:02d}"
    )
    path.mkdir(parents=True, exist_ok=True)
    evidence = path / "training-failures.json"
    rows = [
        {
            "task_id": item.task_id,
            "repeat_index": item.repeat_index,
            "reward": item.reward,
            "error": item.error,
            "agent_error": item.agent_error,
            "output_excerpt": item.output_excerpt,
            "diff": item.diff,
        }
        for item in training.trajectories
        if item.error or item.agent_error or float(item.reward) < 1.0
    ]
    evidence.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "round": round_no,
                "mean_reward": training.mean_reward,
                "failed_or_partial_trajectories": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    opportunity_index = _write_training_opportunity_index(
        path,
        training,
        training_problem_root=training_problem_root,
    )
    analysis_index = write_training_analysis(
        opportunity_index, path / "training-analysis"
    )
    history = write_evolution_history(
        controller_root or run_dir / "pi-source-evolution" / "controller",
        path / "evolution-learning",
    )
    return (
        str(analysis_index.resolve()),
        str(history.resolve()),
        str(opportunity_index.resolve()),
        str(evidence.resolve()),
        f"training_mean_reward={training.mean_reward:.6f}",
        f"failed_or_partial_trajectories={len(rows)}",
        f"all_training_trajectories={len(training.trajectories)}",
    )


def _safe_problem_id(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")
    return safe or "task"


def _trajectory_signals(path: Path) -> dict[str, Any]:
    assistant_turns = 0
    reasoning_chars = 0
    tool_calls: list[str] = []
    tool_signatures: list[str] = []
    timestamps: list[datetime] = []
    if not path.is_file():
        return {
            "assistant_turns": 0,
            "tool_calls": 0,
            "repeated_tool_calls": 0,
            "reasoning_chars": 0,
            "duration_seconds": None,
            "tool_names": {},
        }
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        raw_time = event.get("timestamp")
        if isinstance(raw_time, str):
            try:
                timestamps.append(datetime.fromisoformat(raw_time.replace("Z", "+00:00")))
            except ValueError:
                pass
        if event.get("type") != "message":
            continue
        message = event.get("message") or {}
        if message.get("role") != "assistant":
            continue
        assistant_turns += 1
        for part in message.get("content") or []:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "thinking":
                reasoning_chars += len(str(part.get("thinking") or ""))
            if part.get("type") in {"toolCall", "tool_call"}:
                name = str(part.get("name") or "unknown")
                tool_calls.append(name)
                signature = json.dumps(
                    [name, part.get("arguments")],
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                tool_signatures.append(signature)
    duration = None
    if len(timestamps) >= 2:
        duration = max(0.0, (max(timestamps) - min(timestamps)).total_seconds())
    counts = Counter(tool_signatures)
    return {
        "assistant_turns": assistant_turns,
        "tool_calls": len(tool_calls),
        "repeated_tool_calls": sum(value - 1 for value in counts.values() if value > 1),
        "reasoning_chars": reasoning_chars,
        "duration_seconds": duration,
        "tool_names": dict(sorted(Counter(tool_calls).items())),
    }


def _write_training_opportunity_index(
    round_root: Path,
    training: TrainingBatchEvaluation,
    *,
    training_problem_root: Path | None = None,
) -> Path:
    """Expose all trajectories and paired contrasts to the source Meta-agent."""

    problem_root = (
        Path(training_problem_root).resolve()
        if training_problem_root is not None
        else round_root / "training-problems"
    )
    records: list[dict[str, Any]] = []
    by_task: dict[str, list[dict[str, Any]]] = {}
    for item in training.trajectories:
        trial_root = (
            problem_root
            / _safe_problem_id(item.task_id)
            / f"repeat_{item.repeat_index:02d}"
        )
        trajectory = trial_root / "trajectory.jsonl"
        mechanism = trial_root / "pi-mechanism-evidence.json"
        row = {
            "task_id": item.task_id,
            "repeat_index": item.repeat_index,
            "reward": float(item.reward),
            "tokens": int(item.tokens or 0),
            "error": item.error,
            "agent_error": item.agent_error,
            "trajectory_path": str(trajectory.resolve()),
            "mechanism_evidence_path": (
                str(mechanism.resolve()) if mechanism.is_file() else None
            ),
            "signals": _trajectory_signals(trajectory),
        }
        records.append(row)
        by_task.setdefault(item.task_id, []).append(row)

    contrasts = []
    for task_id, rows in sorted(by_task.items()):
        successes = [row for row in rows if row["reward"] >= 1.0]
        failures = [row for row in rows if row["reward"] < 1.0]
        if not successes or not failures:
            continue
        contrasts.append(
            {
                "task_id": task_id,
                "successful_repeats": [row["repeat_index"] for row in successes],
                "failed_repeats": [row["repeat_index"] for row in failures],
                "success_median_tokens": median(row["tokens"] for row in successes),
                "failure_median_tokens": median(row["tokens"] for row in failures),
                "successful_trajectories": [row["trajectory_path"] for row in successes],
                "failed_trajectories": [row["trajectory_path"] for row in failures],
            }
        )
    path = round_root / "training-opportunity-index.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "purpose": (
                    "Source-capability discovery over every training trajectory; "
                    "inspect paired successes/failures and full JSONL paths before editing."
                ),
                "mean_reward": training.mean_reward,
                "trajectory_count": len(records),
                "successful_trajectory_count": sum(row["reward"] >= 1.0 for row in records),
                "failed_or_partial_trajectory_count": sum(row["reward"] < 1.0 for row in records),
                "within_task_contrasts": contrasts,
                "trajectories": records,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _gate_mean_difference(evidence_ref: str | None) -> float | None:
    if not evidence_ref:
        return None
    path = Path(evidence_ref)
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("score_delta") is not None:
            return float(value["score_delta"])
        differences = value.get("paired_reward_differences") or []
        if not differences:
            differences = [
                row.get("delta")
                for row in value.get("task_scores", [])
                if isinstance(row, dict) and row.get("delta") is not None
            ]
        if not differences:
            return None
        return sum(float(item) for item in differences) / len(differences)
    except (OSError, TypeError, ValueError):
        return None


def _gate_scores(evidence_ref: str | None) -> tuple[float | None, float | None]:
    """Return incumbent/candidate means from immutable gate evidence."""

    if not evidence_ref:
        return None, None
    try:
        value = json.loads(Path(evidence_ref).read_text(encoding="utf-8"))
        current = value.get("current_evaluation") or {}
        candidate = value.get("candidate_evaluation") or {}
        left = current.get("mean_reward")
        right = candidate.get("mean_reward")
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            return float(left), float(right)
        rows = [
            row for row in value.get("task_scores", []) if isinstance(row, dict)
        ]
        baseline = [row.get("baseline_mean") for row in rows]
        proposed = [row.get("candidate_mean") for row in rows]
        if baseline and all(isinstance(item, (int, float)) for item in baseline):
            left = sum(float(item) for item in baseline) / len(baseline)
        if proposed and all(isinstance(item, (int, float)) for item in proposed):
            right = sum(float(item) for item in proposed) / len(proposed)
        return (
            float(left) if isinstance(left, (int, float)) else None,
            float(right) if isinstance(right, (int, float)) else None,
        )
    except (OSError, TypeError, ValueError):
        return None, None


def _all_training_tasks_solved(
    training: TrainingBatchEvaluation, *, repeats: int
) -> bool:
    """Return true only when every valid train task has a complete all-pass cell."""

    if not training.task_ids or repeats < 1:
        return False
    invalid = set(training.invalid_task_ids)
    for task_id in training.task_ids:
        if task_id in invalid:
            return False
        rows = [row for row in training.trajectories if row.task_id == task_id]
        if len(rows) != repeats:
            return False
        if any(
            is_infrastructure_failure(row.error)
            or is_task_invalid_failure(row.error)
            or float(row.reward) < 1.0
            for row in rows
        ):
            return False
    return True


def _frozen_validation_surface(
    training: TrainingBatchEvaluation,
    *,
    train_task_ids: Sequence[str],
    repeats: int,
) -> tuple[str, ...]:
    """Return every clean non-all-pass task, mixed before zero-pass.

    This freezes target eligibility at round start without forcing every
    candidate to rerun the full surface.  Each attempt runs only the subset its
    manifest currently declares; later attempts may choose another eligible task.
    """

    invalid = set(training.invalid_task_ids)
    mixed: list[str] = []
    zero_pass: list[str] = []
    for task_id in train_task_ids:
        rows = [row for row in training.trajectories if row.task_id == task_id]
        if (
            task_id in invalid
            or len(rows) != repeats
            or any(
                is_infrastructure_failure(row.error)
                or is_task_invalid_failure(row.error)
                for row in rows
            )
        ):
            continue
        mean = sum(float(row.reward) for row in rows) / len(rows)
        if 0.0 < mean < 1.0:
            mixed.append(task_id)
        elif mean <= 0.0:
            zero_pass.append(task_id)
    return tuple((*mixed, *zero_pass))


def _random_all_pass_anchor_task_ids(
    training: TrainingBatchEvaluation,
    *,
    train_task_ids: Sequence[str],
    repeats: int,
    selection_key: str,
) -> tuple[str, ...]:
    """Select one auditable pseudorandom 3/3 anchor from the accepted pool."""

    invalid = set(training.invalid_task_ids)
    all_pass: list[str] = []
    for task_id in train_task_ids:
        rows = [row for row in training.trajectories if row.task_id == task_id]
        if (
            task_id not in invalid
            and len(rows) == repeats
            and all(
                not is_infrastructure_failure(row.error)
                and not is_task_invalid_failure(row.error)
                and float(row.reward) >= 1.0
                for row in rows
            )
        ):
            all_pass.append(task_id)
    if not all_pass:
        return ()
    digest = hashlib.sha256(selection_key.encode("utf-8")).digest()
    index = int.from_bytes(digest[:8], "big") % len(all_pass)
    return (all_pass[index],)


def _mixed_training_task_ids(
    training: TrainingBatchEvaluation,
    *,
    train_task_ids: Sequence[str],
    repeats: int,
) -> tuple[str, ...]:
    """Return complete, clean tasks whose accepted pass@N is strictly mixed."""

    invalid = set(training.invalid_task_ids)
    mixed: list[str] = []
    for task_id in train_task_ids:
        rows = [row for row in training.trajectories if row.task_id == task_id]
        if (
            task_id in invalid
            or len(rows) != repeats
            or any(
                is_infrastructure_failure(row.error)
                or is_task_invalid_failure(row.error)
                for row in rows
            )
        ):
            continue
        mean = sum(float(row.reward) for row in rows) / len(rows)
        if 0.0 < mean < 1.0:
            mixed.append(task_id)
    return tuple(mixed)


def _overlay_training_evaluation(
    training: TrainingBatchEvaluation,
    replacement: TrainingBatchEvaluation,
    *,
    train_task_ids: Sequence[str],
) -> TrainingBatchEvaluation:
    """Replace a task subset while preserving one complete accepted pool."""

    replacement_ids = set(replacement.task_ids)
    trajectories = sorted(
        [row for row in training.trajectories if row.task_id not in replacement_ids]
        + list(replacement.trajectories),
        key=lambda row: (train_task_ids.index(row.task_id), row.repeat_index),
    )
    invalid_task_ids = sorted(
        {
            row.task_id
            for row in trajectories
            if is_task_invalid_failure(row.error)
        }
    )
    invalid = set(invalid_task_ids)
    rewards_by_task: dict[str, float] = {}
    for task_id in train_task_ids:
        rewards = [
            float(row.reward)
            for row in trajectories
            if row.task_id == task_id
            and task_id not in invalid
            and not is_infrastructure_failure(row.error)
        ]
        if rewards:
            rewards_by_task[task_id] = sum(rewards) / len(rewards)
    return TrainingBatchEvaluation(
        task_ids=list(train_task_ids),
        trajectories=trajectories,
        mean_reward=(
            sum(rewards_by_task.values()) / len(rewards_by_task)
            if rewards_by_task
            else 0.0
        ),
        clean_trajectories=sum(
            row.task_id not in invalid
            and not is_infrastructure_failure(row.error)
            and not is_task_invalid_failure(row.error)
            for row in trajectories
        ),
        infra_errors=sum(is_infrastructure_failure(row.error) for row in trajectories),
        total_tokens=sum(int(row.tokens or 0) for row in trajectories),
        rewards_by_task=rewards_by_task,
        scored_tasks=len(rewards_by_task),
        physical_infra_attempts=(
            training.physical_infra_attempts + replacement.physical_infra_attempts
        ),
        recovered_infra_attempts=(
            training.recovered_infra_attempts + replacement.recovered_infra_attempts
        ),
        invalid_task_ids=invalid_task_ids,
        invalid_trajectories=sum(row.task_id in invalid for row in trajectories),
    )


def _load_or_initialize_regression_anchors(
    path: Path,
    *,
    training: TrainingBatchEvaluation,
    train_task_ids: Sequence[str],
    repeats: int,
    selection_key: str,
) -> tuple[str, ...]:
    """Keep one original all-pass anchor plus accepted-improvement anchors."""

    if path.is_file():
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("schema_version") != 1:
            raise RuntimeError("unsupported regression anchor ledger schema")
    else:
        value = {
            "schema_version": 1,
            "original_anchor_task_ids": list(
                _random_all_pass_anchor_task_ids(
                    training,
                    train_task_ids=train_task_ids,
                    repeats=repeats,
                    selection_key=selection_key,
                )
            ),
            "improvement_anchor_task_ids": [],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    anchors = [
        str(item)
        for key in ("original_anchor_task_ids", "improvement_anchor_task_ids")
        for item in value.get(key, [])
        if str(item) in train_task_ids
    ]
    return tuple(dict.fromkeys(anchors))


def _add_improvement_regression_anchor(
    path: Path,
    *,
    gate_evidence_ref: str,
    selection_key: str,
) -> str | None:
    """Add at most one deterministic random improved target from this round."""

    value = json.loads(path.read_text(encoding="utf-8"))
    evidence = json.loads(Path(gate_evidence_ref).read_text(encoding="utf-8"))
    targets = {str(item) for item in evidence.get("target_task_ids", [])}
    improved = sorted(
        str(row.get("task_id"))
        for row in evidence.get("task_scores", [])
        if isinstance(row, dict)
        and str(row.get("task_id")) in targets
        and float(row.get("delta") or 0.0) > 0.0
    )
    if not improved:
        return None
    protected = {
        str(item)
        for key in ("original_anchor_task_ids", "improvement_anchor_task_ids")
        for item in value.get(key, [])
    }
    choices = [task_id for task_id in improved if task_id not in protected] or improved
    digest = hashlib.sha256(selection_key.encode("utf-8")).digest()
    selected = choices[int.from_bytes(digest[:8], "big") % len(choices)]
    stored = [str(item) for item in value.get("improvement_anchor_task_ids", [])]
    if selected not in stored:
        stored.append(selected)
        value["improvement_anchor_task_ids"] = stored
        path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return selected


def _promote_targeted_training_evidence(
    *,
    controller: PiSourceEvolution,
    training: TrainingBatchEvaluation,
    prior_rollout_root: Path,
    prior_evidence_ref: Path,
    gate_evidence_ref: str,
    training_root: Path,
    round_archive: Path,
    round_no: int,
    train_task_ids: Sequence[str],
    cfg: RunConfig,
) -> tuple[TrainingBatchEvaluation, Path, Path, tuple[str, ...]]:
    """Overlay accepted target pass@N results onto the reusable train pool."""

    evidence_path = Path(gate_evidence_ref).resolve()
    value = json.loads(evidence_path.read_text(encoding="utf-8"))
    if value.get("passed") is not True:
        raise RuntimeError("accepted candidate has no passing targeted-train evidence")
    causal_targets = tuple(
        str(item) for item in value.get("target_task_ids", [])
    )
    targets = causal_targets
    if not targets:
        raise RuntimeError("accepted candidate has no targeted training tasks")
    anchors = tuple(str(item) for item in value.get("anchor_task_ids", []))
    replacement_task_ids = tuple(dict.fromkeys((*targets, *anchors)))
    # The performance gate may accept a candidate on a clean subset once its
    # physical retry budget is exhausted, deliberately excluding tasks whose
    # rollouts died on infrastructure (``decide_on_clean_subset_after_retry_
    # budget_exhausted``).  Those tasks carry no candidate measurement, so this
    # overlay must not promote them -- but it must not veto the acceptance the
    # gate already made either, which is what raising here used to do: one
    # ``stopReason=error`` on 2 of 45 cells killed a whole cell that had already
    # banked an accepted round.  Deferred tasks keep their last accepted rows,
    # which is what "no new evidence" means for an incremental overlay.
    salvage = value.get("contamination_salvage")
    deferred_task_ids = (
        frozenset(str(item) for item in salvage.get("contaminated_task_ids", []))
        if isinstance(salvage, dict) and salvage.get("applied") is True
        else frozenset()
    ) & set(replacement_task_ids)
    promoted_task_ids = tuple(
        task_id for task_id in replacement_task_ids if task_id not in deferred_task_ids
    )
    promoted_targets = tuple(
        task_id for task_id in targets if task_id not in deferred_task_ids
    )
    if not promoted_task_ids:
        raise RuntimeError("accepted target evidence promotes no task")
    repeats = int(value.get("repeats") or 0)
    if repeats != int(cfg.train_rollouts_per_task):
        raise RuntimeError(
            "accepted target evidence repeat count differs from training contract"
        )
    candidate_evaluation = value.get("candidate_evaluation")
    cells = (
        candidate_evaluation.get("cells")
        if isinstance(candidate_evaluation, dict)
        else None
    )
    if not isinstance(cells, list):
        raise RuntimeError("accepted target evidence has no candidate cells")
    # Only promoted tasks are required to be complete.  A deferred task is
    # frequently *incomplete* rather than merely erroring -- the gate marks a
    # task contaminated when it has fewer than ``repeats`` clean rewards, which
    # is exactly what a dead rollout leaves behind -- so demanding its cells
    # here would reject the same evidence for a second reason.
    expected = {
        (task_id, repeat)
        for task_id in promoted_task_ids
        for repeat in range(repeats)
    }
    observed: dict[tuple[str, int], dict[str, Any]] = {}
    for raw in cells:
        if not isinstance(raw, dict):
            continue
        key = (str(raw.get("task_id") or ""), int(raw.get("repeat_index") or 0))
        if key in expected:
            observed[key] = raw
    if set(observed) != expected:
        raise RuntimeError("accepted target evidence is incomplete")

    replacement: list[TrajRecord] = []
    for task_id, repeat in sorted(expected):
        cell = observed[(task_id, repeat)]
        error = cell.get("error")
        # A *promoted* task must still be clean: the gate scored the candidate on
        # it, so a contaminated cell here would mean the gate decided on evidence
        # it had itself classified as unusable.  That is a real contradiction and
        # still fails closed.
        if is_infrastructure_failure(error) or is_task_invalid_failure(error):
            raise RuntimeError("accepted target evidence is infrastructure-contaminated")
        reward = float(cell.get("reward") or 0.0)
        replacement.append(
            TrajRecord(
                task_id=task_id,
                repeat_index=repeat,
                reward=reward,
                passed=int(reward >= 1.0),
                total=1,
                error=error,
                agent_error=cell.get("agent_error"),
                tokens=int(cell.get("cost_tokens") or 0),
                cost_usd=float(cell.get("cost_usd") or 0.0),
                mechanism_evidence=dict(cell.get("mechanism_evidence") or {}),
            )
        )

    # A deferred task is retained, not replaced: its last accepted rows stay in
    # the pool so the next round still has a complete baseline for it.
    retained = [
        row for row in training.trajectories if row.task_id not in promoted_task_ids
    ]
    trajectories = sorted(
        retained + replacement,
        key=lambda row: (train_task_ids.index(row.task_id), row.repeat_index),
    )
    invalid_task_ids = sorted(
        {
            row.task_id
            for row in trajectories
            if is_task_invalid_failure(row.error)
        }
    )
    invalid = set(invalid_task_ids)
    rewards_by_task: dict[str, float] = {}
    for task_id in train_task_ids:
        rewards = [
            float(row.reward)
            for row in trajectories
            if row.task_id == task_id
            and task_id not in invalid
            and not is_infrastructure_failure(row.error)
        ]
        if rewards:
            rewards_by_task[task_id] = sum(rewards) / len(rewards)
    updated = TrainingBatchEvaluation(
        task_ids=list(train_task_ids),
        trajectories=trajectories,
        mean_reward=(
            sum(rewards_by_task.values()) / len(rewards_by_task)
            if rewards_by_task
            else 0.0
        ),
        clean_trajectories=sum(
            row.task_id not in invalid
            and not is_infrastructure_failure(row.error)
            and not is_task_invalid_failure(row.error)
            for row in trajectories
        ),
        infra_errors=sum(is_infrastructure_failure(row.error) for row in trajectories),
        total_tokens=sum(int(row.tokens or 0) for row in trajectories),
        rewards_by_task=rewards_by_task,
        scored_tasks=len(rewards_by_task),
        physical_infra_attempts=training.physical_infra_attempts,
        recovered_infra_attempts=training.recovered_infra_attempts,
        invalid_task_ids=invalid_task_ids,
        invalid_trajectories=sum(row.task_id in invalid for row in trajectories),
    )

    accepted_root = round_archive / "accepted-training"
    rollout_root = accepted_root / "rollouts"
    if accepted_root.exists():
        raise FileExistsError(f"accepted training archive already exists: {accepted_root}")
    shutil.copytree(prior_rollout_root, rollout_root)
    archived = value.get("archived_candidate_rollouts")
    archived = archived if isinstance(archived, list) else []
    by_target: dict[str, Path] = {}
    for raw in archived:
        if not isinstance(raw, dict) or str(raw.get("task_id") or "") not in promoted_task_ids:
            continue
        score_path = Path(str(raw.get("score_path") or "")).resolve()
        if score_path.is_file():
            by_target[str(raw["task_id"])] = score_path.parent.parent
    for task_id in promoted_task_ids:
        source = by_target.get(task_id)
        if source is None or not source.is_dir():
            raise RuntimeError(f"accepted rollout archive is missing task {task_id}")
        destination = rollout_root / _safe_problem_id(task_id)
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(source, destination)
        for row in replacement:
            if row.task_id != task_id or not row.mechanism_evidence:
                continue
            repeat_root = destination / f"repeat_{row.repeat_index:02d}"
            (repeat_root / "pi-mechanism-evidence.json").write_text(
                json.dumps(row.mechanism_evidence, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    promoted_evidence = (
        training_root
        / f"gen-{controller.generation():03d}-{controller.accepted_commit()[:12]}.json"
    )
    payload = training_evidence_to_json(
        updated,
        generation=controller.generation(),
        source_round=round_no,
    )
    payload.update(
        {
            "evidence_policy": "incremental_accepted_target_overlay",
            "parent_evidence_ref": str(prior_evidence_ref.resolve()),
            "target_gate_evidence_ref": str(evidence_path),
            "rollout_root": str(rollout_root.resolve()),
            "updated_task_ids": list(promoted_task_ids),
            "updated_target_task_ids": list(promoted_targets),
            "accepted_causal_target_task_ids": list(causal_targets),
            "validation_anchor_task_ids": list(anchors),
            # Which tasks the gate's clean-subset salvage excluded, so a reader
            # can tell "kept its previous rows" from "was re-measured".
            "deferred_contaminated_task_ids": sorted(deferred_task_ids),
        }
    )
    training_root.mkdir(parents=True, exist_ok=True)
    promoted_evidence.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    controller.record_training_cache(
        training_root / "current.json",
        _training_provenance(controller, train_task_ids, cfg),
        evidence_ref=str(promoted_evidence.resolve()),
    )
    # A deferred target was not freshly scored, so the caller must not treat it
    # as such: it is still eligible for the acceptance refresh that re-measures
    # remaining mixed tasks.
    return updated, promoted_evidence, rollout_root, promoted_targets


def _refresh_remaining_mixed_training_evidence(
    *,
    controller: PiSourceEvolution,
    training: TrainingBatchEvaluation,
    prior_rollout_root: Path,
    prior_evidence_ref: Path,
    fresh_task_ids: Sequence[str],
    harness_dir: Path,
    tasks: dict[str, object],
    cfg: RunConfig,
    training_root: Path,
    round_archive: Path,
    round_no: int,
    train_task_ids: Sequence[str],
    run_dir: Path | None = None,
    schedule_sha256: str | None = None,
) -> tuple[
    TrainingBatchEvaluation,
    Path,
    Path,
    TrainingBatchEvaluation | None,
    tuple[str, ...],
]:
    """Rerun only untouched mixed tasks after accepting a new harness."""

    refresh_ids = tuple(dict.fromkeys(str(item) for item in fresh_task_ids))
    refreshed: TrainingBatchEvaluation | None = None
    updated = training
    rollout_root = prior_rollout_root
    if refresh_ids:
        refresh_archive = round_archive / "accepted-training-mixed-refresh"
        replacement_root = refresh_archive / "new-rollouts"
        refreshed = _run_journaled_training_batch(
            run_dir=run_dir,
            round_no=round_no,
            phase="mixed-refresh",
            generation=controller.generation(),
            harness_dir=harness_dir,
            task_ids=refresh_ids,
            tasks=tasks,
            cfg=cfg,
            artifact_root=replacement_root,
            schedule_sha256=schedule_sha256,
        )
        updated = _overlay_training_evaluation(
            training,
            refreshed,
            train_task_ids=train_task_ids,
        )
        rollout_root = refresh_archive / "rollouts"
        shutil.copytree(prior_rollout_root, rollout_root)
        for task_id in refresh_ids:
            source = replacement_root / _safe_problem_id(task_id)
            if not source.is_dir():
                raise RuntimeError(
                    f"accepted mixed-task refresh is missing rollout {task_id}"
                )
            destination = rollout_root / _safe_problem_id(task_id)
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(source, destination)

    finding_refresh_ids = _mixed_training_task_ids(
        updated,
        train_task_ids=train_task_ids,
        repeats=int(cfg.train_rollouts_per_task),
    )
    evidence_path = (
        training_root
        / (
            f"gen-{controller.generation():03d}-"
            f"{controller.accepted_commit()[:12]}-round-{round_no:02d}-post-accept.json"
        )
    )
    training_root.mkdir(parents=True, exist_ok=True)
    payload = training_evidence_to_json(
        updated,
        generation=controller.generation(),
        source_round=round_no,
    )
    payload.update(
        {
            "evidence_policy": "accepted_targets_plus_remaining_mixed_refresh",
            "parent_evidence_ref": str(prior_evidence_ref.resolve()),
            "rollout_root": str(rollout_root.resolve()),
            "refreshed_mixed_task_ids": list(refresh_ids),
            "counterfactual_refresh_task_ids": list(finding_refresh_ids),
            "counterfactual_refresh_for_round": round_no + 1,
        }
    )
    evidence_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    controller.record_training_cache(
        training_root / "current.json",
        _training_provenance(controller, train_task_ids, cfg),
        evidence_ref=str(evidence_path.resolve()),
    )
    return updated, evidence_path, rollout_root, refreshed, finding_refresh_ids


def run_pi_source_round(
    t: int,
    state: AgentState,
    tasks: dict[str, object],
    train_task_ids: list[str],
    usage_meter: UsageMeter,
    ledger: Ledger,
    cfg: RunConfig,
    *,
    controller: PiSourceEvolution,
    meta_runner: PiSourceMetaRunner,
    test_tasks: Sequence[object],
    self_test_task: object | None = None,
    max_repair_attempts: int = 2,
    max_performance_attempts: int = 3,
    replay_candidate: CandidateOutcome | None = None,
    schedule_sha256: str | None = None,
) -> RoundRecord:
    """Run one source opportunity and freeze an auditable harness state."""

    if t < 1:
        raise ValueError("source-evolution round must be positive")
    causal_on = resolve_causal_components(cfg)
    use_findings = "findings" in causal_on
    use_targets = "targets" in causal_on
    use_review = "review" in causal_on
    store = ArtifactStore(state.run_dir)
    record = RoundRecord(
        round=t,
        select="train",
        provenance=dict(cfg._provenance or {}),
        train_task_ids=list(train_task_ids),
        selection_task_ids=[],
        selection_source=("targeted_train" if use_targets else "full_train"),
    )
    snapshot = usage_meter.snapshot()
    source_root = state.run_dir / "pi-source-evolution"
    round_archive = source_root / "archive" / f"round-{t:02d}"
    baseline_archive = round_archive / "baseline"
    training_root = source_root / "training"
    training_root.mkdir(parents=True, exist_ok=True)

    accepted_package = controller.accepted_runtime_package_root()
    bind_pi_source_runtime(
        state.current_dir,
        generation=controller.generation(),
        source_commit=controller.accepted_commit(),
        package_root=accepted_package,
        node_executable=cfg.pi_source_node_executable or "node",
    )

    training_provenance = _training_provenance(controller, train_task_ids, cfg)
    cache_path = training_root / "current.json"
    decision = controller.training_cache_decision(cache_path, training_provenance)
    training: TrainingBatchEvaluation
    counterfactual_refresh_task_ids: tuple[str, ...] = ()
    # How many contaminated-repeat repair passes this round spent, on either
    # branch; recorded in the salvage note below.
    repair_pass = 0
    if decision.reuse:
        evidence_path = Path(str(decision.evidence_ref or ""))
        if not evidence_path.is_file():
            raise RuntimeError(
                "Pi source training cache points at missing evidence: "
                f"{evidence_path}"
            )
        raw_training_evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        if raw_training_evidence.get("counterfactual_refresh_for_round") == t:
            counterfactual_refresh_task_ids = tuple(
                str(item)
                for item in raw_training_evidence.get(
                    "counterfactual_refresh_task_ids", []
                )
            )
        _generation, source_round, training = training_evidence_from_json(
            raw_training_evidence
        )
        declared_rollout_root = raw_training_evidence.get("rollout_root")
        training_problem_root = (
            Path(str(declared_rollout_root)).resolve()
            if declared_rollout_root
            else source_root
            / "archive"
            / f"round-{source_round:02d}"
            / "baseline"
            / "rollouts"
        )
        if not training_problem_root.is_dir():
            # Resume compatibility for evidence produced before the archive
            # became the canonical source-evolution layout.
            training_problem_root = (
                source_root
                / "rounds"
                / f"round-{source_round:02d}"
                / "training-problems"
            )
        if training.infra_contaminated:
            repair_pass = 1
            training = repair_training_infrastructure(
                training,
                state.current_dir,
                tasks,
                cfg,
                artifact_root=training_problem_root,
            )
            repair_index = 1
            while True:
                repaired_evidence = (
                    training_root
                    / (
                        f"gen-{controller.generation():03d}-"
                        f"{controller.accepted_commit()[:12]}-"
                        f"infra-repair-{repair_index:02d}.json"
                    )
                )
                if not repaired_evidence.exists():
                    break
                repair_index += 1
            repaired_payload = training_evidence_to_json(
                training,
                generation=controller.generation(),
                source_round=t,
            )
            repaired_payload.update(
                {
                    "evidence_policy": "single_repeat_infrastructure_repair",
                    "parent_evidence_ref": str(evidence_path.resolve()),
                    "rollout_root": str(training_problem_root.resolve()),
                }
            )
            repaired_evidence.write_text(
                json.dumps(repaired_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            evidence_path = repaired_evidence
            controller.record_training_cache(
                cache_path,
                training_provenance,
                evidence_ref=str(evidence_path.resolve()),
            )
            record.note = "repaired only contaminated training repeats"
        record.train_task_ids = list(training.task_ids)
        if not record.note:
            record.note = "reused accepted-commit training evidence"
        record.train_evidence_reused = True
    else:
        artifact_root = baseline_archive / "rollouts"
        training_problem_root = artifact_root
        training = _run_journaled_training_batch(
            run_dir=state.run_dir,
            round_no=t,
            phase="baseline-pool",
            generation=controller.generation(),
            harness_dir=state.current_dir,
            task_ids=train_task_ids,
            tasks=tasks,
            cfg=cfg,
            artifact_root=artifact_root,
            schedule_sha256=schedule_sha256,
        )
        # A fresh pool had no repair pass at all: only the reused-evidence
        # branch above called ``repair_training_infrastructure``, so a first
        # round that hit a sandbox control-plane outage went straight to the
        # fail-fast below with every clean rollout it had already paid for
        # discarded.  Rerun just the contaminated logical repeats, bounded, and
        # stop as soon as a pass stops making progress.
        while training.infra_contaminated and repair_pass < _MAX_TRAINING_REPAIR_PASSES:
            repair_pass += 1
            print(
                f"   .. TRAIN round {t}: repairing contaminated repeats "
                f"(pass {repair_pass}/{_MAX_TRAINING_REPAIR_PASSES}, "
                f"{training.unresolved_infra_attempts} unresolved)",
                flush=True,
            )
            repaired = repair_training_infrastructure(
                training,
                state.current_dir,
                tasks,
                cfg,
                artifact_root=training_problem_root,
            )
            if (
                repaired.unresolved_infra_attempts
                >= training.unresolved_infra_attempts
            ):
                training = repaired
                break
            training = repaired
        evidence_path = (
            training_root
            / f"gen-{controller.generation():03d}-{controller.accepted_commit()[:12]}.json"
        )
        initial_payload = training_evidence_to_json(
            training,
            generation=controller.generation(),
            source_round=t,
        )
        initial_payload.update(
            {
                "evidence_policy": "initial_full_training_pool",
                "rollout_root": str(training_problem_root.resolve()),
            }
        )
        evidence_path.write_text(
            json.dumps(initial_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        controller.record_training_cache(
            cache_path,
            training_provenance,
            evidence_ref=str(evidence_path.resolve()),
        )
        record.task_agent_tokens += training.total_tokens
        record.task_agent_usd += training.total_usd
        record.physical_train_rollouts = len(train_task_ids) * int(
            cfg.train_rollouts_per_task
        )

    baseline_archive.mkdir(parents=True, exist_ok=True)
    archived_training_evidence = baseline_archive / "training-evidence.json"
    archived_training_evidence.write_text(
        json.dumps(
            training_evidence_to_json(
                training,
                generation=controller.generation(),
                source_round=(source_round if decision.reuse else t),
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    record.train_mean_reward = training.mean_reward
    record.train_clean_trajectories = training.clean_trajectories
    record.train_infra_errors = training.unresolved_infra_attempts
    record.train_physical_infra_attempts = training.physical_infra_attempts
    record.train_recovered_infra_attempts = training.recovered_infra_attempts
    record.train_invalid_task_ids = list(training.invalid_task_ids)
    record.train_evidence_ref = str(evidence_path.resolve())
    cache_record = {
        "schema_version": 1,
        "round": t,
        "reuse": decision.reuse,
        "reason": decision.reason,
        "source_commit": controller.accepted_commit(),
        "evidence_ref": str(evidence_path.resolve()),
        "training_task_ids": list(train_task_ids),
    }
    store.write_json(
        source_root / "rounds" / f"round-{t:02d}" / "training-cache-decision.json",
        cache_record,
    )

    training_repeats = int(cfg.train_rollouts_per_task)
    contaminated_train_ids = training.contaminated_task_ids(repeats=training_repeats)
    clean_train_ids = training.clean_task_ids(repeats=training_repeats)
    train_salvage: dict[str, Any] | None = None
    if contaminated_train_ids:
        # An unresolved attempt used to void the round outright, no matter how
        # much clean evidence sat beside it. That is the same
        # all-or-nothing veto already removed from the performance gate: a
        # contaminated task carries no signal about the source, but the tasks
        # that did run still do.  Drop the contaminated tasks from the training
        # surface and proceed on the rest, and only fail the round when too
        # little of the surface survives to represent it.
        enough_clean = len(clean_train_ids) >= _min_clean_training_tasks(
            len(training.task_ids)
        )
        train_salvage = {
            "policy": "train_on_clean_subset_after_repair_passes_exhausted",
            "repair_passes": repair_pass,
            "unresolved_infra_attempts": training.unresolved_infra_attempts,
            "contaminated_task_ids": list(contaminated_train_ids),
            "clean_task_ids": list(clean_train_ids),
            "minimum_clean_task_count": _min_clean_training_tasks(
                len(training.task_ids)
            ),
            "minimum_clean_task_fraction": _MIN_CLEAN_TRAINING_FRACTION,
            "enough_clean_tasks": enough_clean,
            "applied": bool(enough_clean),
        }
        record.train_contamination_salvage = train_salvage
    if contaminated_train_ids and not train_salvage["applied"]:
        record.fatal_infrastructure_error = (
            "Pi source training infrastructure contaminated: "
            f"{training.unresolved_infra_attempts} unresolved attempt(s); "
            f"only {len(clean_train_ids)} of {len(training.task_ids)} training "
            "task(s) survived, below the minimum clean surface"
        )
        record.decision_reason = "training_infrastructure_error"
    elif training.eligible_trajectory_count == 0:
        record.decision_reason = "no_eligible_training_evidence"
        record.note = (record.note + "; " if record.note else "") + (
            "no eligible training evidence; source Meta-agent skipped"
        )
    elif _all_training_tasks_solved(
        training, repeats=int(cfg.train_rollouts_per_task)
    ):
        record.decision_reason = "all_training_tasks_solved"
        record.note = (record.note + "; " if record.note else "") + (
            "every training task is all-pass in the incremental accepted pool; "
            "source Meta-agent skipped"
        )
    else:
        failure_evidence = _failure_evidence(
            state.run_dir,
            round_no=t,
            training=training,
            training_problem_root=training_problem_root,
            controller_root=controller.root,
            evidence_root=baseline_archive / "analysis",
        )
        archive_index = write_round_archive_index(
            round_archive,
            round_no=t,
            baseline_paths={
                "training_evidence": str(archived_training_evidence.resolve()),
                "rollouts": str(training_problem_root.resolve()),
                "analysis_index": failure_evidence[0],
                "evolution_ledger": failure_evidence[1],
                "opportunity_index": failure_evidence[2],
                "failure_summary": failure_evidence[3],
            },
        )
        # A salvaged round must not hand the gate a task whose baseline is
        # contaminated: the gate would then read an incomplete baseline and
        # reject the candidate as ``targeted_training_incomplete``.  The frozen
        # validation surface already excludes contaminated tasks; the direct
        # full-training surface has to exclude them explicitly.
        salvage_excluded = (
            set(contaminated_train_ids)
            if train_salvage is not None and train_salvage["applied"]
            else set()
        )
        eligible_target_task_ids = (
            tuple(
                task_id
                for task_id in train_task_ids
                if task_id not in set(training.invalid_task_ids)
                and task_id not in salvage_excluded
            )
            if not use_targets
            else _frozen_validation_surface(
                training,
                train_task_ids=train_task_ids,
                repeats=int(cfg.train_rollouts_per_task),
            )
        )
        anchor_ledger = training_root / "regression-anchors.json"
        anchor_task_ids = (
            ()
            if not use_targets
            else _load_or_initialize_regression_anchors(
                anchor_ledger,
                training=training,
                train_task_ids=train_task_ids,
                repeats=int(cfg.train_rollouts_per_task),
                selection_key=(
                    f"{int(cfg.shuffle_seed)}:original:{controller.accepted_commit()}"
                ),
            )
        )
        gate = LocalPiTargetedTrainingGate(
            controller,
            harness_dir=state.current_dir,
            tasks=[tasks[task_id] for task_id in train_task_ids],
            accepted_training=training,
            cfg=cfg,
            repeats=int(cfg.train_rollouts_per_task),
            evidence_root=round_archive / "candidates",
            baseline_artifact_root=training_problem_root,
            eligible_target_task_ids=eligible_target_task_ids,
            anchor_task_ids=anchor_task_ids,
            direct_full_training=not use_targets,
            # The gate needs the same retry budget the runner enforces, so that
            # its final attempt can decide on the clean subset instead of
            # discarding a candidate over a task that never ran.
            max_physical_attempts=max_performance_attempts,
        )
        candidate_id = f"round-{t:02d}"
        meta_tokens_before = meta_runner.meta_tokens_spent
        meta_usd_before = meta_runner.meta_usd_spent
        result = meta_runner.run_candidate(
            candidate_id,
            failure_evidence=(str(archive_index.resolve()),) + failure_evidence,
            counterfactual_refresh_task_ids=counterfactual_refresh_task_ids,
            performance_gate=gate,
            max_repair_attempts=max_repair_attempts,
            # A direct-mode candidate still gets one scientific evaluation.
            # Extra attempts are used only when that evaluation is explicitly
            # infrastructure-contaminated; the same compiled commit is retried
            # without asking the Meta-agent for another edit or consuming an
            # evolution round.
            max_performance_attempts=max_performance_attempts,
            post_validation_review=use_review,
            causal_findings=use_findings,
            full_training_gate=not use_targets,
            replay_candidate=replay_candidate,
        )
        usage_meter.charge(
            tokens=meta_runner.meta_tokens_spent - meta_tokens_before,
            cost_usd=meta_runner.meta_usd_spent - meta_usd_before,
        )
        record.accepted = result.status == "accepted"
        # Preserve the concrete decision reason instead of collapsing every
        # non-validation rejection to the ambiguous label ``rejected``.  The
        # owner field below makes the boundary explicit: invalid source/build
        # candidates are rejected by source validation, while valid candidates
        # can still be rejected later by the performance gate.
        record.decision_reason = (
            "accepted" if result.status == "accepted" else result.reason
        )
        record.acceptance_rule = (
            "targeted_training_strict_lift"
            if use_targets
            else "direct_full_training_pass1_screen_then_pass3_two_task_lift_no_severe_regression"
        )
        record.meta_summary = result.reason
        record.d_t = _gate_mean_difference(
            result.gate.evidence_ref if result.gate is not None else None
        )
        current_score, candidate_score = _gate_scores(
            result.gate.evidence_ref if result.gate is not None else None
        )
        if result.validation_score is not None:
            record.validation_score = result.validation_score
        if result.gate is not None:
            record.selection_current_cached = result.gate.incumbent_cached
            record.selection_current = result.gate.incumbent_score
            record.selection_candidate = result.gate.candidate_score
            record.task_agent_tokens += result.gate.task_agent_tokens
            record.task_agent_usd += result.gate.task_agent_usd
        record.meta_selection = {
            "mode": (
                "pi_source_evolution"
                if len(causal_on) == 3
                else "pi_source_direct_evolution"
            ),
            "causal_components": sorted(causal_on),
            "treatment": describe_causal_components(causal_on),
            "candidate_id": result.candidate_id,
            "status": result.status,
            "source_commit": result.source_commit,
            "accepted_generation": result.generation,
            "validation_score": result.validation_score,
            "current_score": current_score,
            "candidate_score": candidate_score,
            "rejection_owner": result.rejection_owner,
            "runtime_package_root": (
                str(result.runtime_package_root)
                if result.runtime_package_root is not None
                else None
            ),
            "modules": list(result.modules),
            "candidate_self_test": (
                {
                    "task_id": result.self_test.task_id,
                    "repeats": 1,
                    "reward": result.self_test.reward,
                    "error": result.self_test.error,
                    "evidence_ref": result.self_test.evidence_ref,
                    "feedback_ref": result.self_test.feedback_ref,
                }
                if result.self_test is not None
                else None
            ),
            "performance_gate": (
                {
                    "passed": result.gate.passed,
                    "evidence_ref": result.gate.evidence_ref,
                    "reason": result.gate.reason,
                    "target_task_ids": list(result.gate.target_task_ids),
                    "eligible_target_task_ids": list(
                        result.gate.eligible_target_task_ids
                    ),
                    "anchor_task_ids": list(result.gate.anchor_task_ids),
                    "evaluated_task_ids": list(result.gate.evaluated_task_ids),
                    "candidate_iteration": result.gate.candidate_iteration,
                    "physical_gate_attempt": result.gate.physical_gate_attempt,
                    "archive_root": result.gate.archive_root,
                }
                if result.gate is not None
                else None
            ),
            # ``validation_score`` above is a reject sentinel rather than a
            # measurement: it is 0.0 exactly when the candidate was rejected
            # before the paired benchmark gate ever ran (invalid source, failed
            # Meta submission).  State that explicitly so a reader or dashboard
            # never has to infer it and end up presenting an unevaluated
            # candidate as a measured 0.000 regression.
            "performance_gate_executed": result.gate is not None,
            "performance_attempts": [
                {
                    "passed": attempt.passed,
                    "evidence_ref": attempt.evidence_ref,
                    "feedback_ref": attempt.feedback_ref,
                    "reason": attempt.reason,
                    "target_task_ids": list(attempt.target_task_ids),
                    "eligible_target_task_ids": list(
                        attempt.eligible_target_task_ids
                    ),
                    "anchor_task_ids": list(attempt.anchor_task_ids),
                    "evaluated_task_ids": list(attempt.evaluated_task_ids),
                    "candidate_iteration": attempt.candidate_iteration,
                    "physical_gate_attempt": attempt.physical_gate_attempt,
                    "candidate_rollouts": attempt.candidate_rollouts,
                    "archive_root": attempt.archive_root,
                }
                for attempt in result.performance_attempts
            ],
            "post_validation_reviews": [
                {
                    "decision": review.decision,
                    "implementation_judgment": review.implementation_judgment,
                    "behavior_judgment": review.behavior_judgment,
                    "score_judgment": review.score_judgment,
                    "failure_disposition": review.failure_disposition,
                    "runtime_trigger_evidence": [
                        dict(item) for item in review.runtime_trigger_evidence
                    ],
                    "rationale": review.rationale,
                    "next_direction": review.next_direction,
                    "reflection_ref": review.reflection_ref,
                    "budget_class": "post_review_gate",
                    "duration_seconds": review.duration_seconds,
                }
                for review in result.post_validation_reviews
            ],
        }
        if result.gate is not None:
            record.selection_task_ids = list(result.gate.target_task_ids)
            record.selection_source = (
                "targeted_train" if use_targets else "full_train"
            )
        for attempt in result.performance_attempts:
            record.task_agent_tokens += attempt.total_tokens
            record.task_agent_usd += attempt.total_usd
            record.physical_train_rollouts += attempt.candidate_rollouts
        if result.self_test is not None:
            record.task_agent_tokens += result.self_test.total_tokens
            record.task_agent_usd += result.self_test.total_usd
        if result.status in {"meta_runtime_failed", "meta_submission_failed"}:
            record.note = (record.note + "; " if record.note else "") + (
                f"Meta-agent {result.status.removeprefix('meta_')} rejected this candidate; accepted "
                "source and training evidence remain unchanged for the next round"
            )
            # A provider that refuses every request (bad credential, wrong
            # payload shape, missing model) is not a Meta-agent that failed to
            # produce a candidate: no candidate could ever have been produced.
            # Recording it as a 0.0 validation score would publish an
            # unevaluated candidate as a measured regression, and continuing
            # would spend the remaining rounds against the same dead route.
            # Fail fast the same way workspace mode already does for a fatal
            # meta provider error, and withhold the reject sentinel.
            #
            # A *retryable* provider refusal that outlived the adapter's bounded
            # backoff is the same fact with a different cause: the request never
            # reached the model, so no candidate was ever evaluated.  Treating
            # it as a rejection published a 0.0 for an unevaluated candidate and
            # let the run keep spending rounds into a throttled route (e.g.
            # recording ``validation_score = 0.0`` for un-retried ``HTTP 429``
            # errors).  Withhold the sentinel and stop, so the
            # already-paid rounds stay resumable once the route recovers
            # (``round_resume.is_resumable_meta_infrastructure_decision``).
            meta_disposition = classify_failure(result.reason)
            meta_retry_exhausted = meta_disposition in {
                FailureDisposition.INFRA_RETRYABLE,
                FailureDisposition.PROVIDER_API_429,
                FailureDisposition.PROVIDER_TPM_LIMIT,
                FailureDisposition.PROVIDER_STREAM_ERROR,
            }
            if (
                meta_disposition is FailureDisposition.INFRA_FATAL
                or meta_retry_exhausted
            ):
                record.validation_score = None
                if meta_retry_exhausted:
                    record.meta_infra_contaminated = True
                    record.meta_selection["provider_retry_exhausted"] = True
                    record.meta_selection["failure_disposition"] = (
                        meta_disposition.value
                    )
                # A lost candidate diff is a fault in the controller's own
                # capture path, not a provider that refused the request. Keep
                # the two attributions distinct so the round's audit trail names
                # the component that actually has to be repaired.
                patch_lost = (
                    SOURCE_PATCH_LOST_MARKER in str(result.reason or "").lower()
                )
                if patch_lost:
                    record.decision_reason = "meta_candidate_diff_lost"
                    record.fatal_infrastructure_error = (
                        f"Pi source candidate diff capture failure: {result.reason}"
                    )
                    record.meta_selection["candidate_diff_lost"] = True
                    record.note += (
                        "; fatal candidate diff capture failure: the Meta-agent "
                        "produced candidate bytes that never reached the "
                        "controller, so the candidate was never evaluated"
                    )
                else:
                    # Both dispositions share this decision reason on purpose:
                    # it is the source path's own statement that Meta produced
                    # no scored candidate for an infrastructure reason, and it
                    # is the reason ``is_resumable_meta_infrastructure_decision``
                    # admits for a delayed resume.
                    record.decision_reason = "meta_provider_infrastructure_error"
                    record.fatal_infrastructure_error = (
                        f"Pi source Meta-agent provider infrastructure error: "
                        f"{result.reason}"
                    )
                    record.meta_selection["provider_infrastructure_error"] = True
                    record.note += (
                        "; retryable provider infrastructure error outlived the "
                        "bounded Meta retry budget: the candidate was never "
                        "evaluated"
                        if meta_retry_exhausted
                        else "; fatal provider infrastructure error: the candidate "
                        "was never evaluated"
                    )
                record.meta_selection["validation_score"] = None
        if result.reason == "meta_budget_exhausted_no_valid_modification":
            record.validation_score = None
            record.meta_selection.update(
                validation_score=None,
                downstream_evaluation_skipped=True,
                failure_disposition=FailureDisposition.AGENT.value,
            )
            record.note = (record.note + "; " if record.note else "") + (
                "Meta-agent exhausted its budget without a successful modification; "
                "candidate rejected without downstream evaluation; accepted source "
                "and training evidence remain unchanged for the next round"
            )
        if record.accepted:
            accepted_package = controller.accepted_runtime_package_root()
            shared_changed = any(
                module.startswith("SHARED_") for module in result.modules
            )
            if shared_changed:
                handoff = source_root / "rounds" / f"round-{t:02d}" / "accepted-harness"
                report = materialize_pi_shared_harness(
                    state.current_dir,
                    controller.accepted_source_root(),
                    handoff,
                )
                bind_pi_source_runtime(
                    handoff,
                    generation=controller.generation(),
                    source_commit=controller.accepted_commit(),
                    package_root=accepted_package,
                    node_executable=cfg.pi_source_node_executable or "node",
                )
                state.adopt(handoff, t)
                record.meta_selection["shared_resource_handoff"] = report.to_json()
            else:
                bind_pi_source_runtime(
                    state.current_dir,
                    generation=controller.generation(),
                    source_commit=controller.accepted_commit(),
                    package_root=accepted_package,
                    node_executable=cfg.pi_source_node_executable or "node",
                )
                state.generation = t
            if result.gate is None or not result.gate.evidence_ref:
                raise RuntimeError(
                    "accepted source candidate is missing targeted gate evidence"
                )
            (
                promoted_training,
                promoted_evidence,
                promoted_rollout_root,
                promoted_targets,
            ) = _promote_targeted_training_evidence(
                controller=controller,
                training=training,
                prior_rollout_root=training_problem_root,
                prior_evidence_ref=evidence_path,
                gate_evidence_ref=result.gate.evidence_ref,
                training_root=training_root,
                round_archive=round_archive,
                round_no=t,
                train_task_ids=train_task_ids,
                cfg=cfg,
            )
            if not use_targets:
                selected_improvement_anchor = None
                remaining_mixed: tuple[str, ...] = ()
                finding_refresh_ids: tuple[str, ...] = ()
                final_training = promoted_training
                final_evidence = promoted_evidence
                final_rollout_root = promoted_rollout_root
            else:
                selected_improvement_anchor = _add_improvement_regression_anchor(
                    anchor_ledger,
                    gate_evidence_ref=result.gate.evidence_ref,
                    selection_key=(
                        f"{int(cfg.shuffle_seed)}:{t}:{controller.accepted_commit()}:"
                        "improvement-anchor"
                    ),
                )
                current_mixed = _mixed_training_task_ids(
                    promoted_training,
                    train_task_ids=train_task_ids,
                    repeats=int(cfg.train_rollouts_per_task),
                )
                freshly_scored = {
                    *promoted_targets,
                    *result.gate.anchor_task_ids,
                    *result.gate.evaluated_task_ids,
                }
                remaining_mixed = tuple(
                    task_id
                    for task_id in current_mixed
                    if task_id not in freshly_scored
                )
                (
                    final_training,
                    final_evidence,
                    final_rollout_root,
                    mixed_refresh,
                    finding_refresh_ids,
                ) = _refresh_remaining_mixed_training_evidence(
                    controller=controller,
                    training=promoted_training,
                    prior_rollout_root=promoted_rollout_root,
                    prior_evidence_ref=promoted_evidence,
                    fresh_task_ids=remaining_mixed,
                    harness_dir=state.current_dir,
                    tasks=tasks,
                    cfg=cfg,
                    training_root=training_root,
                    round_archive=round_archive,
                    round_no=t,
                    train_task_ids=train_task_ids,
                    run_dir=state.run_dir,
                    schedule_sha256=schedule_sha256,
                )
                if mixed_refresh is not None:
                    record.task_agent_tokens += mixed_refresh.total_tokens
                    record.task_agent_usd += mixed_refresh.total_usd
                    record.physical_train_rollouts += len(mixed_refresh.trajectories)
            record.meta_selection["promoted_training_evidence"] = {
                "evidence_ref": str(final_evidence.resolve()),
                "rollout_root": str(final_rollout_root.resolve()),
                "updated_target_task_ids": list(promoted_targets),
                "refreshed_remaining_mixed_task_ids": list(remaining_mixed),
                "counterfactual_refresh_task_ids": list(finding_refresh_ids),
                "selected_improvement_anchor_task_id": selected_improvement_anchor,
                "next_round_anchor_task_ids": (
                    []
                    if not use_targets
                    else list(
                        _load_or_initialize_regression_anchors(
                            anchor_ledger,
                            training=final_training,
                            train_task_ids=train_task_ids,
                            repeats=int(cfg.train_rollouts_per_task),
                            selection_key=(
                                f"{int(cfg.shuffle_seed)}:original:"
                                f"{controller.accepted_commit()}"
                            ),
                        )
                    )
                ),
                "mean_reward": final_training.mean_reward,
            }

    delta_tokens, delta_usd = usage_meter.delta_since(snapshot)
    record.tokens_spent = delta_tokens
    record.usd_spent = delta_usd
    record.budget_remaining = usage_meter.remaining
    state.freeze_round(t)
    ledger.record_round(record)
    store.write_json(
        source_root / "rounds" / f"round-{t:02d}" / "decision.json",
        record.to_json(),
    )
    store.write_json(
        state.run_dir / "agent-current-source-runtime.json",
        {
            "schema_version": 1,
            "round": t,
            "accepted": record.accepted,
            "generation": controller.generation(),
            "source_commit": controller.accepted_commit(),
            "local_runtime_package_root": str(
                controller.accepted_runtime_package_root()
            ),
        },
    )
    return record


def complete_accepted_pi_source_round(
    plan: Any,
    state: AgentState,
    usage_meter: UsageMeter,
    ledger: Ledger,
    cfg: RunConfig,
    *,
    controller: PiSourceEvolution,
    record: RoundRecord,
) -> RoundRecord:
    """Write the commit tail of a round the controller already accepted.

    ``run_pi_source_round`` accepts in two steps: ``controller.accept()`` moves
    the refs and rewrites ``state.json``, and only then does the runner promote
    the accepted target evidence, freeze the harness, append the ledger row and
    write the round decision.  A raise in between leaves generation N accepted
    with none of that tail on disk (see :mod:`rsibench.pi_source.commit_resume`).

    This replays exactly that tail, in the same order, for the ``not
    use_targets`` shape the plan admits: no mixed-task refresh batch and no
    improvement anchor, so nothing here re-runs a rollout or spends a token.
    ``record`` is the reconstruction the resume preparer built from the round's
    already-paid artifacts; the promoted-evidence block is filled in here because
    only the promoter knows it.
    """

    t = int(plan.round_no)
    if controller.generation() != int(plan.generation):
        raise RuntimeError(
            "commit completion generation drifted from the accepted controller state"
        )
    if controller.accepted_commit() != str(plan.accepted_commit):
        raise RuntimeError(
            "commit completion accepted commit drifted from the controller state"
        )
    store = ArtifactStore(state.run_dir)
    source_root = state.run_dir / "pi-source-evolution"
    training_root = source_root / "training"
    prior_evidence = Path(str(plan.prior_evidence_ref))
    _generation, _source_round, training = training_evidence_from_json(
        json.loads(prior_evidence.read_text(encoding="utf-8"))
    )

    # The same binding the accept branch performs: the frozen harness must point
    # at the accepted generation's built runtime before it is snapshotted, or
    # ``agent_r{t}`` would name the parent's package.
    bind_pi_source_runtime(
        state.current_dir,
        generation=controller.generation(),
        source_commit=controller.accepted_commit(),
        package_root=controller.accepted_runtime_package_root(),
        node_executable=cfg.pi_source_node_executable or "node",
    )
    state.generation = t

    (
        promoted_training,
        promoted_evidence,
        promoted_rollout_root,
        promoted_targets,
    ) = _promote_targeted_training_evidence(
        controller=controller,
        training=training,
        prior_rollout_root=Path(str(plan.prior_rollout_root)),
        prior_evidence_ref=prior_evidence,
        gate_evidence_ref=str(plan.gate_evidence_ref),
        training_root=training_root,
        round_archive=source_root / "archive" / f"round-{t:02d}",
        round_no=t,
        train_task_ids=list(plan.train_task_ids),
        cfg=cfg,
    )
    record.meta_selection["promoted_training_evidence"] = {
        "evidence_ref": str(promoted_evidence.resolve()),
        "rollout_root": str(promoted_rollout_root.resolve()),
        "updated_target_task_ids": list(promoted_targets),
        "refreshed_remaining_mixed_task_ids": [],
        "counterfactual_refresh_task_ids": [],
        "selected_improvement_anchor_task_id": None,
        "next_round_anchor_task_ids": [],
        "mean_reward": promoted_training.mean_reward,
    }
    # Recorded so the round is legible as a completion rather than as a round
    # that ran normally: its Meta and gate work happened in an earlier process.
    record.meta_selection["commit_completed_by_resume"] = True
    record.note = (
        (record.note + "; " if record.note else "")
        + "commit tail completed by pi-source-commit-resume from the round's own "
        "paid gate evidence; no rollout or Meta work was repeated"
    )
    state.freeze_round(t)
    ledger.record_round(record)
    store.write_json(
        source_root / "rounds" / f"round-{t:02d}" / "decision.json",
        record.to_json(),
    )
    store.write_json(
        state.run_dir / "agent-current-source-runtime.json",
        {
            "schema_version": 1,
            "round": t,
            "accepted": record.accepted,
            "generation": controller.generation(),
            "source_commit": controller.accepted_commit(),
            "local_runtime_package_root": str(
                controller.accepted_runtime_package_root()
            ),
        },
    )
    # The reconstruction already charged this round's Meta spend to the record;
    # replay it onto the resumed meter so the next round's ``delta_since``
    # baseline and the run's budget accounting match a run that never crashed.
    usage_meter.charge(tokens=int(record.tokens_spent), cost_usd=float(record.usd_spent))
    return record
