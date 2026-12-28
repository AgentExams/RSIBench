"""Cached absolute-score gate for locally-built Pi source candidates.

The incumbent is evaluated once per accepted generation.  Later source
candidates run only their own test pass and compare its absolute mean reward
against the cached incumbent.  A rejection never invalidates the cache; an
acceptance atomically promotes the candidate evaluation into it.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from ..config import RunConfig
from ..evaluator import evaluate_harness
from ..failure_policy import is_infrastructure_failure, is_task_invalid_failure
from ..gate_stats import statistical_gate
from ..providers.base import TaskRecord
from ..tasks import Task
from .learning import causal_target_task_ids
from .archive import archive_candidate_source, archive_evaluation_rollouts
from .evolution import CandidateOutcome, PiSourceEvolution
from .meta_runner import CandidateSelfTestResult, PerformanceGateDecision
from .modules import SHARED_RESOURCE_LAYER
from .shared import materialize_pi_shared_harness
from ..training_batch import TrainingBatchEvaluation
from ..types import Evaluation, EvaluationCell, InfrastructureAttempt, TaskScore

# Fraction of the evaluated surface that must survive infrastructure
# contamination before the direct full-training gate is allowed to decide on the
# clean subset instead of discarding the candidate outright.  Below this the
# remaining evidence is too thin to represent the training surface and the
# contamination veto stands.
_MIN_CLEAN_TASK_FRACTION = 0.75
_MIN_CLEAN_TASK_COUNT = 2
_PASS1_REGRESSION_LIMIT = 3


class LocalPiCandidateSelfTest:
    """Run one controller-selected training task on a built candidate.

    This is diagnostic evidence for the Meta-agent, not an acceptance gate.  The
    controller fixes the task and repeat count, and never mounts test evidence.
    """

    def __init__(
        self,
        controller: PiSourceEvolution,
        *,
        harness_dir: Path | str,
        task: Task | TaskRecord,
        cfg: RunConfig,
        evidence_root: Path | str,
    ) -> None:
        self.controller = controller
        self.harness_dir = Path(harness_dir).resolve()
        self.task = task
        self.cfg = cfg
        self.evidence_root = Path(evidence_root).resolve()

    @staticmethod
    def _artifact_files(evaluation: Evaluation) -> list[str]:
        files: set[str] = set()
        for cell in evaluation.cells:
            if not cell.artifact_ref:
                continue
            root = Path(cell.artifact_ref)
            for relative in (
                "agent/trajectory.json",
                "agent/pi.txt",
                "result.json",
                "exception.txt",
            ):
                path = root / relative
                if path.is_file():
                    files.add(str(path.resolve()))
        return sorted(files)

    def __call__(
        self, outcome: CandidateOutcome, candidate_package: Path
    ) -> CandidateSelfTestResult:
        if outcome.source_commit is None:
            raise ValueError("candidate self-test requires a source commit")
        task_id = self.task.task_id
        root = (
            self.evidence_root
            / outcome.candidate_id
            / f"commit-{outcome.source_commit[:12]}"
        )
        root.mkdir(parents=True, exist_ok=False)
        candidate_harness = self.harness_dir
        validation = outcome.validation
        modules = validation.modules if validation is not None else ()
        registry = self.controller.module_registry
        if registry is not None and any(
            registry.by_id[module].layer == SHARED_RESOURCE_LAYER
            for module in modules
        ):
            candidate_harness = root / "candidate-harness"
            materialize_pi_shared_harness(
                self.harness_dir,
                self.controller.candidate_worktree(outcome.candidate_id),
                candidate_harness,
            )
        evaluation = evaluate_harness(
            candidate_harness,
            [self.task],
            LocalPiPairedPerformanceGate._cfg_with_runtime(
                self.cfg,
                candidate_package,
                source_commit=outcome.source_commit,
                generation=self.controller.generation() + 1,
            ),
            repeats=1,
        )
        cell = evaluation.cells[0] if evaluation.cells else None
        reward = float(cell.reward) if cell and cell.reward is not None else None
        error = str(cell.error) if cell and cell.error else None
        evidence = root / "candidate-self-test.json"
        evidence.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "purpose": (
                        "one fixed training-task candidate diagnostic; not an "
                        "acceptance score and not test evidence"
                    ),
                    "candidate_id": outcome.candidate_id,
                    "candidate_source_commit": outcome.source_commit,
                    "task_id": task_id,
                    "repeats": 1,
                    "reward": reward,
                    "error": error,
                    "artifact_files": self._artifact_files(evaluation),
                    "evaluation": asdict(evaluation),
                },
                ensure_ascii=False,
                indent=2,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        feedback = root / "meta-review-feedback.md"
        feedback.write_text(
            "# Candidate fixed-training-task self-test completed\n\n"
            f"- Task: `{task_id}`\n"
            "- Repeats: `1`\n"
            f"- Reward: `{reward}`\n"
            f"- Error: `{error or 'none'}`\n"
            f"- Evidence: `{evidence.resolve()}`\n\n"
            "This is diagnostic training evidence, not an acceptance gate. On the "
            "next Meta attempt, inspect the staged candidate-self-test evidence and "
            "its trajectory. Judge every submitted causal objective against its "
            "predicted behavior. If the result supports the cumulative diff, preserve "
            "it and resubmit the same causal contract without cosmetic churn. If it "
            "falsifies an objective, revise or revert that objective and update the "
            "cumulative causal contract. The controller will clean-build again before "
            "the performance gate.\n",
            encoding="utf-8",
        )
        return CandidateSelfTestResult(
            task_id=task_id,
            reward=reward,
            error=error,
            evidence_ref=str(evidence.resolve()),
            feedback_ref=str(feedback.resolve()),
            total_tokens=int(evaluation.total_tokens),
            total_usd=float(evaluation.total_usd),
        )


class LocalPiTargetedTrainingGate:
    """Test causal targets, or the full frozen training split in direct mode.

    The accepted-arm scores are immutable cached training evidence.  A source
    candidate is run exactly ``repeats`` times on its current declared targets
    and every controller-protected anchor. A candidate passes only when its
    targets and anchors do not regress and at least one target improves. The
    anchor set contains one original all-pass task plus at most one improved
    target added by each accepted generation.
    """

    def __init__(
        self,
        controller: PiSourceEvolution,
        *,
        harness_dir: Path | str,
        tasks: Iterable[Task | TaskRecord],
        accepted_training: TrainingBatchEvaluation,
        cfg: RunConfig,
        repeats: int,
        evidence_root: Path | str,
        baseline_artifact_root: Path | str | None = None,
        eligible_target_task_ids: Iterable[str] = (),
        anchor_task_ids: Iterable[str] = (),
        direct_full_training: bool = False,
        max_physical_attempts: int = 1,
    ) -> None:
        if repeats < 1:
            raise ValueError("targeted training gate repeats must be positive")
        self.controller = controller
        self.harness_dir = Path(harness_dir).resolve()
        self.tasks = {task.task_id: task for task in tasks}
        self.accepted_training = accepted_training
        self.cfg = cfg
        self.repeats = int(repeats)
        self.evidence_root = Path(evidence_root).resolve()
        self.baseline_artifact_root = (
            Path(baseline_artifact_root).resolve()
            if baseline_artifact_root is not None
            else None
        )
        self.eligible_target_task_ids = tuple(
            dict.fromkeys(str(item) for item in eligible_target_task_ids)
        )
        self.anchor_task_ids = tuple(
            dict.fromkeys(str(item) for item in anchor_task_ids)
        )
        self.direct_full_training = bool(direct_full_training)
        self.max_physical_attempts = max(1, int(max_physical_attempts))
        self._calls: dict[str, int] = {}

    def _next_attempt_number(self, candidate_id: str) -> int:
        """Attempt number that does not collide with evidence already on disk.

        The in-memory counter alone is only correct for a process that ran the
        candidate from its first attempt.  A ``--resume`` builds a fresh gate
        against a run directory that already holds ``attempt-01``, so the
        counter restarts at 1, ``mkdir(exist_ok=False)`` raises
        ``FileExistsError``, and the resume dies inside the round instead of
        continuing.
        Read the directory too and take whichever is higher, so a resume appends
        evidence rather than colliding with it and no prior attempt is
        overwritten.
        """

        counted = self._calls.get(candidate_id, 0)
        root = self.evidence_root / candidate_id
        highest_on_disk = 0
        if root.is_dir():
            for entry in root.iterdir():
                if not entry.is_dir():
                    continue
                suffix = entry.name.removeprefix("attempt-")
                if suffix == entry.name or not suffix.isdigit():
                    continue
                highest_on_disk = max(highest_on_disk, int(suffix))
        return max(counted, highest_on_disk) + 1

    @staticmethod
    def _min_clean_tasks(evaluated_count: int) -> int:
        """Smallest surviving surface that may still carry a gate decision."""

        return max(
            _MIN_CLEAN_TASK_COUNT,
            math.ceil(_MIN_CLEAN_TASK_FRACTION * evaluated_count),
        )

    @staticmethod
    def _clean_reward(error: str | None, reward: float | None) -> float | None:
        if (
            reward is None
            or is_infrastructure_failure(error)
            or is_task_invalid_failure(error)
        ):
            return None
        return float(reward)

    def __call__(
        self, outcome: CandidateOutcome, candidate_package: Path
    ) -> PerformanceGateDecision:
        if outcome.source_commit is None:
            raise ValueError("targeted training gate candidate has no source commit")
        manifest = self.controller.candidate_manifest(outcome.candidate_id)
        if manifest is None:
            raise ValueError("targeted training gate requires a change manifest")
        declared_target_ids = (
            (
                self.eligible_target_task_ids
                if self.eligible_target_task_ids
                else tuple(self.tasks)
            )
            if self.direct_full_training
            else causal_target_task_ids(manifest)
        )
        eligible_target_ids = (
            self.eligible_target_task_ids
            if self.eligible_target_task_ids
            else tuple(self.tasks)
        )
        outside_validation_surface = tuple(
            task_id
            for task_id in declared_target_ids
            if task_id not in eligible_target_ids
        )
        evaluated_ids = tuple(
            dict.fromkeys((*declared_target_ids, *self.anchor_task_ids))
        )
        call = self._next_attempt_number(outcome.candidate_id)
        self._calls[outcome.candidate_id] = call
        root = self.evidence_root / outcome.candidate_id / f"attempt-{call:02d}"
        root.mkdir(parents=True, exist_ok=False)

        baseline_rows: dict[str, list[float]] = {
            task_id: [] for task_id in evaluated_ids
        }
        invalid_reasons: list[str] = []
        if not self.anchor_task_ids and not self.direct_full_training:
            invalid_reasons.append("no_regression_anchor_available")
        if outside_validation_surface:
            invalid_reasons.append(
                "target_outside_frozen_validation_surface:"
                + ",".join(outside_validation_surface)
            )
        for task_id in evaluated_ids:
            if task_id not in self.tasks:
                invalid_reasons.append(f"unknown_evaluated_task:{task_id}")
            if task_id in set(self.accepted_training.invalid_task_ids):
                invalid_reasons.append(f"invalid_baseline_task:{task_id}")
        for row in self.accepted_training.trajectories:
            if row.task_id not in baseline_rows:
                continue
            reward = self._clean_reward(row.error, row.reward)
            if reward is not None:
                baseline_rows[row.task_id].append(reward)
        for task_id, rewards in baseline_rows.items():
            if len(rewards) != self.repeats:
                invalid_reasons.append(
                    f"incomplete_baseline:{task_id}:{len(rewards)}/{self.repeats}"
                )
            elif (
                not self.direct_full_training
                and task_id in declared_target_ids
                and sum(rewards) / len(rewards) >= 1.0
            ):
                invalid_reasons.append(f"no_improvement_room:{task_id}")

        candidate: Evaluation | None = None
        candidate_harness = self.harness_dir
        screening: dict[str, Any] | None = None
        screen_rejected = False
        if declared_target_ids and evaluated_ids and not invalid_reasons:
            validation = outcome.validation
            modules = validation.modules if validation is not None else ()
            registry = self.controller.module_registry
            if registry is not None and any(
                registry.by_id[module].layer == SHARED_RESOURCE_LAYER
                for module in modules
            ):
                candidate_harness = root / "candidate-harness"
                materialize_pi_shared_harness(
                    self.harness_dir,
                    self.controller.candidate_worktree(outcome.candidate_id),
                    candidate_harness,
                )
            candidate = evaluate_harness(
                candidate_harness,
                [self.tasks[task_id] for task_id in evaluated_ids],
                LocalPiPairedPerformanceGate._cfg_with_runtime(
                    self.cfg,
                    candidate_package,
                    source_commit=outcome.source_commit,
                    generation=self.controller.generation() + 1,
                ),
                # A direct full-training candidate is screened with one paired
                # rollout per task.  Only a passing screen expands to the
                # remaining repeats; the evaluator resume map prevents repeat
                # zero from being launched twice.
                repeats=(1 if self.direct_full_training and self.repeats >= 3 else self.repeats),
            )

        candidate_rows: dict[str, list[float]] = {
            task_id: [] for task_id in evaluated_ids
        }
        contaminated: set[str] = set()
        if candidate is not None:
            for cell in candidate.cells:
                if cell.task_id not in candidate_rows:
                    continue
                reward = self._clean_reward(cell.error, cell.reward)
                if reward is None:
                    contaminated.add(cell.task_id)
                else:
                    candidate_rows[cell.task_id].append(reward)
            for task_id, rewards in candidate_rows.items():
                if len(rewards) != self.repeats and not (
                    self.direct_full_training and self.repeats >= 3
                ):
                    contaminated.add(task_id)

            # A task contaminated during the screen must not collapse the whole
            # round to a single repeat: the remaining repeats are still what the
            # gate decides on.  Expand over the surviving tasks whenever they
            # still represent the training surface, and leave the contaminated
            # task marked so the runner can retry or the salvage rule can fire.
            screen_ids = tuple(
                task_id for task_id in evaluated_ids if task_id not in contaminated
            )
            if (
                self.direct_full_training
                and self.repeats >= 3
                and screen_ids
                and (
                    not contaminated
                    or len(screen_ids) >= self._min_clean_tasks(len(evaluated_ids))
                )
            ):
                baseline_one = [baseline_rows[t][0] for t in screen_ids]
                candidate_one = [candidate_rows[t][0] for t in screen_ids]
                pass1_improved = (
                    sum(candidate_one) / len(candidate_one)
                    > sum(baseline_one) / len(baseline_one)
                )
                pass1_regressions = [
                    task_id
                    for task_id, before, after in zip(
                        screen_ids, baseline_one, candidate_one
                    )
                    if before >= 1.0 and after <= 0.0
                ]
                # Pass-1 is an inexpensive catastrophic-regression screen, not
                # an acceptance decision.  A tied or lower single repeat is too
                # noisy to discard a candidate before the remaining repeats are
                # evaluated.  The full three-repeat gate below still requires
                # aggregate improvement, at least two improved tasks, and no
                # severe task regression before accepting the candidate.
                screen_rejected = len(pass1_regressions) >= _PASS1_REGRESSION_LIMIT
                screening = {
                    "policy": "paired_pass1_screen_then_resume_remaining_repeats",
                    "screen_repeats": 1,
                    "required_repeats": self.repeats,
                    "baseline_mean": sum(baseline_one) / len(baseline_one),
                    "candidate_mean": sum(candidate_one) / len(candidate_one),
                    "strict_total_improvement": pass1_improved,
                    "mean_improvement_required": False,
                    "pass1_regression_task_ids": pass1_regressions,
                    "screen_rejected": screen_rejected,
                    "screen_task_ids": list(screen_ids),
                    "screen_contaminated_task_ids": sorted(contaminated),
                }
                if not screen_rejected:
                    resume_outcomes, prior_attempts = _resume_outcomes_from_first_repeat(candidate)
                    candidate = evaluate_harness(
                        candidate_harness,
                        [self.tasks[task_id] for task_id in evaluated_ids],
                        LocalPiPairedPerformanceGate._cfg_with_runtime(
                            self.cfg,
                            candidate_package,
                            source_commit=outcome.source_commit,
                            generation=self.controller.generation() + 1,
                        ),
                        repeats=self.repeats,
                        resume_outcomes=resume_outcomes,
                        prior_infra_attempts=prior_attempts,
                    )
                    candidate_rows = {task_id: [] for task_id in evaluated_ids}
                    contaminated.clear()
                    for cell in candidate.cells:
                        reward = self._clean_reward(cell.error, cell.reward)
                        if reward is None:
                            contaminated.add(cell.task_id)
                        else:
                            candidate_rows[cell.task_id].append(reward)
                    for task_id, rewards in candidate_rows.items():
                        if len(rewards) != self.repeats:
                            contaminated.add(task_id)

        # A task whose rollouts died on infrastructure carries no signal about
        # the candidate.  Retrying the whole evaluation is the first remedy, but
        # once the retry budget is exhausted the alternative to deciding on the
        # clean subset is discarding a candidate that may have won on every task
        # that actually ran.  Salvage only while the surviving surface still
        # represents the training set.
        clean_ids = tuple(
            task_id for task_id in evaluated_ids if task_id not in contaminated
        )
        salvage_ids: tuple[str, ...] = ()
        salvage: dict[str, Any] | None = None
        if contaminated and self.direct_full_training:
            retries_exhausted = call >= self.max_physical_attempts
            enough_clean = len(clean_ids) >= self._min_clean_tasks(len(evaluated_ids))
            if retries_exhausted and enough_clean:
                salvage_ids = clean_ids
            salvage = {
                "policy": "decide_on_clean_subset_after_retry_budget_exhausted",
                "physical_gate_attempt": call,
                "max_physical_attempts": self.max_physical_attempts,
                "retries_exhausted": retries_exhausted,
                "contaminated_task_ids": sorted(contaminated),
                "clean_task_ids": list(clean_ids),
                "minimum_clean_task_count": self._min_clean_tasks(len(evaluated_ids)),
                "minimum_clean_task_fraction": _MIN_CLEAN_TASK_FRACTION,
                "enough_clean_tasks": enough_clean,
                "applied": bool(salvage_ids),
            }
        decision_ids = salvage_ids or evaluated_ids

        task_scores: list[dict[str, Any]] = []
        deltas: dict[str, float] = {}
        for task_id in evaluated_ids:
            baseline_values = baseline_rows.get(task_id, [])
            candidate_values = candidate_rows.get(task_id, [])
            baseline_mean = (
                sum(baseline_values) / len(baseline_values)
                if baseline_values
                else None
            )
            candidate_mean = (
                sum(candidate_values) / len(candidate_values)
                if candidate_values
                else None
            )
            delta = (
                candidate_mean - baseline_mean
                if baseline_mean is not None and candidate_mean is not None
                else None
            )
            if delta is not None:
                deltas[task_id] = delta
            roles: list[str] = []
            if task_id in declared_target_ids:
                roles.append(
                    "direct_search_task"
                    if self.direct_full_training
                    else "causal_target"
                )
            if task_id in self.anchor_task_ids:
                roles.append("regression_anchor")
            task_scores.append(
                {
                    "task_id": task_id,
                    "roles": roles,
                    "baseline_rewards": baseline_values,
                    "candidate_rewards": candidate_values,
                    "baseline_mean": baseline_mean,
                    "candidate_mean": candidate_mean,
                    "delta": delta,
                }
            )

        archived_baseline_rollouts: list[dict[str, Any]] = []
        if self.baseline_artifact_root is not None:
            for row in self.accepted_training.trajectories:
                if row.task_id not in evaluated_ids:
                    continue
                safe_task = re.sub(
                    r"[^A-Za-z0-9._-]+", "_", str(row.task_id)
                ).strip("_") or "task"
                rollout_root = (
                    self.baseline_artifact_root
                    / safe_task
                    / f"repeat_{row.repeat_index:02d}"
                )
                trajectory = rollout_root / "trajectory.jsonl"
                score = rollout_root / "score.json"
                mechanism = rollout_root / "pi-mechanism-evidence.json"
                archived_baseline_rollouts.append(
                    {
                        "task_id": row.task_id,
                        "repeat_index": row.repeat_index,
                        "reward": row.reward,
                        "error": row.error,
                        "trajectory_path": (
                            str(trajectory.resolve()) if trajectory.is_file() else None
                        ),
                        "score_path": str(score.resolve()) if score.is_file() else None,
                        "mechanism_evidence_path": (
                            str(mechanism.resolve()) if mechanism.is_file() else None
                        ),
                    }
                )

        # The aggregate is paired: it spans exactly the tasks the decision is
        # made on, so a salvaged decision compares like with like.
        baseline_values_all = [
            reward
            for task_id in decision_ids
            for reward in baseline_rows.get(task_id, [])
        ]
        candidate_values_all = [
            reward
            for task_id in decision_ids
            for reward in candidate_rows.get(task_id, [])
        ]
        baseline_mean_all = (
            sum(baseline_values_all) / len(baseline_values_all)
            if baseline_values_all
            else None
        )
        candidate_mean_all = (
            sum(candidate_values_all) / len(candidate_values_all)
            if candidate_values_all
            else None
        )
        improved_task_ids = sorted(
            task_id
            for task_id, delta in deltas.items()
            if delta > 0.0 and task_id in set(decision_ids)
        )
        severe_regression_task_ids = sorted(
            row["task_id"]
            for row in task_scores
            if row["task_id"] in set(decision_ids)
            and row["baseline_mean"] == 1.0
            and row["candidate_mean"] is not None
            and row["candidate_mean"] <= (1.0 / 3.0)
        )

        if not declared_target_ids:
            passed, reason = False, "no_causal_target_tasks"
        elif invalid_reasons:
            passed, reason = False, "invalid_causal_target_tasks"
        elif screen_rejected:
            passed, reason = False, "direct_full_training_pass1_screen_rejected"
        elif contaminated and not salvage_ids:
            passed, reason = False, "targeted_training_infrastructure_contaminated"
        elif len(set(decision_ids) & set(deltas)) != len(decision_ids):
            passed, reason = False, "targeted_training_incomplete"
        elif self.direct_full_training and severe_regression_task_ids:
            passed, reason = False, "direct_full_training_severe_task_regression"
        elif self.direct_full_training and len(improved_task_ids) < 2:
            passed, reason = False, "direct_full_training_insufficient_task_improvements"
        elif (
            self.direct_full_training
            and baseline_mean_all is not None
            and candidate_mean_all is not None
            and candidate_mean_all > baseline_mean_all
        ):
            passed = True
            reason = (
                "direct_full_training_improved_on_clean_subset"
                if salvage_ids
                else "direct_full_training_improved"
            )
        elif self.direct_full_training:
            passed, reason = False, "direct_full_training_no_improvement"
        elif any(delta < 0.0 for delta in deltas.values()):
            passed, reason = False, "targeted_training_regressed"
        elif not any(deltas.get(task_id, 0.0) > 0.0 for task_id in declared_target_ids):
            passed, reason = False, "targeted_training_no_improvement"
        else:
            passed, reason = True, "targeted_training_improved"

        target_validation_root = root / "target-validation"
        target_validation_root.mkdir(parents=True, exist_ok=True)
        archived_rollouts = archive_evaluation_rollouts(
            candidate, target_validation_root / "rollouts"
        )
        source_archive = archive_candidate_source(
            self.controller.candidate_worktree(outcome.candidate_id),
            root / "source",
            patch_source=outcome.validation.patch_path if outcome.validation else None,
        )
        evidence = target_validation_root / "result.json"
        evidence.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "candidate_id": outcome.candidate_id,
                    "performance_attempt": call,
                    "candidate_iteration": (
                        1
                        if candidate is not None
                        and (not contaminated or bool(salvage_ids))
                        else 0
                    ),
                    "physical_gate_attempt": call,
                    "accepted_source_commit": self.controller.accepted_commit(),
                    "candidate_source_commit": outcome.source_commit,
                    "target_task_ids": list(declared_target_ids),
                    "eligible_target_task_ids": list(eligible_target_ids),
                    "anchor_task_ids": list(self.anchor_task_ids),
                    "evaluated_task_ids": list(evaluated_ids),
                    "repeats": self.repeats,
                    "evaluation_policy": (
                        "direct_full_training_pass1_screen_then_pass3_two_task_lift_no_severe_regression"
                        if self.direct_full_training
                        else "targeted_nonregression"
                    ),
                    "baseline_mean": baseline_mean_all,
                    "candidate_mean": candidate_mean_all,
                    "mean_delta": (
                        candidate_mean_all - baseline_mean_all
                        if baseline_mean_all is not None
                        and candidate_mean_all is not None
                        else None
                    ),
                    "improved_task_ids": improved_task_ids,
                    "improved_task_count": len(improved_task_ids),
                    "minimum_improved_task_count": 2,
                    "severe_regression_task_ids": severe_regression_task_ids,
                    "severe_regression_rule": "baseline_3_of_3_to_candidate_at_most_1_of_3",
                    "screening": screening,
                    "contamination_salvage": salvage,
                    "decision_task_ids": list(decision_ids),
                    "baseline_source": "cached_accepted_training_evidence",
                    "task_scores": task_scores,
                    "archived_baseline_rollouts": archived_baseline_rollouts,
                    "invalid_reasons": invalid_reasons,
                    "contaminated_task_ids": sorted(contaminated),
                    "passed": passed,
                    "reason": reason,
                    "candidate_artifact_files": (
                        LocalPiCandidateSelfTest._artifact_files(candidate)
                        if candidate is not None
                        else []
                    ),
                    "archived_candidate_rollouts": archived_rollouts,
                    "archived_candidate_source": source_archive,
                    "candidate_evaluation": asdict(candidate) if candidate else None,
                },
                ensure_ascii=False,
                indent=2,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        feedback = target_validation_root / "meta-review-feedback.md"
        score_lines = "\n".join(
            "- `{task_id}`: baseline `{baseline_mean}`, candidate "
            "`{candidate_mean}`, delta `{delta}`".format(**row)
            for row in task_scores
        )
        feedback_title = (
            "# Direct full-training gate result\n\n"
            if self.direct_full_training
            else "# Targeted training gate result\n\n"
        )
        candidate_rollouts = len(candidate.cells) if candidate else 0
        if self.direct_full_training:
            repeat_summary = (
                f"- Configured repeats per task: `{self.repeats}`\n"
                f"- Recorded candidate rollouts: `{candidate_rollouts}`\n"
            )
            if screening is not None:
                count = len(screening["pass1_regression_task_ids"])
                repeat_summary += (
                    f"- Pass@1 regressions: `{count}`\n"
                    "  The first-repeat mean is diagnostic. The screen stops when "
                    f"{_PASS1_REGRESSION_LIMIT} or more tasks drop from a pass to "
                    "zero on the paired first repeat.\n"
                )
                if screen_rejected:
                    repeat_summary += (
                        "  The controller skipped the remaining repeats. The task "
                        "scores below compare one candidate repeat with the full "
                        "cached baseline.\n"
                    )
        else:
            repeat_summary = f"- Repeats per claimed task: `{self.repeats}`\n"
        feedback_tail = (
            "The full gate requires a higher overall mean and improvements on at "
            "least two tasks. It rejects any drop from a task mean of 1 to 1/3 or "
            "less on the tasks used for the decision.\n"
            if self.direct_full_training
            else "The controller runs only the current declared targets plus the "
            f"cumulative regression anchors: {list(self.anchor_task_ids)}. "
            "Unselected mixed tasks are not rerun. The next evolution round may select "
            "different targets from the frozen non-all-pass validation surface, ordered mixed-first "
            f"then zero-pass: {list(eligible_target_ids)}. The accepted baseline was "
            "reused; only your built candidate ran. The controller archives this evidence "
            "and its post-review for the next evolution round; it will not request another "
            "scored source edit in the current round.\n"
        )
        feedback.write_text(
            feedback_title
            + f"- Result: `{reason}`\n"
            f"- Candidate source commit: `{outcome.source_commit}`\n"
            f"{repeat_summary}"
            f"- Evidence: `{evidence.resolve()}`\n\n"
            f"{score_lines or '- No executable causal targets were declared.'}\n\n"
            + feedback_tail,
            encoding="utf-8",
        )
        return PerformanceGateDecision(
            passed=passed,
            evidence_ref=str(evidence.resolve()),
            reason=reason,
            feedback_ref=str(feedback.resolve()),
            target_task_ids=declared_target_ids,
            eligible_target_task_ids=eligible_target_ids,
            anchor_task_ids=self.anchor_task_ids,
            evaluated_task_ids=evaluated_ids,
            candidate_iteration=(
                1
                if candidate is not None and (not contaminated or bool(salvage_ids))
                else 0
            ),
            physical_gate_attempt=call,
            total_tokens=int(candidate.total_tokens) if candidate else 0,
            total_usd=float(candidate.total_usd) if candidate else 0.0,
            candidate_rollouts=candidate_rollouts,
            archive_root=str(root.resolve()),
        )


def _paired_reward_differences(
    current: Evaluation, candidate: Evaluation
) -> tuple[list[float], list[str]]:
    current_cells = {
        (cell.task_id, cell.repeat_index): cell
        for cell in current.cells
        if not is_task_invalid_failure(cell.error)
    }
    candidate_cells = {
        (cell.task_id, cell.repeat_index): cell
        for cell in candidate.cells
        if not is_task_invalid_failure(cell.error)
    }
    contaminated: set[str] = set()
    differences: list[float] = []
    for key in sorted(set(current_cells) | set(candidate_cells)):
        left = current_cells.get(key)
        right = candidate_cells.get(key)
        if left is None or right is None:
            contaminated.add(key[0])
            continue
        if is_infrastructure_failure(left.error) or is_infrastructure_failure(
            right.error
        ):
            contaminated.add(key[0])
            continue
        if left.reward is None or right.reward is None:
            contaminated.add(key[0])
            continue
        differences.append(float(right.reward) - float(left.reward))
    return differences, sorted(contaminated)


def _task_ids_sha256(task_ids: list[str]) -> str:
    payload = json.dumps(sorted(task_ids), separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _evaluation_from_json(value: dict[str, Any]) -> Evaluation:
    data = dict(value)
    data["scores"] = [TaskScore(**row) for row in data.get("scores", [])]
    data["cells"] = [EvaluationCell(**row) for row in data.get("cells", [])]
    data["infra_attempts"] = [
        InfrastructureAttempt(**row) for row in data.get("infra_attempts", [])
    ]
    return Evaluation(**data)


def _resume_outcomes_from_first_repeat(
    evaluation: Evaluation,
) -> tuple[dict[tuple[str, int], tuple[TaskScore, list[InfrastructureAttempt]]], dict[tuple[str, int], list[InfrastructureAttempt]]]:
    """Turn a one-repeat evaluation into resumable repeat-zero cells.

    The staged TRAIN gate uses this to run pass@1 first and then ask the
    evaluator for only repeats 1..k-1.  Passing the first repeat through the
    normal resume interface keeps repeat identities and retry evidence intact.
    """
    outcomes: dict[tuple[str, int], tuple[TaskScore, list[InfrastructureAttempt]]] = {}
    prior: dict[tuple[str, int], list[InfrastructureAttempt]] = {}
    attempts_by_key: dict[tuple[str, int], list[InfrastructureAttempt]] = {}
    for attempt in evaluation.infra_attempts:
        attempts_by_key.setdefault((attempt.task_id, attempt.repeat_index), []).append(attempt)
    for cell in evaluation.cells:
        if cell.repeat_index != 0:
            continue
        key = (cell.task_id, 0)
        score = TaskScore(
            task_id=cell.task_id,
            reward=float(cell.reward or 0.0),
            cost_tokens=cell.cost_tokens,
            cost_usd=cell.cost_usd,
            input_tokens=cell.input_tokens,
            output_tokens=cell.output_tokens,
            actual_usd=cell.actual_usd,
            actual_usd_status=cell.actual_usd_status,
            actual_usd_source=cell.actual_usd_source,
            guard_violations=cell.guard_violations,
            error=cell.error,
            agent_error=cell.agent_error,
            repeat_index=0,
            artifact_ref=cell.artifact_ref,
            mechanism_evidence=cell.mechanism_evidence,
        )
        attempts = attempts_by_key.get(key, [])
        outcomes[key] = (score, attempts)
        if attempts:
            prior[key] = attempts
    return outcomes, prior


class LocalPiCachedPerformanceGate:
    """Evaluate A0 once, then evaluate only each new source candidate."""

    def __init__(
        self,
        controller: PiSourceEvolution,
        *,
        harness_dir: Path | str,
        tasks: Iterable[Task | TaskRecord],
        cfg: RunConfig,
        repeats: int,
        evidence_root: Path | str,
        cache_path: Path | str,
    ) -> None:
        self.controller = controller
        self.harness_dir = Path(harness_dir).resolve()
        self.tasks = list(tasks)
        self.cfg = cfg
        self.repeats = repeats
        self.evidence_root = Path(evidence_root).resolve()
        self.cache_path = Path(cache_path).resolve()
        self._pending_candidate: Evaluation | None = None
        self._pending_candidate_commit: str | None = None

    @staticmethod
    def _cfg_with_runtime(
        cfg: RunConfig, package: Path, *, source_commit: str, generation: int
    ) -> RunConfig:
        updated = copy.copy(cfg)
        updated.pi_package_root = str(package.resolve())
        updated.pi_source_runtime_override = True
        updated.pi_source_runtime_package = True
        updated.pi_source_commit = source_commit
        updated.pi_source_generation = generation
        return updated

    def _identity(self) -> dict[str, Any]:
        task_ids = [task.task_id for task in self.tasks]
        return {
            "schema_version": 1,
            "gate_kind": "pi_source_cached_absolute_score",
            "test_task_ids_sha256": _task_ids_sha256(task_ids),
            "task_ids": task_ids,
            "rollouts_per_task": self.repeats,
        }

    def _write_cache(
        self,
        evaluation: Evaluation,
        *,
        source_commit: str,
        generation: int,
    ) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        value = {
            **self._identity(),
            "source_commit": source_commit,
            "source_round": generation,
            "absolute_score": evaluation.mean_reward,
            "evaluation": asdict(evaluation),
        }
        temporary = self.cache_path.with_name(
            self.cache_path.name + f".tmp-{os.getpid()}"
        )
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.cache_path)

    def _load_cache(self) -> Evaluation | None:
        if not self.cache_path.is_file():
            return None
        value = json.loads(self.cache_path.read_text(encoding="utf-8"))
        expected = {
            **self._identity(),
            "source_commit": self.controller.accepted_commit(),
            "source_round": self.controller.generation(),
        }
        for key, expected_value in expected.items():
            if value.get(key) != expected_value:
                raise ValueError(
                    f"Pi source test gate cache {key}={value.get(key)!r}, "
                    f"expected {expected_value!r}"
                )
        raw = value.get("evaluation")
        if not isinstance(raw, dict):
            raise ValueError("Pi source test gate cache has no evaluation")
        return _evaluation_from_json(raw)

    def commit_accepted(self, *, source_commit: str, generation: int) -> None:
        """Promote the just-accepted candidate into the incumbent cache."""
        if (
            self._pending_candidate is None
            or self._pending_candidate_commit != source_commit
        ):
            raise RuntimeError("accepted Pi source candidate has no pending test score")
        self._write_cache(
            self._pending_candidate,
            source_commit=source_commit,
            generation=generation,
        )

    def __call__(
        self, outcome: CandidateOutcome, candidate_package: Path
    ) -> PerformanceGateDecision:
        if outcome.source_commit is None:
            raise ValueError("performance gate candidate has no source commit")
        root = self.evidence_root / outcome.candidate_id
        root.mkdir(parents=True, exist_ok=False)
        incumbent = self._load_cache()
        incumbent_cached = incumbent is not None
        task_agent_tokens = 0
        task_agent_usd = 0.0
        if incumbent is None:
            incumbent = evaluate_harness(
                self.harness_dir,
                self.tasks,
                self._cfg_with_runtime(
                    self.cfg,
                    self.controller.accepted_runtime_package_root(),
                    source_commit=self.controller.accepted_commit(),
                    generation=self.controller.generation(),
                ),
                repeats=self.repeats,
            )
            task_agent_tokens += incumbent.total_tokens
            task_agent_usd += incumbent.total_usd
            if not incumbent.infra_contaminated_tasks():
                self._write_cache(
                    incumbent,
                    source_commit=self.controller.accepted_commit(),
                    generation=self.controller.generation(),
                )

        candidate_harness = self.harness_dir
        candidate_shared_report = None
        validation = outcome.validation
        modules = validation.modules if validation is not None else ()
        registry = self.controller.module_registry
        changes_shared_resources = bool(
            registry is not None
            and any(
                registry.by_id[module].layer == SHARED_RESOURCE_LAYER
                for module in modules
            )
        )
        if changes_shared_resources:
            candidate_harness = root / "candidate-harness"
            candidate_shared_report = materialize_pi_shared_harness(
                self.harness_dir,
                self.controller.candidate_worktree(outcome.candidate_id),
                candidate_harness,
            )
        incumbent_contamination = incumbent.infra_contaminated_tasks()
        candidate: Evaluation | None = None
        if not incumbent_contamination:
            candidate = evaluate_harness(
                candidate_harness,
                self.tasks,
                self._cfg_with_runtime(
                    self.cfg,
                    candidate_package,
                    source_commit=outcome.source_commit,
                    generation=self.controller.generation() + 1,
                ),
                repeats=self.repeats,
            )
            task_agent_tokens += candidate.total_tokens
            task_agent_usd += candidate.total_usd

        candidate_contamination = (
            candidate.infra_contaminated_tasks() if candidate is not None else []
        )
        incumbent_score = (
            incumbent.mean_reward if not incumbent_contamination else None
        )
        candidate_score = (
            candidate.mean_reward
            if candidate is not None and not candidate_contamination
            else None
        )
        if incumbent_contamination:
            passed = False
            reason = "incumbent_test_infrastructure_error"
        elif candidate_contamination:
            passed = False
            reason = "candidate_test_infrastructure_error"
        else:
            assert incumbent_score is not None and candidate_score is not None
            passed = candidate_score > incumbent_score
            reason = (
                "candidate_absolute_score_improved"
                if passed
                else "candidate_absolute_score_did_not_improve"
            )
            self._pending_candidate = candidate
            self._pending_candidate_commit = outcome.source_commit

        evidence = root / "cached-absolute-score-gate.json"
        evidence.write_text(
            json.dumps(
                {
                    **self._identity(),
                    "candidate_id": outcome.candidate_id,
                    "accepted_source_commit": self.controller.accepted_commit(),
                    "candidate_source_commit": outcome.source_commit,
                    "incumbent_cached": incumbent_cached,
                    "incumbent_score": incumbent_score,
                    "candidate_score": candidate_score,
                    "score_delta": (
                        candidate_score - incumbent_score
                        if candidate_score is not None and incumbent_score is not None
                        else None
                    ),
                    "incumbent_contaminated_task_ids": incumbent_contamination,
                    "candidate_contaminated_task_ids": candidate_contamination,
                    "candidate_shared_modules": (
                        candidate_shared_report.to_json()
                        if candidate_shared_report is not None
                        else None
                    ),
                    "passed": passed,
                    "reason": reason,
                    "incumbent_evaluation": asdict(incumbent),
                    "candidate_evaluation": (
                        asdict(candidate) if candidate is not None else None
                    ),
                },
                ensure_ascii=False,
                indent=2,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        return PerformanceGateDecision(
            passed,
            str(evidence),
            reason,
            incumbent_score=incumbent_score,
            candidate_score=candidate_score,
            incumbent_cached=incumbent_cached,
            task_agent_tokens=task_agent_tokens,
            task_agent_usd=task_agent_usd,
        )


class LocalPiPairedPerformanceGate:
    """Evaluate accepted and candidate local Pi packages on one frozen schedule."""

    def __init__(
        self,
        controller: PiSourceEvolution,
        *,
        harness_dir: Path | str,
        tasks: Iterable[Task | TaskRecord],
        cfg: RunConfig,
        repeats: int,
        evidence_root: Path | str,
    ) -> None:
        self.controller = controller
        self.harness_dir = Path(harness_dir).resolve()
        self.tasks = list(tasks)
        self.cfg = cfg
        self.repeats = repeats
        self.evidence_root = Path(evidence_root).resolve()

    @staticmethod
    def _cfg_with_runtime(
        cfg: RunConfig, package: Path, *, source_commit: str, generation: int
    ) -> RunConfig:
        updated = copy.copy(cfg)
        updated.pi_package_root = str(package.resolve())
        updated.pi_source_runtime_override = True
        updated.pi_source_runtime_package = True
        updated.pi_source_commit = source_commit
        updated.pi_source_generation = generation
        return updated

    def __call__(
        self, outcome: CandidateOutcome, candidate_package: Path
    ) -> PerformanceGateDecision:
        if outcome.source_commit is None:
            raise ValueError("performance gate candidate has no source commit")
        current_package = self.controller.accepted_runtime_package_root()
        root = self.evidence_root / outcome.candidate_id
        root.mkdir(parents=True, exist_ok=False)
        candidate_harness = self.harness_dir
        candidate_shared_report = None
        validation = outcome.validation
        modules = validation.modules if validation is not None else ()
        registry = self.controller.module_registry
        changes_shared_resources = bool(
            registry is not None
            and any(
                registry.by_id[module].layer == SHARED_RESOURCE_LAYER
                for module in modules
            )
        )
        if changes_shared_resources:
            candidate_harness = root / "candidate-harness"
            candidate_shared_report = materialize_pi_shared_harness(
                self.harness_dir,
                self.controller.candidate_worktree(outcome.candidate_id),
                candidate_harness,
            )
        current = evaluate_harness(
            self.harness_dir,
            self.tasks,
            self._cfg_with_runtime(
                self.cfg,
                current_package,
                source_commit=self.controller.accepted_commit(),
                generation=self.controller.generation(),
            ),
            repeats=self.repeats,
        )
        candidate = evaluate_harness(
            candidate_harness,
            self.tasks,
            self._cfg_with_runtime(
                self.cfg,
                candidate_package,
                source_commit=outcome.source_commit,
                generation=self.controller.generation() + 1,
            ),
            repeats=self.repeats,
        )
        differences, contaminated = _paired_reward_differences(current, candidate)
        if contaminated:
            passed = False
            reason = "paired_gate_infrastructure_contaminated"
            statistics = None
        elif self.cfg.acceptance_method == "paired_margin":
            minimum = int(self.cfg.gate_min_pairs)
            margin = float(self.cfg.gate_margin)
            finite = all(math.isfinite(item) for item in differences)
            mean = sum(differences) / len(differences) if differences else None
            if len(differences) < minimum:
                passed = False
                reason = "insufficient_clean_pairs"
            elif not finite:
                passed = False
                reason = "non_finite_difference"
            elif mean is None or mean <= margin:
                passed = False
                reason = "mean_does_not_exceed_margin"
            else:
                passed = True
                reason = "accepted"
            statistics = {
                "accepted": passed,
                "reason": reason,
                "n_pairs": len(differences),
                "mean_difference": mean if finite else None,
                "lower_bound": None,
                "p_value": None,
                "adjusted_alpha": None,
                "margin": margin,
                "significance_required": False,
            }
        else:
            statistics = statistical_gate(
                differences,
                alpha=float(self.cfg.gate_alpha),
                proposals=int(self.cfg.proposals_per_step),
                margin=float(self.cfg.gate_margin),
                confidence=float(self.cfg.gate_confidence),
                bootstrap_count=int(self.cfg.gate_bootstrap_count),
                randomization_count=int(self.cfg.gate_randomization_count),
                exact_max_pairs=int(self.cfg.gate_exact_max_pairs),
                seed=int(self.cfg.gate_seed),
                min_pairs=int(self.cfg.gate_min_pairs),
            )
            passed = statistics.accepted
            reason = statistics.reason
        evidence = root / "paired-performance-gate.json"
        evidence.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "candidate_id": outcome.candidate_id,
                    "accepted_source_commit": self.controller.accepted_commit(),
                    "candidate_source_commit": outcome.source_commit,
                    "current_local_runtime_package": str(current_package),
                    "candidate_local_runtime_package": str(candidate_package),
                    "current_harness": str(self.harness_dir),
                    "candidate_harness": str(candidate_harness),
                    "candidate_shared_modules": (
                        candidate_shared_report.to_json()
                        if candidate_shared_report is not None
                        else None
                    ),
                    "task_ids": [
                        task.task_id for task in self.tasks
                    ],
                    "repeats": self.repeats,
                    "paired_reward_differences": differences,
                    "contaminated_task_ids": contaminated,
                    "statistics": (
                        statistics
                        if isinstance(statistics, dict)
                        else asdict(statistics)
                        if statistics
                        else None
                    ),
                    "passed": passed,
                    "reason": reason,
                    "current_evaluation": asdict(current),
                    "candidate_evaluation": asdict(candidate),
                },
                ensure_ascii=False,
                indent=2,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        return PerformanceGateDecision(passed, str(evidence), reason)
