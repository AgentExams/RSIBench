"""One RSI optimization round: CLI-agent transition rules."""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .acceptance import decide
from .agent_state import AgentState, is_cli_agent_dir
from .artifacts import ArtifactStore, copy_trial_trajectory
from .config import RunConfig, price_usage_for
from .edit_surface import EditSurfaceError, resolve as resolve_edit_surface
from .evaluator import (
    evaluate_harness,
    infrastructure_attempt_summary,
    per_task_value,
)
from .failure_policy import (
    FailureDisposition,
    classify_failure,
    is_meta_budget_exhaustion,
)
from .gate_stats import statistical_gate
from .guards import GuardPolicy
from .harness_layout import HarnessLayout, agent_from_files
from .infra_retry import internal_provider_retry_attempts, run_with_infra_retries
from .integrations import harbor_backend as _harbor_backend
from .ledger import Ledger
from .metrics import grpo_advantages
from .pi_source.resources import (
    PiResourceInfrastructureError,
    preflight_pi_resources,
)
from .proposals import diff_stat
from .round_resume import (
    archive_uncheckpointed_training_cell_artifacts,
    load_candidate_validation_cell_journal,
    load_training_cell_journal,
    load_training_phase_checkpoint,
    prepare_candidate_validation_cell_journal,
    prepare_training_cell_journal,
    write_candidate_validation_cell_checkpoint,
    write_training_cell_checkpoint,
    write_training_phase_checkpoint,
)
from .selection import SelectionMode, build_meta_review_context
from .shared_modules import inspect_shared_modules
from .tasks import Task
from .training_batch import (
    TrainingBatchEvaluation,
    run_training_batch,
    training_evidence_from_json,
    training_evidence_to_json,
)
from .types import (
    BudgetExhausted,
    CandidateTrainingRecord,
    Evaluation,
    EvaluationCell,
    InfrastructureAttempt,
    ProposalOutcome,
    RoundRecord,
    TaskScore,
)
from .usage import UsageMeter


# --------------------------------------------------------------------------- #
# CLI-agent helpers: incumbent cache, direct train gate, and archiving
# --------------------------------------------------------------------------- #
def _test_ids_sha256(task_ids: list[str]) -> str:
    payload = json.dumps(sorted(task_ids), separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def _evaluation_from_json(value: dict) -> Evaluation:
    data = dict(value)
    data["scores"] = [TaskScore(**row) for row in data.get("scores", [])]
    data["cells"] = [EvaluationCell(**row) for row in data.get("cells", [])]
    data["infra_attempts"] = [
        InfrastructureAttempt(**row) for row in data.get("infra_attempts", [])
    ]
    return Evaluation(**data)


def _load_test_gate_cache(
    run_dir: Path,
    *,
    task_ids: list[str],
    repeats: int,
    source_round: int,
) -> Evaluation | None:
    path = run_dir / "test-gate-cache.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text())
    expected = {
        "schema_version": 1,
        "test_task_ids_sha256": _test_ids_sha256(task_ids),
        "rollouts_per_task": repeats,
        "source_round": source_round,
    }
    for key, item in expected.items():
        if value.get(key) != item:
            raise ValueError(
                f"test gate cache {key}={value.get(key)!r}, expected {item!r}"
            )
    evaluation = value.get("evaluation")
    if not isinstance(evaluation, dict):
        raise ValueError("test gate cache has no evaluation object")
    return _evaluation_from_json(evaluation)


def _write_test_gate_cache(
    store: ArtifactStore,
    evaluation: Evaluation,
    *,
    task_ids: list[str],
    repeats: int,
    source_round: int,
) -> None:
    store.write_json(
        store.run_dir / "test-gate-cache.json",
        {
            "schema_version": 1,
            "test_task_ids_sha256": _test_ids_sha256(task_ids),
            "rollouts_per_task": repeats,
            "source_round": source_round,
            "evaluation": asdict(evaluation),
        },
    )


def _agent_visible_provenance(value: Any) -> Any:
    """Remove private selection identities while retaining provenance hashes."""
    if isinstance(value, dict):
        return {
            key: _agent_visible_provenance(item)
            for key, item in value.items()
            if key not in {"test_task_ids"}
        }
    if isinstance(value, list):
        return [_agent_visible_provenance(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_agent_visible_provenance(item) for item in value)
    return value


def _subset_reward(ev: Evaluation, keep_ids: set[str]) -> float:
    rewards = [
        score.reward
        for score in ev.scores
        if score.task_id in keep_ids
        and (
            score.error is None
            or classify_failure(score.error) is FailureDisposition.AGENT
        )
    ]
    return sum(rewards) / len(rewards) if rewards else 0.0


def _train_mean(rewards: dict[str, float], ids: list[str], repeats: int) -> float:
    # Sum whole passes before dividing so equal pass counts always tie.
    values = [rewards[key] for key in ids]
    if repeats > 0 and all(float(v * repeats).is_integer() for v in values):
        return sum(round(v * repeats) for v in values) / (len(ids) * repeats)
    return sum(values) / len(ids)


def _direct_train_gate(
    current_rewards: dict[str, float],
    candidate_rewards: dict[str, float],
    paired_task_ids: list[str],
    *,
    rollouts_per_task: int = 3,
) -> dict[str, object]:
    """Apply the formal full-TRAIN noise guard for a direct candidate.

    Require a strictly higher finite mean, two distinct improved tasks, and
    no regression from 1.0 to at most 1/3 at any rollout count.
    """
    severe_regression_rule = "baseline_1_to_candidate_at_most_1_of_3"
    if not paired_task_ids:
        return {
            "accepted": False,
            "reason": "train_no_paired_tasks",
            "source_split": "train",
            "n_pairs": 0,
            "current_mean_reward": math.nan,
            "candidate_mean_reward": math.nan,
            "mean_difference": None,
            "margin": 0.0,
            "significance_required": False,
            "improved_task_ids": [],
            "improved_task_count": 0,
            "minimum_improved_task_count": 2,
            "severe_regression_task_ids": [],
            "severe_regression_rule": severe_regression_rule,
            "rollouts_per_task": int(rollouts_per_task),
        }

    current_mean = _train_mean(current_rewards, paired_task_ids, rollouts_per_task)
    candidate_mean = _train_mean(candidate_rewards, paired_task_ids, rollouts_per_task)
    improved_task_ids = sorted({
        task_id
        for task_id in paired_task_ids
        if candidate_rewards[task_id] > current_rewards[task_id]
    })
    severe_regression_task_ids = sorted({
        task_id
        for task_id in paired_task_ids
        if current_rewards[task_id] == 1.0
        and candidate_rewards[task_id] <= (1.0 / 3.0)
    })
    finite = (
        math.isfinite(current_mean)
        and math.isfinite(candidate_mean)
        and all(
            math.isfinite(current_rewards[tid])
            and math.isfinite(candidate_rewards[tid])
            for tid in paired_task_ids
        )
    )
    if not finite:
        accepted, reason = False, "train_non_finite_difference"
    elif candidate_mean <= current_mean:
        accepted, reason = False, "train_mean_does_not_improve"
    elif severe_regression_task_ids:
        accepted, reason = False, "train_severe_task_regression"
    elif len(improved_task_ids) < 2:
        accepted, reason = False, "train_insufficient_distinct_task_improvements"
    else:
        accepted, reason = True, "accepted"
    return {
        "accepted": accepted,
        "reason": reason,
        "source_split": "train",
        "n_pairs": len(paired_task_ids),
        "current_mean_reward": current_mean,
        "candidate_mean_reward": candidate_mean,
        "mean_difference": candidate_mean - current_mean if finite else None,
        "margin": 0.0,
        "significance_required": False,
        "improved_task_ids": improved_task_ids,
        "improved_task_count": len(improved_task_ids),
        "minimum_improved_task_count": 2,
        "severe_regression_task_ids": severe_regression_task_ids,
        "severe_regression_rule": severe_regression_rule,
        "rollouts_per_task": int(rollouts_per_task),
    }


def _nonrecoverable_provider_error(records) -> str | None:
    """Return the first terminal provider error that must stop the run."""
    for record in records:
        error = record.error
        if classify_failure(error) is FailureDisposition.INFRA_FATAL:
            return f"{record.task_id}: {error}"
    return None


def _archive_meta_attempts(store, batch_root: Path, results) -> list[dict]:
    """Persist every meta trial, including failures that emit no proposal."""
    attempts: list[dict] = []
    recovered_proposals = {
        result.proposal_index
        for result in results
        if not result.error
        and any(
            prior.error and prior.proposal_index == result.proposal_index
            for prior in results
        )
    }
    for index, result in enumerate(results):
        attempt_root = (
            batch_root / "meta-agent-attempts" / f"attempt_{index:02d}"
        )
        trajectory_ref = None
        runtime_evidence_ref = None
        workspace_evidence_ref = None
        causal_findings_ref = None
        causal_manifest_ref = None
        if result.trial_dir:
            copied = copy_trial_trajectory(
                result.trial_dir, attempt_root / "trajectory.jsonl"
            )
            if copied is not None:
                trajectory_ref = store.relative(copied)
            runtime_source = (
                Path(result.trial_dir) / "agent" / "shared-meta-runtime.json"
            )
            if runtime_source.is_file():
                try:
                    runtime_value = json.loads(runtime_source.read_text())
                except (OSError, ValueError):
                    runtime_value = None
                if isinstance(runtime_value, dict):
                    runtime_copy = store.write_json(
                        attempt_root / "shared-meta-runtime.json", runtime_value
                    )
                    runtime_evidence_ref = store.relative(runtime_copy)
            workspace_source = (
                Path(result.trial_dir)
                / "agent"
                / "meta-workspace-preflight.json"
            )
            if workspace_source.is_file():
                try:
                    workspace_value = json.loads(workspace_source.read_text())
                except (OSError, ValueError):
                    workspace_value = None
                if isinstance(workspace_value, dict):
                    workspace_copy = store.write_json(
                        attempt_root / "meta-workspace-preflight.json",
                        workspace_value,
                    )
                    workspace_evidence_ref = store.relative(workspace_copy)
        if isinstance(getattr(result, "causal_findings", None), dict):
            causal_findings = store.write_json(
                attempt_root / "counterfactual-findings.json",
                result.causal_findings,
            )
            causal_findings_ref = store.relative(causal_findings)
        if isinstance(getattr(result, "causal_manifest", None), dict):
            causal_manifest = store.write_json(
                attempt_root / "causal-manifest.json",
                result.causal_manifest,
            )
            causal_manifest_ref = store.relative(causal_manifest)
        value = {
            "index": index,
            "proposal_index": result.proposal_index,
            "retry_index": result.retry_index,
            "trial_dir": result.trial_dir,
            "trajectory": trajectory_ref,
            "error": result.error,
            "abstained_reason": result.abstained_reason,
            "tokens": result.tokens,
            "cost_usd": result.cost_usd,
            "proposal_count": len(result.proposals),
            "failure_disposition": result.failure_disposition,
            "retry_exhausted": result.retry_exhausted,
            "meta_runtime_mode": result.meta_runtime_mode,
            "meta_runtime_agent": result.meta_runtime_agent,
            "meta_runtime_harness_sha256": result.meta_runtime_harness_sha256,
            "meta_runtime_evidence": runtime_evidence_ref,
            "meta_workspace_evidence": workspace_evidence_ref,
            "causal_findings": causal_findings_ref,
            "causal_manifest": causal_manifest_ref,
            "recovered": bool(
                result.error and result.proposal_index in recovered_proposals
            ),
        }
        metadata = store.write_json(attempt_root / "attempt.json", value)
        value["artifact"] = store.relative(metadata)
        attempts.append(value)
        for retry_no, retry in enumerate(
            internal_provider_retry_attempts(result.provider_events)
        ):
            retry_root = (
                attempt_root / "provider-retries" / f"retry_{retry_no:02d}"
            )
            retry_value = {
                "kind": "meta_agent",
                "proposal_index": result.proposal_index,
                "retry_index": result.retry_index,
                "trial_dir": result.trial_dir,
                "trajectory": trajectory_ref,
                "error": retry["error"],
                "tokens": 0,
                "cost_usd": 0.0,
                "proposal_count": 0,
                "failure_disposition": retry["category"],
                "retry_exhausted": False,
                "recovered": True,
                "internal_provider_retry": True,
                "source": retry["source"],
            }
            retry_metadata = store.write_json(
                retry_root / "attempt.json", retry_value
            )
            retry_value["artifact"] = store.relative(retry_metadata)
            attempts.append(retry_value)
    return attempts


def _archive_meta_review_attempts(
    store, proposal_root: Path, proposal_index: int, results
) -> list[dict]:
    """Persist every physical self-selection review attempt."""
    attempts: list[dict] = []
    recovered = bool(
        results
        and not results[-1].error
        and any(result.error for result in results[:-1])
    )
    for retry_index, result in enumerate(results):
        attempt_root = (
            proposal_root / "meta-review-attempts" / f"attempt_{retry_index:02d}"
        )
        trajectory_ref = None
        runtime_evidence_ref = None
        if result.trial_dir:
            copied = copy_trial_trajectory(
                result.trial_dir, attempt_root / "trajectory.jsonl"
            )
            if copied is not None:
                trajectory_ref = store.relative(copied)
            runtime_source = (
                Path(result.trial_dir) / "agent" / "shared-meta-runtime.json"
            )
            if runtime_source.is_file():
                try:
                    runtime_value = json.loads(runtime_source.read_text())
                except (OSError, ValueError):
                    runtime_value = None
                if isinstance(runtime_value, dict):
                    runtime_copy = store.write_json(
                        attempt_root / "shared-meta-runtime.json", runtime_value
                    )
                    runtime_evidence_ref = store.relative(runtime_copy)
        disposition = (
            classify_failure(result.error).value if result.error else None
        )
        value = {
            "kind": "meta_review",
            "proposal_index": proposal_index,
            "retry_index": retry_index,
            "trial_dir": result.trial_dir,
            "trajectory": trajectory_ref,
            "error": result.error,
            "tokens": result.tokens,
            "cost_usd": result.cost_usd,
            "has_selection": result.selection is not None,
            "failure_disposition": disposition,
            "retry_exhausted": False,
            "meta_runtime_mode": result.meta_runtime_mode,
            "meta_runtime_agent": result.meta_runtime_agent,
            "meta_runtime_harness_sha256": result.meta_runtime_harness_sha256,
            "meta_runtime_evidence": runtime_evidence_ref,
            "recovered": bool(result.error and recovered),
        }
        metadata = store.write_json(attempt_root / "attempt.json", value)
        value["artifact"] = store.relative(metadata)
        attempts.append(value)
        for provider_retry_no, retry in enumerate(
            internal_provider_retry_attempts(result.provider_events)
        ):
            retry_root = (
                attempt_root
                / "provider-retries"
                / f"retry_{provider_retry_no:02d}"
            )
            retry_value = {
                "kind": "meta_review",
                "proposal_index": proposal_index,
                "retry_index": retry_index,
                "trial_dir": result.trial_dir,
                "trajectory": trajectory_ref,
                "error": retry["error"],
                "tokens": 0,
                "cost_usd": 0.0,
                "has_selection": False,
                "failure_disposition": retry["category"],
                "retry_exhausted": False,
                "recovered": True,
                "internal_provider_retry": True,
                "source": retry["source"],
            }
            retry_metadata = store.write_json(
                retry_root / "attempt.json", retry_value
            )
            retry_value["artifact"] = store.relative(retry_metadata)
            attempts.append(retry_value)
    return attempts


def _run_cli_agent_round(
    t: int,
    state: AgentState,
    tasks: dict[str, object],
    train_task_ids: list[str],
    usage_meter: UsageMeter,
    ledger: Ledger,
    cfg: RunConfig,
    _legacy_rng: object | None = None,
    *,
    test_ids: list[str] | None = None,
    schedule_sha256: str | None = None,
    resume_training_checkpoint: Path | None = None,
    resume_rollback_usage: dict[str, object] | None = None,
) -> RoundRecord:
    del _legacy_rng
    causal_mode = cfg.meta_strategy == "causal"
    effective_select = "self" if causal_mode else cfg.select
    record = RoundRecord(
        round=t,
        select=effective_select,
        provenance=_agent_visible_provenance(cfg._provenance or {}),
    )
    store = ArtifactStore(state.run_dir)
    batch_paths = store.step(t)
    if not batch_paths.task_harness.exists():
        store.snapshot_harness(state.current_dir, batch_paths.task_harness)

    def _module_activation(harness_dir: Path):
        marker = harness_dir / "workspace/.rsibench/shared-modules.json"
        return inspect_shared_modules(harness_dir) if marker.is_file() else None

    current_activation = _module_activation(state.current_dir)
    if current_activation is not None:
        store.write_json(
            batch_paths.task_agent / "shared-module-activation.json",
            current_activation.to_json(),
        )
    snap = usage_meter.snapshot()
    if resume_rollback_usage is not None:
        rollback_tokens = int(resume_rollback_usage.get("meta_tokens") or 0)
        rollback_cost = float(
            resume_rollback_usage.get("meta_cost_usd") or 0.0
        )
        rollback_calls = int(resume_rollback_usage.get("meta_calls") or 0)
        if rollback_tokens or rollback_cost or rollback_calls:
            usage_meter.charge(tokens=rollback_tokens, cost_usd=rollback_cost)
            for _ in range(max(0, rollback_calls - 1)):
                usage_meter.charge(tokens=0, cost_usd=0.0)
        record.note = (
            "resumed from training boundary; retained rolled-back Meta spend in "
            f"audit ({rollback_tokens} tokens, ${rollback_cost:.6f})"
        )

    def _finish_round() -> RoundRecord:
        """Finalize one completed round exactly once."""
        d_tokens, d_usd = usage_meter.delta_since(snap)
        record.tokens_spent = d_tokens
        record.usd_spent = d_usd
        record.budget_remaining = usage_meter.remaining
        state.freeze_round(t)
        final_activation = _module_activation(state.current_dir)
        if final_activation is not None:
            value = {
                **final_activation.to_json(),
                "round": t,
                "accepted": bool(record.accepted),
            }
            store.write_json(batch_paths.root / "state-activation.json", value)
            store.write_json(
                state.run_dir / "agent-current-activation.json", value
            )
        generation_index = state.generation
        ledger.record_round(record)
        store.write_json(batch_paths.root / "decision.json", record.to_json())
        store.write_json(
            state.run_dir / "training-evidence-current.json",
            training_evidence_to_json(
                training_evidence_for_current_state,
                generation=generation_index,
                source_round=t,
            ),
        )
        return record

    def _charge_task_agent(evaluation: Evaluation | TrainingBatchEvaluation) -> None:
        record.task_agent_tokens += evaluation.total_tokens
        record.task_agent_input_tokens += evaluation.input_tokens
        record.task_agent_output_tokens += evaluation.output_tokens
        record.task_agent_cache_read_tokens += evaluation.cache_read_tokens
        record.task_agent_cache_write_tokens += evaluation.cache_write_tokens
        record.task_agent_usd = price_usage_for(
            cfg,
            cfg.model,
            input_tokens=record.task_agent_input_tokens,
            output_tokens=record.task_agent_output_tokens,
            cache_read_tokens=record.task_agent_cache_read_tokens,
            cache_write_tokens=record.task_agent_cache_write_tokens,
            total_tokens=record.task_agent_tokens,
        )

    record.train_task_ids = list(train_task_ids)
    previous_activation_path = state.run_dir / "agent-current-activation.json"
    if current_activation is not None and previous_activation_path.is_file():
        previous_activation = json.loads(previous_activation_path.read_text())
        expected_hash = str(previous_activation.get("harness_sha256") or "")
        if expected_hash != current_activation.harness_sha256:
            raise RuntimeError(
                "accepted Pi harness changed before the next rollout: "
                f"expected {expected_hash or 'missing hash'}, got "
                f"{current_activation.harness_sha256}"
            )
    if resume_training_checkpoint is not None:
        if schedule_sha256 is None:
            raise ValueError(
                "schedule_sha256 is required to resume a training checkpoint"
            )
        current_training = load_training_phase_checkpoint(
            resume_training_checkpoint,
            run_dir=state.run_dir,
            expected_step=t,
            expected_generation=state.generation,
            expected_harness_dir=state.current_dir,
            expected_task_ids=record.train_task_ids,
            expected_cfg=cfg,
            expected_schedule_sha256=schedule_sha256,
            expected_provenance=cfg._provenance or {},
        )
    elif (
        effective_select == "train"
        and t > 1
        and (state.run_dir / "training-evidence-current.json").is_file()
    ):
        cached_generation, cached_round, current_training = (
            training_evidence_from_json(
                json.loads(
                    (
                        state.run_dir / "training-evidence-current.json"
                    ).read_text()
                )
            )
        )
        if cached_generation != state.generation:
            raise ValueError(
                "cached incumbent training generation does not match current state"
            )
        if set(current_training.task_ids) != set(record.train_task_ids):
            raise ValueError(
                "cached incumbent training tasks do not match the frozen TRAIN split"
            )
        # The incumbent archive predates adoption. The winning repeats are
        # stored with the proposal, including when the ledger was resumed.
        if cached_generation:
            winners = [
                outcome.index for row in ledger.round_log if row.round == cached_generation
                for outcome in row.outcomes if outcome.accepted
            ]
            if len(winners) != 1:
                raise ValueError("cached training evidence has no unique accepted proposal")
            cached_problems = store.proposal(cached_generation, winners[0]).problems
        else:
            cached_problems = store.step(cached_round).current_problems
        if not cached_problems.is_dir():
            raise ValueError(
                "cached incumbent training evidence has no archived trajectories"
            )
        shutil.copytree(
            cached_problems,
            batch_paths.current_problems,
            dirs_exist_ok=True,
        )
        record.train_evidence_reused = True
    else:
        resume_cells = {}
        journal = None
        if schedule_sha256 is not None:
            journal = prepare_training_cell_journal(
                state.run_dir,
                step=t,
                generation=state.generation,
                harness_dir=state.current_dir,
                task_ids=record.train_task_ids,
                cfg=cfg,
                schedule_sha256=schedule_sha256,
            )
            resume_cells = load_training_cell_journal(
                journal,
                run_dir=state.run_dir,
                expected_step=t,
                expected_generation=state.generation,
                expected_harness_dir=state.current_dir,
                expected_task_ids=record.train_task_ids,
                expected_cfg=cfg,
                expected_schedule_sha256=schedule_sha256,
                expected_provenance=cfg._provenance or {},
            )
            archive_uncheckpointed_training_cell_artifacts(
                journal,
                run_dir=state.run_dir,
                artifact_root=batch_paths.current_problems,
            )
        current_training = run_training_batch(
            state.current_dir,
            record.train_task_ids,
            tasks,
            cfg,
            artifact_root=batch_paths.current_problems,
            resume_cells=resume_cells,
            outcome_callback=(
                None
                if journal is None
                else lambda outcome: write_training_cell_checkpoint(
                    journal,
                    run_dir=state.run_dir,
                    outcome=outcome,
                )
            ),
        )
        if schedule_sha256 is not None:
            write_training_phase_checkpoint(
                state.run_dir,
                step=t,
                generation=state.generation,
                harness_dir=state.current_dir,
                task_ids=record.train_task_ids,
                cfg=cfg,
                schedule_sha256=schedule_sha256,
                evaluation=current_training,
            )

    training_evidence_for_current_state = current_training
    record.train_evidence_ref = str(
        (state.run_dir / "training-evidence-current.json").resolve()
    )
    if not record.train_evidence_reused:
        record.physical_train_rollouts = len(record.train_task_ids) * int(cfg.train_rollouts_per_task)
        _charge_task_agent(current_training)
    traj_records = current_training.trajectories
    record.train_mean_reward = current_training.mean_reward
    record.train_clean_trajectories = current_training.clean_trajectories
    record.train_infra_errors = current_training.unresolved_infra_attempts
    record.train_physical_infra_attempts = (
        current_training.physical_infra_attempts
    )
    record.train_recovered_infra_attempts = (
        current_training.recovered_infra_attempts
    )
    record.train_invalid_task_ids = list(current_training.invalid_task_ids)

    # 2. The on-disk native meta-workspace is the sole proposal context.
    from .meta_workspace import MetaWorkspace, MetaWorkspaceIntegrityError

    shared_edit_surface = None
    edit_surface_spec = cfg.edit_surface
    if edit_surface_spec:
        target_agent = agent_from_files(state.files())
        if target_agent is not None:
            try:
                shared_edit_surface = resolve_edit_surface(
                    edit_surface_spec, target_agent
                ).module_ids
            except EditSurfaceError:
                shared_edit_surface = None

    train_repeats = int(cfg.train_rollouts_per_task)
    contaminated_train_ids = set(
        current_training.contaminated_task_ids(repeats=train_repeats)
    )
    clean_train_ids = current_training.clean_task_ids(repeats=train_repeats)

    ws = MetaWorkspace(state.run_dir, shared_edit_surface=shared_edit_surface)
    meta_visible_traj_records = [
        row
        for row in traj_records
        if row.task_id not in set(current_training.invalid_task_ids)
        and row.task_id not in contaminated_train_ids
    ]
    ws.record_step(
        t,
        state.files(),
        meta_visible_traj_records,
        {
            "mode": "record_only",
            "reference_budget_tokens": cfg.budget_tokens,
            "tokens_spent_before_round": usage_meter.tokens_spent,
        },
    )
    causal_contract: dict | None = None
    if causal_mode:
        from .counterfactual_gate import (
            build_counterfactual_contract_from_trajectories,
        )

        causal_contract = build_counterfactual_contract_from_trajectories(
            meta_visible_traj_records
        )
        store.write_json(ws.root / "causal-contract.json", causal_contract)
    fatal_error = _nonrecoverable_provider_error(traj_records)
    if fatal_error is not None:
        record.decision_reason = "training_infrastructure_error"
        record.fatal_infrastructure_error = fatal_error
        record.note = f"fatal provider infrastructure error: {fatal_error}"
        return _finish_round()

    baseline_clean_set = set(clean_train_ids)
    if current_training.infra_contaminated:
        record.fatal_infrastructure_error = (
            "current training harness has "
            f"{current_training.unresolved_infra_attempts} unrecovered "
            "infrastructure attempt(s)"
        )
        record.decision_reason = "training_infrastructure_error"
        record.note = (
            "training infrastructure contaminated after bounded retries by "
            f"{current_training.physical_infra_attempts} physical infrastructure "
            "attempt(s); stopping before meta-agent and test gate"
        )
        return _finish_round()
    if current_training.invalid_task_ids:
        record.fatal_infrastructure_error = (
            "current training batch has invalid task(s) after bounded retries: "
            + ", ".join(current_training.invalid_task_ids)
        )
        record.note = (
            "invalid TRAIN cells exhausted bounded retries; stopping before "
            "Meta-agent and preserving all other task×repeat checkpoints"
        )
        return _finish_round()
    if causal_mode and causal_contract is not None and not causal_contract.get("required_tasks"):
        record.decision_reason = "causal_all_training_tasks_solved"
        record.note = (
            "causal Meta-agent skipped because every clean TRAIN task is all-pass"
        )
        return _finish_round()
    eligible_trajectories = current_training.eligible_trajectory_count
    required_clean = min(
        eligible_trajectories,
        max(
            int(cfg.train_min_clean_tasks),
            int(
                eligible_trajectories * cfg.train_min_clean_fraction + 0.999999
            ),
        ),
    )
    if record.train_clean_trajectories < required_clean:
        record.note = (
            f"insufficient clean training trajectories: "
            f"{record.train_clean_trajectories}/{eligible_trajectories} eligible clean, "
            f"need {required_clean}; meta-agent and test gate skipped"
        )
        return _finish_round()
    try:
        ws.write_evidence_manifest(t)
    except MetaWorkspaceIntegrityError as exc:
        record.fatal_infrastructure_error = f"Meta workspace integrity: {exc}"
        record.note = (
            "Meta workspace evidence is incomplete; stopping before Meta Agent: "
            f"{exc}"
        )
        return _finish_round()

    # Meta-agent proposal generation.
    from .integrations.harbor_meta_agent import (
        MetaAgentResult,
        run_harbor_meta_agent,
    )

    meta_results = []
    terminal_meta_results = []
    proposals = []
    for index in range(max(1, cfg.proposals_per_step)):
        try:
            meta_res, failed_attempts = run_with_infra_retries(
                lambda: run_harbor_meta_agent(
                    state.current_dir, cfg, t, index=index
                ),
                max_retries=cfg.infra_retries,
                error_of=lambda result: result.error,
            )
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            if is_meta_budget_exhaustion(detail):
                meta_res = MetaAgentResult(error=detail)
                failed_attempts = []
            else:
                raise
        attempts = list(failed_attempts)
        if not any(meta_res is attempt for attempt in attempts):
            attempts.append(meta_res)
        retry_exhausted = bool(
            meta_res.error
            and classify_failure(meta_res.error)
            is FailureDisposition.INFRA_RETRYABLE
            and len(failed_attempts) == cfg.infra_retries + 1
        )
        for retry_index, attempt in enumerate(attempts):
            attempt.proposal_index = index
            attempt.retry_index = retry_index
            if attempt.error:
                attempt.failure_disposition = classify_failure(
                    attempt.error
                ).value
            attempt.retry_exhausted = retry_exhausted and attempt is meta_res
            meta_results.append(attempt)
            usage_meter.charge(
                tokens=attempt.tokens, cost_usd=attempt.cost_usd or 0.0
            )
        terminal_meta_results.append(meta_res)
        if retry_exhausted:
            record.meta_infra_contaminated = True
        if meta_res.error is None:
            proposals.extend(meta_res.proposals)
        if len(proposals) >= max(1, cfg.proposals_per_step):
            break
    proposals = proposals[: max(1, cfg.proposals_per_step)]
    record.meta_attempts = _archive_meta_attempts(
        store, batch_paths.root, meta_results
    )
    meta_internal_retries = sum(
        len(internal_provider_retry_attempts(result.provider_events))
        for result in meta_results
    )
    if meta_internal_retries:
        record.note = (
            (record.note + "; " if record.note else "")
            + f"meta-agent recovered internal provider API retry: "
            f"{meta_internal_retries} attempt(s)"
        )
    if not proposals and any(r.error for r in terminal_meta_results):
        meta_errors = [str(r.error) for r in terminal_meta_results if r.error]
        terminal_meta_error = next(
            (
                str(result.error)
                for result in terminal_meta_results
                if classify_failure(result.error)
                is FailureDisposition.INFRA_FATAL
            ),
            None,
        )
        if terminal_meta_error is not None:
            record.fatal_infrastructure_error = (
                f"meta-agent: {terminal_meta_error}"
            )
            record.note = (
                (record.note + "; " if record.note else "")
                + f"fatal provider infrastructure error: {record.fatal_infrastructure_error}"
            )
            return _finish_round()
        if all(
            classify_failure(error) is FailureDisposition.AGENT
            for error in meta_errors
        ):
            if any(is_meta_budget_exhaustion(error) for error in meta_errors):
                record.decision_reason = (
                    "meta_budget_exhausted_no_valid_modification"
                )
                record.note = (
                    (record.note + "; " if record.note else "")
                    + "meta-agent budget exhausted; round candidate rejected: "
                    + "; ".join(meta_errors)
                )
            else:
                record.decision_reason = "meta_agent_capability_failure"
                record.note = (
                    (record.note + "; " if record.note else "")
                    + "meta-agent capability failure: "
                    + "; ".join(meta_errors)
                )
            return _finish_round()
        if record.meta_infra_contaminated:
            record.decision_reason = "meta_infra_contaminated"
            record.note = (
                (record.note + "; " if record.note else "")
                + "meta-agent infra_contaminated after bounded retries: "
                + "; ".join(meta_errors)
            )
            return _finish_round()
        record.note = (
            (record.note + "; " if record.note else "")
            + "harbor meta-agent failed: "
            + "; ".join(meta_errors)
        )
        return _finish_round()
    if not proposals:
        abstentions = [
            r.abstained_reason for r in meta_results if r.abstained_reason
        ]
        if abstentions:
            record.note = (
                (record.note + "; " if record.note else "")
                + "meta-agent abstained: "
                + "; ".join(abstentions)
            )
        return _finish_round()
    for index, meta_res in enumerate(meta_results):
        proposal_paths = store.proposal(t, index)
        proposal_dir = proposal_paths.root
        proposal_dir.mkdir(parents=True, exist_ok=True)
        if meta_res.trial_dir:
            copied = copy_trial_trajectory(
                meta_res.trial_dir,
                proposal_dir / "meta-agent" / "trajectory.jsonl",
            )
            store.write_json(
                proposal_dir / "meta-agent" / "trial.json",
                {
                    "trial_dir": meta_res.trial_dir,
                    "trajectory": store.relative(copied) if copied else None,
                },
            )
        if index < len(proposals):
            store.write_json(
                proposal_dir / "proposal.json", asdict(proposals[index])
            )

    # 3. Guard checks + suite-level selection (`test`, `train`, or `self`).
    guard_policy = GuardPolicy(cfg, cli_agent=True)
    current_files = state.files()
    selection = SelectionMode.SELF if causal_mode else SelectionMode(cfg.select)
    paired_selection = selection is SelectionMode.TEST
    if selection is SelectionMode.TEST:
        if test_ids is None:
            raise ValueError("test selection requires explicit test task IDs")
        record.selection_task_ids = list(test_ids)
    selection_tasks = [tasks[i] for i in record.selection_task_ids]
    selection_source = "test"
    record.selection_source = selection_source if paired_selection else ""
    selection_current = (
        _load_test_gate_cache(
            state.run_dir,
            task_ids=record.selection_task_ids,
            repeats=cfg.test_rollouts_per_task,
            source_round=state.generation,
        )
        if paired_selection
        else None
    )
    selection_current_from_cache = selection_current is not None
    record.selection_current_cached = selection_current_from_cache
    candidates: list[tuple[int, Path, object, object, list[str]]] = []
    train_selected_candidates: list[tuple[int, Path, object, object, object]] = []
    direct_train_candidates: list[
        tuple[int, Path, object, object, list[str], float, float]
    ] = []
    outcomes: list[ProposalOutcome] = []
    ds_for_group: list[float] = []
    proposals_by_index = {proposal.index: proposal for proposal in proposals}

    for prop in proposals:
        guard = guard_policy.check_proposal(prop, current_files)
        if not guard.passed:
            outcomes.append(
                ProposalOutcome(
                    round=t,
                    index=prop.index,
                    summary=prop.summary or "(unparsed)",
                    mechanisms=prop.mechanisms,
                    diff_stat="invalid",
                    d_t=None,
                    accepted=False,
                    guard=guard,
                )
            )
            continue
        cand_dir = state.make_candidate(
            t, prop.index, prop.files, prop.deletes, prop.renames
        )
        proposal_paths = store.proposal(t, prop.index)
        proposal_dir = proposal_paths.root
        candidate_archive = proposal_paths.task_harness
        if not candidate_archive.exists():
            store.snapshot_harness(cand_dir, candidate_archive)
        preflight_artifacts: list[str] = []
        candidate_activation = _module_activation(cand_dir)
        if candidate_activation is not None:
            activation_path = proposal_dir / "shared-module-activation.json"
            store.write_json(activation_path, candidate_activation.to_json())
            preflight_artifacts.append(store.relative(activation_path))
            if not candidate_activation.ok:
                guard = guard_policy.merge_preflight(
                    guard, list(candidate_activation.diagnostics)
                )
                outcomes.append(
                    ProposalOutcome(
                        round=t,
                        index=prop.index,
                        summary=prop.summary or "(no summary)",
                        mechanisms=prop.mechanisms,
                        diff_stat=diff_stat(current_files, prop.files),
                        d_t=None,
                        accepted=False,
                        guard=guard,
                        decision_reason="pi_module_contract_rejected",
                        artifact_refs=preflight_artifacts,
                    )
                )
                continue
        if (
            HarnessLayout.from_dir(cand_dir).agent == "pi"
            and not _harbor_backend.uses_unmounted_sandbox(cfg)
        ):
            report_path = proposal_dir / "pi-resource-preflight.json"
            try:
                source_code = cand_dir / "source_code"
                preflight_kwargs: dict[str, Any] = {"artifact_path": report_path}
                if source_code.is_dir():
                    preflight_kwargs["source_code"] = source_code
                report = preflight_pi_resources(
                    cand_dir / "workspace", cfg, **preflight_kwargs
                )
            except PiResourceInfrastructureError as exc:
                store.write_json(
                    report_path,
                    {"ok": False, "infrastructure_error": str(exc)},
                )
                guard = guard_policy.merge_preflight(
                    guard, [f"infrastructure error: {exc}"]
                )
                report = None
            preflight_artifacts.append(store.relative(report_path))
            if report is None or not report.ok:
                if report is not None:
                    guard = guard_policy.merge_preflight(
                        guard, list(report.diagnostics)
                    )
                outcomes.append(
                    ProposalOutcome(
                        round=t,
                        index=prop.index,
                        summary=prop.summary or "(no summary)",
                        mechanisms=prop.mechanisms,
                        diff_stat=diff_stat(current_files, prop.files),
                        d_t=None,
                        accepted=False,
                        guard=guard,
                        decision_reason=(
                            "infrastructure_error"
                            if report is None
                            else "pi_resource_preflight_rejected"
                        ),
                        artifact_refs=preflight_artifacts,
                    )
                )
                continue

        if selection in {SelectionMode.TRAIN, SelectionMode.SELF}:
            candidate_training = run_training_batch(
                cand_dir,
                record.train_task_ids,
                tasks,
                cfg,
                artifact_root=proposal_paths.problems,
            )
            _charge_task_agent(candidate_training)
            record.candidate_training.append(
                CandidateTrainingRecord(
                    proposal_index=prop.index,
                    task_ids=list(candidate_training.task_ids),
                    mean_reward=candidate_training.mean_reward,
                    clean_trajectories=candidate_training.clean_trajectories,
                    infra_errors=candidate_training.unresolved_infra_attempts,
                    physical_infra_attempts=(
                        candidate_training.physical_infra_attempts
                    ),
                    recovered_infra_attempts=(
                        candidate_training.recovered_infra_attempts
                    ),
                    total_tokens=candidate_training.total_tokens,
                    per_task_rewards=dict(candidate_training.rewards_by_task),
                    invalid_task_ids=list(candidate_training.invalid_task_ids),
                )
            )
            fatal_error = _nonrecoverable_provider_error(
                candidate_training.trajectories
            )
            if fatal_error is not None:
                record.fatal_infrastructure_error = fatal_error
                outcomes.append(
                    ProposalOutcome(
                        round=t,
                        index=prop.index,
                        summary=prop.summary or "(no summary)",
                        mechanisms=prop.mechanisms,
                        diff_stat=diff_stat(current_files, prop.files),
                        d_t=None,
                        accepted=False,
                        guard=guard,
                        decision_reason="candidate_training_infrastructure_error",
                        artifact_refs=preflight_artifacts,
                    )
                )
                record.note = (
                    (record.note + "; " if record.note else "")
                    + f"fatal provider infrastructure error: {fatal_error}"
                )
                record.outcomes = outcomes
                return _finish_round()

            if candidate_training.infra_contaminated:
                outcomes.append(
                    ProposalOutcome(
                        round=t,
                        index=prop.index,
                        summary=prop.summary or "(no summary)",
                        mechanisms=prop.mechanisms,
                        diff_stat=diff_stat(current_files, prop.files),
                        d_t=None,
                        accepted=False,
                        guard=guard,
                        decision_reason="candidate_training_infrastructure_error",
                        artifact_refs=preflight_artifacts,
                    )
                )
                record.note = (
                    (record.note + "; " if record.note else "")
                    + f"proposal {prop.index}: candidate training has "
                    f"{candidate_training.unresolved_infra_attempts} "
                    "unrecovered infrastructure attempt(s); selection skipped"
                )
                record.fatal_infrastructure_error = (
                    f"proposal {prop.index} candidate training harness has "
                    f"{candidate_training.unresolved_infra_attempts} unrecovered "
                    "infrastructure attempt(s)"
                )
                record.outcomes = outcomes
                return _finish_round()

            invalid_training_ids = set(current_training.invalid_task_ids) | set(
                candidate_training.invalid_task_ids
            )
            cand_clean_set = set(
                candidate_training.clean_task_ids(repeats=train_repeats)
            )
            paired_training_ids = [
                task_id
                for task_id in record.train_task_ids
                if task_id not in invalid_training_ids
                and task_id in baseline_clean_set
                and task_id in cand_clean_set
                and task_id in current_training.rewards_by_task
                and task_id in candidate_training.rewards_by_task
            ]
            if not paired_training_ids:
                outcomes.append(
                    ProposalOutcome(
                        round=t,
                        index=prop.index,
                        summary=prop.summary or "(no summary)",
                        mechanisms=prop.mechanisms,
                        diff_stat=diff_stat(current_files, prop.files),
                        d_t=None,
                        accepted=False,
                        guard=guard,
                        decision_reason="candidate_training_no_valid_tasks",
                        artifact_refs=preflight_artifacts,
                    )
                )
                continue

            if selection is SelectionMode.TRAIN:
                current_mean = _train_mean(
                    current_training.rewards_by_task, paired_training_ids, train_repeats
                )
                candidate_mean = _train_mean(
                    candidate_training.rewards_by_task, paired_training_ids, train_repeats
                )
                d_t = candidate_mean - current_mean
                ds_for_group.append(d_t)
                pending_stats: dict[str, Any] = {
                    "source_split": "train",
                    "n_pairs": len(paired_training_ids),
                    "current_mean_reward": current_mean,
                    "candidate_mean_reward": candidate_mean,
                    "mean_difference": d_t,
                    "margin": 0.0,
                    "significance_required": False,
                }
                outcomes.append(
                    ProposalOutcome(
                        round=t,
                        index=prop.index,
                        summary=prop.summary or "(no summary)",
                        mechanisms=prop.mechanisms,
                        diff_stat=diff_stat(current_files, prop.files),
                        d_t=d_t,
                        accepted=False,
                        guard=guard,
                        decision_reason="train_two_task_nonregression_pending",
                        statistics=pending_stats,
                        artifact_refs=preflight_artifacts,
                    )
                )
                ws.archive_candidate_validation(
                    t,
                    prop.index,
                    proposal_paths.problems,
                    candidate_training.trajectories,
                    mean_reward=candidate_training.mean_reward,
                    accepted=False,
                    decision_reason="train_two_task_nonregression_pending",
                )
                direct_train_candidates.append(
                    (
                        prop.index,
                        cand_dir,
                        guard,
                        candidate_training,
                        paired_training_ids,
                        current_mean,
                        candidate_mean,
                    )
                )
                continue

            review_evidence = build_meta_review_context(
                current=current_training,
                candidate=candidate_training,
                proposal=prop,
                guard=guard,
                ledger_rows=ledger.to_json(),
                excluded_task_ids=invalid_training_ids | contaminated_train_ids,
            )
            from .integrations.harbor_meta_agent import (
                MetaReviewResult,
                run_harbor_meta_review,
            )

            review_path = proposal_paths.root / "review.json"
            review_path.write_text(review_evidence + "\n")
            try:
                review, failed_review_attempts = run_with_infra_retries(
                    lambda: run_harbor_meta_review(
                        state.current_dir,
                        cand_dir,
                        ws.root,
                        review_path,
                        cfg,
                        t,
                        index=prop.index,
                    ),
                    max_retries=cfg.infra_retries,
                    error_of=lambda result: result.error,
                )
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                if is_meta_budget_exhaustion(detail):
                    review = MetaReviewResult(error=detail)
                    failed_review_attempts = []
                else:
                    raise
            review_attempts = list(failed_review_attempts)
            if not any(review is attempt for attempt in review_attempts):
                review_attempts.append(review)
            archived_review_attempts = _archive_meta_review_attempts(
                store, proposal_paths.root, prop.index, review_attempts
            )
            retry_exhausted = bool(
                review.error
                and classify_failure(review.error)
                is FailureDisposition.INFRA_RETRYABLE
                and len(failed_review_attempts) == cfg.infra_retries + 1
            )
            if retry_exhausted and archived_review_attempts:
                terminal_attempt = next(
                    attempt
                    for attempt in reversed(archived_review_attempts)
                    if not attempt.get("internal_provider_retry")
                )
                terminal_attempt["retry_exhausted"] = True
                store.write_json(
                    proposal_paths.root
                    / "meta-review-attempts"
                    / f"attempt_{len(review_attempts) - 1:02d}"
                    / "attempt.json",
                    {
                        key: value
                        for key, value in terminal_attempt.items()
                        if key != "artifact"
                    },
                )
            record.meta_attempts.extend(archived_review_attempts)
            review_internal_retries = sum(
                len(internal_provider_retry_attempts(result.provider_events))
                for result in review_attempts
            )
            if review_internal_retries:
                record.note = (
                    (record.note + "; " if record.note else "")
                    + "meta review recovered internal provider API retry: "
                    f"{review_internal_retries} attempt(s)"
                )
            for attempt in review_attempts:
                usage_meter.charge(
                    tokens=attempt.tokens, cost_usd=attempt.cost_usd or 0.0
                )
            if review.error is not None or review.selection is None:
                disposition = classify_failure(review.error)
                review_budget_exhausted = is_meta_budget_exhaustion(review.error)
                outcomes.append(
                    ProposalOutcome(
                        round=t,
                        index=prop.index,
                        summary=prop.summary or "(no summary)",
                        mechanisms=prop.mechanisms,
                        diff_stat=diff_stat(current_files, prop.files),
                        d_t=None,
                        accepted=False,
                        guard=guard,
                        decision_reason=(
                            "meta_review_budget_exhausted"
                            if review_budget_exhausted
                            else "meta_review_capability_rejected"
                            if disposition is FailureDisposition.AGENT
                            else "meta_review_infrastructure_error"
                        ),
                        artifact_refs=preflight_artifacts,
                    )
                )
                record.note = (
                    (record.note + "; " if record.note else "")
                    + f"proposal {prop.index}: "
                    + (review.error or "meta review missing selection")
                )
                if disposition is FailureDisposition.INFRA_FATAL:
                    record.fatal_infrastructure_error = (
                        f"meta-review proposal {prop.index}: {review.error}"
                    )
                    record.note += "; fatal provider infrastructure error"
                    record.outcomes = outcomes
                    return _finish_round()
                if retry_exhausted or disposition is FailureDisposition.UNKNOWN:
                    record.meta_infra_contaminated = True
                    record.decision_reason = "meta_review_infra_contaminated"
                    record.note += "; meta review infrastructure contaminated"
                    record.outcomes = outcomes
                    return _finish_round()
                continue
            proposal_paths.summary.parent.mkdir(parents=True, exist_ok=True)
            proposal_paths.summary.write_text(review.summary + "\n")
            store.write_json(
                proposal_paths.selection, asdict(review.selection)
            )
            preflight_artifacts.extend(
                [
                    store.relative(proposal_paths.summary),
                    store.relative(proposal_paths.selection),
                ]
            )
            record.meta_summary = review.summary
            record.meta_selection = asdict(review.selection)
            outcome = ProposalOutcome(
                round=t,
                index=prop.index,
                summary=prop.summary or "(no summary)",
                mechanisms=prop.mechanisms,
                diff_stat=diff_stat(current_files, prop.files),
                d_t=None,
                accepted=False,
                guard=guard,
                decision_reason=f"meta_train_selection_{review.selection.decision}",
                statistics={
                    "meta_selection": asdict(review.selection),
                    "train_current": current_training.mean_reward,
                    "train_candidate": candidate_training.mean_reward,
                    "train_reward_delta": (
                        candidate_training.mean_reward
                        - current_training.mean_reward
                    ),
                },
                artifact_refs=preflight_artifacts,
            )
            outcomes.append(outcome)
            ws.archive_candidate_validation(
                t,
                prop.index,
                proposal_paths.problems,
                candidate_training.trajectories,
                mean_reward=candidate_training.mean_reward,
                accepted=review.selection.decision == "accept",
                decision_reason=outcome.decision_reason,
            )
            train_selected_candidates.append(
                (
                    prop.index,
                    cand_dir,
                    guard,
                    review.selection,
                    candidate_training,
                )
            )
            continue

        selection_candidate = None
        if not paired_selection:
            continue
        if selection_current is None:
            cur_val_journal = prepare_candidate_validation_cell_journal(
                state.run_dir,
                step=t,
                generation=state.generation,
                harness_dir=state.current_dir,
                task_ids=record.selection_task_ids,
                repeats=cfg.test_rollouts_per_task,
                cfg=cfg,
                proposal_index=None,
                selection_source=selection_source,
                schedule_sha256=schedule_sha256 or "",
            )
            cur_resume_outcomes, cur_prior_attempts = (
                load_candidate_validation_cell_journal(
                    cur_val_journal,
                    run_dir=state.run_dir,
                    expected_step=t,
                    expected_generation=state.generation,
                    expected_harness_dir=state.current_dir,
                    expected_task_ids=record.selection_task_ids,
                    expected_repeats=cfg.test_rollouts_per_task,
                    expected_cfg=cfg,
                    expected_proposal_index=None,
                    expected_selection_source=selection_source,
                    expected_schedule_sha256=schedule_sha256 or "",
                    expected_provenance=cfg._provenance or {},
                )
            )
            selection_current = evaluate_harness(
                state.current_dir,
                selection_tasks,
                cfg,
                repeats=cfg.test_rollouts_per_task,
                resume_outcomes=cur_resume_outcomes,
                prior_infra_attempts=cur_prior_attempts,
                outcome_callback=lambda key, outcome, j=cur_val_journal: write_candidate_validation_cell_checkpoint(
                    j, run_dir=state.run_dir, key=key, outcome=outcome
                ),
            )
            _charge_task_agent(selection_current)
            _archive_evaluation(
                store,
                selection_current,
                t,
                proposal_index=None,
                selection_source=selection_source,
            )
            fatal_error = _nonrecoverable_provider_error(
                selection_current.scores
            )
            if fatal_error is not None:
                record.fatal_infrastructure_error = fatal_error
                record.note = (
                    (record.note + "; " if record.note else "")
                    + f"fatal provider infrastructure error: {fatal_error}"
                )
                return _finish_round()
            current_contamination = selection_current.infra_contaminated_tasks()
            if current_contamination:
                record.decision_reason = (
                    f"{selection_source}_current_infrastructure_error"
                )
                record.fatal_infrastructure_error = (
                    f"{selection_source} current harness has unrecovered infrastructure "
                    f"errors on {len(current_contamination)} task(s)"
                )
                record.note = (
                    (record.note + "; " if record.note else "")
                    + f"infrastructure-contaminated {selection_source} infra error on current "
                    f"agent ({len(current_contamination)} task(s)); stopping before "
                    "the next optimization step"
                )
                return _finish_round()
            _write_test_gate_cache(
                store,
                selection_current,
                task_ids=record.selection_task_ids,
                repeats=cfg.test_rollouts_per_task,
                source_round=state.generation,
            )
        if selection_candidate is None:
            cand_val_journal = prepare_candidate_validation_cell_journal(
                state.run_dir,
                step=t,
                generation=state.generation,
                harness_dir=cand_dir,
                task_ids=record.selection_task_ids,
                repeats=cfg.test_rollouts_per_task,
                cfg=cfg,
                proposal_index=prop.index,
                selection_source=selection_source,
                schedule_sha256=schedule_sha256 or "",
            )
            cand_resume_outcomes, cand_prior_attempts = (
                load_candidate_validation_cell_journal(
                    cand_val_journal,
                    run_dir=state.run_dir,
                    expected_step=t,
                    expected_generation=state.generation,
                    expected_harness_dir=cand_dir,
                    expected_task_ids=record.selection_task_ids,
                    expected_repeats=cfg.test_rollouts_per_task,
                    expected_cfg=cfg,
                    expected_proposal_index=prop.index,
                    expected_selection_source=selection_source,
                    expected_schedule_sha256=schedule_sha256 or "",
                    expected_provenance=cfg._provenance or {},
                )
            )
            selection_candidate = evaluate_harness(
                cand_dir,
                selection_tasks,
                cfg,
                repeats=cfg.test_rollouts_per_task,
                resume_outcomes=cand_resume_outcomes,
                prior_infra_attempts=cand_prior_attempts,
                outcome_callback=lambda key, outcome, j=cand_val_journal: write_candidate_validation_cell_checkpoint(
                    j, run_dir=state.run_dir, key=key, outcome=outcome
                ),
            )
            _charge_task_agent(selection_candidate)
            _archive_evaluation(
                store,
                selection_candidate,
                t,
                proposal_index=prop.index,
                selection_source=selection_source,
            )
        fatal_error = _nonrecoverable_provider_error(selection_candidate.scores)
        if fatal_error is not None:
            record.fatal_infrastructure_error = fatal_error
            record.note = (
                (record.note + "; " if record.note else "")
                + f"fatal provider infrastructure error: {fatal_error}"
            )
            return _finish_round()
        candidate_contamination = selection_candidate.infra_contaminated_tasks()
        if candidate_contamination:
            outcomes.append(
                ProposalOutcome(
                    round=t,
                    index=prop.index,
                    summary=prop.summary or "(no summary)",
                    mechanisms=prop.mechanisms,
                    diff_stat=diff_stat(current_files, prop.files),
                    d_t=None,
                    accepted=False,
                    guard=guard,
                    decision_reason=f"{selection_source}_infrastructure_error",
                    artifact_refs=preflight_artifacts,
                )
            )
            record.decision_reason = (
                f"{selection_source}_candidate_infrastructure_error"
            )
            record.fatal_infrastructure_error = (
                f"{selection_source} candidate harness has unrecovered infrastructure "
                f"errors on {len(candidate_contamination)} task(s)"
            )
            record.note = (
                (record.note + "; " if record.note else "")
                + f"proposal {prop.index} has infrastructure-contaminated "
                f"{selection_source} ({len(candidate_contamination)} task(s)); stopping "
                "before the next optimization step"
            )
            record.outcomes = outcomes
            return _finish_round()
        invalid_selection_ids = set(selection_current.invalid_tasks()) | set(
            selection_candidate.invalid_tasks()
        )
        record.selection_invalid_task_ids = sorted(
            set(record.selection_invalid_task_ids) | invalid_selection_ids
        )
        keep_ids = [
            task_id
            for task_id in record.selection_task_ids
            if task_id not in invalid_selection_ids
        ]
        if not keep_ids:
            outcomes.append(
                ProposalOutcome(
                    round=t,
                    index=prop.index,
                    summary=prop.summary or "(no summary)",
                    mechanisms=prop.mechanisms,
                    diff_stat=diff_stat(current_files, prop.files),
                    d_t=None,
                    accepted=False,
                    guard=guard,
                    decision_reason=f"{selection_source}_no_valid_tasks",
                    artifact_refs=preflight_artifacts,
                )
            )
            continue
        keep_set = set(keep_ids)
        runtime_violations = [
            f"{s.task_id}: {s.guard_violations} violation(s)"
            for s in selection_candidate.scores
            if s.guard_violations > 0 and s.task_id in keep_set
        ]
        guard = guard_policy.merge_runtime(guard, runtime_violations)
        d_t = _subset_reward(selection_candidate, keep_set) - _subset_reward(
            selection_current, keep_set
        )
        ds_for_group.append(d_t)
        outcomes.append(
            ProposalOutcome(
                round=t,
                index=prop.index,
                summary=prop.summary or "(no summary)",
                mechanisms=prop.mechanisms,
                diff_stat=diff_stat(current_files, prop.files),
                d_t=d_t,
                accepted=False,
                guard=guard,
                artifact_refs=preflight_artifacts,
            )
        )
        candidates.append(
            (prop.index, cand_dir, guard, selection_candidate, keep_ids)
        )

    if len(ds_for_group) > 1:
        advs = grpo_advantages(ds_for_group)
        adv_iter = iter(advs)
        for o in outcomes:
            if o.d_t is not None:
                o.advantage = next(adv_iter)

    # 4. Select best guard-passing candidate and apply the acceptance rule.
    accepted_any = False
    if selection is SelectionMode.TRAIN:
        record.acceptance_rule = "train_two_task_nonregression"
        passing_train = [
            candidate
            for candidate in direct_train_candidates
            if candidate[2].passed
        ]
        if passing_train:
            best = max(passing_train, key=lambda candidate: candidate[6])
            (
                k_best,
                cand_dir,
                _guard,
                candidate_training,
                paired_training_ids,
                current_mean,
                candidate_mean,
            ) = best
            gate = _direct_train_gate(
                current_training.rewards_by_task,
                candidate_training.rewards_by_task,
                paired_training_ids,
                rollouts_per_task=train_repeats,
            )
            d_t = candidate_mean - current_mean
            improved = bool(gate["accepted"])
            may_update = improved and cfg.condition != "no_update"
            if may_update:
                state.adopt(cand_dir, t)
                training_evidence_for_current_state = candidate_training
                accepted_any = True
            if improved and cfg.condition == "no_update":
                decision_reason = "no_update_control"
            else:
                decision_reason = str(gate["reason"])
            record.d_t = d_t
            record.threshold = 0.0
            record.decision_reason = decision_reason
            record.statistical_decision = {
                **gate,
                "accepted": may_update,
                "reason": decision_reason,
            }
            for outcome in outcomes:
                if outcome.index == k_best and outcome.d_t is not None:
                    outcome.accepted = may_update
                    outcome.decision_reason = decision_reason
                    outcome.statistics = dict(record.statistical_decision)
                    outcome.artifact_refs.append(
                        store.relative(store.proposal(t, k_best).root)
                    )
            for candidate in direct_train_candidates:
                (
                    idx,
                    _cand_dir,
                    _guard,
                    cand_training,
                    _paired_ids,
                    _cur_mean,
                    cand_mean,
                ) = candidate
                is_winner = idx == k_best
                ws.archive_candidate_validation(
                    t,
                    idx,
                    store.proposal(t, idx).problems,
                    cand_training.trajectories,
                    mean_reward=cand_mean,
                    accepted=is_winner and may_update,
                    decision_reason=(
                        decision_reason
                        if is_winner
                        else "train_two_task_nonregression_not_selected"
                    ),
                )
        elif direct_train_candidates:
            record.decision_reason = "train_guard_rejected"

    if selection is SelectionMode.SELF:
        record.acceptance_rule = (
            "causal_train_post_review" if causal_mode else "meta_train_selection"
        )
        explicit_accepts = [
            candidate
            for candidate in train_selected_candidates
            if candidate[2].passed and candidate[3].decision == "accept"
        ]
        if explicit_accepts:
            if causal_mode:
                explicit_accepts = sorted(
                    explicit_accepts,
                    key=lambda candidate: candidate[4].mean_reward,
                    reverse=True,
                )
            (
                k_best,
                cand_dir,
                _guard,
                _meta_selection,
                candidate_training,
            ) = explicit_accepts[0]
            causal_statistics: dict[str, object] = {}
            causal_passed = True
            causal_reason = (
                "causal_train_post_review_accepted"
                if causal_mode
                else "meta_train_selection_accepted"
            )
            if causal_mode:
                proposal = proposals_by_index[k_best]
                manifest = proposal.causal_manifest or {}
                targets = [
                    str(item) for item in manifest.get("target_task_ids", [])
                ]
                cand_clean = set(
                    candidate_training.clean_task_ids(repeats=train_repeats)
                )
                paired_ids = [
                    task_id
                    for task_id in record.train_task_ids
                    if task_id in baseline_clean_set
                    and task_id in cand_clean
                    and task_id in current_training.rewards_by_task
                    and task_id in candidate_training.rewards_by_task
                    and task_id not in set(current_training.invalid_task_ids)
                    and task_id not in set(candidate_training.invalid_task_ids)
                ]
                if paired_ids:
                    current_mean = sum(
                        current_training.rewards_by_task[item]
                        for item in paired_ids
                    ) / len(paired_ids)
                    candidate_mean = sum(
                        candidate_training.rewards_by_task[item]
                        for item in paired_ids
                    ) / len(paired_ids)
                else:
                    current_mean = math.nan
                    candidate_mean = math.nan
                target_deltas = {
                    item: (
                        candidate_training.rewards_by_task[item]
                        - current_training.rewards_by_task[item]
                    )
                    for item in targets
                    if item in paired_ids
                }
                anchor_ids = [
                    item
                    for item in paired_ids
                    if current_training.rewards_by_task[item] >= 1.0
                ]
                anchor_deltas = {
                    item: (
                        candidate_training.rewards_by_task[item]
                        - current_training.rewards_by_task[item]
                    )
                    for item in anchor_ids
                }
                mean_delta = candidate_mean - current_mean
                causal_statistics = {
                    "source_split": "train",
                    "current_mean_reward": current_mean,
                    "candidate_mean_reward": candidate_mean,
                    "mean_difference": mean_delta,
                    "target_task_ids": targets,
                    "target_deltas": target_deltas,
                    "anchor_task_ids": anchor_ids,
                    "anchor_deltas": anchor_deltas,
                    "post_review": asdict(_meta_selection),
                }
                if not target_deltas or not any(
                    value > 0.0 for value in target_deltas.values()
                ):
                    causal_passed = False
                    causal_reason = "causal_target_does_not_improve"
                elif any(value < 0.0 for value in target_deltas.values()):
                    causal_passed = False
                    causal_reason = "causal_target_regression"
                elif any(value < 0.0 for value in anchor_deltas.values()):
                    causal_passed = False
                    causal_reason = "causal_anchor_regression"
                elif not math.isfinite(mean_delta) or mean_delta <= 0.0:
                    causal_passed = False
                    causal_reason = "causal_train_mean_does_not_improve"
                record.d_t = mean_delta if math.isfinite(mean_delta) else None
                record.threshold = 0.0
                record.statistical_decision = {
                    "accepted": causal_passed and cfg.condition != "no_update",
                    "reason": causal_reason,
                    **causal_statistics,
                }
            may_update = causal_passed and cfg.condition != "no_update"
            if may_update:
                state.adopt(cand_dir, t)
                training_evidence_for_current_state = candidate_training
                accepted_any = True
            record.decision_reason = (
                "no_update_control"
                if causal_passed and cfg.condition == "no_update"
                else causal_reason
            )
            for outcome in outcomes:
                if outcome.index == k_best:
                    outcome.accepted = may_update
                    outcome.decision_reason = record.decision_reason
                    if causal_statistics:
                        outcome.statistics = dict(record.statistical_decision)
                    outcome.artifact_refs.append(
                        store.relative(store.proposal(t, k_best).root)
                    )
            ws.archive_candidate_validation(
                t,
                k_best,
                store.proposal(t, k_best).problems,
                candidate_training.trajectories,
                mean_reward=candidate_training.mean_reward,
                accepted=may_update,
                decision_reason=record.decision_reason,
            )
        elif train_selected_candidates:
            record.decision_reason = (
                "causal_post_review_rejected"
                if causal_mode
                else "meta_train_selection_rejected"
            )

    passing = [c for c in candidates if c[2].passed]
    if (
        paired_selection
        and passing
        and selection_current is not None
    ):
        best = max(
            (c for c in passing),
            key=lambda c: _subset_reward(c[3], set(c[4])),
        )
        k_best, cand_dir, guard_best, selection_candidate, keep_best = best
        keep_best_set = set(keep_best)
        d_t = _subset_reward(
            selection_candidate, keep_best_set
        ) - _subset_reward(selection_current, keep_best_set)
        cur_by_task = selection_current.scores_by_task()
        cand_by_task = selection_candidate.scores_by_task()
        per_task = [
            cand_by_task[tid].reward - cur_by_task[tid].reward
            for tid in keep_best
            if tid in cur_by_task and tid in cand_by_task
        ]
        threshold: float | None = None
        if cfg.acceptance_method in {"open_rsi", "paired_margin"}:
            reward_diffs = [
                cand_by_task[tid].reward - cur_by_task[tid].reward
                for tid in keep_best
                if tid in cur_by_task and tid in cand_by_task
            ]
            cost_ok = (
                cfg.gate_max_cost_ratio is None
                or selection_current.total_tokens <= 0
                or selection_candidate.total_tokens
                / selection_current.total_tokens
                <= cfg.gate_max_cost_ratio
            )
            threshold = cfg.gate_margin
            if cfg.acceptance_method == "paired_margin":
                enough_pairs = len(per_task) >= cfg.gate_min_pairs
                finite_pairs = all(math.isfinite(diff) for diff in per_task)
                improvement_ok = finite_pairs and d_t > cfg.gate_margin
                accepted = (
                    enough_pairs
                    and improvement_ok
                    and guard_best.passed
                    and cost_ok
                )
                if not enough_pairs:
                    decision_reason = "insufficient_clean_pairs"
                elif not finite_pairs:
                    decision_reason = "non_finite_difference"
                elif not improvement_ok:
                    decision_reason = "mean_does_not_exceed_margin"
                elif not cost_ok:
                    decision_reason = "cost_ratio_exceeded"
                elif not guard_best.passed:
                    decision_reason = "guard_rejected"
                else:
                    decision_reason = "accepted"
                decision_rule = "paired_margin"
                record.statistical_decision = {
                    "accepted": accepted,
                    "reason": decision_reason,
                    "source_split": selection_source,
                    "n_pairs": len(per_task),
                    "mean_difference": d_t if finite_pairs else None,
                    "lower_bound": None,
                    "p_value": None,
                    "adjusted_alpha": None,
                    "margin": cfg.gate_margin,
                    "significance_required": False,
                    "cost_ok": cost_ok,
                }
            else:
                statistical = statistical_gate(
                    reward_diffs,
                    alpha=cfg.gate_alpha,
                    proposals=cfg.proposals_per_step,
                    margin=cfg.gate_margin,
                    confidence=cfg.gate_confidence,
                    bootstrap_count=cfg.gate_bootstrap_count,
                    randomization_count=cfg.gate_randomization_count,
                    exact_max_pairs=cfg.gate_exact_max_pairs,
                    seed=cfg.gate_seed + t * 1000 + k_best,
                    min_pairs=cfg.gate_min_pairs,
                )
                accepted = statistical.accepted and guard_best.passed and cost_ok
                decision_rule = "open_rsi"
                decision_reason = (
                    statistical.reason if cost_ok else "cost_ratio_exceeded"
                )
                record.statistical_decision = {
                    **statistical.to_json(),
                    "source_split": selection_source,
                    "significance_required": True,
                    "cost_ok": cost_ok,
                }
        else:
            legacy = decide(d_t, per_task, guard_best, cfg)
            accepted = legacy.accepted
            decision_rule = legacy.rule
            threshold = legacy.threshold
            decision_reason = (
                "accepted" if legacy.accepted else "legacy_gate_rejected"
            )
        record.selection_current = _subset_reward(
            selection_current, keep_best_set
        )
        record.selection_candidate = _subset_reward(
            selection_candidate, keep_best_set
        )
        record.d_t = d_t
        record.acceptance_rule = decision_rule
        record.decision_reason = decision_reason
        record.threshold = threshold
        if accepted and cfg.condition != "no_update":
            state.adopt(cand_dir, t)
            _write_test_gate_cache(
                store,
                selection_candidate,
                task_ids=record.selection_task_ids,
                repeats=cfg.test_rollouts_per_task,
                source_round=t,
            )
            accepted_any = True
        for o in outcomes:
            if o.index == k_best and o.d_t is not None:
                o.accepted = accepted and cfg.condition != "no_update"
                o.decision_reason = decision_reason
                o.statistics = dict(record.statistical_decision)
                o.artifact_refs.append(
                    store.relative(store.proposal(t, k_best).root)
                )
    record.accepted = accepted_any
    record.outcomes = outcomes
    return _finish_round()


def run_round(
    t: int,
    state: AgentState,
    tasks: dict[str, Any],
    train_ids: list[str],
    val_or_meter: Any,
    model_or_ledger: Any,
    ledger_or_cfg: Any,
    cfg_or_rng: Any = None,
    rng: random.Random | None = None,
    *,
    test_ids: list[str] | None = None,
    schedule_sha256: str | None = None,
    resume_training_checkpoint: Path | None = None,
    resume_rollback_usage: dict[str, object] | None = None,
) -> RoundRecord:
    """Execute one formal CLI-agent RSI round."""
    del rng
    if not is_cli_agent_dir(state.current_dir):
        raise ValueError(
            f"CLI-agent transition requires kind='cli-agent': {state.current_dir}"
        )
    return _run_cli_agent_round(
        t,
        state,
        tasks,
        train_ids,
        val_or_meter,
        model_or_ledger,
        ledger_or_cfg,
        cfg_or_rng,
        test_ids=test_ids,
        schedule_sha256=schedule_sha256,
        resume_training_checkpoint=resume_training_checkpoint,
        resume_rollback_usage=resume_rollback_usage,
    )


def _archive_evaluation(
    store: ArtifactStore,
    evaluation: Evaluation,
    step: int,
    proposal_index: int | None,
    *,
    selection_source: str = "test",
) -> None:
    root = store.private_selection_root(step, selection_source) / (
        "baseline" if proposal_index is None else f"proposal_{proposal_index:02d}"
    )
    rows = [asdict(cell) for cell in evaluation.cells]
    store.write_json(root / "cells.json", rows)
    store.write_json(
        root / "infra-attempts.json",
        [asdict(attempt) for attempt in evaluation.infra_attempts],
    )
    store.write_json(
        root / "summary.json",
        {
            "value": evaluation.value,
            "mean_reward": evaluation.mean_reward,
            "total_tokens": evaluation.total_tokens,
            "total_usd": evaluation.total_usd,
            "infra_error_rate": evaluation.infra_error_rate(),
            "infra_contaminated_tasks": evaluation.infra_contaminated_tasks(),
            "invalid_task_ids": evaluation.invalid_tasks(),
            "invalid_task_count": len(evaluation.invalid_tasks()),
            "scored_task_count": evaluation.scored_task_count,
            **infrastructure_attempt_summary(evaluation),
            # Backward-compatible aliases for already-produced analysis scripts.
            "infra_attempt_count": len(evaluation.infra_attempts),
            "recovered_infra_attempts": evaluation.recovered_infra_attempts(),
        },
    )
    for cell in evaluation.cells:
        if not cell.artifact_ref:
            continue
        dst = store.selection_trajectory(
            step,
            cell.task_id,
            proposal_index,
            cell.repeat_index,
            source=selection_source,
        )
        copy_trial_trajectory(cell.artifact_ref, dst)
        if cell.mechanism_evidence:
            store.write_json(
                dst.parent / "pi-mechanism-evidence.json",
                cell.mechanism_evidence,
            )
