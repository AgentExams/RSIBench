"""`rsibench run` formal CLI-agent suite and cell execution."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._common import (
    apply_reduced_timeout_overrides,
    catalog_root,
    check_fixed_meta_agent_symmetry,
    codex_transport_provenance,
    ensure_parser_defaults,
    fmt_metric,
    load_json_list,
    load_json_object,
    pi_source_surface_key,
    resolve_backend,
    resolve_edit_surface,
    resolve_run_split_path,
    resolve_suite_backends,
    rule,
    runtime_environment_name,
    setup_meta_agent_endpoint,
    split_tasks,
    suite_cell_environment,
    task_definitions_sha256,
    train_batch_size_for_bench,
    validate_agent_runtime,
)

if TYPE_CHECKING:
    from ..config import RunConfig
    from ..types import Evaluation, RoundRecord


DEFAULT_PI_SOURCE_ROOT = "runs/_pi_source/pi-v0.82.1"


def add_formal_run_arguments(p_run: argparse.ArgumentParser) -> None:
    """Attach formal CLI-agent options to the `run` subparser."""
    p_run.add_argument("--model", default=None)
    p_run.add_argument(
        "--condition", default=None,
        choices=["no_update", "accepted_only", "accepted_ledger"],
    )
    p_run.add_argument(
        "--eval-workers", type=int, default=None,
        help="tasks to evaluate concurrently (self-hosted endpoints tolerate 4-8)",
    )
    p_run.add_argument("--agent", default=None)
    p_run.add_argument("--bench", default=None)
    p_run.add_argument(
        "--backend",
        default=None,
        help="config/backend name (docker, e2b), or auto for e2b across all benchmarks",
    )
    p_run.add_argument(
        "--select",
        choices=("train", "self"),
        default="train",
        help="candidate selector: matched training tasks (train) or meta-agent review (self)",
    )
    p_run.add_argument(
        "--meta-model",
        default=None,
        help="optional distinct Meta-agent model catalog name (for Pi source evolution)",
    )
    p_run.add_argument("--num-steps", type=int, default=None)
    p_run.add_argument(
        "--formal-evolution-steps",
        type=int,
        choices=(3, 5),
        default=5,
    )
    p_run.add_argument(
        "--train-batch-size",
        default=None,
        type=lambda value: value if value == "all" else int(value),
    )
    p_run.add_argument("--train-rollouts-per-task", type=int, default=None)
    p_run.add_argument("--test-rollouts-per-task", type=int, default=None)
    p_run.add_argument("--proposals-per-step", type=int, default=None)
    p_run.add_argument(
        "--without-replacement-until-exhausted",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    p_run.add_argument("--shuffle-seed", type=int, default=42)
    p_run.add_argument("--edit-surface", default=None)
    p_run.add_argument(
        "--meta-strategy",
        choices=("causal", "direct"),
        default="direct",
    )
    p_run.add_argument("--causal-components", default="")
    p_run.add_argument(
        "--fixed-meta-agent",
        action="store_true",
        help="pin the Meta-agent to immutable agent_r0 while the task-agent evolves",
    )
    p_run.add_argument(
        "--pi-evolution-mode",
        choices=("workspace", "source"),
        default="workspace",
    )
    p_run.add_argument("--pi-source-root", default=DEFAULT_PI_SOURCE_ROOT)
    p_run.add_argument("--pi-source-node-executable", default="")
    p_run.add_argument(
        "--_pi-source-node-archive",
        dest="pi_source_node_archive",
        default="",
        help=argparse.SUPPRESS,
    )
    p_run.add_argument(
        "--pi-source-meta-strategy",
        choices=("causal", "direct"),
        default=None,
    )
    p_run.add_argument("--pi-source-max-repair-attempts", type=int, default=3)
    p_run.add_argument(
        "--test-state-policy",
        choices=("all-accepted", "endpoints"),
        default="endpoints",
    )
    p_run.add_argument(
        "--module-ablation",
        choices=("auto", "on", "off"),
        default="off",
    )
    p_run.add_argument("--readiness", choices=("smoke",), default="formal")
    p_run.add_argument("--split-file", default=None)
    p_run.add_argument("--train-size", type=int, default=None)
    p_run.add_argument("--test-size", type=int, default=None)
    p_run.add_argument("--load-harness", default=None)
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--yes", action="store_true")
    p_run.add_argument("--preflight-only", action="store_true")
    p_run.add_argument("--stop-after-search", action="store_true")
    p_run.add_argument("--allow-infra-patch-resume", action="store_true")
    p_run.add_argument("--retry-finalization", action="store_true")
    p_run.add_argument("--retry-training-infrastructure", action="store_true")
    p_run.add_argument("--retry-target-validation-infrastructure", action="store_true")
    p_run.add_argument("--retry-pass1-policy", action="store_true")
    p_run.add_argument("--max-parallel", default="1")
    p_run.add_argument("--max-model-parallel", default="all")
    p_run.add_argument("--task-timeout", type=int, default=None)
    p_run.add_argument("--verifier-timeout", type=int, default=None)
    p_run.add_argument("--meta-timeout", type=int, default=None)
    p_run.add_argument("--memory-mb", type=int, default=None)
    p_run.add_argument("--_cell", action="store_true", help=argparse.SUPPRESS)
    p_run.add_argument("--_phase-resume", action="store_true", help=argparse.SUPPRESS)
    p_run.add_argument("--_pi-source-training-resume", action="store_true", help=argparse.SUPPRESS)
    p_run.add_argument("--_pi-source-commit-resume", action="store_true", help=argparse.SUPPRESS)
    p_run.add_argument("--_pi-source-target-validation-resume", action="store_true", help=argparse.SUPPRESS)
    p_run.add_argument("--_pi-source-pass1-policy-resume", action="store_true", help=argparse.SUPPRESS)
    p_run.add_argument("--run-dir", default=None, help=argparse.SUPPRESS)
    p_run.set_defaults(dry_run_label=None)


def _errors_by_task(evaluation: Evaluation) -> dict[str, str]:
    return {s.task_id: s.error for s in evaluation.scores if s.error}


def _warn_on_errors(label: str, evaluation: Evaluation) -> None:
    errs = _errors_by_task(evaluation)
    n = len(evaluation.scores)
    if not errs:
        return
    print(
        f"  !! WARNING [{label}]: {len(errs)}/{n} tasks errored (reward=0 from "
        "a failure, not the agent). Sample:",
        flush=True,
    )
    for tid, msg in list(errs.items())[:3]:
        print(f"       - {tid}: {str(msg)[:160]}", flush=True)


def _all_rounds_training_blocked(rounds: list[RoundRecord]) -> bool:
    return bool(rounds) and all(
        round_record.train_task_ids
        and round_record.train_clean_trajectories == 0
        and round_record.train_infra_errors == len(round_record.train_task_ids)
        for round_record in rounds
    )


def _round_infrastructure_errors(rounds: list[RoundRecord]) -> list[str]:
    errors: list[str] = []
    for record in rounds:
        if record.train_infra_errors:
            errors.append(
                f"round {record.round} current training: "
                f"{record.train_infra_errors} infrastructure error(s)"
            )
        for candidate in record.candidate_training:
            if candidate.infra_errors:
                errors.append(
                    f"round {record.round} proposal {candidate.proposal_index} training: "
                    f"{candidate.infra_errors} infrastructure error(s)"
                )
        note = str(record.note or "")
        lowered = note.lower()
        if "pair-dropped" in lowered:
            errors.append(f"round {record.round} test gate: {note}")
        if "harbor meta-agent failed" in lowered or record.meta_infra_contaminated:
            errors.append(f"round {record.round} meta-agent: {note}")
        if any(
            outcome.decision_reason == "infrastructure_error"
            for outcome in record.outcomes
        ):
            errors.append(f"round {record.round} Pi resource preflight failed")
    return errors


def _infra_attempt_observability(
    run_dir: Path, rounds: list[RoundRecord], curve_result: Any
) -> dict[str, object]:
    from ..evaluator import (
        archived_infrastructure_attempt_summary,
        merge_infrastructure_attempt_summaries,
    )
    from ..failure_policy import FailureDisposition

    failed_meta_attempts = [
        attempt
        for record in rounds
        for attempt in record.meta_attempts
        if attempt.get("error") and not attempt.get("internal_provider_retry")
    ]
    infra_dispositions = {
        FailureDisposition.INFRA_RETRYABLE.value,
        FailureDisposition.INFRA_FATAL.value,
        FailureDisposition.UNKNOWN.value,
    }
    meta_attempts = [
        attempt
        for attempt in failed_meta_attempts
        if str(attempt.get("failure_disposition") or FailureDisposition.UNKNOWN.value)
        in infra_dispositions
    ]
    meta_provider_retries = sum(
        bool(attempt.get("internal_provider_retry"))
        for record in rounds
        for attempt in record.meta_attempts
    )
    meta_classifications: dict[str, int] = {}
    for attempt in meta_attempts:
        category = str(attempt.get("failure_disposition") or "unknown")
        meta_classifications[category] = meta_classifications.get(category, 0) + 1
    summary = merge_infrastructure_attempt_summaries(
        curve_result.infrastructure_attempt_summary(),
        archived_infrastructure_attempt_summary(run_dir),
        {
            "physical_infra_attempt_count": len(meta_attempts),
            "recovered_infra_attempt_count": sum(
                bool(attempt.get("recovered")) for attempt in meta_attempts
            ),
            "infra_attempt_classification_counts": meta_classifications,
        },
    )
    summary["recovered_provider_retry_count"] = (
        int(summary.get("recovered_provider_retry_count", 0) or 0)
        + meta_provider_retries
    )
    return summary


def _infra_attempt_invalid_reason(observability: dict[str, object]) -> str | None:
    from ..infra_retry import unrecovered_infrastructure_attempt_count

    count = unrecovered_infrastructure_attempt_count(observability)
    if count <= 0:
        return None
    return (
        f"{count} unrecovered infrastructure attempt(s) observed; "
        "no valid terminal score is available"
    )


def _scoring_metrics(v0_paired: Any, vT_paired: Any, num_steps: int) -> dict[str, float]:
    from ..metrics import delta_test, rsi_slope

    return {
        "delta_test": delta_test(vT_paired.value, v0_paired.value),
        "reward_delta_test": delta_test(vT_paired.mean_reward, v0_paired.mean_reward),
        "rsi_slope": rsi_slope(vT_paired.value, v0_paired.value, num_steps),
        "reward_rsi_slope": rsi_slope(
            vT_paired.mean_reward, v0_paired.mean_reward, num_steps
        ),
    }


def _whole_usage_for_result(
    cfg: RunConfig,
    rounds: list[RoundRecord],
    *,
    state_curve_tokens: int = 0,
    state_curve_cost_usd: float = 0.0,
    shared_ablation_tokens: int = 0,
    shared_ablation_cost_usd: float = 0.0,
    pi_source_ablation_tokens: int = 0,
    pi_source_ablation_cost_usd: float = 0.0,
    complete: bool,
) -> dict[str, Any]:
    from ..experiment_usage import whole_experiment_usage

    task_input, task_output = cfg.price_for(cfg.model)
    meta_input, meta_output = cfg.price_for(cfg.meta_model_id or cfg.model)
    return whole_experiment_usage(
        meta_agent_tokens=sum(record.tokens_spent for record in rounds),
        meta_agent_cost_usd=sum(record.usd_spent for record in rounds),
        round_task_agent_tokens=sum(record.task_agent_tokens for record in rounds),
        round_task_agent_cost_usd=sum(record.task_agent_usd for record in rounds),
        state_curve_task_agent_tokens=state_curve_tokens,
        state_curve_task_agent_cost_usd=state_curve_cost_usd,
        shared_ablation_tokens=shared_ablation_tokens,
        shared_ablation_cost_usd=shared_ablation_cost_usd,
        pi_source_ablation_tokens=pi_source_ablation_tokens,
        pi_source_ablation_cost_usd=pi_source_ablation_cost_usd,
        task_blended_usd_per_million=(task_input + task_output) / 2,
        meta_blended_usd_per_million=(meta_input + meta_output) / 2,
        complete=complete,
    )


def _final_state_curve_cell(curve_result: Any, final_source_round: int) -> Any:
    final_cell = next(
        (cell for cell in curve_result.cells if cell.round == final_source_round),
        None,
    )
    if final_cell is not None:
        return final_cell
    if not curve_result.cells:
        raise RuntimeError("held-out state curve returned no evaluation cells")
    if not curve_result.invalid:
        raise RuntimeError(
            "held-out state curve omitted the final accepted state without an invalid reason"
        )
    curve_result.invalid_reasons.append(
        "held-out final accepted state was not evaluated after an earlier fatal endpoint failure"
    )
    return curve_result.cells[-1]


def _materialize_best_harness(
    source: Path, destination: Path, *, replace_existing: bool
) -> None:
    from ..round_resume import harness_tree_sha256

    if destination.exists():
        if replace_existing:
            shutil.rmtree(destination)
        elif harness_tree_sha256(destination) == harness_tree_sha256(source):
            return
        else:
            raise FileExistsError(
                f"best harness already exists with different bytes: {destination}"
            )
    shutil.copytree(source, destination)


def _round_candidate_iterations(record: RoundRecord) -> int:
    sel = record.meta_selection if isinstance(record.meta_selection, dict) else {}
    attempts = sel.get("performance_attempts")
    if isinstance(attempts, list):
        return sum(
            int(attempt.get("candidate_iteration") or 0)
            for attempt in attempts
            if isinstance(attempt, dict)
        )
    gate = sel.get("performance_gate")
    if isinstance(gate, dict) and "candidate_iteration" in gate:
        return int(gate.get("candidate_iteration") or 0)
    return len(record.candidate_training)


def _terminal_module_ablation_enabled(*, bench: str, mode: str, readiness: str) -> bool:
    if bench != "terminal" or mode == "off":
        return False
    return mode == "on" or (mode == "auto" and readiness == "formal")


def _final_pi_mechanism_probe(evaluation: Evaluation) -> Any:
    from ..mechanism_probe import evaluate_final_pi_trials

    trial_dirs: list[Path] = []
    loader_report: dict[str, Any] = {}
    seen: set[Path] = set()
    for cell in evaluation.cells:
        if not cell.artifact_ref:
            continue
        trial = Path(cell.artifact_ref)
        if trial in seen:
            continue
        seen.add(trial)
        trial_dirs.append(trial)
        report_path = trial / "agent" / "pi-resource-preflight.json"
        if loader_report or not report_path.is_file():
            continue
        try:
            value = json.loads(report_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        if isinstance(value, dict):
            loader_report = value
    return evaluate_final_pi_trials(loader_report=loader_report, trial_dirs=trial_dirs)


def finalize_cell_run(
    *,
    args: argparse.Namespace,
    run_dir: Path,
    cfg: RunConfig,
    test_tasks: list[object],
    rounds: list[RoundRecord],
    provenance: dict[str, Any],
    train_ids: list[str],
    test_ids: list[str],
    fatal_stop_reason: str | None,
    replace_existing: bool = False,
    continuation: dict[str, Any] | None = None,
) -> int:
    """Recompute the final held-out curve and write result.json."""
    from ..artifacts import ArtifactStore
    from ..failure_policy import FailureDisposition, classify_failure
    from ..held_out_usage import held_out_test_usage
    from ..infra_retry import is_retryable_infrastructure_error
    from ..mechanism_audit import write_pi_mechanism_audit
    from ..metrics import acceptance_rate, improvement_auc, time_to_fraction
    from ..state_curve import score_archived_states

    ensure_parser_defaults(args, add_formal_run_arguments)
    if not hasattr(args, "repo_root"):
        args.repo_root = "."

    store = ArtifactStore(run_dir)
    accepted_rounds = [record.round for record in rounds if record.accepted]
    schedule = json.loads((run_dir / "training-schedule.json").read_text(encoding="utf-8"))
    curve_result = score_archived_states(
        run_dir,
        test_tasks,
        cfg,
        total_rounds=len(rounds),
        accepted_rounds=accepted_rounds,
        state_policy=str(args.test_state_policy),
    )
    store.write_json(run_dir / "test-evaluation-artifacts.json", curve_result.artifact_manifest())
    final_source_round = accepted_rounds[-1] if accepted_rounds else 0
    final_cell = _final_state_curve_cell(curve_result, final_source_round)
    pending_held_out_cells = [
        {
            "generation": cell.generation,
            "source_round": cell.round,
            "task_id": observation.task_id,
            "repeat_index": observation.repeat_index,
            "error": observation.error,
        }
        for cell in curve_result.cells
        for observation in cell.state.cells
        if is_retryable_infrastructure_error(observation.error)
    ]
    nonretryable_held_out_cells = [
        observation
        for cell in curve_result.cells
        for observation in cell.state.cells
        if observation.error
        and classify_failure(observation.error)
        in {FailureDisposition.INFRA_FATAL, FailureDisposition.UNKNOWN}
    ]
    v0, vT = curve_result.cells[0].state, final_cell.state
    _warn_on_errors("A0 baseline", v0)
    _warn_on_errors(f"A{final_cell.round}", vT)
    scoring = _scoring_metrics(v0, vT, len(rounds))
    lift_at_accepted_round = {cell.round: cell.lift for cell in curve_result.cells}
    lifts: list[float] = []
    active_lift = 0.0
    for round_no in range(len(rounds) + 1):
        active_lift = lift_at_accepted_round.get(round_no, active_lift)
        lifts.append(active_lift)
    measured = set(accepted_rounds).issubset(lift_at_accepted_round)
    scoring["improvement_auc"] = improvement_auc(lifts) if measured else None
    target_round = (
        time_to_fraction(lifts, target=0.9 * final_cell.lift)
        if measured and final_cell.lift > 0
        else None
    )
    scoring["time_to_90pct_final_lift"] = target_round
    if target_round is None:
        scoring["tokens_to_90pct_final_lift"] = None
        scoring["usd_to_90pct_final_lift"] = None
    else:
        reached = rounds[:target_round]
        scoring["tokens_to_90pct_final_lift"] = sum(
            row.tokens_spent + row.task_agent_tokens for row in reached
        )
        scoring["usd_to_90pct_final_lift"] = sum(
            row.usd_spent + row.task_agent_usd for row in reached
        )

    best_harness = run_dir / "best_harness"
    _materialize_best_harness(
        run_dir / f"agent_r{final_source_round}",
        best_harness,
        replace_existing=replace_existing,
    )
    best_harness_manifest = {
        "selection_source": cfg.select,
        "source_step": final_source_round,
        "source_round": final_source_round,
        "generation": len(accepted_rounds),
        "accepted_steps": accepted_rounds,
        "accepted_rounds": accepted_rounds,
        "path": "best_harness",
    }
    store.write_json(run_dir / "best_harness.json", best_harness_manifest)

    ablation_mode = str(args.module_ablation)
    readiness_mode = args.readiness
    ablation_requested = ablation_mode == "on" or (
        ablation_mode == "auto" and readiness_mode == "formal"
    )
    terminal_ablation_enabled = _terminal_module_ablation_enabled(
        bench=str(args.bench), mode=ablation_mode, readiness=readiness_mode
    )

    pi_source_ablation: dict[str, Any] = {
        "schema_version": 2,
        "ablation_method": "keep_one_changed_module",
        "dependency_policy": "accepted_change_atomic_closure",
        "status": "not_applicable",
        "changed_modules": [],
        "skipped_unchanged_modules": [],
        "reused_full_modules": [],
        "results_json": None,
        "rollouts_per_task": cfg.test_rollouts_per_task,
        "additional_task_agent_tokens": 0,
        "additional_task_agent_usd": 0.0,
        "invalid": False,
        "invalid_reason": "",
    }
    source_controller_root = run_dir / "pi-source-evolution/controller"
    if source_controller_root.is_dir() and not terminal_ablation_enabled:
        pi_source_ablation["status"] = (
            "skipped_non_terminal"
            if args.bench != "terminal" and ablation_requested
            else "disabled"
        )
    elif source_controller_root.is_dir() and curve_result.invalid:
        pi_source_ablation.update(
            {
                "status": "skipped_invalid_test_curve",
                "invalid": True,
                "invalid_reason": (
                    "Pi source-module ablation skipped because held-out "
                    "state-curve scoring is infrastructure-contaminated"
                ),
            }
        )
    elif source_controller_root.is_dir():
        pi_source_ablation["status"] = "pending"
        from ..pi_source.ablation import evaluate_pi_source_ablation
        from ..pi_source.evolution import CommandSpec, PiSourceEvolution
        from ..pi_source.modules import SourceModuleRegistry

        try:
            source_controller = PiSourceEvolution(
                source_controller_root,
                build_commands=(
                    CommandSpec("install", ("npm", "ci", "--ignore-scripts"), 1200),
                    CommandSpec("build-offline", ("npm", "run", "build:offline"), 1800),
                ),
                smoke_commands=(
                    CommandSpec(
                        "pi-version",
                        ("node", "packages/coding-agent/dist/cli.js", "--version"),
                        60,
                    ),
                ),
                artifact_paths=("packages/coding-agent/dist/cli.js",),
                environment={"PI_OFFLINE": "1"},
                module_registry=SourceModuleRegistry.pi_default(),
            )
            changed_source_modules = [
                module_id
                for module_id, value in source_controller.current_module_state()["modules"].items()
                if module_id.startswith("PI_SRC_") and value["net_changed"]
            ]
            if not changed_source_modules:
                pi_source_ablation.update(
                    {
                        "status": "completed_no_source_changes",
                        "changed_modules": [],
                        "skipped_unchanged_modules": [
                            module_id
                            for module_id in source_controller.current_module_state()["modules"]
                            if module_id.startswith("PI_SRC_")
                        ],
                    }
                )
            else:
                source_ablation_cfg = replace(
                    cfg,
                    harbor_trials_dir=str(run_dir / "pi-source-module-ablation/trials"),
                )
                report = evaluate_pi_source_ablation(
                    source_controller,
                    baseline_harness_dir=run_dir / "agent_r0",
                    test_tasks=test_tasks,
                    cfg=source_ablation_cfg,
                    output_path=run_dir / "pi-source-module-ablation/results.json",
                )
                pi_source_ablation.update(
                    {
                        "status": "invalid" if report["invalid"] else "completed",
                        "changed_modules": report["changed_modules"],
                        "skipped_unchanged_modules": report["skipped_unchanged_modules"],
                        "results_json": "pi-source-module-ablation/results.json",
                        "additional_task_agent_tokens": report["additional_task_agent_tokens"],
                        "additional_task_agent_usd": report["additional_task_agent_usd"],
                        "invalid": report["invalid"],
                        "invalid_reason": report["invalid_reason"],
                    }
                )
        except Exception as exc:
            pi_source_ablation.update(
                {
                    "status": "failed",
                    "invalid": True,
                    "invalid_reason": f"automatic Pi source-module ablation failed: {type(exc).__name__}: {exc}",
                }
            )

    ablation_invalid_reasons: list[str] = []
    shared_marker = best_harness / "workspace/.rsibench/shared-modules.json"
    run_shared_ablation = terminal_ablation_enabled and shared_marker.is_file()
    shared_module_ablation: dict[str, Any] = {
        "schema_version": 2,
        "status": (
            "pending"
            if run_shared_ablation
            else "skipped_non_terminal"
            if args.bench != "terminal" and ablation_requested
            else "disabled"
        ),
        "agent": args.agent,
        "ablation_method": "keep_one_changed_module",
        "rollouts_per_task": cfg.test_rollouts_per_task,
        "primary_test_rollouts_per_task": cfg.test_rollouts_per_task,
        "manifest": None,
        "results_json": None,
        "results_csv": None,
        "changed_modules": [],
        "reused_full_modules": [],
        "scores": {},
        "additional_task_agent_tokens": 0,
        "additional_task_agent_usd": 0.0,
        "additional_actual_usd": None,
        "additional_actual_usd_status": "missing_price",
        "invalid": False,
        "invalid_reason": "",
    }
    if run_shared_ablation and curve_result.invalid:
        shared_module_ablation.update(
            {
                "status": "skipped_invalid_test_curve",
                "invalid": True,
                "invalid_reason": (
                    "shared module ablation skipped because held-out state-curve "
                    "scoring is infrastructure-contaminated"
                ),
            }
        )
    elif run_shared_ablation:
        shared_root = run_dir / "shared-module-ablation"
        from ..shared_ablation import (
            evaluate_shared_ablation_variants,
            materialize_shared_ablation_variants,
        )

        try:
            if shared_root.exists() and not replace_existing:
                raise FileExistsError(f"shared module ablation already exists: {shared_root}")
            variants_root = shared_root / "harnesses"
            manifest = materialize_shared_ablation_variants(
                run_dir / "agent_r0",
                best_harness,
                variants_root,
                resume=replace_existing,
            )
            if not manifest["changed_modules"]:
                shared_module_ablation.update(
                    {
                        "status": "completed_no_shared_changes",
                        "changed_modules": [],
                        "skipped_unchanged_modules": list(manifest["skipped_unchanged_modules"]),
                        "manifest": "shared-module-ablation/harnesses/manifest.json",
                    }
                )
            else:
                shared_cfg = replace(cfg, harbor_trials_dir=str(shared_root / "trials"))
                report = evaluate_shared_ablation_variants(
                    variants_root,
                    test_tasks,
                    shared_cfg,
                    repeats=cfg.test_rollouts_per_task,
                    output_path=shared_root / "results.json",
                )
                shared_module_ablation.update(
                    {
                        "status": "invalid" if report["invalid"] else "completed",
                        "changed_modules": list(manifest["changed_modules"]),
                        "skipped_unchanged_modules": list(manifest["skipped_unchanged_modules"]),
                        "manifest": "shared-module-ablation/harnesses/manifest.json",
                        "results_json": "shared-module-ablation/results.json",
                        "results_csv": "shared-module-ablation/results.csv",
                        "scores": {
                            row["id"]: {
                                "value": row["value"],
                                "mean_reward": row["mean_reward"],
                                "evaluation_source": row["evaluation_source"],
                            }
                            for row in report["variants"]
                        },
                        "rollouts_per_task": report["repeats"],
                        "additional_task_agent_tokens": report["additional_task_agent_tokens"],
                        "additional_task_agent_usd": report["additional_task_agent_usd"],
                        "additional_actual_usd": report["additional_actual_usd"],
                        "additional_actual_usd_status": report["additional_actual_usd_status"],
                        "invalid": report["invalid"],
                        "invalid_reason": report["invalid_reason"],
                    }
                )
                if report["invalid"]:
                    ablation_invalid_reasons.append(report["invalid_reason"])
        except Exception as exc:
            shared_root.mkdir(parents=True, exist_ok=True)
            shared_module_ablation.update(
                {
                    "status": "failed",
                    "invalid": True,
                    "invalid_reason": f"automatic shared module ablation failed: {type(exc).__name__}: {exc}",
                }
            )
            store.write_json(
                shared_root / "error.json",
                {"schema_version": 1, "error_type": type(exc).__name__, "error": str(exc)},
            )
            ablation_invalid_reasons.append(str(shared_module_ablation["invalid_reason"]))

    alphas = [record.accepted for record in rounds]
    candidate_iterations = sum(_round_candidate_iterations(record) for record in rounds)
    accepted_generation = len(accepted_rounds)

    out: dict[str, Any] = {
        "agent": args.agent,
        "model": cfg.model,
        "bench": args.bench,
        "experiment": "config-driven",
        "shuffle_seed": cfg.shuffle_seed,
        "condition": cfg.condition,
        "starting_state": cfg.starting_state,
        "fixed_meta_agent": cfg.fixed_meta_agent,
        "train_batch_size": cfg.train_batch_size,
        "effective_train_batch_size": schedule["effective_batch_size"],
        "num_steps": cfg.num_steps,
        "completed_steps": len(rounds),
        "proposals_per_step": cfg.proposals_per_step,
        "without_replacement_until_exhausted": cfg.without_replacement_until_exhausted,
        "rounds_run": len(rounds),
        "fatal_infrastructure_error": fatal_stop_reason,
        "task_model_id": cfg.task_model_id,
        "meta_model_id": cfg.meta_model_id if len(rounds) > 0 else None,
        "same_model_roles": cfg.same_model_roles,
        "test_rollouts_per_task": cfg.test_rollouts_per_task,
        "test_gate_rollouts_per_task": cfg.test_rollouts_per_task,
        "train_rollouts_per_task": cfg.train_rollouts_per_task,
        "training_schedule_sha256": schedule["schedule_sha256"],
        "total_train_rollouts": schedule["total_train_rollouts"],
        "completed_train_rollouts": sum(
            record.physical_train_rollouts for record in rounds
        ),
        "reused_training_evidence_rounds": [
            record.round
            for record in rounds
            if record.train_evidence_reused
        ],
        "candidate_train_rollouts": sum(
            len(candidate.task_ids) * cfg.train_rollouts_per_task
            for record in rounds
            for candidate in record.candidate_training
        ),
        "total_training_set_rollouts": sum(
            (
                len(record.train_task_ids)
                + sum(len(candidate.task_ids) for candidate in record.candidate_training)
            )
            * cfg.train_rollouts_per_task
            for record in rounds
        ),
        "effective_train_epochs": schedule["effective_train_epochs"],
        "select": cfg.select,
        "selection_conditioned_reporting": cfg.select == "test",
        "test_gate_scores": [
            {
                "step": record.round,
                "current": record.selection_current,
                "candidate": record.selection_candidate,
                "accepted": record.accepted,
            }
            for record in rounds
            if record.selection_source == "test"
        ],
        "provenance": provenance,
        "n_train": len(train_ids),
        "n_test": len(test_ids),
        "V_test_A0": v0.value,
        "V_test_AT": vT.value,
        "final_test_score_A0": v0.mean_reward,
        "final_test_score_AT": vT.mean_reward,
        "reward_A0": v0.mean_reward,
        "reward_AT": vT.mean_reward,
        "task_agent_tokens_A0": v0.total_tokens,
        "task_agent_usd_A0": v0.total_usd,
        "task_agent_tokens_AT": vT.total_tokens,
        "task_agent_usd_AT": vT.total_usd,
        "held_out_test_usage": held_out_test_usage(
            v0, vT, model=cfg.model, rollouts_per_task=cfg.test_rollouts_per_task
        ),
        "reward_Astar": vT.mean_reward,
        "V_test_Astar": vT.value,
        "meta_agent_tokens": sum(record.tokens_spent for record in rounds),
        "meta_agent_usd": sum(record.usd_spent for record in rounds),
        "round_task_agent_tokens": sum(record.task_agent_tokens for record in rounds),
        "round_task_agent_usd": sum(record.task_agent_usd for record in rounds),
        **scoring,
        "acceptance_rate": acceptance_rate(alphas),
        "accepted_steps": accepted_rounds,
        "accepted_rounds": accepted_rounds,
        "accepted_generation": accepted_generation,
        "candidate_iteration_count": candidate_iterations,
        "tested_generations": [
            {"generation": cell.generation, "source_round": cell.round}
            for cell in curve_result.cells
        ],
        "test_evaluation_order": [cell.round for cell in curve_result.cells],
        "test_state_policy": str(args.test_state_policy),
        "test_artifact_manifest": "test-evaluation-artifacts.json",
        "held_out_resume_policy": (
            "reuse_clean_state_task_repeat_cells; rerun_only_missing_or_"
            "infrastructure_contaminated_cells"
        ),
        "held_out_checkpoint_summary": "test-evaluation-checkpoints/resume-summary.json",
        "held_out_pending_cells": pending_held_out_cells,
        "held_out_pending_cell_count": len(pending_held_out_cells),
        "held_out_finalization_status": (
            "failed_nonretryable"
            if nonretryable_held_out_cells
            else "retry_required"
            if pending_held_out_cells
            else "complete"
        ),
        "best_harness": best_harness_manifest,
        "per_task_A0": v0.rewards_by_task(),
        "per_task_AT": vT.rewards_by_task(),
        "errors_A0": _errors_by_task(v0),
        "errors_AT": _errors_by_task(vT),
        "agent_errors_A0": v0.agent_failed_tasks(),
        "agent_errors_AT": vT.agent_failed_tasks(),
        "invalid_task_ids": list(curve_result.invalid_task_ids),
        "invalid_task_count": len(curve_result.invalid_task_ids),
        "scored_test_task_count": vT.scored_task_count,
        "steps": [record.to_json() for record in rounds],
        "rounds": [record.to_json() for record in rounds],
        "state_curve": curve_result.to_json(),
        "state_curve_task_agent_tokens": curve_result.total_tokens,
        "state_curve_task_agent_usd": curve_result.total_usd,
        "shared_module_ablation": shared_module_ablation,
        "shared_module_ablation_status": shared_module_ablation["status"],
        "shared_module_ablation_task_agent_tokens": shared_module_ablation[
            "additional_task_agent_tokens"
        ],
        "shared_module_ablation_task_agent_usd": shared_module_ablation[
            "additional_task_agent_usd"
        ],
        "pi_source_module_ablation": pi_source_ablation,
        "pi_source_module_ablation_status": pi_source_ablation["status"],
        "pi_source_module_ablation_task_agent_tokens": pi_source_ablation[
            "additional_task_agent_tokens"
        ],
        "pi_source_module_ablation_task_agent_usd": pi_source_ablation[
            "additional_task_agent_usd"
        ],
    }
    if continuation is not None:
        out["continuation"] = continuation
    round_infrastructure_errors = _round_infrastructure_errors(rounds)
    out["round_infrastructure_errors"] = round_infrastructure_errors
    out["infrastructure_error_count"] = len(round_infrastructure_errors) + len(
        curve_result.invalid_reasons
    )
    infra_observability = _infra_attempt_observability(run_dir, rounds, curve_result)
    out.update(infra_observability)

    if args.agent == "pi" and args.readiness != "formal":
        _, case_study_audit = write_pi_mechanism_audit(run_dir)
        out["case_study_audit"] = case_study_audit.to_json()
        final_probe = _final_pi_mechanism_probe(vT)
        store.write_json(run_dir / "final-pi-mechanism-probe.json", final_probe.to_json())
        out["final_pi_mechanism_probe"] = final_probe.to_json()
        out["final_pi_mechanisms_ok"] = final_probe.ok
        out["final_pi_skill_loaded"] = final_probe.skill_loaded
        out["final_pi_mcp_calls"] = final_probe.successful_mcp_calls
        out["final_pi_memory_verified"] = final_probe.memory_roundtrip_verified
        out["final_pi_compaction_verified"] = final_probe.compaction_policy_verified

    invalid_reasons = list(curve_result.invalid_reasons)
    invalid_reasons.extend(ablation_invalid_reasons)
    if pi_source_ablation["invalid"]:
        invalid_reasons.append(str(pi_source_ablation["invalid_reason"]))
    if fatal_stop_reason is not None:
        invalid_reasons.append(f"fatal provider infrastructure error: {fatal_stop_reason}")
    if _all_rounds_training_blocked(rounds):
        invalid_reasons.append("all RSI rounds blocked by training infrastructure errors")
    if round_infrastructure_errors:
        invalid_reasons.append(
            f"{len(round_infrastructure_errors)} search-phase infrastructure "
            "contamination(s); see round_infrastructure_errors"
        )
    infra_attempt_reason = _infra_attempt_invalid_reason(infra_observability)
    if infra_attempt_reason is not None:
        invalid_reasons.append(infra_attempt_reason)
    out["invalid"] = bool(invalid_reasons)
    out["invalid_reason"] = "; ".join(invalid_reasons)
    whole_usage = _whole_usage_for_result(
        cfg,
        rounds,
        state_curve_tokens=curve_result.total_tokens,
        state_curve_cost_usd=curve_result.total_usd,
        shared_ablation_tokens=shared_module_ablation["additional_task_agent_tokens"],
        shared_ablation_cost_usd=shared_module_ablation["additional_task_agent_usd"],
        pi_source_ablation_tokens=pi_source_ablation["additional_task_agent_tokens"],
        pi_source_ablation_cost_usd=pi_source_ablation["additional_task_agent_usd"],
        complete=not out["invalid"],
    )
    out["whole_experiment_usage"] = whole_usage
    out["whole_experiment_tokens"] = whole_usage["total_tokens"]
    out["whole_experiment_cost_usd"] = whole_usage["cost_usd"]
    out["whole_experiment_reported_cost_usd"] = whole_usage["reported_cost_usd"]
    store.write_json(run_dir / "result.json", out)

    print(rule())
    print(" SUMMARY")
    print(f"   baseline V_test_A0       : {out['V_test_A0']:.4f}")
    print(f"   final V_test_AT          : {out['V_test_AT']:.4f}")
    print(f"   delta_test (V_test lift) : {out['delta_test']:+.4f}")
    print(f"   reward_delta_test        : {out['reward_delta_test']:+.4f}")
    print(f"   rsi_slope (lift / step)  : {out['rsi_slope']:+.4f}")
    print(
        f"   acceptance_rate          : {out['acceptance_rate']:.2f}  "
        f"(accepted: {out['accepted_rounds'] or 'none'})"
    )
    print(f"   accepted_generation      : {accepted_generation}  (candidates={candidate_iterations})")
    whole_cost = out["whole_experiment_cost_usd"]
    whole_cost_text = "unknown" if whole_cost is None else f"${whole_cost:.4f}"
    print(f"   whole experiment spend   : {out['whole_experiment_tokens']:,} tok  {whole_cost_text}")
    print(f"   run dir                  : {run_dir}")
    if out["invalid"]:
        print(f"   !! RUN INVALID           : {out['invalid_reason']}")
    print(rule(), flush=True)
    return 1 if out["invalid"] else 0


def _write_search_only_result(
    *,
    args: argparse.Namespace,
    run_dir: Path,
    cfg: RunConfig,
    rounds: list[RoundRecord],
    train_ids: list[str],
    test_ids: list[str],
    fatal_stop_reason: str | None,
) -> int:
    from ..artifacts import ArtifactStore

    accepted_steps = [record.round for record in rounds if record.accepted]
    final_source_step = accepted_steps[-1] if accepted_steps else 0
    best_harness = run_dir / "best_harness"
    if best_harness.exists():
        shutil.rmtree(best_harness)
    shutil.copytree(run_dir / f"agent_r{final_source_step}", best_harness)

    store = ArtifactStore(run_dir)
    store.write_json(
        run_dir / "best_harness.json",
        {
            "selection_source": cfg.select,
            "source_step": final_source_step,
            "source_round": final_source_step,
            "accepted_steps": accepted_steps,
            "accepted_rounds": accepted_steps,
            "path": "best_harness",
            "test_state_curve_run": False,
        },
    )
    completed_steps = len(rounds)
    effective_batch = min(cfg.train_batch_size, len(train_ids))
    planned_train_trials = effective_batch * cfg.train_rollouts_per_task * cfg.num_steps
    planned_test_gate_trials = (
        len(test_ids) * cfg.test_rollouts_per_task * (1 + cfg.num_steps)
    )
    invalid = fatal_stop_reason is not None or completed_steps != cfg.num_steps
    whole_usage = _whole_usage_for_result(cfg, rounds, complete=False)
    store.write_json(
        run_dir / "result.search.json",
        {
            "schema_version": 1,
            "status": "invalid" if invalid else "search_complete",
            "invalid": invalid,
            "invalid_reason": (
                fatal_stop_reason
                or (
                    None
                    if completed_steps == cfg.num_steps
                    else f"completed {completed_steps}/{cfg.num_steps} steps"
                )
            ),
            "agent": args.agent,
            "model": cfg.model,
            "bench": args.bench,
            "select": cfg.select,
            "condition": cfg.condition,
            "fixed_meta_agent": cfg.fixed_meta_agent,
            "num_steps": cfg.num_steps,
            "completed_steps": completed_steps,
            "train_batch_size": cfg.train_batch_size,
            "effective_train_batch_size": effective_batch,
            "train_rollouts_per_task": cfg.train_rollouts_per_task,
            "test_rollouts_per_task": cfg.test_rollouts_per_task,
            "n_train": len(train_ids),
            "n_test": len(test_ids),
            "accepted_steps": accepted_steps,
            "accepted_generation": len(accepted_steps),
            "candidate_iteration_count": sum(
                _round_candidate_iterations(record) for record in rounds
            ),
            "planned_train_logical_trials": planned_train_trials,
            "planned_test_gate_logical_trials": planned_test_gate_trials,
            "planned_logical_trials": planned_train_trials + planned_test_gate_trials,
            "maximum_logical_trial_concurrency": max(
                effective_batch * cfg.train_rollouts_per_task,
                len(test_ids) * cfg.test_rollouts_per_task,
            ),
            "test_state_curve_run": False,
            "whole_experiment_usage": whole_usage,
            "whole_experiment_tokens": whole_usage["total_tokens"],
            "whole_experiment_cost_usd": whole_usage["cost_usd"],
            "whole_experiment_reported_cost_usd": whole_usage["reported_cost_usd"],
            "rounds": [record.to_json() for record in rounds],
        },
    )
    print(
        "Search-only run complete; final test state curve was not started. "
        f"Result: {run_dir / 'result.search.json'}",
        flush=True,
    )
    return 1 if invalid else 0


def _formal_provenance_inputs(
    root: Path,
    cfg: RunConfig,
    *,
    train_ids: list[str],
    test_ids: list[str],
) -> dict[str, object]:
    source_roots = [
        path for path in (root / "rsibench", root / "scripts") if path.is_dir()
    ] or [Path(__file__).resolve().parents[1]]
    return {
        "train_task_ids": list(train_ids),
        "test_task_ids": list(test_ids),
        "evaluation_protocol": {
            "selection": cfg.select,
            "test_timing": (
                "during_each_selection_and_after_all_optimization_steps"
                if cfg.select == "test"
                else "after_all_optimization_steps"
            ),
            "selection_conditioned_reporting": cfg.select == "test",
            "tested_generations": "A0_and_accepted_only",
            "test_rollouts_per_task": cfg.test_rollouts_per_task,
            "train_rollouts_per_task": cfg.train_rollouts_per_task,
            "training_rollout_protocol": (
                "fixed_batch_schedule_B_times_T_with_cached_test_greedy"
                if cfg.select == "test"
                else (
                    "fixed_batch_schedule_B_times_T_with_cached_incumbent_"
                    "two_task_nonregression_gate"
                    if cfg.select == "train"
                    else (
                        "fixed_batch_schedule_B_times_T_with_paired_candidate_self_review"
                        if cfg.select == "self"
                        else "unsupported_selection_mode"
                    )
                )
            ),
            "proposals_per_step": cfg.proposals_per_step,
            "shuffle_seed_scope": "training_task_schedule_only",
        },
        "evaluator_runtime": {
            "backend": cfg.harbor_environment_type,
            "task_agent_backend": cfg.task_agent_backend,
            "task_agent_timeout_seconds": cfg.cli_run_timeout,
            "harbor_revision": cfg.harbor_revision,
            "toolchain_lock_sha256": os.environ.get(
                "RSIBENCH_TOOLCHAIN_TOOLCHAIN_LOCK_SHA256", "unmanaged"
            ),
            "verifier_timeout_seconds": cfg.verifier_timeout,
            "verifier_max_timeout_seconds": cfg.verifier_max_timeout,
        },
        "source_roots": source_roots,
    }


def _validate_formal_cell_protocol(
    args: argparse.Namespace, cfg: RunConfig, *, full_train_size: int
) -> None:
    if (args.readiness or "formal") != "formal":
        return
    frozen = cfg.num_steps == 0 and (
        cfg.condition == "no_update" or bool(args.load_harness)
    )
    expected_steps = (
        0 if frozen else int(args.formal_evolution_steps or 5)
    )
    if not frozen and expected_steps not in {3, 5}:
        raise SystemExit(
            "formal protocol drift:\n  - formal evolution steps must be 3 or 5"
        )
    test_rollouts = int(cfg.test_rollouts_per_task)
    train_rollouts = int(cfg.train_rollouts_per_task)
    if test_rollouts not in {1, 3} or train_rollouts != test_rollouts:
        raise SystemExit(
            "formal protocol drift:\n  - train/test rollouts_per_task must "
            "match and be either 1 (current) or 3 (legacy)"
        )
    agent = str(args.agent or "pi")
    strategy = str(cfg.meta_strategy or "direct")
    expected_select = "train"
    if not frozen and agent in {"claude-code", "codex"} and strategy == "causal":
        expected_select = "self"
    checks = {
        "select": (cfg.select, expected_select),
        "num_steps": (cfg.num_steps, expected_steps),
        "train_batch_size": (
            cfg.train_batch_size,
            8 if args.bench == "crafted-swe" else full_train_size,
        ),
        "train_rollouts_per_task": (cfg.train_rollouts_per_task, test_rollouts),
        "proposals_per_step": (cfg.proposals_per_step, 1),
        "shuffle_seed": (cfg.shuffle_seed, 42),
    }
    drift = [
        f"{name}={actual!r} (expected {expected!r})"
        for name, (actual, expected) in checks.items()
        if actual != expected
    ]
    if args.train_size is not None:
        drift.append("--train-size is diagnostic-only")
    if args.test_size is not None:
        drift.append("--test-size is diagnostic-only")
    if args.test_state_policy not in {"endpoints", "all-accepted"}:
        drift.append("test_state_policy must be endpoints or all-accepted")
    if args.bench == "terminal" and cfg.cli_run_timeout is not None:
        drift.append("terminal task-agent timeout must inherit Harbor task.toml")
    timeout_bench = args.bench
    if (
        timeout_bench in {"crafted-swe", "frontier", "environment-learning", "science"}
        and cfg.cli_run_timeout != 3600
    ):
        drift.append(f"{timeout_bench} task-agent timeout must be 3600 seconds")
    if drift:
        raise SystemExit("formal protocol drift:\n  - " + "\n  - ".join(drift))


def _populate_pi_toolchain_env(
    env: Any,
    *,
    repo_root: Path,
    include_source: bool = True,
    include_node: bool = True,
) -> None:
    from ..pi_source.formal import installed_pi_toolchain_paths

    paths = installed_pi_toolchain_paths(repo_root)
    if not paths:
        return
    mappings: list[tuple[str, str]] = [
        ("RSIBENCH_TOOLCHAIN_TOOLCHAIN_LOCK_SHA256", "toolchain_lock_sha256"),
        ("RSIBENCH_TOOLCHAIN_PI_NPM_CACHE_ROOT", "pi_npm_cache_root"),
        ("RSIBENCH_TOOLCHAIN_PI_MODEL_DATA_ROOT", "pi_model_data_root"),
    ]
    if include_source:
        mappings.append(("RSIBENCH_TOOLCHAIN_PI_SOURCE_ROOT", "pi_source_root"))
    if include_node:
        mappings.extend(
            [
                ("RSIBENCH_TOOLCHAIN_NODE_EXECUTABLE", "node_executable"),
                ("RSIBENCH_TOOLCHAIN_NODE_ARTIFACT", "node_artifact"),
                ("RSIBENCH_PI_SOURCE_NODE_ARCHIVE", "node_artifact"),
            ]
        )
    for env_key, path_key in mappings:
        if str(env.get(env_key, "")).strip():
            continue
        value = str(paths.get(path_key, "")).strip()
        if value:
            env[env_key] = value


def _resolve_pi_source_node_archive(
    args: argparse.Namespace,
    *,
    required: bool = False,
    repo_root: Path | None = None,
) -> Path | None:
    value = str(
        args.pi_source_node_archive
        or os.environ.get("RSIBENCH_PI_SOURCE_NODE_ARCHIVE", "")
        or os.environ.get("RSIBENCH_TOOLCHAIN_NODE_ARTIFACT", "")
    ).strip()
    if not value:
        from ..pi_source.formal import installed_pi_toolchain_paths

        cached = installed_pi_toolchain_paths(
            repo_root, components=("node",)
        ).get("node_artifact", "")
        if cached and Path(cached).is_file():
            return Path(cached).resolve()
        if required:
            raise SystemExit(
                "Pi source E2B runtime requires a pinned Node archive; run "
                "'rsibench toolchain install --agent pi' or set "
                "RSIBENCH_TOOLCHAIN_NODE_ARTIFACT or RSIBENCH_PI_SOURCE_NODE_ARCHIVE"
            )
        return None
    archive = Path(value).expanduser().resolve()
    if not archive.is_file():
        raise SystemExit(f"pinned Pi source Node archive is missing: {archive}")
    return archive


def _restore_frozen_resume_scientific_config(cfg: RunConfig, run_dir: Path) -> None:
    stored = load_json_object(run_dir / "config.resolved.json", "frozen resume config")
    for field in (
        "cli_run_timeout",
        "harbor_reward_key",
        "meta_model_id",
        "model_id",
        "prices",
        "task_model_id",
    ):
        if field in stored:
            setattr(cfg, field, stored[field])


def _pi_source_history_resume(args: argparse.Namespace) -> bool:
    return (
        args._pi_source_training_resume
        or args._pi_source_commit_resume
        or args._pi_source_target_validation_resume
        or args._pi_source_pass1_policy_resume
    )


def _run_cell(args: argparse.Namespace) -> int:
    from ..agent_state import AgentState
    from ..artifacts import ArtifactStore, create_run_dir
    from ..catalog import ConfigCatalog
    from ..config import RunConfig
    from ..harness_layout import HarnessLayout
    from ..ledger import Ledger
    from ..meta_workbench import MetaWorkbench
    from ..pi_source.runtime import bind_pi_source_runtime
    from ..preflight.bench_readiness import bench_readiness_issues
    from ..providers import get_provider
    from ..provenance import build_run_provenance
    from ..resources import (
        build_cpu_admission_controller,
        build_model_admission_controller,
        cpu_launch_allowed,
        host_cpu_gate_enabled,
        resolve_eval_workers,
        sample_cpu_utilization,
    )
    from ..round_resume import (
        RoundResumeValidationError,
        config_fingerprint,
        prepare_pi_source_commit_resume,
        provenance_fingerprint,
    )
    from ..suite import expand_cells
    from ..training_schedule import generate_training_schedule
    from ..transition import run_round
    from ..types import RoundRecord
    from ..usage import UsageMeter
    from .resume import (
        prepare_pi_source_pass1_policy_resume,
        prepare_pi_source_target_validation_resume,
        prepare_pi_source_training_resume,
        validate_cell_phase_resume,
        validate_finalization_retry,
    )

    root = Path(args.repo_root).resolve()
    catalog = ConfigCatalog.load(catalog_root(root))
    backend_cfg = resolve_backend(catalog, args.backend)
    try:
        bench_cfg = catalog.benches[args.bench]
        model_cfg = catalog.models[args.model]
        meta_model_cfg = catalog.models[args.meta_model or args.model]
        agent_cfg = catalog.agents[args.agent]
    except KeyError as exc:
        raise SystemExit(f"unknown configured value: {exc.args[0]}") from exc

    expand_cells(catalog, bench=args.bench, model=args.model, agent=args.agent)
    readiness_mode = args.readiness or "smoke"
    split_path = resolve_run_split_path(root, bench_cfg, args, readiness_mode=readiness_mode)
    readiness = bench_readiness_issues(root, bench_cfg, readiness=readiness_mode)
    if readiness:
        raise SystemExit(
            f"bench {args.bench!r} is not qualified:\n  - " + "\n  - ".join(readiness)
        )

    load_harness = args.load_harness or agent_cfg.load
    harness_dir = (
        Path(load_harness).expanduser() if load_harness else root / agent_cfg.harness
    )
    if not harness_dir.is_absolute():
        harness_dir = root / harness_dir
    harness_dir = harness_dir.resolve()
    try:
        loaded_agent = HarnessLayout.from_dir(harness_dir).agent
    except ValueError as exc:
        raise SystemExit(f"invalid task-agent harness {harness_dir}: {exc}") from exc
    if loaded_agent != args.agent:
        raise SystemExit(
            f"loaded harness is for agent {loaded_agent!r}, expected {args.agent!r}: {harness_dir}"
        )

    pi_evolution_mode = str(args.pi_evolution_mode or "workspace")
    if pi_evolution_mode == "source" and args.agent != "pi":
        raise SystemExit("--pi-evolution-mode source requires --agent pi")
    if args.meta_model and pi_evolution_mode != "source":
        raise SystemExit("--meta-model currently requires --pi-evolution-mode source")
    if pi_evolution_mode == "source" and args.select != "train":
        raise SystemExit(
            "Pi source evolution requires --select train; held-out TEST is only evaluated after TRAIN-only search"
        )
    if (
        pi_evolution_mode == "source"
        and args._phase_resume
        and not args.retry_finalization
        and not args._pi_source_training_resume
        and not args._pi_source_target_validation_resume
        and not args._pi_source_pass1_policy_resume
    ):
        raise SystemExit(
            "Pi source evolution phase resume is not yet qualified; start a new cell"
        )

    train_batch_size = train_batch_size_for_bench(args, bench_cfg, root)
    cfg = RunConfig.from_cell(
        bench_cfg,
        model_cfg,
        agent_cfg,
        backend_cfg,
        num_steps=args.num_steps,
        shuffle_seed=args.shuffle_seed,
        train_batch_size=train_batch_size,
        test_rollouts_per_task=args.test_rollouts_per_task,
        train_rollouts_per_task=args.train_rollouts_per_task,
        proposals_per_step=args.proposals_per_step,
        without_replacement_until_exhausted=args.without_replacement_until_exhausted,
        condition=args.condition,
        select=args.select,
    )
    cfg.meta_strategy = str(args.meta_strategy or "direct")
    cfg.causal_components = str(args.causal_components or "")
    cfg.fixed_meta_agent = args.fixed_meta_agent
    edit_surface_spec, legacy_edit_surface = resolve_edit_surface(args, args.agent)
    cfg.edit_surface = edit_surface_spec

    resolved_pi_source_root: Path | None = None
    if pi_evolution_mode == "source":
        from ..pi_source.formal import (
            resolve_pi_source_node_executable,
            resolve_pi_source_root,
        )

        cfg.pi_source_mode = True
        cfg.pi_source_edit_surface = legacy_edit_surface or "full-18"
        cfg.pi_source_meta_strategy = str(
            args.pi_source_meta_strategy or cfg.meta_strategy
        )
        cfg.meta_strategy = cfg.pi_source_meta_strategy
        raw_source_root = str(args.pi_source_root or "").strip()
        raw_source_node = str(args.pi_source_node_executable or "").strip()
        resolved_pi_source_root = resolve_pi_source_root(
            args.pi_source_root, repo_root=root
        )
        node_executable, node_explicit = resolve_pi_source_node_executable(
            args.pi_source_node_executable, repo_root=root
        )
        cfg.pi_source_node_explicit = node_explicit
        cfg.pi_source_node_executable = node_executable
        cloud_pi_source = runtime_environment_name(cfg.harbor_environment_type) == "e2b"
        node_archive = _resolve_pi_source_node_archive(
            args, required=cloud_pi_source, repo_root=root
        )
        if node_archive is not None:
            cfg.pi_source_node_archive = str(node_archive)
        _populate_pi_toolchain_env(
            os.environ,
            repo_root=root,
            include_source=(
                not raw_source_root
                or raw_source_root.replace("\\", "/") == DEFAULT_PI_SOURCE_ROOT
            ),
            include_node=not raw_source_node,
        )

    cfg.eval_workers_cap = backend_cfg.eval_workers_cap
    if model_cfg.eval_workers_cap is not None:
        cfg.eval_workers_cap = min(cfg.eval_workers_cap, model_cfg.eval_workers_cap)
    apply_reduced_timeout_overrides(cfg, args)

    runtime_budget = None
    if runtime_environment_name(cfg.harbor_environment_type) == "e2b":
        from ..runtime_budget import (
            SANDBOX_CLEANUP_BUFFER_SECONDS,
            resolve_runtime_budget,
        )

        budget = resolve_runtime_budget(bench_cfg, root, cfg, split_file=split_path)
        required_runtime = budget.longest_continuous_sandbox.seconds
        if cfg.num_steps > 0:
            required_runtime = max(
                required_runtime,
                cfg.cli_setup_timeout
                + (cfg.meta_run_timeout or 1800)
                + 120
                + SANDBOX_CLEANUP_BUFFER_SECONDS,
            )
        cfg.e2b_sandbox_timeout = required_runtime
        runtime_budget = budget

    validate_agent_runtime(args.agent, cfg)
    setup_meta_agent_endpoint(
        cfg,
        model_cfg.resolve_endpoint(),
        meta_model_cfg.resolve_endpoint(),
    )

    prior_16 = None
    prior_path = os.environ.get("RSIBENCH_PRIOR_16_REPORT")
    if prior_path:
        prior_16 = load_json_object(Path(prior_path), "RSIBENCH_PRIOR_16_REPORT")
    cfg.eval_workers = resolve_eval_workers(
        cfg.eval_workers,
        prior_16,
        cap=cfg.eval_workers_cap,
        threshold=cfg.cpu_threshold,
        staged_admission=host_cpu_gate_enabled(cfg),
    )
    try:
        startup_cpu = sample_cpu_utilization(cfg.cpu_sample_interval)
    except (OSError, RuntimeError) as exc:
        print(f"refusing launch: CPU utilization could not be sampled: {exc}")
        return 75
    if host_cpu_gate_enabled(cfg) and not cpu_launch_allowed(startup_cpu, cfg.cpu_threshold):
        print(
            f"refusing launch: CPU utilization {startup_cpu:.2f}% >= {cfg.cpu_threshold:g}%"
        )
        return 75

    workbench_path = Path(cfg.meta_workbench_dir)
    if not workbench_path.is_absolute():
        candidate = root / workbench_path
        if not candidate.exists() and cfg.meta_workbench_dir == "rsibench/runtime/meta-workbench":
            workbench_path = Path(__file__).resolve().parents[1] / "runtime" / "meta-workbench"
        else:
            workbench_path = candidate

    provider = get_provider(bench_cfg.provider)
    tasks_root = root / bench_cfg.tasks
    tasks_list = provider.tasks(root=str(tasks_root))
    tasks = {t.task_id: t for t in tasks_list}
    train, test = split_tasks(tasks, split_path)
    for name, value in (
        ("train", args.train_size),
        ("test", args.test_size),
    ):
        if value is not None and value < 1:
            raise SystemExit(f"--{name}-size must be a positive integer")
    train_limit = args.train_size or bench_cfg.values.get(
        "train-size", len(train)
    )
    test_limit = args.test_size or bench_cfg.values.get(
        "test-size", len(test)
    )
    available = {"train": len(train), "test": len(test)}
    _validate_formal_cell_protocol(args, cfg, full_train_size=available["train"])
    requested = {"train": int(train_limit), "test": int(test_limit)}
    oversized = {
        name: (requested[name], available[name])
        for name in requested
        if requested[name] > available[name]
    }
    if oversized:
        detail = ", ".join(
            f"{name} requested={want} available={have}"
            for name, (want, have) in oversized.items()
        )
        raise SystemExit(f"configured split size exceeds fixed split: {detail}")
    train = train[: int(train_limit)]
    test = test[: int(test_limit)]
    if (
        readiness_mode == "formal"
        and args.bench == "crafted-swe"
        and (len(train) != 8 or len(test) != 8)
    ):
        raise SystemExit("crafted-swe formal protocol requires exactly 8 train and 8 test tasks")

    explicit_eval_workers = args.eval_workers
    if explicit_eval_workers is not None:
        if explicit_eval_workers < 1:
            raise SystemExit("--eval-workers must be a positive integer")
        cfg.eval_workers = min(explicit_eval_workers, cfg.eval_workers_cap)

    train_ids, test_ids = sorted(train), sorted(test)
    if not train_ids or not test_ids:
        raise SystemExit(f"empty split: train={len(train_ids)} test={len(test_ids)}")

    role_suffix = f"_meta-{args.meta_model}" if args.meta_model else ""
    run_id = args.run_id or (
        f"{args.agent}_{args.model}{role_suffix}_{args.bench}_shuffle{args.shuffle_seed}"
        f"_{datetime.now():%Y%m%d_%H%M%S}"
    )
    run_dir = Path(args.run_dir).resolve() if args.run_dir else root / "runs" / run_id
    phase_resuming = args._phase_resume
    if phase_resuming:
        if not run_dir.is_dir():
            raise SystemExit(f"resumable cell directory is missing: {run_dir}")
        stored_cfg_raw = load_json_object(run_dir / "config.resolved.json", "frozen resume config")
        stored_prov_raw = load_json_object(run_dir / "provenance.json", "frozen resume provenance")
        check_fixed_meta_agent_symmetry(stored_cfg_raw, cfg, stored_provenance=stored_prov_raw)
        _restore_frozen_resume_scientific_config(cfg, run_dir)
    else:
        try:
            create_run_dir(run_dir)
        except FileExistsError as exc:
            raise SystemExit(str(exc)) from exc

    workbench_snapshot = run_dir / "meta-workbench"
    try:
        if phase_resuming:
            if not workbench_snapshot.is_dir():
                raise FileNotFoundError("resumable cell has no meta-workbench snapshot")
            workbench = MetaWorkbench.load(workbench_snapshot)
        else:
            workbench = MetaWorkbench.load(workbench_path).snapshot(workbench_snapshot)
    except (FileNotFoundError, OSError, ValueError) as exc:
        raise SystemExit(f"invalid per-run Meta Workbench snapshot: {exc}") from exc

    cfg.meta_workbench_dir = str(workbench.root)
    cfg.meta_workbench_sha256 = workbench.sha256
    controller = build_cpu_admission_controller(cfg, run_dir / "cpu_samples.jsonl")
    controller.record_sample(startup_cpu)
    cfg._cpu_admission_controller = controller
    cfg._model_admission_controller = build_model_admission_controller(
        cfg, run_dir / "model_admission.jsonl"
    )
    store = ArtifactStore(run_dir)
    training_schedule = generate_training_schedule(
        train_ids,
        train_batch_size=cfg.train_batch_size,
        num_steps=cfg.num_steps,
        train_rollouts_per_task=cfg.train_rollouts_per_task,
        shuffle_seed=cfg.shuffle_seed,
        without_replacement_until_exhausted=cfg.without_replacement_until_exhausted,
    )
    schedule_json = training_schedule.to_json()
    resolved_splits = {"train": train_ids, "test": test_ids}

    def current_provenance(initial_harness: Path) -> dict[str, Any]:
        value = build_run_provenance(
            workbench=workbench.root,
            initial_harness=initial_harness,
            split_file=split_path,
            effective_config=cfg.to_json(),
            runtimes={
                "claude_code": cfg.claude_code_version,
                "codex": cfg.codex_version,
                "harbor_revision": cfg.harbor_revision,
                "pi": cfg.pi_agent_version,
                "toolchain_lock_sha256": os.environ.get(
                    "RSIBENCH_TOOLCHAIN_TOOLCHAIN_LOCK_SHA256", "unmanaged"
                ),
            },
            **_formal_provenance_inputs(root, cfg, train_ids=train_ids, test_ids=test_ids),
        )
        if args.bench == "crafted-swe" and readiness_mode == "formal":
            value["formal_split_policy"] = {"train": 8, "test": 8}
            value["formal_task_agent_timeout_seconds"] = 3600
        value["task_definitions_sha256"] = task_definitions_sha256(tasks_root)
        value["training_schedule"] = {
            "path": "training-schedule.json",
            "sha256": schedule_json["schedule_sha256"],
            "shuffle_seed": cfg.shuffle_seed,
        }
        return value

    rounds: list[RoundRecord]
    resume_checkpoint: Path | None = None
    resume_rollback_usage: dict[str, object] | None = None
    pass1_replay_candidate = None
    pass1_replay_round: int | None = None
    pi_source_commit_plan = None
    pi_source_commit_record: RoundRecord | None = None

    if phase_resuming:
        expected_provenance = current_provenance(run_dir / "agent_r0")
        if args._pi_source_pass1_policy_resume:
            rounds, pass1_replay_candidate, pass1_replay_round = (
                prepare_pi_source_pass1_policy_resume(
                    run_dir,
                    cfg=cfg,
                    schedule=schedule_json,
                    splits=resolved_splits,
                    current_provenance=expected_provenance,
                )
            )
        elif args._pi_source_target_validation_resume:
            rounds = prepare_pi_source_target_validation_resume(
                run_dir,
                cfg=cfg,
                schedule=schedule_json,
                splits=resolved_splits,
                current_provenance=expected_provenance,
                allow_infra_patch_resume=args.allow_infra_patch_resume,
            )
        elif args._pi_source_commit_resume:
            try:
                rounds, pi_source_commit_plan, pi_source_commit_record = (
                    prepare_pi_source_commit_resume(
                        run_dir,
                        cfg=cfg,
                        schedule=schedule_json,
                        splits=resolved_splits,
                        current_provenance=expected_provenance,
                        allow_infra_patch_resume=args.allow_infra_patch_resume,
                        expected_steps=int(cfg.num_steps),
                    )
                )
            except RoundResumeValidationError as exc:
                raise SystemExit(str(exc)) from exc
        elif args._pi_source_training_resume:
            rounds = prepare_pi_source_training_resume(
                run_dir,
                cfg=cfg,
                schedule=schedule_json,
                splits=resolved_splits,
                current_provenance=expected_provenance,
                allow_infra_patch_resume=args.allow_infra_patch_resume,
            )
        elif args.retry_finalization:
            rounds = validate_finalization_retry(
                run_dir,
                cfg=cfg,
                schedule=schedule_json,
                splits=resolved_splits,
                current_provenance=expected_provenance,
                allow_infra_patch_resume=args.allow_infra_patch_resume,
            )
        else:
            rounds, resume_checkpoint, resume_rollback_usage = (
                validate_cell_phase_resume(
                    run_dir,
                    cfg=cfg,
                    schedule=schedule_json,
                    splits=resolved_splits,
                    current_provenance=expected_provenance,
                    allow_infra_patch_resume=args.allow_infra_patch_resume,
                )
            )
        provenance = load_json_object(run_dir / "provenance.json", "resumable provenance")
        cfg._provenance = provenance
        if args.retry_finalization:
            retry_root = run_dir / "finalization-retries"
            retry_index = 1 + len(list(retry_root.glob("attempt-*.json")))
            retry_record = {
                "schema_version": 1,
                "kind": "infrastructure_only_finalization_retry",
                "attempt": retry_index,
                "eval_workers": cfg.eval_workers,
                "source_result": (
                    "result.json"
                    if (run_dir / "result.json").is_file()
                    else "test-evaluation-artifacts.json"
                ),
                "source_invalid_reason": (
                    load_json_object(
                        run_dir / "result.json", "invalid finalization result"
                    ).get("invalid_reason")
                    if (run_dir / "result.json").is_file()
                    else "interrupted_after_checkpoint_before_result"
                ),
                "stored_code_sha256": provenance.get("code_sha256"),
                "resumed_code_sha256": expected_provenance.get("code_sha256"),
                "operational_config_drift": cfg._resume_operational_config_drift,
            }
            search_audit = run_dir / "audit" / "search-only-finalization-resume.json"
            if not (run_dir / "result.json").is_file() and search_audit.is_file():
                source = load_json_object(search_audit, "search finalization")
                retry_record.update(
                    kind=source["kind"], source_result=source["source_result"], source_invalid_reason=None
                )
            store.write_json(retry_root / f"attempt-{retry_index:02d}.json", retry_record)
            return finalize_cell_run(
                args=args,
                run_dir=run_dir,
                cfg=cfg,
                test_tasks=[tasks[task_id] for task_id in test_ids],
                rounds=rounds,
                provenance=provenance,
                train_ids=train_ids,
                test_ids=test_ids,
                fatal_stop_reason=None,
                replace_existing=True,
                continuation=retry_record,
            )
        accepted_steps = [record.round for record in rounds if record.accepted]
        state = AgentState.resume(
            run_dir, generation=accepted_steps[-1] if accepted_steps else 0
        )
        ledger = Ledger.resume(
            cfg.condition,
            rounds,
            run_dir / "meta_workspace" / "ledger.jsonl",
            audit_path=run_dir / "audit" / "ledger.full.jsonl",
        )
        usage_meter = UsageMeter.resume(
            cfg.budget_tokens,
            tokens_spent=sum(record.tokens_spent for record in rounds),
            usd_spent=sum(record.usd_spent for record in rounds),
            calls=sum(len(record.meta_attempts) for record in rounds),
        )
    else:
        rounds = []
        schedule_path = training_schedule.write(run_dir / "training-schedule.json")
        provenance = current_provenance(harness_dir)
        if provenance["meta_workbench_sha256"] != cfg.meta_workbench_sha256:
            raise SystemExit("provenance workbench hash disagrees with frozen workbench")
        check_fixed_meta_agent_symmetry(None, cfg, current_provenance=provenance)
        cfg._provenance = provenance
        provenance["training_schedule"]["path"] = schedule_path.name
        store.write_json(run_dir / "provenance.json", provenance)
        store.write_json(run_dir / "config.resolved.json", cfg.to_json())
        transport_provenance = codex_transport_provenance(args, cfg)
        if transport_provenance is not None:
            store.write_json(run_dir / "transport.provenance.json", transport_provenance)
        if runtime_budget is not None:
            store.write_json(run_dir / "runtime-budget.resolved.json", asdict(runtime_budget))
        store.write_json(run_dir / "splits.resolved.json", resolved_splits)
        store.write_json(
            run_dir / "split.source.json",
            json.loads(split_path.read_text(encoding="utf-8")),
        )
        state = AgentState(run_dir, harness_dir)
        ledger = Ledger(
            cfg.condition,
            run_dir / "meta_workspace" / "ledger.jsonl",
            audit_path=run_dir / "audit" / "ledger.full.jsonl",
        )
        usage_meter = UsageMeter(cfg.budget_tokens)

    pi_source_context = None
    if pi_evolution_mode == "source":
        from ..pi_source.formal import (
            create_formal_pi_source_context,
            qualify_formal_pi_source_meta_agent,
            resume_formal_pi_source_context,
        )

        try:
            context_factory = (
                resume_formal_pi_source_context
                if _pi_source_history_resume(args)
                else create_formal_pi_source_context
            )
            pi_source_context = context_factory(
                repo_root=root,
                run_dir=run_dir,
                source_root=resolved_pi_source_root or args.pi_source_root,
                harness_dir=state.current_dir,
                cfg=cfg,
                meta_harness_dir=(
                    run_dir / "agent_r0"
                    if args.fixed_meta_agent
                    else state.current_dir
                ),
            )
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(
                f"Pi source-evolution initialization failed: {exc}"
            ) from exc
        cfg.pi_source_commit = pi_source_context.controller.accepted_commit()
        cfg.pi_source_generation = pi_source_context.controller.generation()
        cfg.pi_source_runtime_package = True
        frozen_harnesses = [state.current_dir]
        if not _pi_source_history_resume(args):
            frozen_harnesses.append(run_dir / "agent_r0")
        for frozen in frozen_harnesses:
            bind_pi_source_runtime(
                frozen,
                generation=pi_source_context.controller.generation(),
                source_commit=pi_source_context.controller.accepted_commit(),
                package_root=pi_source_context.baseline_package_root,
                node_executable=cfg.pi_source_node_executable,
            )
        if not _pi_source_history_resume(args):
            provenance["pi_source_evolution"] = {
                "schema_version": 1,
                "mode": "source",
                "edit_surface": cfg.pi_source_edit_surface,
                "edit_surface_spec": cfg.edit_surface,
                "meta_strategy": cfg.pi_source_meta_strategy,
                "meta_agent": "pi",
                "recursive_self_improvement": True,
                "meta_runtime_follows_accepted_generation": not args.fixed_meta_agent,
                "fixed_meta_agent": args.fixed_meta_agent,
                "meta_harness_dir": (
                    str((run_dir / "agent_r0").resolve())
                    if args.fixed_meta_agent
                    else str(state.current_dir.resolve())
                ),
                "upstream_commit": pi_source_context.controller.accepted_commit(),
                "local_source_root": str(pi_source_context.source_root),
                "controller_root": "pi-source-evolution/controller",
                "fail_closed_runtime": True,
            }
            check_fixed_meta_agent_symmetry(
                cfg.to_json(), cfg, current_provenance=provenance
            )
            cfg._provenance = provenance
            store.write_json(run_dir / "provenance.json", provenance)
        smoke_root = run_dir / "pi-source-evolution" / "meta-agent-smoke-gate.json"
        if _pi_source_history_resume(args):
            smoke = load_json_object(smoke_root, "Pi source Meta-agent smoke gate")
            if smoke.get("qualified") is not True:
                raise SystemExit("Pi source training resume requires a passed smoke gate")
        else:
            try:
                smoke_result = qualify_formal_pi_source_meta_agent(
                    pi_source_context,
                    max_repair_attempts=args.pi_source_max_repair_attempts,
                    wall_clock_seconds=int(cfg.meta_run_timeout or 1800),
                )
            except Exception as exc:
                tokens = int(getattr(exc, "tokens", 0) or 0)
                cost_usd = float(getattr(exc, "cost_usd", 0.0) or 0.0)
                usage_meter.charge(tokens=tokens, cost_usd=cost_usd)
                store.write_json(
                    smoke_root,
                    {
                        "schema_version": 1,
                        "status": "failed",
                        "qualified": False,
                        "reason": f"{type(exc).__name__}: {exc}",
                        "training_started": False,
                        "accepted_commit": pi_source_context.controller.accepted_commit(),
                        "accepted_generation": pi_source_context.controller.generation(),
                        "meta_agent_tokens": tokens,
                        "meta_agent_usd": cost_usd,
                    },
                )
                print(
                    f"Pi source Meta-agent smoke gate failed before training: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                return 1
            usage_meter.charge(
                tokens=pi_source_context.meta_runner.meta_tokens_spent,
                cost_usd=pi_source_context.meta_runner.meta_usd_spent,
            )
            store.write_json(
                smoke_root,
                {
                    "schema_version": 1,
                    "status": "passed",
                    "qualified": True,
                    "reason": smoke_result.reason,
                    "training_started": False,
                    "source_commit": smoke_result.source_commit,
                    "runtime_package_root": str(smoke_result.runtime_package_root),
                    "accepted_commit_unchanged": pi_source_context.controller.accepted_commit(),
                    "accepted_generation_unchanged": pi_source_context.controller.generation(),
                    "meta_agent_tokens": pi_source_context.meta_runner.meta_tokens_spent,
                    "meta_agent_usd": pi_source_context.meta_runner.meta_usd_spent,
                },
            )

    print(rule())
    print(f" RSIBench run  |  agent={args.agent}  model={args.model}  bench={args.bench}")
    print(rule(), flush=True)

    test_tasks = [tasks[i] for i in test_ids]
    fatal_stop_reason: str | None = None
    resume_step = len(rounds) + 1 if resume_checkpoint is not None else None
    for t in range(len(rounds) + 1, cfg.num_steps + 1):
        if pi_source_context is None:
            rec = run_round(
                t,
                state,
                tasks,
                training_schedule.batch_for_step(t),
                usage_meter,
                ledger,
                cfg,
                test_ids=test_ids,
                schedule_sha256=schedule_json["schedule_sha256"],
                resume_training_checkpoint=(
                    resume_checkpoint if t == resume_step else None
                ),
                resume_rollback_usage=(
                    resume_rollback_usage if t == resume_step else None
                ),
            )
        elif (
            pi_source_commit_plan is not None
            and pi_source_commit_record is not None
            and t == int(pi_source_commit_plan.round_no)
        ):
            from ..pi_source.round import complete_accepted_pi_source_round

            rec = complete_accepted_pi_source_round(
                pi_source_commit_plan,
                state,
                usage_meter,
                ledger,
                cfg,
                controller=pi_source_context.controller,
                record=pi_source_commit_record,
            )
        else:
            from ..pi_source.round import run_pi_source_round

            rec = run_pi_source_round(
                t,
                state,
                tasks,
                training_schedule.batch_for_step(t),
                usage_meter,
                ledger,
                cfg,
                controller=pi_source_context.controller,
                meta_runner=pi_source_context.meta_runner,
                test_tasks=test_tasks,
                self_test_task=tasks[train_ids[0]],
                max_repair_attempts=args.pi_source_max_repair_attempts,
                replay_candidate=(
                    pass1_replay_candidate if t == pass1_replay_round else None
                ),
                schedule_sha256=schedule_json["schedule_sha256"],
            )
        rounds.append(rec)
        tag = (
            "INFRA-CONTAMINATED"
            if rec.meta_infra_contaminated
            else "ACCEPTED"
            if rec.accepted
            else "rejected"
        )
        print(
            f"-- step {rec.round}: {tag}  d_t={fmt_metric(rec.d_t)}  "
            f"rule={rec.acceptance_rule or '-'}  tokens={rec.tokens_spent:,}",
            flush=True,
        )
        if rec.fatal_infrastructure_error is not None:
            fatal_stop_reason = rec.fatal_infrastructure_error
            print(f"   !! FAIL-FAST: {fatal_stop_reason}", flush=True)
            break

    if pi_source_context is not None and rounds and all(
        (record.meta_selection or {}).get("status")
        in {"meta_runtime_failed", "meta_submission_failed"}
        for record in rounds
    ):
        fatal_stop_reason = (
            "all Pi source Meta-agent rounds exhausted without a valid protocol "
            "candidate; accepted source and cached training evidence are unchanged"
        )

    if args.stop_after_search or fatal_stop_reason is not None:
        return _write_search_only_result(
            args=args,
            run_dir=run_dir,
            cfg=cfg,
            rounds=rounds,
            train_ids=train_ids,
            test_ids=test_ids,
            fatal_stop_reason=fatal_stop_reason,
        )

    return finalize_cell_run(
        args=args,
        run_dir=run_dir,
        cfg=cfg,
        test_tasks=test_tasks,
        rounds=rounds,
        provenance=provenance,
        train_ids=train_ids,
        test_ids=test_ids,
        fatal_stop_reason=fatal_stop_reason,
    )


def _suite_invocation(
    args: argparse.Namespace,
    *,
    backend_name: str,
    select: str,
    readiness_mode: str,
    pi_source_root: str | Path | None = None,
    pi_source_node_executable: str | None = None,
) -> dict[str, Any]:
    effective_pi_source_root = (
        args.pi_source_root if pi_source_root is None else pi_source_root
    )
    effective_pi_source_node = (
        args.pi_source_node_executable
        if pi_source_node_executable is None
        else pi_source_node_executable
    )
    return {
        "bench": args.bench,
        "model": args.model,
        "meta_model": args.meta_model,
        "agent": args.agent,
        "backend": backend_name,
        "select": select,
        "condition": args.condition,
        "num_steps": args.num_steps,
        "formal_evolution_steps": args.formal_evolution_steps,
        "stop_after_search": args.stop_after_search,
        "train_batch_size": args.train_batch_size,
        "train_size": args.train_size,
        "test_size": args.test_size,
        "split_file": args.split_file,
        "test_rollouts_per_task": args.test_rollouts_per_task,
        "train_rollouts_per_task": args.train_rollouts_per_task,
        "proposals_per_step": args.proposals_per_step,
        "without_replacement_until_exhausted": args.without_replacement_until_exhausted,
        "readiness": readiness_mode,
        "load_harness": args.load_harness,
        "task_timeout": args.task_timeout,
        "verifier_timeout": args.verifier_timeout,
        "meta_timeout": args.meta_timeout,
        "memory_mb": args.memory_mb,
        "module_ablation": args.module_ablation,
        "test_state_policy": args.test_state_policy,
        "eval_workers": args.eval_workers,
        "pi_evolution_mode": args.pi_evolution_mode,
        "pi_source_root": (
            str(effective_pi_source_root)
            if effective_pi_source_root is not None
            else None
        ),
        "pi_source_node_executable": (
            str(effective_pi_source_node)
            if effective_pi_source_node is not None
            else None
        ),
        "pi_source_max_repair_attempts": args.pi_source_max_repair_attempts,
        "pi_source_edit_surface": pi_source_surface_key(
            args.edit_surface
        ),
        "edit_surface": args.edit_surface or "full",
        "pi_source_meta_strategy": args.pi_source_meta_strategy,
        "meta_strategy": args.meta_strategy,
        "causal_components": args.causal_components or "",
        "fixed_meta_agent": args.fixed_meta_agent,
        "shuffle_seed": args.shuffle_seed,
    }


def _check_existing_suite_compatibility(
    suite_dir: Path,
    args: argparse.Namespace,
    *,
    backend_name: str,
    select: str,
    readiness_mode: str,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    if not suite_dir.exists():
        return {}
    current_fixed = args.fixed_meta_agent
    suite_path = suite_dir / "suite.json"
    if not suite_path.is_file():
        preflight = suite_dir / "preflight.json"
        if preflight.is_file() and list(suite_dir.iterdir()) == [preflight]:
            return {}
        cfg_path = suite_dir / "config.resolved.json"
        prov_path = suite_dir / "provenance.json"
        if cfg_path.is_file() or prov_path.is_file():
            stored_cfg = (
                load_json_object(cfg_path, "existing run config")
                if cfg_path.is_file()
                else None
            )
            stored_prov = (
                load_json_object(prov_path, "existing run provenance")
                if prov_path.is_file()
                else None
            )
            check_fixed_meta_agent_symmetry(
                stored_cfg,
                {"fixed_meta_agent": current_fixed},
                stored_provenance=stored_prov,
            )
        raise SystemExit(f"existing run directory has no suite.json: {suite_dir}")

    prior = load_json_object(suite_path, "existing suite manifest")
    run_id = suite_dir.name
    prior_backend = prior.get("backend")
    if prior_backend and prior_backend != backend_name:
        raise SystemExit(
            f"suite {run_id!r} already uses backend {prior_backend!r}; "
            f"refusing to mix {backend_name!r} into the same suite"
        )
    prior_select = prior.get("select", "train")
    if prior_select != select:
        raise SystemExit(
            f"suite {run_id!r} already uses --select {prior_select}; "
            f"refusing to mix --select {select} into the same suite"
        )
    prior_invocation = prior.get("invocation") or {}
    check_fixed_meta_agent_symmetry(
        prior_invocation,
        {"fixed_meta_agent": current_fixed},
    )
    invocation = _suite_invocation(
        args, backend_name=backend_name, select=select, readiness_mode=readiness_mode
    )
    for field, current in invocation.items():
        # Worker count is operational. Pi paths are resolved after the dry run.
        if field in {"eval_workers", "pi_source_root", "pi_source_node_executable"}:
            continue
        if field == "stop_after_search" and args.retry_finalization:
            continue
        if field not in prior_invocation:
            continue
        previous = prior_invocation[field]
        if field == "num_steps" and previous is None and readiness_mode == "formal":
            previous = prior_invocation.get("formal_evolution_steps", 5)
        if previous != current:
            raise SystemExit(f"suite {run_id!r} has different {field}, use a new --run-id")
    cells_root = suite_dir / "cells"
    if cells_root.is_dir():
        for cfg_file in sorted(cells_root.glob("*/*/*/attempts/*/config.resolved.json")):
            prov_file = cfg_file.with_name("provenance.json")
            check_fixed_meta_agent_symmetry(
                load_json_object(cfg_file, "cell resolved config"),
                {"fixed_meta_agent": current_fixed},
                stored_provenance=(
                    load_json_object(prov_file, "cell provenance")
                    if prov_file.is_file()
                    else None
                ),
            )
    return {
        (row["bench"], row["model"], row["agent"]): row
        for row in prior.get("cells", [])
    }


def _print_dry_run_plan(
    *,
    root: Path,
    cells: list[Any],
    backend_by_bench: dict[str, Any],
    run_id: str | None,
    operation: str,
) -> int:
    existing: dict[tuple[Any, Any, Any], dict[str, Any]] = {}
    if run_id:
        suite_path = root / "runs" / run_id / "suite.json"
        if suite_path.is_file():
            suite = json.loads(suite_path.read_text(encoding="utf-8"))
            existing = {
                (row.get("bench"), row.get("model"), row.get("agent")): row
                for row in suite.get("cells") or []
            }
    print(f"DRY RUN {operation}: no API or E2B calls will be made.")
    for cell in cells:
        row = existing.get((cell.bench, cell.model, cell.agent), {})
        result = root / "runs" / str(run_id) / str(row.get("result", ""))
        completed = row.get("status") == "completed" and result.is_file()
        action = (
            "static-check + backend-qualification"
            if operation == "preflight"
            else "skip-completed"
            if completed
            else "run"
        )
        print(
            f"  {cell.bench}/{cell.model}/{cell.agent} "
            f"backend={backend_by_bench[cell.bench].name} action={action}"
        )
    print(f"Planned cells: {len(cells)}")
    return 0


def cmd_run_formal(args: argparse.Namespace) -> int:
    from ..artifacts import create_run_dir
    from ..catalog import ConfigCatalog
    from ..causal_components import CausalComponentsError, parse_causal_components
    from ..integrations.codex_transport import codex_uses_local_account
    from ..pi_source.commit_resume import CommitResumeError, commit_replay_plan
    from ..pi_source.pass1_resume import Pass1PolicyResumeError, pass1_policy_replay_plan
    from ..pi_source.target_resume import (
        TargetValidationResumeError,
        target_validation_replay_boundary,
    )
    from ..preflight.bench_readiness import selected_bench_readiness_issues
    from ..preflight.e2b_preflight import preflight_e2b_api_key
    from ..preflight.model_preflight import PreflightResult, preflight_models, should_continue
    from ..results import collect_suite, failure_reason, write_summaries
    from ..round_resume import (
        RoundResumeValidationError,
        discover_pending_pi_source_training_cell_journals,
        discover_pending_training_cell_journal,
        discover_pending_training_checkpoint,
        is_resumable_meta_infrastructure_decision,
    )
    from ..suite import expand_cells, parse_limit, run_scheduled
    from .resume import (
        pi_source_finalization_interrupted,
        pi_source_interrupted_meta_resume_round,
        pi_source_training_resume_eligible,
    )

    ensure_parser_defaults(args, add_formal_run_arguments)
    if not hasattr(args, "repo_root"):
        args.repo_root = "."

    readiness_mode = args.readiness or "formal"
    if readiness_mode == "formal" and any(
        value is not None
        for value in (args.task_timeout, args.verifier_timeout, args.meta_timeout, args.memory_mb)
    ):
        raise SystemExit(
            "formal runs inherit official task, verifier, meta-agent, and resource "
            "limits; reduced overrides are available only with --readiness smoke"
        )
    if args.condition == "no_update":
        if args.num_steps not in (None, 0):
            raise SystemExit("no_update requires --num-steps 0")
        args.num_steps = 0
    elif readiness_mode == "formal" and args.num_steps is None:
        args.num_steps = args.formal_evolution_steps
    if args._cell and not args.dry_run:
        return _run_cell(args)

    root = Path(args.repo_root).resolve()
    catalog = ConfigCatalog.load(catalog_root(root))
    meta_model_name = args.meta_model
    if meta_model_name and meta_model_name not in catalog.models:
        raise SystemExit(f"unknown Meta-agent model {meta_model_name!r}")
    if meta_model_name and args.pi_evolution_mode != "source":
        raise SystemExit("--meta-model currently requires --pi-evolution-mode source")
    try:
        parse_causal_components(args.causal_components or None)
    except CausalComponentsError as exc:
        raise SystemExit(f"invalid --causal-components: {exc}") from exc

    select = args.select
    try:
        cells = expand_cells(
            catalog,
            bench=args.bench,
            model=args.model,
            agent=args.agent,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    for agent_name in sorted({cell.agent for cell in cells}):
        resolve_edit_surface(args, agent_name)

    selected_benches = {cell.bench for cell in cells}
    if args.split_file is not None:
        if len(selected_benches) != 1:
            raise SystemExit("--split-file requires exactly one selected benchmark")
        resolve_run_split_path(
            root,
            catalog.benches[next(iter(selected_benches))],
            args,
            readiness_mode=readiness_mode,
        )

    backend_name, backend_by_bench = resolve_suite_backends(
        catalog, args.backend, selected_benches
    )

    if args.run_id:
        candidate_suite_dir = root / "runs" / str(args.run_id)
        if candidate_suite_dir.exists():
            _check_existing_suite_compatibility(
                candidate_suite_dir,
                args,
                backend_name=backend_name,
                select=select,
                readiness_mode=readiness_mode,
            )
            for cell in cells:
                cell_dir = candidate_suite_dir / "cells" / cell.bench / cell.model / cell.agent
                saved = cell_dir / "config.resolved.json"
                if not saved.is_file():
                    continue
                config = load_json_object(saved, "resolved cell config")
                for field, profile in (
                    ("task_model_id", cell.model),
                    ("meta_model_id", meta_model_name or cell.model),
                ):
                    if config.get(field) and config[field] != catalog.models[profile].resolve_endpoint().model_id:
                        raise SystemExit(f"resolved {field} changed, use a new --run-id")

    if args.dry_run:
        if args.pi_evolution_mode == "source":
            from ..pi_source.formal import resolve_pi_source_root

            if any(cell.agent != "pi" for cell in cells):
                raise SystemExit(
                    "--pi-evolution-mode source requires every selected cell to use Pi"
                )
            source = resolve_pi_source_root(args.pi_source_root, repo_root=root)
            if not (source / ".git").is_dir():
                raise SystemExit(
                    f"Pi source baseline is missing: {source} "
                    "(run 'rsibench toolchain install --agent pi' or pass --pi-source-root)"
                )
        operation = (
            "preflight"
            if args.preflight_only
            else args.dry_run_label or "run"
        )
        return _print_dry_run_plan(
            root=root,
            cells=cells,
            backend_by_bench=backend_by_bench,
            run_id=args.run_id,
            operation=operation,
        )

    effective_pi_source_root = args.pi_source_root
    effective_pi_source_node = args.pi_source_node_executable
    raw_pi_source_root = str(args.pi_source_root or "").strip()
    raw_pi_source_node = str(args.pi_source_node_executable or "").strip()
    pi_source_node_archive: Path | None = None
    if args.pi_evolution_mode == "source" and any(cell.agent == "pi" for cell in cells):
        from ..pi_source.formal import (
            resolve_pi_source_node_executable,
            resolve_pi_source_root,
        )

        effective_pi_source_root = str(
            resolve_pi_source_root(args.pi_source_root, repo_root=root)
        )
        resolved_node, resolved_node_explicit = resolve_pi_source_node_executable(
            args.pi_source_node_executable, repo_root=root
        )
        if resolved_node_explicit:
            effective_pi_source_node = resolved_node
        if any(
            runtime_environment_name(backend_by_bench[cell.bench]) == "e2b"
            for cell in cells
            if cell.agent == "pi"
        ):
            pi_source_node_archive = _resolve_pi_source_node_archive(
                args, required=True, repo_root=root
            )

    selected_models = sorted(
        {cell.model for cell in cells} | ({meta_model_name} if meta_model_name else set())
    )
    agents_by_model: dict[str, set[str]] = {}
    for cell in cells:
        agents_by_model.setdefault(cell.model, set()).add(cell.agent)
    if meta_model_name:
        for cell in cells:
            agents_by_model.setdefault(meta_model_name, set()).add(cell.agent)

    local_codex_models = {
        name
        for name, agents in agents_by_model.items()
        if agents == {"codex"} and codex_uses_local_account()
    }
    if codex_uses_local_account() and local_codex_models != set(selected_models):
        raise SystemExit(
            "RSIBENCH_CODEX_AUTH_MODE=chatgpt is valid only when every task and Meta-agent uses Codex"
        )

    claude_code_models = {
        name for name, agents in agents_by_model.items() if agents == {"claude-code"}
    }
    configured_models = [
        catalog.models[name] for name in selected_models if name not in local_codex_models
    ]
    checks = {name: PreflightResult(name, True, "") for name in local_codex_models}
    if configured_models:
        checks.update(
            preflight_models(
                configured_models,
                claude_code_models=claude_code_models if claude_code_models else (),
            )
        )
    failed = {name: result for name, result in checks.items() if not result.ok}
    if failed:
        print("Model preflight failures:")
        for name, result in sorted(failed.items()):
            print(f"  {name}: {result.error}")
    if meta_model_name and meta_model_name in failed:
        print("Meta-agent model preflight failed; no experiment cells were started.")
        return 2

    backend_issues: list[str] = []
    if any(
        runtime_environment_name(backend_by_bench[name]) == "e2b"
        for name in selected_benches
    ):
        e2b_key = preflight_e2b_api_key()
        if not e2b_key.ok:
            backend_issues.append(e2b_key.error)

    if backend_issues:
        print("Backend preflight failures:")
        for issue in backend_issues:
            print(f"  {backend_name}: {issue}")

    readiness = selected_bench_readiness_issues(
        root,
        [catalog.benches[name] for name in sorted(selected_benches)],
        readiness=readiness_mode,
    )
    if readiness:
        print("Benchmark readiness failures:")
        for name, issues in sorted(readiness.items()):
            for issue in issues:
                print(f"  {name}: {issue}")

    if readiness or backend_issues:
        print("All preflight failures were reported; no experiment cells were started.")
        return 2

    if args.preflight_only:
        if failed:
            print("Preflight failed; no experiment cells were started.")
            return 2
        print(
            f"Preflight passed for {len(cells)} cell(s) across "
            f"{len(selected_benches)} benchmark(s); no experiment cells were started."
        )
        return 0

    if failed and not should_continue(has_failures=True, assume_yes=bool(args.yes)):
        print("No experiment cells were started.")
        return 2

    run_id = args.run_id or f"suite_{datetime.now():%Y%m%d_%H%M%S}"
    suite_dir = root / "runs" / run_id
    existing_rows = _check_existing_suite_compatibility(
        suite_dir,
        args,
        backend_name=backend_name,
        select=select,
        readiness_mode=readiness_mode,
    )
    if not suite_dir.exists():
        create_run_dir(suite_dir)

    initial = [
        existing_rows.get(
            (cell.bench, cell.model, cell.agent),
            {
                "bench": cell.bench,
                "model": cell.model,
                "agent": cell.agent,
                "backend": backend_by_bench[cell.bench].name,
                "select": select,
                "status": "pending",
                "reason": "",
                "result": f"cells/{cell.bench}/{cell.model}/{cell.agent}/result.json",
            },
        ).copy()
        for cell in cells
    ]
    for row in initial:
        row["backend"] = backend_by_bench[row["bench"]].name
        row["select"] = select
        if (suite_dir / row["result"]).is_file() and not row.get("returncode"):
            if row.get("status") == "completed":
                continue
            if row.get("status") == "search_complete" and not args.retry_finalization:
                continue
        if row["model"] in failed:
            row.update(status="skipped_preflight", reason=failed[row["model"]].error)
        else:
            row.update(status="pending", reason="")

    invocation = _suite_invocation(
        args,
        backend_name=backend_name,
        select=select,
        readiness_mode=readiness_mode,
        pi_source_root=effective_pi_source_root,
        pi_source_node_executable=effective_pi_source_node,
    )
    suite_value = {
        "run_id": run_id,
        "backend": backend_name,
        "select": select,
        "invocation": invocation,
        "cells": initial,
    }
    (suite_dir / "suite.json").write_text(
        json.dumps(suite_value, indent=2) + "\n", encoding="utf-8"
    )

    expected_steps = int(
        args.num_steps
        if args.num_steps is not None
        else args.formal_evolution_steps
    )
    target_validation_retry_cells: set[tuple[str, str, str]] = set()
    if args.retry_target_validation_infrastructure:
        for row in initial:
            key = (str(row["bench"]), str(row["model"]), str(row["agent"]))
            attempts = suite_dir / "cells" / key[0] / key[1] / key[2] / "attempts"
            numbers = sorted(
                int(path.name)
                for path in attempts.glob("*")
                if path.is_dir() and path.name.isdigit()
            )
            if not numbers:
                continue
            try:
                target_validation_replay_boundary(
                    attempts / str(numbers[-1]), expected_steps=expected_steps
                )
            except TargetValidationResumeError:
                continue
            target_validation_retry_cells.add(key)

    pass1_policy_retry_cells: set[tuple[str, str, str]] = set()
    if args.retry_pass1_policy:
        for row in initial:
            key = (str(row["bench"]), str(row["model"]), str(row["agent"]))
            attempts = suite_dir / "cells" / key[0] / key[1] / key[2] / "attempts"
            numbers = sorted(
                int(path.name)
                for path in attempts.glob("*")
                if path.is_dir() and path.name.isdigit()
            )
            if not numbers:
                continue
            try:
                pass1_policy_replay_plan(
                    attempts / str(numbers[-1]), expected_steps=expected_steps
                )
            except Pass1PolicyResumeError:
                continue
            pass1_policy_retry_cells.add(key)

    done = {
        (row["bench"], row["model"], row["agent"])
        for row in initial
        if row["status"] in {"completed", "search_complete"}
        and (suite_dir / row["result"]).is_file()
        and (row["bench"], row["model"], row["agent"]) not in target_validation_retry_cells
        and (row["bench"], row["model"], row["agent"]) not in pass1_policy_retry_cells
    }
    runnable = [
        cell
        for cell in cells
        if cell.model not in failed and (cell.bench, cell.model, cell.agent) not in done
    ]

    def copy_attempt_artifacts(attempt_dir: Path, cell_dir: Path) -> None:
        for artifact in (
            "result.json",
            "result.search.json",
            "config.resolved.json",
            "runtime-budget.resolved.json",
            "provenance.json",
            "transport.provenance.json",
            "splits.resolved.json",
            "training-schedule.json",
            "case-study-audit.json",
            "final-pi-mechanism-probe.json",
            "best_harness.json",
            "test-evaluation-artifacts.json",
        ):
            source = attempt_dir / artifact
            if source.is_file():
                shutil.copy2(source, cell_dir / artifact)
        for name in ("agent_r0", "best_harness"):
            source_harness = attempt_dir / name
            if source_harness.is_dir():
                dest_harness = cell_dir / name
                if dest_harness.exists():
                    shutil.rmtree(dest_harness)
                shutil.copytree(source_harness, dest_harness)
        for ablation_name in (
            "module-ablation",
            "shared-module-ablation",
            "pi-source-module-ablation",
        ):
            source_ablation = attempt_dir / ablation_name
            if source_ablation.is_dir():
                dest_ablation = cell_dir / ablation_name
                if dest_ablation.exists():
                    shutil.rmtree(dest_ablation)
                shutil.copytree(source_ablation, dest_ablation)

    def launch(cell: Any) -> dict[str, Any]:
        from ..infra_retry import is_429_resume_eligible

        cell_backend = backend_by_bench[cell.bench].name
        cell_dir = suite_dir / "cells" / cell.bench / cell.model / cell.agent
        attempts_dir = cell_dir / "attempts"
        attempts_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = cell_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        retained_numbers = {
            int(path.name)
            for path in attempts_dir.iterdir()
            if path.is_dir() and path.name.isdigit()
        }
        attempt_numbers = set(retained_numbers)
        for path in logs_dir.glob("attempt-*.log"):
            suffix = path.stem.removeprefix("attempt-")
            if suffix.isdigit():
                attempt_numbers.add(int(suffix))

        phase_resume = False
        finalization_retry = False
        pi_source_training_resume = False
        pi_source_commit_resume = False
        pi_source_target_validation_resume = False
        pi_source_pass1_policy_resume = False
        attempt = max(attempt_numbers, default=0) + 1
        attempt_dir = attempts_dir / str(attempt)
        latest_attempt = max(retained_numbers, default=0)
        latest_dir = attempts_dir / str(latest_attempt)
        pending_checkpoint = None
        pending_cell_journal = None

        if latest_attempt and latest_dir.is_dir():
            try:
                pending_checkpoint = discover_pending_training_checkpoint(latest_dir)
            except RoundResumeValidationError:
                pending_checkpoint = next(
                    iter(latest_dir.glob("checkpoints/step_*/training-complete.json")),
                    None,
                )
            try:
                pending_cell_journal = discover_pending_training_cell_journal(latest_dir)
            except RoundResumeValidationError:
                pending_cell_journal = next(
                    iter(latest_dir.glob("training-cells/step_*/manifest.json")),
                    None,
                )

        if (
            latest_attempt
            and args.retry_training_infrastructure
            and pi_source_interrupted_meta_resume_round(latest_dir) is not None
        ):
            phase_resume = True
            pi_source_training_resume = True
            attempt = latest_attempt
            attempt_dir = latest_dir
        if (
            latest_attempt
            and args.retry_training_infrastructure
            and not phase_resume
        ):
            try:
                commit_replay_plan(latest_dir, expected_steps=expected_steps)
            except CommitResumeError:
                pass
            else:
                phase_resume = True
                pi_source_commit_resume = True
                pi_source_training_resume = True
                attempt = latest_attempt
                attempt_dir = latest_dir
        if (
            latest_attempt
            and args.retry_training_infrastructure
            and not phase_resume
            and not (latest_dir / "result.json").is_file()
            and not (latest_dir / "result.search.json").is_file()
        ):
            try:
                if discover_pending_pi_source_training_cell_journals(latest_dir):
                    phase_resume = True
                    pi_source_training_resume = True
                    attempt = latest_attempt
                    attempt_dir = latest_dir
            except RoundResumeValidationError:
                pass

        if (
            latest_attempt
            and (latest_dir / "result.search.json").is_file()
            and args.retry_training_infrastructure
        ):
            search_result = load_json_object(
                latest_dir / "result.search.json", "Pi source training failure result"
            )
            source_decisions = sorted(
                (latest_dir / "pi-source-evolution" / "rounds").glob(
                    "round-*/decision.json"
                )
            )
            latest_decision = (
                load_json_object(source_decisions[-1], "latest Pi source decision")
                if source_decisions
                else {}
            )
            meta_infra_resumable = bool(
                source_decisions
                and is_resumable_meta_infrastructure_decision(source_decisions[-1])
            )
            if search_result.get("invalid") and (
                (
                    latest_decision.get("decision_reason") == "training_infrastructure_error"
                    and pi_source_training_resume_eligible(
                        latest_dir,
                        search_result=search_result,
                        latest_decision=latest_decision,
                    )
                )
                or meta_infra_resumable
            ):
                phase_resume = True
                pi_source_training_resume = True
                attempt = latest_attempt
                attempt_dir = latest_dir

        if (
            latest_attempt
            and (latest_dir / "result.json").is_file()
            and args.retry_target_validation_infrastructure
        ):
            try:
                target_validation_replay_boundary(latest_dir, expected_steps=expected_steps)
            except TargetValidationResumeError as exc:
                return {
                    "bench": cell.bench,
                    "model": cell.model,
                    "agent": cell.agent,
                    "backend": cell_backend,
                    "select": select,
                    "status": "failed",
                    "returncode": 1,
                    "reason": str(exc),
                    "result": f"cells/{cell.bench}/{cell.model}/{cell.agent}/result.json",
                }
            phase_resume = True
            pi_source_target_validation_resume = True
            attempt = latest_attempt
            attempt_dir = latest_dir

        if latest_attempt and args.retry_pass1_policy:
            try:
                pass1_policy_replay_plan(latest_dir, expected_steps=expected_steps)
            except Pass1PolicyResumeError as exc:
                return {
                    "bench": cell.bench,
                    "model": cell.model,
                    "agent": cell.agent,
                    "backend": cell_backend,
                    "select": select,
                    "status": "failed",
                    "returncode": 1,
                    "reason": str(exc),
                    "result": f"cells/{cell.bench}/{cell.model}/{cell.agent}/result.json",
                }
            phase_resume = True
            pi_source_pass1_policy_resume = True
            attempt = latest_attempt
            attempt_dir = latest_dir

        if (
            latest_attempt
            and (latest_dir / "result.search.json").is_file()
            and not (latest_dir / "result.json").is_file()
            and args.retry_finalization
        ):
            search_result = load_json_object(
                latest_dir / "result.search.json", "completed search-only result"
            )
            if (
                search_result.get("status") == "search_complete"
                and not search_result.get("invalid")
                and search_result.get("test_state_curve_run") is False
            ):
                phase_resume = True
                finalization_retry = True
                attempt = latest_attempt
                attempt_dir = latest_dir

        if (
            latest_attempt
            and not phase_resume
            and args.retry_finalization
            and not (latest_dir / "result.json").is_file()
            and not (latest_dir / "result.search.json").is_file()
            and pi_source_finalization_interrupted(
                latest_dir, expected_steps=expected_steps
            )
        ):
            phase_resume = True
            finalization_retry = True
            attempt = latest_attempt
            attempt_dir = latest_dir

        if (
            latest_attempt
            and (latest_dir / "result.json").is_file()
            and pending_checkpoint is None
            and not pi_source_target_validation_resume
            and not pi_source_pass1_policy_resume
        ):
            try:
                promoted_result = load_json_object(
                    latest_dir / "result.json", "completed attempt result"
                )
            except SystemExit as exc:
                return {
                    "bench": cell.bench,
                    "model": cell.model,
                    "agent": cell.agent,
                    "backend": cell_backend,
                    "select": select,
                    "status": "failed",
                    "returncode": 1,
                    "reason": str(exc),
                    "result": f"cells/{cell.bench}/{cell.model}/{cell.agent}/result.json",
                }
            invalid = bool(promoted_result.get("invalid"))
            previous = existing_rows.get((cell.bench, cell.model, cell.agent), {})
            if not invalid and (previous.get("status") == "failed" or previous.get("returncode")):
                return {**previous, "status": "failed"}
            if (
                invalid
                and args.retry_finalization
                and (
                    is_429_resume_eligible(str(promoted_result.get("invalid_reason") or ""))
                    or (
                        promoted_result.get("held_out_finalization_status") == "retry_required"
                        and bool(promoted_result.get("held_out_pending_cells"))
                    )
                )
            ):
                phase_resume = True
                finalization_retry = True
                attempt = latest_attempt
                attempt_dir = latest_dir
            else:
                copy_attempt_artifacts(latest_dir, cell_dir)
                return {
                    "bench": cell.bench,
                    "model": cell.model,
                    "agent": cell.agent,
                    "backend": cell_backend,
                    "select": select,
                    "status": "failed" if invalid else "completed",
                    "returncode": 1 if invalid else 0,
                    "reason": str(promoted_result.get("invalid_reason") or "") if invalid else "",
                    "result": f"cells/{cell.bench}/{cell.model}/{cell.agent}/result.json",
                    "promoted_from_attempt": latest_attempt,
                }

        if latest_attempt and latest_dir.is_dir():
            has_decision = any(
                latest_dir.glob("meta_workspace/archive/step_*/decision.json")
            )
            if (
                pending_checkpoint is not None
                or has_decision
                or pending_cell_journal is not None
            ):
                phase_resume = True
                attempt = latest_attempt
                attempt_dir = latest_dir

        endpoint = catalog.models[cell.model].resolve_endpoint()
        meta_endpoint = (
            catalog.models[meta_model_name].resolve_endpoint()
            if meta_model_name
            else endpoint
        )
        env = suite_cell_environment(endpoint, meta_endpoint=meta_endpoint)
        if args.pi_evolution_mode == "source" and cell.agent == "pi":
            _populate_pi_toolchain_env(
                env,
                repo_root=root,
                include_source=(
                    not raw_pi_source_root
                    or raw_pi_source_root.replace("\\", "/") == DEFAULT_PI_SOURCE_ROOT
                ),
                include_node=not raw_pi_source_node,
            )
        command = [
            sys.executable,
            "-m",
            "rsibench.cli",
            "--repo-root",
            str(root),
            "run",
            "--bench",
            cell.bench,
            "--model",
            cell.model,
            "--agent",
            cell.agent,
            "--_cell",
            "--run-dir",
            str(attempt_dir),
            "--backend",
            cell_backend,
            "--select",
            select,
            "--shuffle-seed",
            str(args.shuffle_seed),
            "--module-ablation",
            str(args.module_ablation),
            "--test-state-policy",
            str(args.test_state_policy),
            "--meta-strategy",
            str(args.meta_strategy or "direct"),
            "--edit-surface",
            str(args.edit_surface or "full"),
            "--pi-evolution-mode",
            str(args.pi_evolution_mode),
        ]
        search_only = args.stop_after_search and not finalization_retry
        if search_only:
            command.append("--stop-after-search")
        if args.causal_components:
            command += ["--causal-components", str(args.causal_components)]
        if readiness_mode == "smoke":
            command += ["--readiness", "smoke"]
        if meta_model_name:
            command += ["--meta-model", meta_model_name]
        if args.pi_evolution_mode == "source":
            command += [
                "--pi-source-root",
                str(effective_pi_source_root),
                "--pi-source-node-executable",
                str(effective_pi_source_node),
                "--pi-source-max-repair-attempts",
                str(args.pi_source_max_repair_attempts),
            ]
            if args.pi_source_meta_strategy:
                command += ["--pi-source-meta-strategy", str(args.pi_source_meta_strategy)]
            if pi_source_node_archive is not None:
                command += ["--_pi-source-node-archive", str(pi_source_node_archive)]
        if args.fixed_meta_agent:
            command.append("--fixed-meta-agent")
        if phase_resume:
            command.append("--_phase-resume")
            if pi_source_training_resume:
                command.append("--_pi-source-training-resume")
            if pi_source_commit_resume:
                command.append("--_pi-source-commit-resume")
            if pi_source_target_validation_resume:
                command.append("--_pi-source-target-validation-resume")
            if pi_source_pass1_policy_resume:
                command.append("--_pi-source-pass1-policy-resume")
            if finalization_retry:
                command.append("--retry-finalization")
            if args.allow_infra_patch_resume:
                command.append("--allow-infra-patch-resume")
        if args.condition is not None:
            command += ["--condition", str(args.condition)]
        if args.num_steps is not None:
            command += ["--num-steps", str(args.num_steps)]
        command += [
            "--formal-evolution-steps",
            str(args.formal_evolution_steps),
        ]
        if args.train_batch_size is not None:
            command += [
                "--train-batch-size",
                str(train_batch_size_for_bench(args, catalog.benches[cell.bench], root)),
            ]
        for flag, value in (("--train-size", args.train_size), ("--test-size", args.test_size)):
            if value is not None:
                command += [flag, str(value)]
        if args.split_file is not None:
            command += ["--split-file", str(args.split_file)]
        if args.test_rollouts_per_task is not None:
            command += ["--test-rollouts-per-task", str(args.test_rollouts_per_task)]
        if args.train_rollouts_per_task is not None:
            command += ["--train-rollouts-per-task", str(args.train_rollouts_per_task)]
        if args.eval_workers is not None:
            command += ["--eval-workers", str(args.eval_workers)]
        if args.proposals_per_step is not None:
            command += ["--proposals-per-step", str(args.proposals_per_step)]
        replacement = args.without_replacement_until_exhausted
        if replacement is not None:
            command.append(
                "--without-replacement-until-exhausted"
                if replacement
                else "--no-without-replacement-until-exhausted"
            )
        for flag, value in (
            ("--task-timeout", args.task_timeout),
            ("--verifier-timeout", args.verifier_timeout),
            ("--meta-timeout", args.meta_timeout),
            ("--memory-mb", args.memory_mb),
        ):
            if value is not None:
                command += [flag, str(value)]
        if args.load_harness:
            command += ["--load-harness", str(args.load_harness)]

        if phase_resume:
            resume_index = 1 + len(list(logs_dir.glob(f"attempt-{attempt}-resume-*.log")))
            log = logs_dir / f"attempt-{attempt}-resume-{resume_index}.log"
        else:
            log = logs_dir / f"attempt-{attempt}.log"
        with log.open("w", encoding="utf-8") as fh:
            completed = subprocess.run(command, env=env, stdout=fh, stderr=subprocess.STDOUT)
        filename = "result.search.json" if search_only else "result.json"
        code = completed.returncode
        reason = ""
        if code:
            reason = failure_reason(
                result_path=attempt_dir / filename, log_path=log, returncode=code,
            )
        elif not (attempt_dir / filename).is_file():
            code, reason = 1, f"missing {filename} after successful subprocess"
        else:
            copy_attempt_artifacts(attempt_dir, cell_dir)
        status = "search_complete" if search_only else "completed"
        return {
            "bench": cell.bench,
            "model": cell.model,
            "agent": cell.agent,
            "backend": cell_backend,
            "select": select,
            "status": "failed" if code else status,
            "returncode": code,
            "reason": reason,
            "result": f"cells/{cell.bench}/{cell.model}/{cell.agent}/{filename}",
        }

    rows = (
        run_scheduled(
            runnable,
            bench_limit=parse_limit(
                args.max_parallel, total=len({cell.bench for cell in runnable})
            ),
            model_limit=parse_limit(
                args.max_model_parallel, total=len({cell.model for cell in runnable})
            ),
            launch=launch,
        )
        if runnable
        else []
    )
    completed = {(row["bench"], row["model"], row["agent"]): row for row in rows}
    final = [
        completed.get((row["bench"], row["model"], row["agent"]), row)
        for row in initial
    ]
    final_suite_value = {
        "run_id": run_id,
        "backend": backend_name,
        "select": select,
        "invocation": invocation,
        "cells": final,
    }
    (suite_dir / "suite.json").write_text(
        json.dumps(final_suite_value, indent=2) + "\n", encoding="utf-8"
    )
    summary = collect_suite(suite_dir)
    write_summaries(suite_dir, summary)
    print(f"Suite results: {suite_dir}")
    return 0 if final and all(row["status"] in {"completed", "search_complete"} for row in final) else 1
