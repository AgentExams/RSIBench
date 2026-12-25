"""`rsibench resume` and `rsibench continue-steps` subcommands."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._common import (
    alias_run_args,
    catalog_root,
    check_fixed_meta_agent_symmetry,
    ensure_parser_defaults,
    fmt_metric,
    load_json_list,
    load_json_object,
    setup_meta_agent_endpoint,
    suite_cell_environment,
    validate_agent_runtime,
)

if TYPE_CHECKING:
    from ..config import RunConfig


def add_resume_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run-id", required=True)
    p.add_argument(
        "--backend",
        default=None,
        choices=("docker", "e2b", "auto"),
        help="assert every recorded suite/cell backend; never overrides the run",
    )
    p.add_argument(
        "--fixed-meta-agent",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="assert symmetric fixed_meta_agent setting matching the recorded suite",
    )
    p.add_argument("--max-parallel", default="1")
    p.add_argument("--max-model-parallel", default="all")
    p.add_argument("--eval-workers", type=int, default=None)
    p.add_argument("--yes", action="store_true")
    p.add_argument("--retry-finalization", action="store_true")
    p.add_argument("--retry-training-infrastructure", action="store_true")
    p.add_argument("--retry-target-validation-infrastructure", action="store_true")
    p.add_argument("--retry-pass1-policy", action="store_true")
    p.add_argument("--allow-infra-patch-resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")


def add_continue_steps_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run-id", required=True)
    p.add_argument("--from-step", type=int, required=True)
    p.add_argument("--total-steps", type=int, required=True)
    p.add_argument("--backend", required=True, choices=("docker", "e2b"))
    p.add_argument(
        "--fixed-meta-agent",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="assert symmetric fixed_meta_agent setting matching the recorded suite",
    )
    p.add_argument("--max-parallel", default="1")
    p.add_argument("--bench", help=argparse.SUPPRESS)
    p.add_argument("--model", help=argparse.SUPPRESS)
    p.add_argument("--agent", help=argparse.SUPPRESS)
    p.add_argument("--_cell-run-dir", dest="cell_run_dir", help=argparse.SUPPRESS)


def register_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_resume = sub.add_parser(
        "resume", help="resume incomplete cells from a suite manifest"
    )
    add_resume_arguments(p_resume)
    p_resume.set_defaults(func=cmd_resume)

    p_continue = sub.add_parser(
        "continue-steps",
        help="continue a validated suite to a larger optimization-step target",
    )
    add_continue_steps_arguments(p_continue)
    p_continue.set_defaults(func=cmd_continue_steps)


def pi_source_interrupted_meta_resume_round(attempt_dir: Path) -> int | None:
    decision_paths = sorted(
        (attempt_dir / "pi-source-evolution" / "rounds").glob("round-*/decision.json")
    )
    rounds = []
    for path in decision_paths:
        try:
            rounds.append(int(path.parent.name.removeprefix("round-")))
        except ValueError:
            return None
    if rounds != list(range(1, len(rounds) + 1)):
        return None
    interrupted_round = len(rounds) + 1
    controller = attempt_dir / "pi-source-evolution" / "controller"
    candidate = controller / "records" / f"round-{interrupted_round:02d}" / "candidate.json"
    worktree = controller / "worktrees" / "candidates" / f"round-{interrupted_round:02d}"
    if candidate.is_file() and worktree.is_dir():
        try:
            value = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            return None
        if value.get("status") == "editing":
            return interrupted_round
    audit_root = attempt_dir / "audit" / "pi-source-interrupted-meta-resume"
    for resume_path in sorted(audit_root.glob("attempt-*/resume.json"), reverse=True):
        try:
            value = json.loads(resume_path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            continue
        if int(value.get("interrupted_round") or 0) == interrupted_round:
            return interrupted_round
    return None


def pi_source_training_resume_eligible(
    attempt_dir: Path,
    *,
    search_result: dict[str, Any],
    latest_decision: dict[str, Any],
) -> bool:
    from ..round_resume import is_contaminated_round_resume_eligible

    return is_contaminated_round_resume_eligible(
        attempt_dir, search_result=search_result, latest_decision=latest_decision
    )


def pi_source_finalization_interrupted(
    attempt_dir: Path, *, expected_steps: int
) -> bool:
    from ..round_resume import (
        RoundResumeValidationError,
        discover_pending_pi_source_training_cell_journals,
    )

    if (attempt_dir / "result.json").is_file() or (attempt_dir / "result.search.json").is_file():
        return False
    checkpoint_root = attempt_dir / "test-evaluation-checkpoints"
    if not checkpoint_root.is_dir() or not any(checkpoint_root.rglob("*.json")):
        return False
    try:
        if discover_pending_pi_source_training_cell_journals(attempt_dir):
            return False
    except RoundResumeValidationError:
        return False
    rounds = sorted(
        int(path.parent.name.removeprefix("round-"))
        for path in (attempt_dir / "pi-source-evolution" / "rounds").glob(
            "round-*/decision.json"
        )
        if path.parent.name.removeprefix("round-").isdigit()
    )
    return rounds == list(range(1, expected_steps + 1))


_RESUME_OPERATIONAL_CONFIG_FIELDS = frozenset(
    {
        "eval_workers",
        "eval_workers_cap",
        "harness_name",
        "model_concurrency_capacity",
        "base_url",
        "agent_base_url",
        "meta_base_url",
        "meta_agent_base_url",
    }
)

_RESUME_BACKEND_OPERATIONAL_CONFIG_FIELDS = frozenset(
    {
        "cpu_max_active",
        "e2b_lease_renew_interval",
        "e2b_sandbox_timeout",
        "harbor_environment_type",
        "harbor_override_cpus",
        "harbor_override_memory_mb",
        "infra_retries",
        "sforge_judge_url",
    }
)


def _effective_resume_prices(config: dict[str, Any]) -> dict[str, dict[str, float]] | None:
    from ..config import RunConfig

    logical_model = config.get("model")
    prices = config.get("prices")
    if not isinstance(logical_model, str) or not logical_model or not isinstance(prices, dict):
        return None
    role_model_ids = {
        "task": config.get("task_model_id") or config.get("model_id") or logical_model,
        "meta": config.get("meta_model_id"),
    }
    if not all(model_id is None or isinstance(model_id, str) for model_id in role_model_ids.values()):
        return None
    try:
        resolver = RunConfig(model=logical_model, prices=prices)
        resolved = {
            role: resolver.price_details_for(model_id)
            for role, model_id in role_model_ids.items()
            if model_id is not None
        }
        if prices and len(prices) == 1 and all(not any(rate.values()) for rate in resolved.values()):
            sole = next(iter(prices.values()))
            if isinstance(sole, dict):
                rate = {
                    "input": float(sole.get("input", 0.0)),
                    "output": float(sole.get("output", 0.0)),
                    "cacheRead": float(sole.get("cacheRead", 0.0)),
                    "cacheWrite": float(sole.get("cacheWrite", 0.0)),
                }
                return {role: dict(rate) for role in resolved}
        return resolved
    except (KeyError, TypeError, ValueError):
        return None


def _resume_config_drift(
    stored_config: dict[str, Any],
    current_config: RunConfig | dict[str, Any],
    *,
    allow_backend_change: bool = False,
) -> dict[str, dict[str, Any]]:
    from ..round_resume import config_fingerprint

    current = current_config if isinstance(current_config, dict) else current_config.to_json()
    changed = {
        key: {"stored": stored_config.get(key), "resumed": current.get(key)}
        for key in sorted(set(stored_config) | set(current))
        if not (key.startswith("<REDACTED_") and key.endswith(">"))
        if config_fingerprint({key: stored_config.get(key)})
        != config_fingerprint({key: current.get(key)})
    }
    allowed = set(_RESUME_OPERATIONAL_CONFIG_FIELDS)
    if allow_backend_change:
        allowed.update(_RESUME_BACKEND_OPERATIONAL_CONFIG_FIELDS)
    if "prices" in changed:
        stored_prices = _effective_resume_prices(stored_config)
        current_prices = _effective_resume_prices(current)
        if stored_prices is not None and stored_prices == current_prices:
            allowed.add("prices")
    scientific = sorted(set(changed) - allowed)
    if scientific:
        raise SystemExit("resumable scientific config changed: " + ", ".join(scientific))
    return changed


def _completed_round_records(run_dir: Path) -> list[Any]:
    from ..round_resume import is_resumable_infrastructure_decision
    from ..types import RoundRecord

    archive = run_dir / "meta_workspace" / "archive"
    records: list[RoundRecord] = []
    resumable_step_seen = False
    for path in sorted(archive.glob("step_*/decision.json")):
        if is_resumable_infrastructure_decision(path):
            resumable_step_seen = True
            continue
        if resumable_step_seen:
            raise SystemExit(
                "committed round exists after a resumable Meta infrastructure step"
            )
        value = load_json_object(path, f"round decision {path.parent.name}")
        try:
            records.append(RoundRecord.from_json(value))
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"invalid round decision at {path}: {exc}") from exc
    expected = list(range(1, len(records) + 1))
    if [record.round for record in records] != expected:
        raise SystemExit("resumable round decisions are not contiguous from step 1")
    return records


def _validate_pi_source_history_resume(
    run_dir: Path,
    *,
    cfg: Any,
    schedule: dict[str, Any],
    splits: dict[str, list[str]],
    current_provenance: dict[str, Any],
    label: str,
    allow_infra_patch_resume: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from ..round_resume import config_fingerprint

    stored_config = load_json_object(run_dir / "config.resolved.json", "Pi source resume config")
    config_drift = _resume_config_drift(
        stored_config, cfg, allow_backend_change=allow_infra_patch_resume
    )
    if config_drift:
        cfg._resume_checkpoint_config_sha256 = config_fingerprint(stored_config)
    if load_json_object(run_dir / "training-schedule.json", "Pi source resume schedule") != schedule:
        raise SystemExit(f"{label} resume schedule changed")
    if load_json_object(run_dir / "splits.resolved.json", "Pi source resume split") != splits:
        raise SystemExit(f"{label} resume task ids changed")

    stored_provenance = load_json_object(run_dir / "provenance.json", "Pi source resume provenance")
    check_fixed_meta_agent_symmetry(
        stored_config,
        cfg,
        stored_provenance=stored_provenance,
        current_provenance=current_provenance,
    )
    stable_fields = (
        "code_sha256",
        "meta_workbench_sha256",
        "split_sha256",
        "runtime_versions",
        "train_task_ids_sha256",
        "test_task_ids_sha256",
        "evaluation_protocol_sha256",
        "evaluator_runtime_sha256",
        "task_definitions_sha256",
    )
    changed = [
        key
        for key in stable_fields
        if stored_provenance.get(key) != current_provenance.get(key)
    ]
    if allow_infra_patch_resume:
        changed = [key for key in changed if key != "code_sha256"]
    if (
        allow_infra_patch_resume
        and {
            "e2b_lease_renew_interval",
            "e2b_sandbox_timeout",
            "harbor_environment_type",
            "sforge_judge_url",
        }.intersection(config_drift)
    ):
        changed = [key for key in changed if key != "evaluator_runtime_sha256"]
    if changed:
        raise SystemExit(f"{label} resume provenance changed: " + ", ".join(changed))
    return stored_provenance, config_drift


def prepare_pi_source_target_validation_resume(
    run_dir: Path,
    *,
    cfg: Any,
    schedule: dict[str, Any],
    splits: dict[str, list[str]],
    current_provenance: dict[str, Any],
    allow_infra_patch_resume: bool = False,
) -> list[Any]:
    from ..pi_source.target_resume import (
        TargetValidationResumeError,
        archive_target_validation_tail,
    )
    from ..round_resume import config_fingerprint
    from ..types import RoundRecord

    if not allow_infra_patch_resume:
        raise SystemExit(
            "target-validation infrastructure recovery requires "
            "--allow-infra-patch-resume and an audited code change"
        )
    stored_config = load_json_object(
        run_dir / "config.resolved.json", "Pi source target-validation resume config"
    )
    if _resume_config_drift(stored_config, cfg, allow_backend_change=True):
        cfg._resume_checkpoint_config_sha256 = config_fingerprint(stored_config)
    if load_json_object(run_dir / "training-schedule.json", "Pi source target-validation schedule") != schedule:
        raise SystemExit("Pi source target-validation resume schedule changed")
    if load_json_object(run_dir / "splits.resolved.json", "Pi source target-validation split") != splits:
        raise SystemExit("Pi source target-validation resume task ids changed")

    stored_provenance = load_json_object(
        run_dir / "provenance.json", "Pi source target-validation resume provenance"
    )
    check_fixed_meta_agent_symmetry(
        stored_config, cfg, stored_provenance=stored_provenance, current_provenance=current_provenance
    )
    stable_fields = (
        "meta_workbench_sha256",
        "split_sha256",
        "runtime_versions",
        "train_task_ids_sha256",
        "test_task_ids_sha256",
        "evaluation_protocol_sha256",
        "evaluator_runtime_sha256",
        "task_definitions_sha256",
    )
    changed = [
        key for key in stable_fields if stored_provenance.get(key) != current_provenance.get(key)
    ]
    if changed:
        raise SystemExit(
            "Pi source target-validation resume provenance changed: " + ", ".join(changed)
        )
    stored_code = str(stored_provenance.get("code_sha256") or "")
    resumed_code = str(current_provenance.get("code_sha256") or "")
    if not stored_code or not resumed_code or stored_code == resumed_code:
        raise SystemExit(
            "target-validation infrastructure recovery requires a distinct audited code patch"
        )
    try:
        boundary = archive_target_validation_tail(
            run_dir,
            expected_steps=int(cfg.num_steps),
            stored_code_sha256=stored_code,
            resumed_code_sha256=resumed_code,
        )
    except TargetValidationResumeError as exc:
        raise SystemExit(str(exc)) from exc
    decisions = [
        RoundRecord.from_json(
            load_json_object(path, f"preserved Pi source decision {path.parent.name}")
        )
        for path in sorted((run_dir / "pi-source-evolution/rounds").glob("round-*/decision.json"))
    ]
    if [record.round for record in decisions] != list(range(1, boundary)):
        raise SystemExit("target-validation recovery did not preserve the clean prefix")
    return decisions


def prepare_pi_source_pass1_policy_resume(
    run_dir: Path,
    *,
    cfg: Any,
    schedule: dict[str, Any],
    splits: dict[str, list[str]],
    current_provenance: dict[str, Any],
) -> tuple[list[Any], Any, int]:
    from ..pi_source.pass1_resume import (
        Pass1PolicyResumeError,
        archive_pass1_policy_tail,
    )
    from ..round_resume import config_fingerprint
    from ..types import RoundRecord

    stored_config = load_json_object(
        run_dir / "config.resolved.json", "Pi source pass1-policy resume config"
    )
    if _resume_config_drift(stored_config, cfg, allow_backend_change=False):
        cfg._resume_checkpoint_config_sha256 = config_fingerprint(stored_config)
    if load_json_object(run_dir / "training-schedule.json", "Pi source pass1-policy schedule") != schedule:
        raise SystemExit("Pi source pass1-policy resume schedule changed")
    if load_json_object(run_dir / "splits.resolved.json", "Pi source pass1-policy split") != splits:
        raise SystemExit("Pi source pass1-policy resume task ids changed")
    stored_provenance = load_json_object(
        run_dir / "provenance.json", "Pi source pass1-policy resume provenance"
    )
    check_fixed_meta_agent_symmetry(
        stored_config, cfg, stored_provenance=stored_provenance, current_provenance=current_provenance
    )
    stable_fields = (
        "meta_workbench_sha256",
        "split_sha256",
        "train_task_ids_sha256",
        "test_task_ids_sha256",
        "evaluation_protocol_sha256",
        "task_definitions_sha256",
    )
    changed = [
        key for key in stable_fields if stored_provenance.get(key) != current_provenance.get(key)
    ]
    if changed:
        raise SystemExit(
            "Pi source pass1-policy resume provenance changed: " + ", ".join(changed)
        )
    stored_code = str(stored_provenance.get("code_sha256") or "")
    resumed_code = str(current_provenance.get("code_sha256") or "")
    if not stored_code or not resumed_code or stored_code == resumed_code:
        raise SystemExit("pass1-policy recovery requires the audited gate code patch")
    try:
        plan = archive_pass1_policy_tail(
            run_dir,
            expected_steps=int(cfg.num_steps),
            stored_code_sha256=stored_code,
            resumed_code_sha256=resumed_code,
        )
    except Pass1PolicyResumeError as exc:
        raise SystemExit(str(exc)) from exc
    decisions = [
        RoundRecord.from_json(
            load_json_object(path, f"preserved Pi source decision {path.parent.name}")
        )
        for path in sorted((run_dir / "pi-source-evolution/rounds").glob("round-*/decision.json"))
    ]
    if [record.round for record in decisions] != list(range(1, plan.boundary)):
        raise SystemExit("pass1-policy recovery did not preserve the clean prefix")
    return decisions, plan.candidate_outcome, plan.boundary


def prepare_pi_source_training_resume(
    run_dir: Path,
    *,
    cfg: Any,
    schedule: dict[str, Any],
    splits: dict[str, list[str]],
    current_provenance: dict[str, Any],
    allow_infra_patch_resume: bool = False,
) -> list[Any]:
    from ..artifacts import ArtifactStore
    from ..round_resume import (
        discover_pending_pi_source_training_cell_journals,
        is_resumable_meta_infrastructure_decision,
        pi_source_training_cell_journal_round,
        rollback_interrupted_pi_source_meta_edit,
    )
    from ..types import RoundRecord

    result_path = run_dir / "result.search.json"
    result = (
        load_json_object(result_path, "Pi source training failure result")
        if result_path.is_file()
        else None
    )
    if result is not None and not result.get("invalid"):
        raise SystemExit("Pi source training resume requires an invalid search result")

    stored_provenance, config_drift = _validate_pi_source_history_resume(
        run_dir,
        cfg=cfg,
        schedule=schedule,
        splits=splits,
        current_provenance=current_provenance,
        label="Pi source training",
        allow_infra_patch_resume=allow_infra_patch_resume,
    )
    decisions: list[tuple[Path, RoundRecord]] = []
    for path in sorted((run_dir / "pi-source-evolution" / "rounds").glob("round-*/decision.json")):
        value = load_json_object(path, f"Pi source decision {path.parent.name}")
        decisions.append((path, RoundRecord.from_json(value)))
    if [record.round for _path, record in decisions] != list(range(1, len(decisions) + 1)):
        raise SystemExit("Pi source training decisions are not contiguous")
    if not decisions and result is not None:
        raise SystemExit("Pi source training resume has no failed round decision")

    interrupted_round = len(decisions) + 1
    if pi_source_interrupted_meta_resume_round(run_dir) == interrupted_round:
        rollback_interrupted_pi_source_meta_edit(
            run_dir,
            round_no=interrupted_round,
            stored_code_sha256=str(stored_provenance.get("code_sha256") or ""),
            resumed_code_sha256=str(current_provenance.get("code_sha256") or ""),
            config_drift=config_drift,
        )
        return [record for _path, record in decisions]

    if result is None:
        pending = discover_pending_pi_source_training_cell_journals(run_dir)
        if not pending:
            raise SystemExit(
                "Pi source training resume requires result.search.json unless the "
                "next contiguous round has an interrupted candidate or TRAIN journal"
            )
        undecided_rounds = {pi_source_training_cell_journal_round(path) for path in pending}
        unexpected = sorted(undecided_rounds - {interrupted_round})
        if unexpected:
            raise SystemExit(
                f"Pi source training journals are undecided outside round {interrupted_round}: {unexpected}"
            )
        rollback_interrupted_pi_source_meta_edit(
            run_dir,
            round_no=interrupted_round,
            stored_code_sha256=str(stored_provenance.get("code_sha256") or ""),
            resumed_code_sha256=str(current_provenance.get("code_sha256") or ""),
            config_drift=config_drift,
        )
        return [record for _path, record in decisions]

    failed_path, failed = decisions[-1]
    if failed.fatal_infrastructure_error is None or (
        failed.decision_reason != "training_infrastructure_error"
        and not is_resumable_meta_infrastructure_decision(failed_path)
    ):
        raise SystemExit(
            "latest Pi source decision is not a resumable training infrastructure failure"
        )
    if failed.decision_reason == "training_infrastructure_error" and failed.train_infra_errors < 1:
        raise SystemExit(
            "latest Pi source decision is not a resumable training infrastructure failure"
        )

    audit_root = run_dir / "audit" / "pi-source-training-resume"
    attempt = 1 + len(list(audit_root.glob("attempt-*")))
    audit = audit_root / f"attempt-{attempt:02d}"
    audit.mkdir(parents=True)
    shutil.copy2(failed_path, audit / "failed-decision.json")
    shutil.copy2(run_dir / "result.search.json", audit / "result.search.json")
    if is_resumable_meta_infrastructure_decision(failed_path):
        rollback_interrupted_pi_source_meta_edit(
            run_dir,
            round_no=failed.round,
            audit_dir=audit / "interrupted-candidate",
            stored_code_sha256=str(stored_provenance.get("code_sha256") or ""),
            resumed_code_sha256=str(current_provenance.get("code_sha256") or ""),
            config_drift=config_drift,
        )
    for relative in ("meta_workspace/ledger.jsonl", "audit/ledger.full.jsonl"):
        source = run_dir / relative
        if not source.is_file():
            raise SystemExit(f"Pi source training resume ledger is missing: {source}")
        destination = audit / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        rows = [
            json.loads(line)
            for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip() and int(json.loads(line).get("round", 0) or 0) < failed.round
        ]
        ArtifactStore(run_dir).write_jsonl(source, rows)
    failed_harness = run_dir / f"agent_r{failed.round}"
    if failed_harness.exists():
        shutil.move(str(failed_harness), str(audit / failed_harness.name))
    ArtifactStore(run_dir).write_json(
        audit / "resume.json",
        {
            "schema_version": 1,
            "failed_round": failed.round,
            "failed_train_infra_errors": failed.train_infra_errors,
            "stored_code_sha256": stored_provenance.get("code_sha256"),
            "resumed_code_sha256": current_provenance.get("code_sha256"),
            "config_drift": config_drift,
            "policy": "rerun_only_contaminated_logical_repeats",
        },
    )
    return [record for _path, record in decisions[:-1]]


def validate_finalization_retry(
    run_dir: Path,
    *,
    cfg: Any,
    schedule: dict[str, Any],
    splits: dict[str, list[str]],
    current_provenance: dict[str, Any],
    allow_infra_patch_resume: bool = False,
) -> list[Any]:
    from ..artifacts import ArtifactStore
    from ..failure_policy import (
        FailureDisposition,
        classify_failure,
        is_infrastructure_failure,
    )
    from ..infra_retry import is_retryable_infrastructure_error
    from ..types import RoundRecord

    result_path = run_dir / "result.json"
    search_only_path = run_dir / "result.search.json"
    held_out_checkpoint_dir = run_dir / "test-evaluation-checkpoints"
    held_out_evidence = (run_dir / "test-evaluation-artifacts.json").is_file() or (
        held_out_checkpoint_dir.is_dir() and any(held_out_checkpoint_dir.rglob("*.json"))
    )
    search_result = (
        load_json_object(search_only_path, "completed search-only result")
        if not result_path.is_file() and search_only_path.is_file()
        else None
    )
    search_only = bool(
        search_result is not None
        and search_result.get("status") == "search_complete"
        and not search_result.get("invalid")
        and search_result.get("test_state_curve_run") is False
    )
    interrupted_before_result = bool(
        not result_path.is_file() and not search_only and held_out_evidence
    )
    if search_result is not None and not search_only and not interrupted_before_result:
        raise SystemExit("finalization retry requires a valid completed search-only result")
    if search_only:
        result = {
            "invalid": True,
            "completed_steps": search_result["completed_steps"],
            "fatal_infrastructure_error": None,
            "round_infrastructure_errors": [],
            "held_out_finalization_status": "not_started",
        }
    elif interrupted_before_result:
        result = {
            "invalid": True,
            "completed_steps": cfg.num_steps,
            "fatal_infrastructure_error": None,
            "round_infrastructure_errors": [],
            "held_out_finalization_status": "retry_required",
        }
    else:
        result = load_json_object(result_path, "invalid finalization result")

    if not result.get("invalid"):
        raise SystemExit("finalization retry requires an invalid completed result")
    if result.get("fatal_infrastructure_error"):
        raise SystemExit("finalization retry cannot recover a fatal search failure")
    if result.get("round_infrastructure_errors"):
        raise SystemExit("finalization retry cannot hide search-phase contamination")
    if int(result.get("completed_steps", -1)) != int(cfg.num_steps):
        raise SystemExit("finalization retry requires every source round to be complete")

    held_out_manifest_path = run_dir / "test-evaluation-artifacts.json"
    held_out_manifest = (
        load_json_list(held_out_manifest_path, "held-out test artifact manifest")
        if held_out_manifest_path.is_file()
        else []
    )
    held_out_errors: list[str] = []
    pending_cells = result.get("held_out_pending_cells") or []
    pending_keys = {
        (item.get("generation"), item.get("source_round"), item.get("task_id"), item.get("repeat_index"))
        for item in pending_cells
        if isinstance(item, dict)
    }
    for cell in held_out_manifest:
        if not isinstance(cell, dict):
            continue
        cell_key = (cell.get("generation"), cell.get("source_round"), cell.get("task_id"), cell.get("repeat_index"))
        if pending_keys and cell_key not in pending_keys:
            continue
        detail = cell.get("error")
        if not detail and cell.get("agent_error") and is_infrastructure_failure(str(cell.get("agent_error"))):
            detail = cell.get("agent_error")
        if detail:
            held_out_errors.append(str(detail))

    interrupted_clean = bool(interrupted_before_result and not held_out_errors)
    if not (search_only or interrupted_clean):
        if not held_out_errors:
            raise SystemExit(
                "finalization retry requires an infrastructure-invalid held-out test curve"
            )
        nonretryable = [
            err
            for err in held_out_errors
            if classify_failure(err) in {FailureDisposition.INFRA_FATAL, FailureDisposition.UNKNOWN}
        ]
        if nonretryable:
            raise SystemExit(
                "finalization retry refused non-retryable failure: " + nonretryable[0]
            )
        if not [err for err in held_out_errors if is_retryable_infrastructure_error(err)]:
            raise SystemExit(
                "finalization retry refused non-retryable failure: " + held_out_errors[0]
            )

    stored_config = load_json_object(run_dir / "config.resolved.json", "finalization source config")
    config_drift = _resume_config_drift(
        stored_config, cfg, allow_backend_change=allow_infra_patch_resume
    )
    cfg._resume_operational_config_drift = config_drift
    if load_json_object(run_dir / "training-schedule.json", "finalization source schedule") != schedule:
        raise SystemExit("finalization retry training schedule changed")
    if load_json_object(run_dir / "splits.resolved.json", "finalization source split") != splits:
        raise SystemExit("finalization retry task ids changed")

    stored_provenance = load_json_object(run_dir / "provenance.json", "finalization source provenance")
    check_fixed_meta_agent_symmetry(
        stored_config, cfg, stored_provenance=stored_provenance, current_provenance=current_provenance
    )
    stable_fields = (
        "code_sha256",
        "meta_workbench_sha256",
        "split_sha256",
        "runtime_versions",
        "train_task_ids_sha256",
        "test_task_ids_sha256",
        "evaluation_protocol_sha256",
        "evaluator_runtime_sha256",
        "task_definitions_sha256",
    )
    changed = [
        key for key in stable_fields if stored_provenance.get(key) != current_provenance.get(key)
    ]
    if allow_infra_patch_resume:
        changed = [key for key in changed if key != "code_sha256"]
    if allow_infra_patch_resume and "harbor_environment_type" in config_drift:
        changed = [key for key in changed if key != "evaluator_runtime_sha256"]
    if changed:
        raise SystemExit("finalization retry provenance changed: " + ", ".join(changed))

    pi_decision_paths = sorted(
        (run_dir / "pi-source-evolution" / "rounds").glob("round-*/decision.json")
    )
    if pi_decision_paths:
        rounds = [
            RoundRecord.from_json(
                load_json_object(path, f"Pi source decision {path.parent.name}")
            )
            for path in pi_decision_paths
        ]
    else:
        rounds = _completed_round_records(run_dir)
    if [record.round for record in rounds] != list(range(1, cfg.num_steps + 1)):
        raise SystemExit("finalization retry source decisions are not complete and contiguous")
    if search_only:
        ArtifactStore(run_dir).write_json(
            run_dir / "audit" / "search-only-finalization-resume.json",
            {
                "schema_version": 1,
                "kind": "completed_search_to_endpoint_only_finalization",
                "source_decision_count": len(rounds),
                "source_result": "result.search.json",
                "policy": "reuse_frozen_search_and_launch_only_missing_endpoints",
            },
        )
    elif interrupted_before_result:
        ArtifactStore(run_dir).write_json(
            run_dir / "audit" / "interrupted-finalization-resume.json",
            {
                "schema_version": 1,
                "kind": "interrupted_after_checkpoint_before_result",
                "source_decision_count": len(rounds),
                "held_out_error_count": len(held_out_errors),
                "stale_search_result_preserved": search_result is not None,
                "policy": "retry_only_infrastructure_invalid_held_out_cells",
            },
        )
    return rounds


def validate_cell_phase_resume(
    run_dir: Path,
    *,
    cfg: Any,
    schedule: dict[str, Any],
    splits: dict[str, list[str]],
    current_provenance: dict[str, Any],
    allow_infra_patch_resume: bool = False,
) -> tuple[list[Any], Path | None, dict[str, object] | None]:
    from ..round_resume import (
        RoundResumeValidationError,
        config_fingerprint,
        discover_pending_training_cell_journal,
        discover_pending_training_checkpoint,
        is_resumable_training_infrastructure_decision,
        provenance_fingerprint,
        rollback_failed_training_step,
        rollback_to_training_boundary,
        rollback_uncheckpointed_training_step,
    )

    stored_config = load_json_object(
        run_dir / "config.resolved.json", "resumable effective config"
    )
    config_drift = _resume_config_drift(
        stored_config, cfg, allow_backend_change=allow_infra_patch_resume
    )
    if config_drift:
        cfg._resume_checkpoint_config_sha256 = config_fingerprint(stored_config)
    if load_json_object(run_dir / "training-schedule.json", "resumable training schedule") != schedule:
        raise SystemExit("resumable cell training schedule changed")
    if load_json_object(run_dir / "splits.resolved.json", "resumable fixed splits") != splits:
        raise SystemExit("resumable cell task ids changed")

    stored_provenance = load_json_object(run_dir / "provenance.json", "resumable provenance")
    check_fixed_meta_agent_symmetry(
        stored_config, cfg, stored_provenance=stored_provenance, current_provenance=current_provenance
    )
    code_drift: dict[str, str] | None = None
    if provenance_fingerprint(stored_provenance) != provenance_fingerprint(current_provenance):
        changed = sorted(
            key
            for key in set(stored_provenance) | set(current_provenance)
            if stored_provenance.get(key) != current_provenance.get(key)
        )
        if "code_sha256" in changed and not allow_infra_patch_resume:
            raise SystemExit(
                "resumable controller code changed; restart with a new run-id "
                "unless approved via --allow-infra-patch-resume"
            )
        allowed_drift: set[str] = set()
        if allow_infra_patch_resume:
            allowed_drift.update({"code_sha256", "evaluator_runtime_sha256", "runtime_versions"})
        if config_drift:
            allowed_drift.add("effective_config_sha256")
        if set(changed) - allowed_drift:
            raise SystemExit(
                "resumable provenance changed (harness/task/runtime drift): "
                + ", ".join(changed)
            )
        if "code_sha256" in changed:
            code_drift = {
                "stored_code_sha256": str(stored_provenance.get("code_sha256") or ""),
                "resumed_code_sha256": str(current_provenance.get("code_sha256") or ""),
            }
            cfg._resume_checkpoint_provenance_sha256 = provenance_fingerprint(stored_provenance)

    records = _completed_round_records(run_dir)
    try:
        checkpoint = discover_pending_training_checkpoint(run_dir)
    except RoundResumeValidationError as exc:
        raise SystemExit(f"invalid phase resume checkpoint: {exc}") from exc
    if checkpoint is None:
        try:
            cell_journal = discover_pending_training_cell_journal(run_dir)
        except RoundResumeValidationError as exc:
            raise SystemExit(f"invalid training cell journal: {exc}") from exc
        if cell_journal is not None:
            journal_step = int(cell_journal.parent.name.removeprefix("step_"))
            if journal_step != len(records) + 1:
                raise SystemExit(
                    "training cell journal is not the next step after committed decisions"
                )
            return records, None, None
        if not records:
            raise SystemExit("cell has no committed decision or training checkpoint")
        next_step = len(records) + 1
        uncheckpointed = run_dir / "meta_workspace" / "archive" / f"step_{next_step:02d}"
        if uncheckpointed.exists():
            accepted = [record.round for record in records if record.accepted]
            try:
                rollback_usage = rollback_uncheckpointed_training_step(
                    run_dir=run_dir,
                    expected_step=next_step,
                    expected_generation=accepted[-1] if accepted else 0,
                )
            except RoundResumeValidationError as exc:
                raise SystemExit(
                    f"invalid uncheckpointed phase resume transaction: {exc}"
                ) from exc
            return records, None, rollback_usage
        return records, None, None

    checkpoint_step = int(checkpoint.parent.name.removeprefix("step_"))
    if checkpoint_step != len(records) + 1:
        raise SystemExit("training checkpoint is not the next step after committed decisions")
    raw_steps = schedule.get("steps")
    if not isinstance(raw_steps, list) or checkpoint_step > len(raw_steps):
        raise SystemExit("training checkpoint step is outside the frozen schedule")
    scheduled = raw_steps[checkpoint_step - 1]
    if not isinstance(scheduled, dict) or not isinstance(scheduled.get("task_ids"), list):
        raise SystemExit("frozen training schedule has invalid task IDs")
    accepted = [record.round for record in records if record.accepted]
    decision = (
        run_dir / "meta_workspace" / "archive" / f"step_{checkpoint_step:02d}" / "decision.json"
    )
    checkpoint_provenance = (
        stored_provenance if code_drift is not None or config_drift else current_provenance
    )
    try:
        rollback_args = {
            "run_dir": run_dir,
            "expected_step": checkpoint_step,
            "expected_generation": accepted[-1] if accepted else 0,
            "expected_task_ids": list(scheduled["task_ids"]),
            "expected_cfg": cfg,
            "expected_schedule_sha256": str(schedule.get("schedule_sha256") or ""),
            "expected_provenance": checkpoint_provenance,
        }
        if is_resumable_training_infrastructure_decision(decision):
            rollback_failed_training_step(
                checkpoint, preserve_audit=code_drift is None, **rollback_args
            )
            return records, None, None
        rollback_usage = rollback_to_training_boundary(checkpoint, **rollback_args)
    except RoundResumeValidationError as exc:
        raise SystemExit(f"invalid phase resume transaction: {exc}") from exc
    return records, checkpoint, rollback_usage


def _print_resume_dry_run(*, root: Path, run_id: str, cells: list[dict[str, Any]]) -> int:
    print(f"DRY RUN resume {run_id}: no API or E2B calls will be made.")
    runnable = 0
    for row in cells:
        result = root / "runs" / run_id / str(row.get("result", ""))
        completed = row.get("status") == "completed" and result.is_file()
        action = "skip-completed" if completed else "resume"
        runnable += not completed
        print(
            f"  {row.get('bench')}/{row.get('model')}/{row.get('agent')} "
            f"backend={row.get('backend') or 'recorded'} action={action}"
        )
    print(f"Planned cells: {len(cells)}; cells to resume: {runnable}")
    return 0


def _prepare_resume_pi_toolchain(
    root: Path, invocation: dict[str, Any], cells: list[dict[str, Any]]
) -> None:
    agents = {str(row.get("agent") or "") for row in cells}
    if invocation.get("pi_evolution_mode") != "source" or "pi" not in agents:
        return
    from ..toolchain import ToolchainError, ensure_for_agent

    recorded_source = Path(str(invocation.get("pi_source_root") or "")).expanduser().resolve()
    cache_root: Path | None = None
    if (
        len(recorded_source.parents) >= 4
        and recorded_source.parents[1].name == "pi_source"
        and recorded_source.parents[2].name == "installs"
    ):
        cache_root = recorded_source.parents[3]
    try:
        paths = ensure_for_agent(
            root, "pi", cache_root=cache_root, include_controller=False
        )
    except (OSError, subprocess.SubprocessError, ToolchainError) as exc:
        raise SystemExit(f"resume locked Pi toolchain preparation failed: {exc}") from exc

    for invocation_key, toolchain_key, label in (
        ("pi_source_root", "pi_source_root", "Pi source root"),
        ("pi_source_node_executable", "node_executable", "Pi Node executable"),
    ):
        locked = str(paths[toolchain_key])
        recorded = str(invocation.get(invocation_key) or "").strip()
        if recorded and Path(recorded).expanduser().resolve() != Path(locked).resolve():
            raise SystemExit(
                f"refusing to resume: recorded {label} differs from the locked toolchain "
                f"({recorded} != {locked})"
            )
        invocation[invocation_key] = locked

    for key in (
        "toolchain_lock_sha256",
        "node_artifact",
        "node_executable",
        "pi_source_root",
        "pi_npm_cache_root",
        "pi_model_data_root",
    ):
        value = str(paths.get(key) or "").strip()
        if not value:
            raise SystemExit(f"resume locked Pi toolchain did not resolve required path: {key}")
        os.environ[f"RSIBENCH_TOOLCHAIN_{key.upper()}"] = value
    os.environ["RSIBENCH_PI_SOURCE_NODE_ARCHIVE"] = str(paths["node_artifact"])
    os.environ["RSIBENCH_TOOLCHAIN_PREPARED"] = "1"
    invocation["pi_source_node_archive"] = str(paths["node_artifact"])


def cmd_resume(args: argparse.Namespace) -> int:
    from .run_formal import cmd_run_formal

    ensure_parser_defaults(args, add_resume_arguments)
    if not hasattr(args, "repo_root"):
        args.repo_root = "."

    root = Path(args.repo_root).resolve()
    suite_dir = root / "runs" / args.run_id
    suite_path = suite_dir / "suite.json"
    if not suite_path.is_file():
        raise SystemExit(f"suite manifest is missing: {suite_path}")
    suite = load_json_object(suite_path, "suite manifest")
    invocation = dict(suite.get("invocation") or {})
    cells = suite.get("cells") or []
    requested_backend = args.backend
    required_backend = str(
        requested_backend
        or invocation.get("backend")
        or suite.get("backend")
        or "docker"
    )
    if not cells:
        raise SystemExit(
            f"refusing to resume with --backend {required_backend}: suite contains no cells"
        )
    recorded = {
        "suite": suite.get("backend"),
        "invocation": invocation.get("backend"),
    }
    mismatches = [
        f"{scope}={value}"
        for scope, value in recorded.items()
        if value != required_backend
    ]
    if required_backend == "auto":
        mismatches.extend(
            f"cell[{index}]={row.get('backend')}"
            for index, row in enumerate(cells)
            if row.get("backend") != "e2b"
        )
    else:
        mismatches.extend(
            f"cell[{index}]={row.get('backend')}"
            for index, row in enumerate(cells)
            if row.get("backend") != required_backend
        )
    if mismatches:
        raise SystemExit(
            f"refusing to resume with --backend {required_backend}; "
            "recorded backend mismatch: " + ", ".join(mismatches)
        )

    stored_fixed = bool(invocation.get("fixed_meta_agent", False))
    requested_fixed = args.fixed_meta_agent
    effective_fixed = stored_fixed if requested_fixed is None else bool(requested_fixed)
    check_fixed_meta_agent_symmetry(invocation, {"fixed_meta_agent": effective_fixed})
    cells_root = suite_dir / "cells"
    if cells_root.is_dir():
        for cfg_file in sorted(cells_root.glob("*/*/*/attempts/*/config.resolved.json")):
            prov_file = cfg_file.with_name("provenance.json")
            check_fixed_meta_agent_symmetry(
                load_json_object(cfg_file, "cell resolved config"),
                {"fixed_meta_agent": effective_fixed},
                stored_provenance=(
                    load_json_object(prov_file, "cell provenance")
                    if prov_file.is_file()
                    else None
                ),
            )

    if args.dry_run:
        return _print_resume_dry_run(root=root, run_id=args.run_id, cells=cells)

    for field in ("bench", "model", "agent"):
        unique = sorted({str(row[field]) for row in cells if row.get(field)})
        invocation.setdefault(field, unique[0] if len(unique) == 1 else None)
    _prepare_resume_pi_toolchain(root, invocation, cells)
    invocation.update(
        {
            "repo_root": str(root),
            "run_id": args.run_id,
            "yes": bool(args.yes),
            "max_parallel": args.max_parallel,
            "max_model_parallel": args.max_model_parallel,
            "fixed_meta_agent": effective_fixed,
            "retry_finalization": args.retry_finalization,
            "retry_training_infrastructure": args.retry_training_infrastructure,
            "retry_target_validation_infrastructure": args.retry_target_validation_infrastructure,
            "retry_pass1_policy": args.retry_pass1_policy,
            "allow_infra_patch_resume": args.allow_infra_patch_resume,
        }
    )
    if args.eval_workers is not None:
        invocation["eval_workers"] = args.eval_workers
    return cmd_run_formal(alias_run_args(argparse.Namespace(**invocation)))


def _schedule_prefix_matches(existing: dict[str, Any], extended: dict[str, Any]) -> bool:
    old_steps = existing.get("steps")
    new_steps = extended.get("steps")
    return (
        isinstance(old_steps, list)
        and isinstance(new_steps, list)
        and new_steps[: len(old_steps)] == old_steps
        and existing.get("shuffle_seed") == extended.get("shuffle_seed")
        and existing.get("effective_batch_size") == extended.get("effective_batch_size")
    )


def _recover_inflight_step(run_dir: Path, continuation_dir: Path) -> Path | None:
    from ..artifacts import ArtifactStore
    from ..round_resume import (
        RoundResumeValidationError,
        discover_pending_training_checkpoint,
    )

    inflight_root = continuation_dir / "inflight"
    if not inflight_root.is_dir():
        return None
    entries = sorted(path for path in inflight_root.glob("step_*") if path.is_dir())
    if len(entries) > 1:
        raise SystemExit("multiple in-flight continuation steps require manual audit")
    if not entries:
        return None
    transaction = entries[0]
    metadata = load_json_object(transaction / "transaction.json", "step transaction")
    step = metadata.get("step")
    if not isinstance(step, int) or step < 1:
        raise SystemExit("continuation transaction has an invalid step")
    try:
        pending_checkpoint = discover_pending_training_checkpoint(run_dir)
    except RoundResumeValidationError as exc:
        raise SystemExit(f"invalid in-flight training checkpoint: {exc}") from exc
    if pending_checkpoint is not None:
        checkpoint_step = int(pending_checkpoint.parent.name.removeprefix("step_"))
        if checkpoint_step != step:
            raise SystemExit("in-flight transaction and training checkpoint disagree")
    backup = transaction / "backup"
    rollback_parent = continuation_dir / "rollback-audit" / f"step_{step:02d}"
    rollback_parent.mkdir(parents=True, exist_ok=True)
    rollback_index = 0
    while (rollback_parent / f"rollback_{rollback_index:02d}").exists():
        rollback_index += 1
    rollback_root = rollback_parent / f"rollback_{rollback_index:02d}"
    rollback_root.mkdir()
    partial_current = run_dir / "agent_current"
    if partial_current.is_dir():
        shutil.copytree(partial_current, rollback_root / "agent_current")
    for relative in (
        "meta_workspace/ledger.jsonl",
        "audit/ledger.full.jsonl",
        "training-evidence-current.json",
        "agent-current-activation.json",
        "test-gate-cache.json",
    ):
        source = run_dir / relative
        if source.is_file():
            dest = rollback_root / "partial-files" / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
    ArtifactStore(run_dir).write_json(
        rollback_root / "rollback.json",
        {"schema_version": 1, "step": step, "status": "rolled_back_to_continuation_boundary"},
    )
    current = run_dir / "agent_current"
    if current.exists():
        shutil.rmtree(current)
    shutil.copytree(backup / "agent_current", current)
    for relative in (
        "meta_workspace/ledger.jsonl",
        "audit/ledger.full.jsonl",
        "training-evidence-current.json",
    ):
        source = backup / relative
        dest = run_dir / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    gate_cache = run_dir / "test-gate-cache.json"
    backup_gate_cache = backup / "test-gate-cache.json"
    if bool(metadata.get("test_gate_cache_present")):
        if not backup_gate_cache.is_file():
            raise SystemExit("continuation test gate cache backup is missing")
        shutil.copy2(backup_gate_cache, gate_cache)
    elif gate_cache.exists():
        gate_cache.unlink()
    activation = run_dir / "agent-current-activation.json"
    backup_activation = backup / "agent-current-activation.json"
    if bool(metadata.get("agent_current_activation_present")):
        if not backup_activation.is_file():
            raise SystemExit("continuation activation backup is missing")
        shutil.copy2(backup_activation, activation)
    elif activation.exists():
        activation.unlink()
    for path in (
        run_dir / f"agent_r{step}",
        run_dir / "meta_workspace" / "archive" / f"step_{step:02d}",
        run_dir / "private_test_selection" / f"step_{step:02d}",
    ):
        if path.is_dir():
            shutil.rmtree(path)
    for candidate in run_dir.glob(f"candidate_r{step}_k*"):
        if candidate.is_dir():
            shutil.rmtree(candidate)
    shutil.rmtree(transaction)
    return pending_checkpoint


def _begin_step_transaction(
    run_dir: Path, continuation_dir: Path, *, step: int, completed_step: int
) -> Path:
    from ..artifacts import ArtifactStore

    inflight = continuation_dir / "inflight" / f"step_{step:02d}"
    if inflight.exists():
        raise SystemExit(f"unrecovered continuation transaction: {inflight}")
    inflight.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".step_{step:02d}.", dir=inflight.parent))
    try:
        shutil.copytree(run_dir / "agent_current", temporary / "backup/agent_current")
        for relative in (
            "meta_workspace/ledger.jsonl",
            "audit/ledger.full.jsonl",
            "training-evidence-current.json",
        ):
            source = run_dir / relative
            if not source.is_file():
                raise SystemExit(f"missing continuation boundary evidence: {source}")
            dest = temporary / "backup" / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
        activation_source = run_dir / "agent-current-activation.json"
        activation_present = activation_source.is_file()
        if activation_present:
            shutil.copy2(
                activation_source, temporary / "backup/agent-current-activation.json"
            )
        gate_cache_source = run_dir / "test-gate-cache.json"
        gate_cache_present = gate_cache_source.is_file()
        if gate_cache_present:
            shutil.copy2(gate_cache_source, temporary / "backup/test-gate-cache.json")
        ArtifactStore(run_dir).write_json(
            temporary / "transaction.json",
            {
                "schema_version": 4,
                "step": step,
                "completed_step": completed_step,
                "agent_current_activation_present": activation_present,
                "test_gate_cache_present": gate_cache_present,
                "archive_root": f"meta_workspace/archive/step_{step:02d}",
                "private_selection_root": f"private_test_selection/step_{step:02d}",
            },
        )
        os.replace(temporary, inflight)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return inflight


def _continue_steps_cell(args: argparse.Namespace) -> int:
    from ..agent_state import AgentState
    from ..artifacts import ArtifactStore
    from ..catalog import ConfigCatalog
    from ..checkpoint_resume import (
        CheckpointValidationError,
        build_continuation_checkpoint,
        load_resolved_run_config,
        load_round_records,
    )
    from ..ledger import Ledger
    from ..provenance import _canonical_effective_config
    from ..providers import get_provider
    from ..training_schedule import generate_training_schedule
    from ..transition import run_round
    from ..types import RoundRecord
    from ..usage import UsageMeter
    from .run_formal import finalize_cell_run

    root = Path(args.repo_root).resolve()
    run_dir = Path(args.cell_run_dir).resolve()
    if args.backend not in {"docker", "e2b"}:
        raise SystemExit("continue-steps requires --backend docker or e2b")
    if args.total_steps <= args.from_step:
        raise SystemExit("--total-steps must be greater than --from-step")

    continuation_dir = run_dir / "continuation"
    continuation_dir.mkdir(exist_ok=True)
    recovered_training_checkpoint = _recover_inflight_step(run_dir, continuation_dir)
    result = load_json_object(run_dir / "result.json", "source result")
    cfg = load_resolved_run_config(run_dir / "config.resolved.json")
    provenance = load_json_object(run_dir / "provenance.json", "source provenance")
    resolved_split = load_json_object(run_dir / "splits.resolved.json", "resolved split")
    if args.fixed_meta_agent is not None:
        check_fixed_meta_agent_symmetry(
            cfg.to_json(),
            {"fixed_meta_agent": bool(args.fixed_meta_agent)},
            stored_provenance=provenance,
        )
    else:
        check_fixed_meta_agent_symmetry(
            cfg.to_json(), cfg, stored_provenance=provenance
        )
    if cfg.harbor_environment_type != args.backend:
        raise SystemExit(
            f"source run backend differs from continuation backend: "
            f"{cfg.harbor_environment_type} != {args.backend}"
        )

    status_path = continuation_dir / "status.json"
    resuming = status_path.is_file()
    if resuming:
        status = load_json_object(status_path, "continuation status")
        if status.get("from_step") != args.from_step:
            raise SystemExit("continuation from_step changed")
        if status.get("total_steps") != args.total_steps:
            raise SystemExit("continuation total_steps changed")
        completed_step = int(status.get("completed_step", -1))
    else:
        if result.get("num_steps") != args.from_step:
            raise SystemExit(
                f"source result has num_steps={result.get('num_steps')!r}, expected {args.from_step}"
            )
        try:
            checkpoint = build_continuation_checkpoint(
                run_dir, completed_step=args.from_step
            )
        except (OSError, CheckpointValidationError) as exc:
            raise SystemExit(f"continuation checkpoint validation failed: {exc}") from exc
        shutil.copy2(
            run_dir / "result.json", continuation_dir / f"result.step{args.from_step}.json"
        )
        ArtifactStore(run_dir).write_json(
            continuation_dir / f"checkpoint-step{args.from_step}.json",
            checkpoint.to_json(),
        )
        completed_step = args.from_step
        status = {
            "schema_version": 2,
            "status": "running",
            "backend": args.backend,
            "from_step": args.from_step,
            "total_steps": args.total_steps,
            "completed_step": completed_step,
            "schedule_sha256_at_boundary": checkpoint.schedule_sha256,
        }
        ArtifactStore(run_dir).write_json(status_path, status)

    catalog = ConfigCatalog.load(catalog_root(root))
    bench_cfg = catalog.benches[args.bench]
    model_cfg = catalog.models[args.model]
    endpoint = model_cfg.resolve_endpoint()
    if endpoint.model_id != cfg.model_id:
        raise SystemExit("continuation model endpoint differs from frozen model_id")
    setup_meta_agent_endpoint(cfg, endpoint)
    validate_agent_runtime(args.agent, cfg)
    source_num_steps = cfg.num_steps

    provider = get_provider(bench_cfg.provider)
    tasks = {
        task.task_id: task for task in provider.tasks(root=str(root / bench_cfg.tasks))
    }
    train_ids = list(resolved_split["train"])
    test_ids = list(resolved_split["test"])
    if (set(train_ids) | set(test_ids)) - set(tasks):
        raise SystemExit("frozen split references missing tasks")

    existing_schedule = load_json_object(run_dir / "training-schedule.json", "training schedule")
    expected_existing_steps = args.total_steps if resuming else source_num_steps
    expected_existing_schedule = generate_training_schedule(
        train_ids,
        train_batch_size=cfg.train_batch_size,
        num_steps=expected_existing_steps,
        train_rollouts_per_task=cfg.train_rollouts_per_task,
        shuffle_seed=cfg.shuffle_seed,
        without_replacement_until_exhausted=cfg.without_replacement_until_exhausted,
    ).to_json()
    if existing_schedule != expected_existing_schedule:
        raise SystemExit("stored training schedule does not match the frozen B/T contract")
    cfg.num_steps = args.total_steps
    cfg.validate()
    extended_schedule = generate_training_schedule(
        train_ids,
        train_batch_size=cfg.train_batch_size,
        num_steps=args.total_steps,
        train_rollouts_per_task=cfg.train_rollouts_per_task,
        shuffle_seed=cfg.shuffle_seed,
        without_replacement_until_exhausted=cfg.without_replacement_until_exhausted,
    )
    if not _schedule_prefix_matches(existing_schedule, extended_schedule.to_json()):
        raise SystemExit("extended training schedule does not preserve the frozen prefix")
    extended_schedule.write(run_dir / "training-schedule.json")

    config_json = cfg.to_json()
    provenance = dict(provenance)
    provenance["effective_config_sha256"] = hashlib.sha256(
        _canonical_effective_config(config_json)
    ).hexdigest()
    provenance["continuation"] = {
        "from_step": args.from_step,
        "total_steps": args.total_steps,
        "source_schedule_sha256": status["schedule_sha256_at_boundary"],
        "extended_schedule_sha256": extended_schedule.to_json()["schedule_sha256"],
    }
    cfg._provenance = provenance
    store = ArtifactStore(run_dir)
    store.write_json(run_dir / "config.resolved.json", config_json)
    store.write_json(run_dir / "provenance.json", provenance)

    source_result = load_json_object(
        continuation_dir / f"result.step{args.from_step}.json", "frozen source result"
    )
    rounds = load_round_records(source_result)
    for step in range(args.from_step + 1, completed_step + 1):
        decision = load_json_object(
            run_dir / "meta_workspace/archive" / f"step_{step:02d}" / "decision.json",
            f"step {step} decision",
        )
        rounds.append(RoundRecord.from_json(decision))
    if [row.round for row in rounds] != list(range(1, completed_step + 1)):
        raise SystemExit("continued step decisions are not contiguous")

    accepted_steps = [row.round for row in rounds if row.accepted]
    state = AgentState.resume(
        run_dir, generation=accepted_steps[-1] if accepted_steps else 0
    )
    ledger = Ledger.resume(
        cfg.condition,
        rounds,
        run_dir / "meta_workspace/ledger.jsonl",
        audit_path=run_dir / "audit/ledger.full.jsonl",
    )
    usage_meter = UsageMeter.resume(
        cfg.budget_tokens,
        tokens_spent=sum(row.tokens_spent for row in rounds),
        usd_spent=sum(row.usd_spent for row in rounds),
        calls=sum(len(row.meta_attempts) for row in rounds),
    )
    fatal_stop_reason = None
    for step in range(completed_step + 1, args.total_steps + 1):
        transaction = _begin_step_transaction(
            run_dir, continuation_dir, step=step, completed_step=step - 1
        )
        record = run_round(
            step,
            state,
            tasks,
            extended_schedule.batch_for_step(step),
            usage_meter,
            ledger,
            cfg,
            test_ids=test_ids,
            schedule_sha256=extended_schedule.to_json()["schedule_sha256"],
            resume_training_checkpoint=(
                recovered_training_checkpoint if step == completed_step + 1 else None
            ),
        )
        rounds.append(record)
        status["completed_step"] = step
        store.write_json(status_path, status)
        shutil.rmtree(transaction)
        print(
            f"-- continued step {step}: "
            f"{'ACCEPTED' if record.accepted else 'rejected'} d_t={fmt_metric(record.d_t)}",
            flush=True,
        )
        if record.fatal_infrastructure_error is not None:
            fatal_stop_reason = record.fatal_infrastructure_error
            break

    status["status"] = "final_scoring"
    store.write_json(status_path, status)
    returncode = finalize_cell_run(
        args=args,
        run_dir=run_dir,
        cfg=cfg,
        test_tasks=[tasks[task_id] for task_id in test_ids],
        rounds=rounds,
        provenance=provenance,
        train_ids=train_ids,
        test_ids=test_ids,
        fatal_stop_reason=fatal_stop_reason,
        replace_existing=True,
        continuation=dict(status),
    )
    status["status"] = "completed" if returncode == 0 else "invalid"
    store.write_json(status_path, status)
    final_result = load_json_object(run_dir / "result.json", "continued result")
    final_result["continuation"] = dict(status)
    store.write_json(run_dir / "result.json", final_result)
    return returncode


def cmd_continue_steps(args: argparse.Namespace) -> int:
    from ..catalog import ConfigCatalog
    from ..results import collect_suite, write_summaries
    from ..suite import parse_limit

    ensure_parser_defaults(args, add_continue_steps_arguments)
    if not hasattr(args, "repo_root"):
        args.repo_root = "."

    if args.backend not in {"docker", "e2b"}:
        raise SystemExit("continue-steps requires --backend docker or e2b")
    if args.cell_run_dir:
        return _continue_steps_cell(args)

    root = Path(args.repo_root).resolve()
    suite_dir = root / "runs" / args.run_id
    suite_path = suite_dir / "suite.json"
    suite = load_json_object(suite_path, "suite manifest")
    if suite.get("backend") != args.backend:
        raise SystemExit(
            f"source suite backend differs from continuation backend: "
            f"{suite.get('backend')} != {args.backend}"
        )
    invocation = suite.get("invocation") or {}
    if args.fixed_meta_agent is not None:
        check_fixed_meta_agent_symmetry(
            invocation, {"fixed_meta_agent": bool(args.fixed_meta_agent)}
        )
    rows = suite.get("cells")
    if not isinstance(rows, list) or not rows:
        raise SystemExit("source suite contains no cells")
    catalog = ConfigCatalog.load(catalog_root(root))
    if args.backend == "e2b" and not os.environ.get("E2B_API_KEY", "").strip():
        raise SystemExit("E2B continuation requires E2B_API_KEY")

    def launch(row: dict[str, Any]) -> dict[str, Any]:
        cell_dir = suite_dir / "cells" / row["bench"] / row["model"] / row["agent"]
        attempts = sorted(
            (path for path in (cell_dir / "attempts").glob("*") if path.is_dir()),
            key=lambda path: int(path.name) if path.name.isdigit() else -1,
        )
        if not attempts:
            raise RuntimeError(f"no retained attempt for {cell_dir}")
        attempt = attempts[-1]
        endpoint = catalog.models[row["model"]].resolve_endpoint()
        command = [
            sys.executable,
            "-m",
            "rsibench.cli",
            "--repo-root",
            str(root),
            "continue-steps",
            "--run-id",
            args.run_id,
            "--from-step",
            str(args.from_step),
            "--total-steps",
            str(args.total_steps),
            "--backend",
            args.backend,
            "--_cell-run-dir",
            str(attempt),
            "--bench",
            row["bench"],
            "--model",
            row["model"],
            "--agent",
            row["agent"],
        ]
        if args.fixed_meta_agent is True:
            command.append("--fixed-meta-agent")
        elif args.fixed_meta_agent is False:
            command.append("--no-fixed-meta-agent")
        log = cell_dir / "logs" / f"continue-step{args.from_step}-to{args.total_steps}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        environment = suite_cell_environment(endpoint)
        with log.open("w", encoding="utf-8") as fh:
            completed = subprocess.run(
                command, env=environment, stdout=fh, stderr=subprocess.STDOUT
            )
        value = dict(row)
        value.update(
            status="completed" if completed.returncode == 0 else "failed",
            returncode=completed.returncode,
            reason="" if completed.returncode == 0 else f"continue rc={completed.returncode}",
        )
        for artifact in (
            "result.json",
            "config.resolved.json",
            "provenance.json",
            "splits.resolved.json",
            "training-schedule.json",
            "best_harness.json",
            "test-evaluation-artifacts.json",
        ):
            source = attempt / artifact
            if source.is_file():
                shutil.copy2(source, cell_dir / artifact)
        return value

    worker_count = parse_limit(args.max_parallel, total=len(rows))
    completed_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(worker_count, len(rows))) as pool:
        futures = [pool.submit(launch, row) for row in rows]
        for future in as_completed(futures):
            completed_rows.append(future.result())
    completed_rows.sort(key=lambda row: (row["bench"], row["model"], row["agent"]))
    suite["cells"] = completed_rows
    suite["continuation"] = {
        "from_step": args.from_step,
        "total_steps": args.total_steps,
    }
    suite_path.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    write_summaries(suite_dir, collect_suite(suite_dir))
    return 0 if all(row["status"] == "completed" for row in completed_rows) else 1
