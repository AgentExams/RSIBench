"""Out-of-distribution (OOD) transfer evaluation for frozen best harnesses."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from .artifacts import create_run_dir
from .cli_cmds._common import (
    catalog_root,
    ensure_parser_defaults,
    resolve_run_split_path,
    resolve_suite_backends,
    runtime_environment_name,
    setup_meta_agent_endpoint,
    split_tasks,
    validate_agent_runtime,
)
from .cli_cmds.ood import add_ood_arguments
from .config import RunConfig
from .evaluator import (
    EvaluationOutcome,
    EvaluationOutcomeKey,
    evaluate_harness,
    infrastructure_attempt_summary,
    reaggregate_evaluation,
)
from .failure_policy import FailureDisposition, classify_failure, is_infrastructure_failure
from .harness_layout import HarnessLayout, normalize_agent_name
from .held_out_usage import held_out_test_endpoint_usage
from .pi_source.runtime import config_for_pi_source_runtime, read_pi_source_runtime
from .round_resume import RoundResumeValidationError, harness_tree_sha256
from .shared_modules import SHARED_CONTRACT_MARKER, inspect_shared_modules
from .types import Evaluation, InfrastructureAttempt, TaskScore


_CHECKPOINT_SCHEMA_VERSION = 1


class OodValidationError(ValueError):
    """Raised when OOD matrix planning or source checkpoint provenance fails closed."""


@dataclass(frozen=True)
class OodCellPlan:
    source_bench: str
    target_bench: str
    model: str
    agent: str
    backend: str
    environment_type: str


@dataclass(frozen=True)
class OodMatrixPlan:
    source_run: str
    model: str
    agent: str
    backend: str
    source_benches: tuple[str, ...]
    target_benches: tuple[str, ...]
    cells: tuple[OodCellPlan, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "source_run": self.source_run,
            "model": self.model,
            "agent": self.agent,
            "backend": self.backend,
            "source_benches": list(self.source_benches),
            "target_benches": list(self.target_benches),
            "cells": [asdict(cell) for cell in self.cells],
        }


@dataclass(frozen=True)
class SourceCheckpointBundle:
    source_bench: str
    model: str
    agent: str
    cell_dir: Path
    a0_dir: Path
    a_last_dir: Path
    a0_round: int
    a_last_round: int
    generation: int
    pi_source_mode: bool
    provenance: dict[str, Any]
    a0_runtime: dict[str, Any] | None = None
    a_last_runtime: dict[str, Any] | None = None


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _read_json_dict(path: Path, label: str, *, required: bool = False) -> dict[str, Any] | None:
    if not path.is_file():
        if required:
            raise OodValidationError(f"missing {label}: {path}")
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise OodValidationError(f"invalid {label} at {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise OodValidationError(f"{label} must be a JSON object: {path}")
    return value


def plan_ood_matrix(
    catalog: Any,
    *,
    source_run: str,
    model: str,
    agent: str,
    source_benches: Sequence[str] | None = None,
    target_benches: Sequence[str] | None = None,
    backend: str | None = "auto",
) -> OodMatrixPlan:
    """Validate OOD matrix arguments and build a static source -> target plan."""
    run_name = str(source_run or "").strip()
    if not run_name:
        raise OodValidationError("--source-run must not be empty")
    if model not in catalog.models:
        raise OodValidationError(f"unknown model {model!r}")
    if agent not in catalog.agents:
        raise OodValidationError(f"unknown agent {agent!r}")
    if agent not in catalog.models[model].agents:
        raise OodValidationError(
            f"agent {agent!r} is not allowed for model {model!r}"
        )

    sources = tuple(source_benches) if source_benches else tuple(sorted(catalog.benches))
    targets = tuple(target_benches) if target_benches else tuple(sorted(catalog.benches))
    unknown = (set(sources) | set(targets)) - set(catalog.benches)
    if unknown:
        raise OodValidationError(f"unknown benchmark(s): {sorted(unknown)}")

    backend_name, backend_by_bench = resolve_suite_backends(
        catalog, backend, set(targets)
    )
    cells: list[OodCellPlan] = []
    for source in sources:
        for target in targets:
            target_backend = backend_by_bench[target]
            env_type = runtime_environment_name(target_backend)
            cells.append(
                OodCellPlan(
                    source_bench=source,
                    target_bench=target,
                    model=model,
                    agent=agent,
                    backend=target_backend.name,
                    environment_type=env_type,
                )
            )
    return OodMatrixPlan(
        source_run=run_name,
        model=model,
        agent=agent,
        backend=backend_name,
        source_benches=sources,
        target_benches=targets,
        cells=tuple(cells),
    )


def _check_expected_identity(
    *,
    label: str,
    agent_value: Any = None,
    model_value: Any = None,
    bench_value: Any = None,
    expected_agent: str,
    expected_model: str,
    expected_bench: str,
) -> None:
    if agent_value is not None and str(agent_value).strip():
        try:
            normalized = normalize_agent_name(str(agent_value).strip())
        except ValueError as exc:
            raise OodValidationError(f"{label} has invalid agent {agent_value!r}") from exc
        if normalized != expected_agent:
            raise OodValidationError(
                f"{label} agent mismatch: expected {expected_agent!r}, got {normalized!r}"
            )
    if model_value is not None and str(model_value).strip():
        if str(model_value).strip() != expected_model:
            raise OodValidationError(
                f"{label} model mismatch: expected {expected_model!r}, got {model_value!r}"
            )
    if bench_value is not None and str(bench_value).strip():
        if str(bench_value).strip() != expected_bench:
            raise OodValidationError(
                f"{label} bench mismatch: expected {expected_bench!r}, got {bench_value!r}"
            )


def validate_source_checkpoint_provenance(
    source_cell_dir: Path | str,
    *,
    expected_bench: str,
    expected_model: str,
    expected_agent: str,
) -> SourceCheckpointBundle:
    """Validate frozen source A0/A_last checkpoints and fail closed on mismatch."""
    try:
        canonical_agent = normalize_agent_name(expected_agent)
    except ValueError as exc:
        raise OodValidationError(str(exc)) from exc

    cell_dir = Path(source_cell_dir).resolve()
    if not cell_dir.is_dir():
        raise OodValidationError(f"frozen source checkpoint dir is missing: {cell_dir}")

    a0_dir = cell_dir / "agent_r0"
    if not a0_dir.is_dir():
        raise OodValidationError(f"frozen source A0 checkpoint is missing: {a0_dir}")

    best_meta = _read_json_dict(cell_dir / "best_harness.json", "best_harness.json")
    result_meta = _read_json_dict(cell_dir / "result.json", "result.json")
    resolved_cfg = _read_json_dict(cell_dir / "config.resolved.json", "config.resolved.json")
    provenance = _read_json_dict(
        cell_dir / "provenance.json", "provenance.json", required=True
    )
    assert provenance is not None

    schema_version = provenance.get("schema_version")
    if schema_version is not None and schema_version != 1:
        raise OodValidationError(
            f"unsupported provenance schema_version {schema_version!r} in {cell_dir}"
        )

    prov_cfg = provenance.get("config")
    if prov_cfg is not None and not isinstance(prov_cfg, dict):
        raise OodValidationError(f"provenance.config must be an object in {cell_dir}")
    if prov_cfg is not None:
        _check_expected_identity(
            label="provenance.config",
            agent_value=prov_cfg.get("harness_name"),
            model_value=prov_cfg.get("model"),
            bench_value=prov_cfg.get("task_source"),
            expected_agent=canonical_agent,
            expected_model=expected_model,
            expected_bench=expected_bench,
        )
    if resolved_cfg is not None:
        _check_expected_identity(
            label="config.resolved.json",
            agent_value=resolved_cfg.get("harness_name"),
            model_value=resolved_cfg.get("model"),
            bench_value=resolved_cfg.get("task_source"),
            expected_agent=canonical_agent,
            expected_model=expected_model,
            expected_bench=expected_bench,
        )
        if prov_cfg is not None:
            for key in ("model", "harness_name", "pi_source_mode"):
                if (
                    key in prov_cfg
                    and key in resolved_cfg
                    and prov_cfg[key] != resolved_cfg[key]
                ):
                    raise OodValidationError(
                        f"provenance.config.{key} disagrees with config.resolved.json in {cell_dir}"
                    )
    if result_meta is not None:
        _check_expected_identity(
            label="result.json",
            agent_value=result_meta.get("agent"),
            model_value=result_meta.get("model"),
            bench_value=result_meta.get("bench"),
            expected_agent=canonical_agent,
            expected_model=expected_model,
            expected_bench=expected_bench,
        )

    # Locate A_last checkpoint.
    a_last_round = 0
    generation = 0
    if best_meta is not None:
        raw_round = best_meta.get("source_round", best_meta.get("source_step", 0))
        a_last_round = int(raw_round or 0)
        generation = int(best_meta.get("generation", 0) or 0)
    elif result_meta is not None:
        accepted = (
            result_meta.get("accepted_rounds")
            or result_meta.get("accepted_steps")
            or []
        )
        if isinstance(accepted, list) and accepted:
            a_last_round = int(accepted[-1])
            generation = len(accepted)

    best_harness_dir = cell_dir / "best_harness"
    round_snapshot_dir = cell_dir / f"agent_r{a_last_round}"
    if best_harness_dir.is_dir():
        a_last_dir = best_harness_dir
    elif round_snapshot_dir.is_dir():
        a_last_dir = round_snapshot_dir
    else:
        raise OodValidationError(
            f"frozen source A_last checkpoint is missing: {best_harness_dir}"
        )

    # Verify harness layout agent identity on both endpoints.
    for endpoint_label, endpoint_dir in (("A0", a0_dir), ("A_last", a_last_dir)):
        try:
            layout = HarnessLayout.from_dir(endpoint_dir)
        except ValueError as exc:
            raise OodValidationError(
                f"invalid frozen {endpoint_label} harness at {endpoint_dir}: {exc}"
            ) from exc
        if layout.agent != canonical_agent:
            raise OodValidationError(
                f"{endpoint_label} harness agent mismatch: expected {canonical_agent!r}, "
                f"got {layout.agent!r} ({endpoint_dir})"
            )
        if (endpoint_dir / SHARED_CONTRACT_MARKER).is_file():
            shared = inspect_shared_modules(endpoint_dir)
            if not shared.ok:
                raise OodValidationError(
                    f"{endpoint_label} shared-module contract invalid: "
                    + "; ".join(shared.diagnostics)
                )
            if shared.agent != canonical_agent:
                raise OodValidationError(
                    f"{endpoint_label} shared-module agent mismatch: {shared.agent!r}"
                )

    pi_source_prov = provenance.get("pi_source_evolution")
    if pi_source_prov is not None and not isinstance(pi_source_prov, dict):
        raise OodValidationError("provenance.pi_source_evolution must be an object")

    a0_has_runtime = (a0_dir / "workspace/.rsibench/pi-source-runtime.json").is_file()
    a_last_has_runtime = (a_last_dir / "workspace/.rsibench/pi-source-runtime.json").is_file()
    cfg_pi_source = bool(
        (prov_cfg or {}).get("pi_source_mode")
        or (resolved_cfg or {}).get("pi_source_mode")
    )
    pi_source_mode = bool(pi_source_prov) or cfg_pi_source or a0_has_runtime or a_last_has_runtime

    a0_runtime_json: dict[str, Any] | None = None
    a_last_runtime_json: dict[str, Any] | None = None
    if pi_source_mode:
        if canonical_agent != "pi":
            raise OodValidationError(
                f"Pi source provenance requires agent='pi', got {canonical_agent!r}"
            )
        if isinstance(pi_source_prov, dict):
            prov_meta_agent = pi_source_prov.get("meta_agent")
            if prov_meta_agent is not None and str(prov_meta_agent) != "pi":
                raise OodValidationError(
                    f"pi_source_evolution meta_agent mismatch: {prov_meta_agent!r}"
                )
        try:
            a0_binding = read_pi_source_runtime(a0_dir)
            a_last_binding = read_pi_source_runtime(a_last_dir)
        except Exception as exc:
            raise OodValidationError(
                f"invalid Pi source runtime checkpoint in {cell_dir}: {exc}"
            ) from exc
        if a0_binding is None or a_last_binding is None:
            raise OodValidationError(
                f"Pi source run is missing fail-closed runtime marker in {cell_dir}"
            )
        if a0_binding.generation != 0:
            raise OodValidationError(
                f"A0 Pi source runtime must have generation=0, got {a0_binding.generation}"
            )
        if isinstance(pi_source_prov, dict) and pi_source_prov.get("upstream_commit"):
            expected_commit = str(pi_source_prov["upstream_commit"]).strip()
            if a0_binding.source_commit != expected_commit:
                raise OodValidationError(
                    "A0 Pi source commit disagrees with provenance.pi_source_evolution.upstream_commit"
                )
        if best_meta is not None and "generation" in best_meta:
            if a_last_binding.generation != generation:
                raise OodValidationError(
                    f"A_last Pi source runtime generation ({a_last_binding.generation}) "
                    f"disagrees with best_harness.json ({generation})"
                )
        a0_runtime_json = a0_binding.to_json()
        a_last_runtime_json = a_last_binding.to_json()

    return SourceCheckpointBundle(
        source_bench=expected_bench,
        model=expected_model,
        agent=canonical_agent,
        cell_dir=cell_dir,
        a0_dir=a0_dir,
        a_last_dir=a_last_dir,
        a0_round=0,
        a_last_round=a_last_round,
        generation=generation,
        pi_source_mode=pi_source_mode,
        provenance=provenance,
        a0_runtime=a0_runtime_json,
        a_last_runtime=a_last_runtime_json,
    )


def _endpoint_identity(
    *,
    endpoint_label: str,
    source_bench: str,
    target_bench: str,
    harness_sha256: str,
    task_id: str,
    repeat_index: int,
    cfg: RunConfig,
) -> dict[str, Any]:
    return {
        "endpoint": endpoint_label,
        "source_bench": source_bench,
        "target_bench": target_bench,
        "harness_sha256": harness_sha256,
        "task_id": task_id,
        "repeat_index": int(repeat_index),
        "model": cfg.model,
        "model_id": str(cfg.model_id),
        "agent": cfg.agent,
        "backend": cfg.harbor_environment_type,
        "test_rollouts_per_task": cfg.test_rollouts_per_task,
        "task_token_budget": cfg.task_token_budget,
        "lambda": float(cfg.lam),
        "rho": float(cfg.rho),
        "prices": _json_safe(cfg.prices),
    }


def _endpoint_checkpoint_path(
    root: Path, *, endpoint_label: str, task_id: str, repeat_index: int
) -> Path:
    slug = hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:16]
    return root / endpoint_label / f"task-{slug}.repeat-{repeat_index:03d}.json"


def _write_endpoint_checkpoint(
    path: Path, *, identity: dict[str, Any], outcome: EvaluationOutcome
) -> None:
    score, attempts = outcome
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {
                "schema_version": _CHECKPOINT_SCHEMA_VERSION,
                "identity": identity,
                "score": _json_safe(asdict(score)),
                "infra_attempts": _json_safe([asdict(a) for a in attempts]),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_endpoint_checkpoint(
    path: Path, *, identity: dict[str, Any]
) -> tuple[EvaluationOutcome | None, list[InfrastructureAttempt]]:
    if not path.is_file():
        return None, []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != _CHECKPOINT_SCHEMA_VERSION:
            return None, []
        if payload.get("identity") != identity:
            return None, []
        score = TaskScore(**payload["score"])
        attempts = [
            InfrastructureAttempt(**row) for row in payload.get("infra_attempts", [])
        ]
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None, []
    for detail in (score.error, score.agent_error):
        if detail and is_infrastructure_failure(str(detail)):
            return None, attempts
    return (score, attempts), []


def _evaluate_frozen_endpoint(
    *,
    endpoint_label: str,
    harness_dir: Path,
    source_bench: str,
    target_bench: str,
    test_tasks: Sequence[object],
    cfg: RunConfig,
    checkpoint_root: Path,
) -> tuple[Evaluation, dict[str, Any]]:
    endpoint_cfg, _binding = config_for_pi_source_runtime(harness_dir, cfg)
    try:
        harness_sha256 = harness_tree_sha256(harness_dir)
    except RoundResumeValidationError:
        harness_sha256 = "empty-stub"

    repeats = max(1, endpoint_cfg.test_rollouts_per_task)
    identities: dict[EvaluationOutcomeKey, dict[str, Any]] = {}
    checkpoints: dict[EvaluationOutcomeKey, Path] = {}
    resumed: dict[EvaluationOutcomeKey, EvaluationOutcome] = {}
    prior_attempts: dict[EvaluationOutcomeKey, list[InfrastructureAttempt]] = {}

    for task in test_tasks:
        task_id = task.task_id
        for repeat_index in range(repeats):
            key = (task_id, repeat_index)
            identity = _endpoint_identity(
                endpoint_label=endpoint_label,
                source_bench=source_bench,
                target_bench=target_bench,
                harness_sha256=harness_sha256,
                task_id=task_id,
                repeat_index=repeat_index,
                cfg=endpoint_cfg,
            )
            checkpoint = _endpoint_checkpoint_path(
                checkpoint_root,
                endpoint_label=endpoint_label,
                task_id=task_id,
                repeat_index=repeat_index,
            )
            identities[key] = identity
            checkpoints[key] = checkpoint
            outcome, history = _load_endpoint_checkpoint(checkpoint, identity=identity)
            if outcome is not None:
                resumed[key] = outcome
            elif history:
                prior_attempts[key] = history

    def persist(key: EvaluationOutcomeKey, outcome: EvaluationOutcome) -> None:
        _write_endpoint_checkpoint(
            checkpoints[key], identity=identities[key], outcome=outcome
        )

    evaluation = evaluate_harness(
        harness_dir,
        list(test_tasks),
        endpoint_cfg,
        resume_outcomes=resumed,
        prior_infra_attempts=prior_attempts,
        outcome_callback=persist,
    )
    summary = {
        "endpoint": endpoint_label,
        "harness_sha256": harness_sha256,
        "logical_cell_count": len(identities),
        "reused_clean_cell_count": len(resumed),
        "evaluated_cell_count": len(identities) - len(resumed),
    }
    return evaluation, summary


def _normalize_ood_price_table(raw_prices: Any) -> dict[str, Any] | None:
    """Normalize catalog pricing dicts (`input`, `output`, `cacheRead`, `cacheWrite`) for held-out usage reporting."""
    if not isinstance(raw_prices, dict) or not raw_prices:
        return None
    out: dict[str, Any] = {}
    for model_name, entry in raw_prices.items():
        if not isinstance(entry, dict):
            continue
        if "input_usd_per_million" in entry and "output_usd_per_million" in entry:
            out[str(model_name)] = dict(entry)
            continue
        if "input" in entry and "output" in entry:
            input_rate = float(entry["input"])
            output_rate = float(entry["output"])
            out[str(model_name)] = {
                "model": str(model_name),
                "input_usd_per_million": input_rate,
                "cached_input_usd_per_million": float(
                    entry.get("cacheRead", input_rate)
                ),
                "cache_write_usd_per_million": float(
                    entry.get("cacheWrite", input_rate)
                ),
                "output_usd_per_million": output_rate,
                "long_context_input_threshold": int(
                    entry.get("long_context_input_threshold", 10**18)
                ),
                "long_context_input_multiplier": float(
                    entry.get("long_context_input_multiplier", 1.0)
                ),
                "long_context_output_multiplier": float(
                    entry.get("long_context_output_multiplier", 1.0)
                ),
            }
    return out or None


def _validate_a0_score(value: Any, label: str) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise OodValidationError(f"{label} must be a finite number in [0, 1]")
    return float(value)


def evaluate_frozen_ood_pair(
    bundle: SourceCheckpointBundle,
    *,
    target_bench: str,
    test_tasks: Sequence[object],
    a0_score: float,
    cfg: RunConfig,
    pair_dir: Path | str,
    repeats: int | None = None,
) -> dict[str, Any]:
    """Evaluate the frozen source harness against the saved target A0 score."""
    a0_score = _validate_a0_score(a0_score, f"target {target_bench!r} A0 score")
    task_list = list(test_tasks)
    if not task_list:
        raise OodValidationError(f"target benchmark {target_bench!r} has no test tasks")

    root = Path(pair_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    effective_repeats = max(1, repeats if repeats is not None else cfg.test_rollouts_per_task)
    pair_cfg = copy.copy(cfg)
    pair_cfg.test_rollouts_per_task = effective_repeats
    pair_cfg.condition = "no_update"
    pair_cfg.num_steps = 0
    pair_cfg.harbor_trials_dir = str(root / "trials")

    checkpoint_root = root / "checkpoints"
    eval_a_last, ckpt_a_last = _evaluate_frozen_endpoint(
        endpoint_label="A_last",
        harness_dir=bundle.a_last_dir,
        source_bench=bundle.source_bench,
        target_bench=target_bench,
        test_tasks=task_list,
        cfg=pair_cfg,
        checkpoint_root=checkpoint_root,
    )

    invalid_task_ids = sorted(eval_a_last.invalid_tasks())
    if invalid_task_ids:
        eval_a_last = reaggregate_evaluation(
            eval_a_last, pair_cfg, excluded_task_ids=set(invalid_task_ids)
        )

    invalid_reasons: list[str] = []
    contaminated = eval_a_last.infra_contaminated_tasks()
    if contaminated:
        invalid_reasons.append(
            f"A_last infrastructure-contaminated tasks: {', '.join(contaminated)}"
        )
    for score in eval_a_last.scores:
        if classify_failure(score.error) is FailureDisposition.INFRA_FATAL:
            invalid_reasons.append(
                f"A_last fatal provider error on {score.task_id}: {score.error}"
            )
            break

    usage = held_out_test_endpoint_usage(
        eval_a_last,
        model=pair_cfg.model,
        price_table=_normalize_ood_price_table(pair_cfg.prices),
    )
    loaded_score = float(eval_a_last.value)
    backend_name = pair_cfg.harbor_environment_type
    result_payload: dict[str, Any] = {
        "schema_version": 2,
        "source_bench": bundle.source_bench,
        "target_bench": target_bench,
        "model": bundle.model,
        "agent": bundle.agent,
        "backend": backend_name,
        "environment_type": backend_name,
        "pi_source_mode": bundle.pi_source_mode,
        "source_generation": bundle.generation,
        "source_round": bundle.a_last_round,
        "n_test": len(task_list),
        "rollouts_per_task": effective_repeats,
        "a0_score": a0_score,
        "loaded_score": loaded_score,
        "lift": loaded_score - a0_score,
        "reward_A_last": eval_a_last.mean_reward,
        "scored_task_count_A_last": eval_a_last.scored_task_count,
        "invalid_task_ids": invalid_task_ids,
        "per_task_A_last": eval_a_last.rewards_by_task(),
        "tokens_A_last": eval_a_last.total_tokens,
        "total_tokens": eval_a_last.total_tokens,
        "held_out_test_usage": {
            "scope": "held_out_test_A_last_only",
            "a_last": usage,
        },
        "infra_observability": {
            "A_last": infrastructure_attempt_summary(eval_a_last),
        },
        "checkpoints": {"A_last": ckpt_a_last},
        "invalid": bool(invalid_reasons),
        "invalid_reason": "; ".join(invalid_reasons),
        "status": "failed" if invalid_reasons else "completed",
    }
    temporary = (root / "result.json").with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(result_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(root / "result.json")
    return result_payload


def _resolve_source_cell_dir(
    source_suite: Path,
    *,
    source_bench: str,
    model: str,
    agent: str,
    total_sources: int,
) -> Path:
    cell_dir = source_suite / "cells" / source_bench / model / agent
    if cell_dir.is_dir():
        return cell_dir
    if total_sources == 1 and (source_suite / "provenance.json").is_file():
        return source_suite
    raise OodValidationError(
        f"frozen source checkpoint dir is missing for {source_bench}/{model}/{agent}: {cell_dir}"
    )


def run_ood(args: Any) -> int:
    """Execute or dry-run an OOD evaluation matrix across frozen source checkpoints."""
    from .catalog import ConfigCatalog
    from .preflight.bench_readiness import selected_bench_readiness_issues
    from .preflight.model_preflight import preflight_models
    from .providers import get_provider

    ensure_parser_defaults(args, add_ood_arguments)
    args.repo_root = args.repo_root if hasattr(args, "repo_root") else "."
    root = Path(args.repo_root).resolve()
    catalog = ConfigCatalog.load(catalog_root(root))
    try:
        plan = plan_ood_matrix(
            catalog,
            source_run=args.source_run,
            model=args.model,
            agent=args.agent,
            source_benches=args.source_bench,
            target_benches=args.target_bench,
            backend=args.backend,
        )
    except OodValidationError as exc:
        raise SystemExit(str(exc)) from exc

    if args.dry_run:
        print("DRY RUN ood: no source suite, API, or E2B access will be attempted.")
        print(
            f"  source-run={plan.source_run} model={plan.model} agent={plan.agent} "
            f"backend={plan.backend}"
        )
        for cell in plan.cells:
            print(
                f"  {cell.source_bench} -> {cell.target_bench} "
                f"backend={cell.backend} action=evaluate"
            )
        print(f"Planned OOD cells: {len(plan.cells)}")
        return 0

    source_suite = root / "runs" / plan.source_run
    if not source_suite.is_dir():
        raise SystemExit(f"source run directory is missing: {source_suite}")

    bundles: dict[str, SourceCheckpointBundle] = {}
    for source_bench in plan.source_benches:
        try:
            cell_dir = _resolve_source_cell_dir(
                source_suite,
                source_bench=source_bench,
                model=plan.model,
                agent=plan.agent,
                total_sources=len(plan.source_benches),
            )
            bundles[source_bench] = validate_source_checkpoint_provenance(
                cell_dir,
                expected_bench=source_bench,
                expected_model=plan.model,
                expected_agent=plan.agent,
            )
        except OodValidationError as exc:
            raise SystemExit(str(exc)) from exc

    target_a0_scores: dict[str, float] = {}
    for target_bench in plan.target_benches:
        cell_key = f"{target_bench}/{plan.model}/{plan.agent}"
        path = source_suite / "cells" / cell_key / "result.json"
        label = f"target baseline for {cell_key}"
        try:
            result = _read_json_dict(path, label, required=True)
            target_a0_scores[target_bench] = _validate_a0_score(
                result.get("V_test_A0"), f"{label} V_test_A0 at {path}"
            )
        except OodValidationError as exc:
            raise SystemExit(str(exc)) from exc

    readiness_mode = args.readiness
    readiness = selected_bench_readiness_issues(
        root,
        [catalog.benches[name] for name in plan.target_benches],
        readiness=readiness_mode,
    )
    if readiness:
        lines = [
            f"{bench}: {issue}"
            for bench, issues in sorted(readiness.items())
            for issue in issues
        ]
        raise SystemExit("OOD benchmark readiness failed:\n  - " + "\n  - ".join(lines))

    model_cfg = catalog.models[plan.model]
    check = preflight_models([model_cfg])[plan.model]
    if not check.ok:
        raise SystemExit(f"model preflight failed: {check.error}")

    if any(cell.environment_type == "e2b" for cell in plan.cells):
        if not os.environ.get("E2B_API_KEY", "").strip():
            raise SystemExit("OOD E2B runs require E2B_API_KEY")

    _, backend_by_bench = resolve_suite_backends(
        catalog, args.backend, set(plan.target_benches)
    )
    agent_cfg = catalog.agents[plan.agent]
    target_tasks_by_bench: dict[str, list[object]] = {}
    target_cfg_by_bench: dict[str, RunConfig] = {}
    requested_repeats = args.test_rollouts_per_task
    shuffle_seed = args.shuffle_seed
    endpoint = model_cfg.resolve_endpoint()

    for target_bench in plan.target_benches:
        bench_cfg = catalog.benches[target_bench]
        backend_cfg = backend_by_bench[target_bench]
        split_path = resolve_run_split_path(
            root, bench_cfg, args, readiness_mode=readiness_mode
        )
        provider = get_provider(bench_cfg.provider)
        tasks_list = provider.tasks(root=str(root / bench_cfg.tasks))
        tasks_map = {t.task_id: t for t in tasks_list}
        _train_ids, test_ids = split_tasks(tasks_map, split_path)
        test_limit = int(bench_cfg.values.get("test-size", len(test_ids)))
        if not 0 < test_limit <= len(test_ids):
            raise SystemExit(
                f"OOD target benchmark {target_bench!r} has invalid test size: "
                f"requested={test_limit} available={len(test_ids)}"
            )
        target_tasks_by_bench[target_bench] = [
            tasks_map[tid] for tid in sorted(test_ids[:test_limit])
        ]

        cfg = RunConfig.from_cell(
            bench_cfg,
            model_cfg,
            agent_cfg,
            backend_cfg,
            num_steps=0,
            condition="no_update",
            select="test",
            shuffle_seed=shuffle_seed,
            test_rollouts_per_task=requested_repeats,
        )
        setup_meta_agent_endpoint(cfg, endpoint)
        if all(b.pi_source_mode for b in bundles.values()):
            cfg.pi_source_mode = True
            cfg.pi_source_runtime_package = True
        if runtime_environment_name(backend_cfg) == "e2b":
            from .runtime_budget import resolve_runtime_budget

            budget = resolve_runtime_budget(bench_cfg, root, cfg, split_file=split_path)
            cfg.e2b_sandbox_timeout = budget.longest_continuous_sandbox.seconds
        validate_agent_runtime(plan.agent, cfg)
        target_cfg_by_bench[target_bench] = cfg

    run_id = args.run_id or (
        f"ood_{plan.source_run}_{datetime.now():%Y%m%d_%H%M%S}"
    )
    run_dir = root / "runs" / run_id
    create_run_dir(run_dir)

    def _run_pair(cell: OodCellPlan) -> dict[str, Any]:
        pair_dir = run_dir / "cells" / cell.source_bench / cell.target_bench
        payload = evaluate_frozen_ood_pair(
            bundles[cell.source_bench],
            target_bench=cell.target_bench,
            test_tasks=target_tasks_by_bench[cell.target_bench],
            a0_score=target_a0_scores[cell.target_bench],
            cfg=target_cfg_by_bench[cell.target_bench],
            pair_dir=pair_dir,
            repeats=requested_repeats,
        )
        payload["result"] = str((pair_dir / "result.json").relative_to(run_dir).as_posix())
        return payload

    max_parallel = max(1, args.max_parallel)
    workers = max(1, min(max_parallel, len(plan.cells)))
    rows: list[dict[str, Any]] = []
    if workers == 1 or len(plan.cells) <= 1:
        for cell in plan.cells:
            rows.append(_run_pair(cell))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_pair, cell): cell for cell in plan.cells}
            for future in as_completed(futures):
                rows.append(future.result())

    rows.sort(key=lambda row: (row["source_bench"], row["target_bench"]))
    manifest = {
        "schema_version": 2,
        "run_id": run_id,
        "source_run": plan.source_run,
        "model": plan.model,
        "agent": plan.agent,
        "backend": plan.backend,
        "readiness": readiness_mode,
        "results": rows,
        "summary": {
            "total_pairs": len(rows),
            "completed_pairs": sum(1 for row in rows if row["status"] == "completed"),
            "failed_pairs": sum(1 for row in rows if row["status"] != "completed"),
        },
    }
    (run_dir / "ood_results.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    csv_fields = (
        "source_bench",
        "target_bench",
        "model",
        "agent",
        "backend",
        "environment_type",
        "pi_source_mode",
        "source_generation",
        "source_round",
        "status",
        "a0_score",
        "loaded_score",
        "lift",
        "reward_A_last",
        "n_test",
        "rollouts_per_task",
        "tokens_A_last",
        "total_tokens",
        "a_last_cost_usd",
        "invalid",
        "invalid_reason",
        "result",
    )
    with (run_dir / "ood_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()
        for row in rows:
            usage = row.get("held_out_test_usage") or {}
            flat = {
                **row,
                "a_last_cost_usd": (usage.get("a_last") or {}).get("cost_usd"),
            }
            writer.writerow({field: flat.get(field) for field in csv_fields})

    print(f"OOD matrix results: {run_dir}")
    return 0 if rows and all(row["status"] == "completed" for row in rows) else 1
