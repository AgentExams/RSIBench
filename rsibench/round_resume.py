"""Fail-closed checkpoints and crash recovery at round/phase boundaries."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from .artifacts import ArtifactStore
from .config import RunConfig
from .failure_policy import (
    FailureDisposition,
    classify_failure,
    is_infrastructure_failure,
    is_task_invalid_failure,
)
from .infra_retry import is_429_resume_eligible
from .meta_workspace import TrajRecord
from .provenance import _canonical_effective_config
from .training_batch import (
    TrainingBatchEvaluation,
    TrainingCellOutcome,
    training_evidence_from_json,
    training_evidence_to_json,
)
from .types import InfrastructureAttempt, RoundRecord, TaskScore


SCHEMA_VERSION = 2
TRAINING_CELL_SCHEMA_VERSION = 1
VALIDATION_CELL_SCHEMA_VERSION = 1

_BOUNDARY_FILES = (
    "meta_workspace/ledger.jsonl",
    "audit/ledger.full.jsonl",
    "training-evidence-current.json",
    "agent-current-activation.json",
)


class RoundResumeValidationError(ValueError):
    """A phase checkpoint or resume boundary cannot be safely reused."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    try:
        return _sha256_bytes(path.read_bytes())
    except OSError as exc:
        raise RoundResumeValidationError(
            f"cannot read checkpoint evidence {path}: {exc}"
        ) from exc


def harness_tree_sha256(root: Path | str) -> str:
    """Hash every regular harness file by path and content."""
    directory = Path(root)
    if not directory.is_dir():
        raise RoundResumeValidationError(
            f"harness directory is missing: {directory}"
        )
    digest = hashlib.sha256()
    files = [path for path in sorted(directory.rglob("*")) if path.is_file()]
    if not files:
        raise RoundResumeValidationError(
            f"harness contains no files: {directory}"
        )
    for path in files:
        relative = path.relative_to(directory).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def config_fingerprint(cfg: RunConfig | dict[str, Any]) -> str:
    value = cfg.to_json() if isinstance(cfg, RunConfig) else dict(cfg)
    return _sha256_bytes(_canonical_effective_config(value))


def _checkpoint_config_matches(
    checkpoint_sha256: str, expected_cfg: RunConfig | dict[str, Any]
) -> bool:
    """Accept the current config or an audited pre-resume checkpoint hash."""
    expected = {config_fingerprint(expected_cfg)}
    if isinstance(expected_cfg, RunConfig) and expected_cfg._resume_checkpoint_config_sha256:
        expected.add(expected_cfg._resume_checkpoint_config_sha256)
    return checkpoint_sha256 in expected


def provenance_fingerprint(value: dict[str, Any]) -> str:
    return _sha256_bytes(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    )


def _fixed_meta_agent_flag(value: RunConfig | Mapping[str, Any]) -> bool:
    if isinstance(value, Mapping):
        return bool(value.get("fixed_meta_agent", False))
    return value.fixed_meta_agent


def verify_fixed_meta_agent_symmetry(
    stored_config: Mapping[str, Any] | None,
    current_cfg: RunConfig | Mapping[str, Any],
    *,
    stored_provenance: Mapping[str, Any] | None = None,
    current_provenance: Mapping[str, Any] | None = None,
) -> bool:
    """Enforce symmetric (bidirectional) ``fixed_meta_agent`` verification.

    Resuming a ``fixed_meta_agent=False`` run with ``fixed_meta_agent=True``
    OR resuming a ``fixed_meta_agent=True`` run with ``fixed_meta_agent=False``
    must both fail closed.
    """
    current_flag = _fixed_meta_agent_flag(current_cfg)
    stored_flag: bool | None = None
    if stored_config is not None:
        stored_flag = _fixed_meta_agent_flag(stored_config)
        if stored_flag != current_flag:
            raise RoundResumeValidationError(
                "resumable fixed_meta_agent mismatch: "
                f"stored={stored_flag!r}, resumed={current_flag!r}"
            )

    for label, prov in (
        ("stored", stored_provenance),
        ("current", current_provenance),
    ):
        if not isinstance(prov, Mapping):
            continue
        pi_evol = prov.get("pi_source_evolution")
        if not isinstance(pi_evol, Mapping):
            continue
        expected_flag = current_flag if label == "current" or stored_flag is None else stored_flag
        if "fixed_meta_agent" in pi_evol:
            prov_flag = bool(pi_evol.get("fixed_meta_agent"))
            if prov_flag != expected_flag:
                raise RoundResumeValidationError(
                    f"{label} provenance fixed_meta_agent={prov_flag!r} "
                    f"disagrees with expected {expected_flag!r}"
                )
        if "meta_runtime_follows_accepted_generation" in pi_evol:
            follows = bool(pi_evol.get("meta_runtime_follows_accepted_generation"))
            if follows != (not expected_flag):
                raise RoundResumeValidationError(
                    f"{label} provenance meta_runtime_follows_accepted_generation="
                    f"{follows!r} disagrees with fixed_meta_agent={expected_flag!r}"
                )
    if (
        isinstance(stored_provenance, Mapping)
        and isinstance(current_provenance, Mapping)
        and isinstance(stored_provenance.get("pi_source_evolution"), Mapping)
        and isinstance(current_provenance.get("pi_source_evolution"), Mapping)
    ):
        stored_prov_flag = bool(
            stored_provenance["pi_source_evolution"].get(
                "fixed_meta_agent",
                not stored_provenance["pi_source_evolution"].get(
                    "meta_runtime_follows_accepted_generation", True
                ),
            )
        )
        current_prov_flag = bool(
            current_provenance["pi_source_evolution"].get(
                "fixed_meta_agent",
                not current_provenance["pi_source_evolution"].get(
                    "meta_runtime_follows_accepted_generation", True
                ),
            )
        )
        if stored_prov_flag != current_prov_flag:
            raise RoundResumeValidationError(
                "resumable provenance fixed_meta_agent mismatch: "
                f"stored={stored_prov_flag!r}, resumed={current_prov_flag!r}"
            )
    return current_flag


def validate_resume_provenance(
    stored_provenance: Mapping[str, Any],
    current_provenance: Mapping[str, Any],
    *,
    allow_infra_patch_resume: bool = False,
    config_drift: Mapping[str, Any] | None = None,
    stored_config: Mapping[str, Any] | None = None,
    current_cfg: RunConfig | Mapping[str, Any] | None = None,
    stable_fields: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Fail closed on ``code_sha256`` / provenance drift unless explicitly allowed.

    Records both ``stored_code_sha256`` and ``resumed_code_sha256`` in the
    returned audit dictionary.
    """
    if current_cfg is not None:
        verify_fixed_meta_agent_symmetry(
            stored_config,
            current_cfg,
            stored_provenance=stored_provenance,
            current_provenance=current_provenance,
        )

    if stable_fields is not None:
        changed = sorted(
            key
            for key in stable_fields
            if stored_provenance.get(key) != current_provenance.get(key)
        )
    else:
        changed = sorted(
            key
            for key in set(stored_provenance) | set(current_provenance)
            if stored_provenance.get(key) != current_provenance.get(key)
        )

    if "code_sha256" in changed and not allow_infra_patch_resume:
        raise RoundResumeValidationError(
            "resumable controller code changed (code_sha256 drift); restart with a "
            "new run-id unless an audited non-semantic infrastructure patch is "
            "approved via --allow-infra-patch-resume"
        )

    allowed_drift: set[str] = set()
    if allow_infra_patch_resume:
        allowed_drift.update(
            {"code_sha256", "evaluator_runtime_sha256", "runtime_versions"}
        )
    if config_drift:
        allowed_drift.add("effective_config_sha256")
    disallowed = sorted(set(changed) - allowed_drift)
    if disallowed:
        raise RoundResumeValidationError(
            "resumable provenance changed (harness/task/runtime drift): "
            + ", ".join(disallowed)
        )

    stored_code = str(stored_provenance.get("code_sha256") or "")
    resumed_code = str(current_provenance.get("code_sha256") or "")
    if (
        "code_sha256" in changed
        and current_cfg is not None
        and isinstance(current_cfg, RunConfig)
    ):
        current_cfg._resume_checkpoint_provenance_sha256 = (
            provenance_fingerprint(dict(stored_provenance))
        )
    return {
        "stored_code_sha256": stored_code,
        "resumed_code_sha256": resumed_code,
        "code_sha256_changed": "code_sha256" in changed,
        "allow_infra_patch_resume": bool(allow_infra_patch_resume),
        "changed_provenance_fields": changed,
        "config_drift": dict(config_drift or {}),
    }


def is_contaminated_round_resume_eligible(
    run_dir: Path | str,
    *,
    search_result: Mapping[str, Any] | None = None,
    latest_decision: Mapping[str, Any] | None = None,
    require_429_only: bool = False,
) -> bool:
    """Admit delayed resume by unwrapping wrapped 429/infra trajectory errors.

    Round summaries wrap trajectory errors as
    ``"Pi source training infrastructure contaminated: N unresolved attempt(s)"``
    (or similar), which hides the underlying HTTP 429 / retryable errors from
    ``is_429_resume_eligible(invalid_reason)``. Unwrapping ``train_evidence_ref``
    (confined inside ``run_dir``) inspects each underlying trajectory error
    directly.
    """
    attempt_dir = Path(run_dir).resolve()
    invalid_reason = str(
        (search_result or {}).get("invalid_reason")
        or (latest_decision or {}).get("fatal_infrastructure_error")
        or ""
    )
    if is_429_resume_eligible(invalid_reason):
        return True

    if latest_decision is None:
        return False
    evidence_ref = str(latest_decision.get("train_evidence_ref") or "").strip()
    if not evidence_ref:
        return False
    evidence_path = Path(evidence_ref)
    if not evidence_path.is_absolute():
        evidence_path = attempt_dir / evidence_path
    try:
        evidence_path = evidence_path.resolve(strict=True)
        evidence_path.relative_to(attempt_dir)
    except (FileNotFoundError, OSError, ValueError):
        return False
    try:
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(evidence, dict):
        return False
    evaluation = evidence.get("evaluation")
    trajectories = (
        evaluation.get("trajectories") if isinstance(evaluation, dict) else None
    )
    if not isinstance(trajectories, list):
        return False
    terminal_errors = [
        str(row.get("error") or "")
        for row in trajectories
        if isinstance(row, dict)
        and is_infrastructure_failure(str(row.get("error") or ""))
    ]
    try:
        expected_errors = int(latest_decision.get("train_infra_errors") or 0)
    except (TypeError, ValueError):
        return False
    if expected_errors <= 0 or len(terminal_errors) != expected_errors:
        return False
    if require_429_only:
        return all(is_429_resume_eligible(error) for error in terminal_errors)
    return all(
        classify_failure(error) is FailureDisposition.INFRA_RETRYABLE
        or is_429_resume_eligible(error)
        for error in terminal_errors
    )


def is_resumable_meta_infrastructure_decision(path: Path | str) -> bool:
    """Whether a written decision only records an incomplete infra-owned step."""
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(value, dict):
        return False
    test_gate_infra_reasons = {
        "test_current_infrastructure_error",
        "test_candidate_infrastructure_error",
    }
    if (
        value.get("decision_reason") in test_gate_infra_reasons
        and bool(value.get("fatal_infrastructure_error"))
    ):
        return True
    if (
        value.get("accepted") is True
        or value.get("outcomes")
        or value.get("candidate_training")
        or value.get("selection_current") is not None
        or value.get("selection_candidate") is not None
    ):
        return False
    source_meta_infra_reasons = {
        "meta_provider_infrastructure_error",
        "meta_candidate_diff_lost",
    }
    if (
        value.get("decision_reason") in source_meta_infra_reasons
        and bool(value.get("fatal_infrastructure_error"))
        and value.get("validation_score") is None
    ):
        return True
    attempts = value.get("meta_attempts")
    if not isinstance(attempts, list) or not attempts:
        return False
    infrastructure_dispositions = {
        "infra_retryable",
        "infra_fatal",
        "provider_api_429",
        "provider_tpm_limit",
        "provider_stream_error",
        "unknown",
    }
    return all(
        isinstance(attempt, dict)
        and bool(attempt.get("error"))
        and not attempt.get("abstained_reason")
        and int(attempt.get("proposal_count") or 0) == 0
        and str(attempt.get("failure_disposition") or "unknown")
        in infrastructure_dispositions
        for attempt in attempts
    )


def is_resumable_training_infrastructure_decision(path: Path | str) -> bool:
    """Whether training stopped on infra before Meta or the test gate could run."""
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(value, dict):
        return False
    return (
        value.get("accepted") is not True
        and not value.get("outcomes")
        and not value.get("candidate_training")
        and not value.get("meta_attempts")
        and value.get("selection_current") is None
        and value.get("selection_candidate") is None
        and (
            int(value.get("train_infra_errors") or 0) > 0
            or bool(value.get("train_invalid_task_ids"))
        )
        and bool(value.get("fatal_infrastructure_error"))
    )


def is_resumable_infrastructure_decision(path: Path | str) -> bool:
    """Whether an infra-only decision may be retried without changing science."""
    return is_resumable_meta_infrastructure_decision(
        path
    ) or is_resumable_training_infrastructure_decision(path)


@dataclass(frozen=True)
class TrainingPhaseCheckpoint:
    schema_version: int
    phase: str
    step: int
    generation: int
    harness_sha256: str
    task_ids: tuple[str, ...]
    config_sha256: str
    schedule_sha256: str
    provenance_sha256: str
    evidence_relative_path: str
    evidence_sha256: str
    boundary_relative_path: str
    boundary_sha256: str

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "phase": self.phase,
            "step": self.step,
            "generation": self.generation,
            "harness_sha256": self.harness_sha256,
            "task_ids": list(self.task_ids),
            "config_sha256": self.config_sha256,
            "schedule_sha256": self.schedule_sha256,
            "provenance_sha256": self.provenance_sha256,
            "evidence_relative_path": self.evidence_relative_path,
            "evidence_sha256": self.evidence_sha256,
            "boundary_relative_path": self.boundary_relative_path,
            "boundary_sha256": self.boundary_sha256,
        }

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> "TrainingPhaseCheckpoint":
        required = {
            "schema_version",
            "phase",
            "step",
            "generation",
            "harness_sha256",
            "task_ids",
            "config_sha256",
            "schedule_sha256",
            "provenance_sha256",
            "evidence_relative_path",
            "evidence_sha256",
            "boundary_relative_path",
            "boundary_sha256",
        }
        if set(value) != required:
            missing = sorted(required - set(value))
            extra = sorted(set(value) - required)
            raise RoundResumeValidationError(
                f"invalid training checkpoint fields: missing={missing}, extra={extra}"
            )
        task_ids = value["task_ids"]
        if not isinstance(task_ids, list) or not all(
            isinstance(item, str) for item in task_ids
        ):
            raise RoundResumeValidationError(
                "checkpoint task_ids must be strings"
            )
        if len(task_ids) != len(set(task_ids)):
            raise RoundResumeValidationError(
                "checkpoint task_ids must be unique"
            )
        for name in ("step", "generation"):
            item = value[name]
            if not isinstance(item, int) or isinstance(item, bool) or item < 0:
                raise RoundResumeValidationError(
                    f"checkpoint {name} is invalid"
                )
        if int(value["step"]) < 1:
            raise RoundResumeValidationError(
                "checkpoint step must be positive"
            )
        for name in (
            "harness_sha256",
            "config_sha256",
            "schedule_sha256",
            "provenance_sha256",
            "evidence_sha256",
            "boundary_sha256",
        ):
            item = value[name]
            if (
                not isinstance(item, str)
                or len(item) != 64
                or any(char not in "0123456789abcdef" for char in item)
            ):
                raise RoundResumeValidationError(
                    f"checkpoint {name} is invalid"
                )
        if value["schema_version"] != SCHEMA_VERSION:
            raise RoundResumeValidationError(
                f"unsupported training checkpoint schema {value['schema_version']!r}"
            )
        if value["phase"] != "training_complete":
            raise RoundResumeValidationError(
                f"unsupported checkpoint phase {value['phase']!r}"
            )
        for field in ("evidence_relative_path", "boundary_relative_path"):
            relative = value[field]
            if (
                not isinstance(relative, str)
                or not relative
                or Path(relative).is_absolute()
                or ".." in Path(relative).parts
            ):
                raise RoundResumeValidationError(f"invalid checkpoint {field}")
        return cls(
            schema_version=SCHEMA_VERSION,
            phase="training_complete",
            step=int(value["step"]),
            generation=int(value["generation"]),
            harness_sha256=str(value["harness_sha256"]),
            task_ids=tuple(task_ids),
            config_sha256=str(value["config_sha256"]),
            schedule_sha256=str(value["schedule_sha256"]),
            provenance_sha256=str(value["provenance_sha256"]),
            evidence_relative_path=str(value["evidence_relative_path"]),
            evidence_sha256=str(value["evidence_sha256"]),
            boundary_relative_path=str(value["boundary_relative_path"]),
            boundary_sha256=str(value["boundary_sha256"]),
        )


def checkpoint_path(run_dir: Path | str, step: int) -> Path:
    return (
        Path(run_dir)
        / "checkpoints"
        / f"step_{step:02d}"
        / "training-complete.json"
    )


def training_cell_journal_path(run_dir: Path | str, step: int) -> Path:
    return (
        Path(run_dir) / "training-cells" / f"step_{step:02d}" / "manifest.json"
    )


def _training_cell_identity(
    *,
    step: int,
    generation: int,
    harness_dir: Path | str,
    task_ids: list[str],
    cfg: RunConfig,
    schedule_sha256: str,
    phase: str = "training_in_progress",
) -> dict[str, Any]:
    return {
        "schema_version": TRAINING_CELL_SCHEMA_VERSION,
        "phase": str(phase),
        "step": int(step),
        "generation": int(generation),
        "harness_sha256": harness_tree_sha256(harness_dir),
        "task_ids": list(task_ids),
        "repeats": int(cfg.train_rollouts_per_task),
        "config_sha256": config_fingerprint(cfg),
        "schedule_sha256": str(schedule_sha256),
        "provenance_sha256": provenance_fingerprint(cfg._provenance or {}),
    }


def prepare_training_cell_journal(
    run_dir: Path | str,
    *,
    step: int,
    generation: int,
    harness_dir: Path | str,
    task_ids: list[str],
    cfg: RunConfig,
    schedule_sha256: str,
) -> Path:
    """Create the identity marker before the first TRAIN cell is launched."""
    return _prepare_training_cell_journal_at(
        training_cell_journal_path(run_dir, step),
        run_dir=run_dir,
        step=step,
        generation=generation,
        harness_dir=harness_dir,
        task_ids=task_ids,
        cfg=cfg,
        schedule_sha256=schedule_sha256,
    )


def _prepare_training_cell_journal_at(
    path: Path,
    *,
    run_dir: Path | str,
    step: int,
    generation: int,
    harness_dir: Path | str,
    task_ids: list[str],
    cfg: RunConfig,
    schedule_sha256: str,
    phase: str = "training_in_progress",
) -> Path:
    """Write, or fail-closed revalidate, one TRAIN journal identity marker."""
    expected = _training_cell_identity(
        step=step,
        generation=generation,
        harness_dir=harness_dir,
        task_ids=task_ids,
        cfg=cfg,
        schedule_sha256=schedule_sha256,
        phase=phase,
    )
    if path.is_file():
        raw = _load_json_object(path, "training cell journal")
        comparable = dict(expected)
        if raw.get("config_sha256") != comparable["config_sha256"]:
            resumed = cfg._resume_checkpoint_config_sha256
            if resumed and raw.get("config_sha256") == resumed:
                comparable["config_sha256"] = resumed
        if raw.get("provenance_sha256") != comparable["provenance_sha256"]:
            resumed = cfg._resume_checkpoint_provenance_sha256
            if resumed and raw.get("provenance_sha256") == resumed:
                comparable["provenance_sha256"] = resumed
        if raw != comparable:
            raise RoundResumeValidationError(
                "training cell journal identity does not match the resumed run"
            )
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    ArtifactStore(Path(run_dir)).write_json(path, expected)
    return path


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise RoundResumeValidationError(f"invalid {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise RoundResumeValidationError(f"{label} must be an object")
    return value


def write_training_cell_checkpoint(
    journal: Path | str,
    *,
    run_dir: Path | str,
    outcome: TrainingCellOutcome,
) -> Path:
    """Publish one clean logical TRAIN cell after its artifacts are durable."""
    row = outcome.trajectory
    if is_infrastructure_failure(row.error) or is_task_invalid_failure(
        row.error
    ):
        raise RoundResumeValidationError(
            "cannot checkpoint an invalid training cell"
        )
    root = Path(run_dir).resolve()
    artifact_root = Path(outcome.artifact_root or "").resolve()
    try:
        artifact_relative = artifact_root.relative_to(root).as_posix()
    except ValueError as exc:
        raise RoundResumeValidationError(
            "training cell artifacts escape the run directory"
        ) from exc
    artifact_sha256 = harness_tree_sha256(artifact_root)
    key = hashlib.sha256(
        f"{row.task_id}\0{int(row.repeat_index)}".encode("utf-8")
    ).hexdigest()
    destination = Path(journal).parent / "cells" / f"{key}.json"
    payload = {
        "schema_version": TRAINING_CELL_SCHEMA_VERSION,
        "task_id": row.task_id,
        "repeat_index": int(row.repeat_index),
        "trajectory": asdict(row),
        "physical_infra_attempts": int(outcome.physical_infra_attempts),
        "recovered_infra_attempts": int(outcome.recovered_infra_attempts),
        "artifact_relative_path": artifact_relative,
        "artifact_sha256": artifact_sha256,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if _load_json_object(destination, "training cell checkpoint") != payload:
            raise RoundResumeValidationError(
                f"conflicting training cell checkpoint for {row.task_id} repeat {row.repeat_index}"
            )
        return destination
    ArtifactStore(root).write_json(destination, payload)
    return destination


def load_training_cell_journal(
    journal: Path | str,
    *,
    run_dir: Path | str,
    expected_step: int,
    expected_generation: int,
    expected_harness_dir: Path | str,
    expected_task_ids: list[str],
    expected_cfg: RunConfig,
    expected_schedule_sha256: str,
    expected_provenance: dict[str, Any],
    expected_phase: str = "training_in_progress",
) -> dict[tuple[str, int], TrainingCellOutcome]:
    """Validate and load only durable, clean task×repeat checkpoints."""
    path = Path(journal)
    raw = _load_json_object(path, "training cell journal")
    expected = _training_cell_identity(
        step=expected_step,
        generation=expected_generation,
        harness_dir=expected_harness_dir,
        task_ids=expected_task_ids,
        cfg=expected_cfg,
        schedule_sha256=expected_schedule_sha256,
        phase=expected_phase,
    )
    expected["provenance_sha256"] = provenance_fingerprint(expected_provenance)
    if raw.get("config_sha256") != expected["config_sha256"]:
        resumed = expected_cfg._resume_checkpoint_config_sha256
        if resumed and raw.get("config_sha256") == resumed:
            expected["config_sha256"] = resumed
    if raw.get("provenance_sha256") != expected["provenance_sha256"]:
        resumed = expected_cfg._resume_checkpoint_provenance_sha256
        if resumed and raw.get("provenance_sha256") == resumed:
            expected["provenance_sha256"] = resumed
    if raw != expected:
        raise RoundResumeValidationError(
            "training cell journal identity does not match the resumed run"
        )
    expected_keys = {
        (task_id, repeat_index)
        for task_id in expected_task_ids
        for repeat_index in range(int(expected_cfg.train_rollouts_per_task))
    }
    root = Path(run_dir).resolve()
    loaded: dict[tuple[str, int], TrainingCellOutcome] = {}
    for cell_path in sorted((path.parent / "cells").glob("*.json")):
        value = _load_json_object(cell_path, "training cell checkpoint")
        if value.get("schema_version") != TRAINING_CELL_SCHEMA_VERSION:
            raise RoundResumeValidationError("unsupported training cell schema")
        try:
            row = TrajRecord(**dict(value["trajectory"]))
            key = (str(value["task_id"]), int(value["repeat_index"]))
            physical = int(value["physical_infra_attempts"])
            recovered = int(value["recovered_infra_attempts"])
            relative = str(value["artifact_relative_path"])
            artifact_sha256 = str(value["artifact_sha256"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RoundResumeValidationError(
                f"invalid training cell checkpoint: {exc}"
            ) from exc
        if key not in expected_keys or key in loaded:
            raise RoundResumeValidationError(
                f"unexpected/duplicate training cell {key}"
            )
        if (row.task_id, int(row.repeat_index)) != key:
            raise RoundResumeValidationError(
                f"training cell identity mismatch {key}"
            )
        if is_infrastructure_failure(row.error) or is_task_invalid_failure(
            row.error
        ):
            raise RoundResumeValidationError(
                f"training cell is not reusable {key}"
            )
        artifact_root = _resolve_relative(root, relative, label="cell artifacts")
        if harness_tree_sha256(artifact_root) != artifact_sha256:
            raise RoundResumeValidationError(
                f"training cell artifact hash mismatch {key}"
            )
        loaded[key] = TrainingCellOutcome(
            trajectory=row,
            physical_infra_attempts=physical,
            recovered_infra_attempts=recovered,
            artifact_root=artifact_root,
        )
    return loaded


def _checkpoint_from_path(path: Path | str) -> TrainingPhaseCheckpoint:
    checkpoint_file = Path(path)
    try:
        raw = json.loads(checkpoint_file.read_text())
    except (OSError, ValueError) as exc:
        raise RoundResumeValidationError(
            f"invalid training checkpoint {checkpoint_file}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise RoundResumeValidationError("training checkpoint must be an object")
    return TrainingPhaseCheckpoint.from_json(raw)


def _resolve_relative(root: Path, relative: str, *, label: str) -> Path:
    path = (root.resolve() / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise RoundResumeValidationError(
            f"checkpoint {label} escapes run directory"
        ) from exc
    return path


def _write_boundary_snapshot(
    root: Path, destination: Path, harness_dir: Path
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=".boundary-", dir=destination.parent)
    )
    try:
        shutil.copytree(harness_dir, temporary / "agent_current")
        present: dict[str, bool] = {}
        for relative in _BOUNDARY_FILES:
            source = root / relative
            present[relative] = source.is_file()
            if source.is_file():
                target = temporary / "files" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        (temporary / "state.json").write_text(
            json.dumps(
                {"schema_version": 1, "files": present},
                sort_keys=True,
                indent=2,
            )
            + "\n"
        )
        if destination.exists():
            shutil.rmtree(destination)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def write_training_phase_checkpoint(
    run_dir: Path | str,
    *,
    step: int,
    generation: int,
    harness_dir: Path | str,
    task_ids: list[str],
    cfg: RunConfig,
    schedule_sha256: str,
    evaluation: TrainingBatchEvaluation,
) -> Path:
    """Persist evidence first and publish the completion marker last."""
    root = Path(run_dir)
    destination = checkpoint_path(root, step)
    evidence_path = destination.parent / "training-evidence.json"
    boundary_path = destination.parent / "training-boundary"
    store = ArtifactStore(root)
    _write_boundary_snapshot(root, boundary_path, Path(harness_dir))
    store.write_json(
        evidence_path,
        training_evidence_to_json(
            evaluation, generation=generation, source_round=step
        ),
    )
    checkpoint = TrainingPhaseCheckpoint(
        schema_version=SCHEMA_VERSION,
        phase="training_complete",
        step=step,
        generation=generation,
        harness_sha256=harness_tree_sha256(harness_dir),
        task_ids=tuple(task_ids),
        config_sha256=config_fingerprint(cfg),
        schedule_sha256=schedule_sha256,
        provenance_sha256=provenance_fingerprint(cfg._provenance or {}),
        evidence_relative_path=evidence_path.relative_to(root).as_posix(),
        evidence_sha256=_sha256_file(evidence_path),
        boundary_relative_path=boundary_path.relative_to(root).as_posix(),
        boundary_sha256=harness_tree_sha256(boundary_path),
    )
    store.write_json(destination, checkpoint.to_json())
    return destination


def load_training_phase_checkpoint(
    path: Path | str,
    *,
    run_dir: Path | str,
    expected_step: int,
    expected_generation: int,
    expected_harness_dir: Path | str,
    expected_task_ids: list[str],
    expected_cfg: RunConfig,
    expected_schedule_sha256: str,
    expected_provenance: dict[str, Any] | None = None,
) -> TrainingBatchEvaluation:
    """Validate all frozen inputs before returning reusable training evidence."""
    checkpoint = _checkpoint_from_path(path)
    checks = (
        (checkpoint.step == expected_step, "step"),
        (checkpoint.generation == expected_generation, "generation"),
        (list(checkpoint.task_ids) == list(expected_task_ids), "task ids"),
        (
            _checkpoint_config_matches(checkpoint.config_sha256, expected_cfg),
            "config fingerprint",
        ),
        (
            checkpoint.schedule_sha256 == expected_schedule_sha256,
            "schedule fingerprint",
        ),
        (
            expected_provenance is None
            or checkpoint.provenance_sha256
            == provenance_fingerprint(expected_provenance),
            "provenance fingerprint",
        ),
        (
            checkpoint.harness_sha256
            == harness_tree_sha256(expected_harness_dir),
            "harness hash",
        ),
    )
    for passed, label in checks:
        if not passed:
            raise RoundResumeValidationError(
                f"training checkpoint {label} does not match the resumed run"
            )
    root = Path(run_dir).resolve()
    evidence_path = _resolve_relative(
        root, checkpoint.evidence_relative_path, label="evidence"
    )
    if _sha256_file(evidence_path) != checkpoint.evidence_sha256:
        raise RoundResumeValidationError(
            "training checkpoint evidence hash mismatch"
        )
    try:
        evidence_raw = json.loads(evidence_path.read_text())
    except (OSError, ValueError) as exc:
        raise RoundResumeValidationError(
            f"invalid training evidence: {exc}"
        ) from exc
    if not isinstance(evidence_raw, dict):
        raise RoundResumeValidationError("training evidence must be an object")
    try:
        generation, source_round, evaluation = training_evidence_from_json(
            evidence_raw
        )
    except ValueError as exc:
        raise RoundResumeValidationError(str(exc)) from exc
    if generation != checkpoint.generation or source_round != checkpoint.step:
        raise RoundResumeValidationError(
            "training evidence boundary metadata mismatch"
        )
    if evaluation.task_ids != list(checkpoint.task_ids):
        raise RoundResumeValidationError(
            "training evidence task ids mismatch"
        )
    return evaluation


def _copy_partial_file(source: Path, destination: Path) -> None:
    if not source.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _archive_and_remove(source: Path, destination: Path) -> None:
    if not source.exists():
        return
    if destination.exists():
        if destination.is_dir():
            shutil.rmtree(destination)
        else:
            destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(destination))


def _partial_meta_usage(step_root: Path) -> dict[str, int | float]:
    tokens = 0
    cost = 0.0
    calls = 0
    for path in sorted(step_root.rglob("attempt.json")):
        try:
            value = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(value, dict):
            continue
        tokens += int(value.get("tokens") or 0)
        cost += float(value.get("cost_usd") or 0.0)
        calls += 1
    return {"tokens": tokens, "cost_usd": cost, "calls": calls}


def rollback_to_training_boundary(
    path: Path | str,
    *,
    run_dir: Path | str,
    expected_step: int,
    expected_generation: int,
    expected_task_ids: list[str],
    expected_cfg: RunConfig,
    expected_schedule_sha256: str,
    expected_provenance: dict[str, Any],
    stored_code_sha256: str | None = None,
    resumed_code_sha256: str | None = None,
) -> dict[str, int | float | str]:
    """Rollback an uncommitted step while retaining its partial work in audit."""
    root = Path(run_dir).resolve()
    checkpoint = _checkpoint_from_path(path)
    checks = (
        (checkpoint.step == expected_step, "step"),
        (checkpoint.generation == expected_generation, "generation"),
        (list(checkpoint.task_ids) == list(expected_task_ids), "task ids"),
        (
            _checkpoint_config_matches(checkpoint.config_sha256, expected_cfg),
            "config fingerprint",
        ),
        (
            checkpoint.schedule_sha256 == expected_schedule_sha256,
            "schedule fingerprint",
        ),
        (
            checkpoint.provenance_sha256
            == provenance_fingerprint(expected_provenance),
            "provenance fingerprint",
        ),
    )
    for passed, label in checks:
        if not passed:
            raise RoundResumeValidationError(
                f"training checkpoint {label} does not match the resumed run"
            )
    boundary = _resolve_relative(
        root, checkpoint.boundary_relative_path, label="boundary"
    )
    if harness_tree_sha256(boundary) != checkpoint.boundary_sha256:
        raise RoundResumeValidationError(
            "training checkpoint boundary hash mismatch"
        )
    boundary_harness = boundary / "agent_current"
    if harness_tree_sha256(boundary_harness) != checkpoint.harness_sha256:
        raise RoundResumeValidationError(
            "training checkpoint boundary harness mismatch"
        )
    decision = (
        root
        / "meta_workspace"
        / "archive"
        / f"step_{expected_step:02d}"
        / "decision.json"
    )
    if decision.is_file() and not is_resumable_infrastructure_decision(decision):
        raise RoundResumeValidationError(
            "cannot rollback a committed round decision"
        )

    audit_parent = (
        root / "audit" / "resume-rollbacks" / f"step_{expected_step:02d}"
    )
    audit_parent.mkdir(parents=True, exist_ok=True)
    prior_usage = {"tokens": 0, "cost_usd": 0.0, "calls": 0}
    for prior in sorted(audit_parent.glob("rollback_*/rollback.json")):
        try:
            value = json.loads(prior.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(value, dict):
            continue
        prior_usage["tokens"] += int(
            value.get("partial_meta_tokens", value.get("meta_tokens", 0)) or 0
        )
        prior_usage["cost_usd"] += float(
            value.get("partial_meta_cost_usd", value.get("meta_cost_usd", 0.0))
            or 0.0
        )
        prior_usage["calls"] += int(
            value.get("partial_meta_calls", value.get("meta_calls", 0)) or 0
        )
    index = 0
    while (audit_parent / f"rollback_{index:02d}").exists():
        index += 1
    audit_root = audit_parent / f"rollback_{index:02d}"
    audit_root.mkdir()
    step_root = root / "meta_workspace" / "archive" / f"step_{expected_step:02d}"
    usage = _partial_meta_usage(step_root)
    for relative in _BOUNDARY_FILES:
        _copy_partial_file(
            root / relative, audit_root / "partial-files" / relative
        )
    for relative in (
        "meta-agent-attempts",
        "state-activation.json",
        "decision.json",
        "budget.json",
        "task-agent/harness",
        "task-agent/module-activation.json",
    ):
        _archive_and_remove(
            step_root / relative, audit_root / "step-artifacts" / relative
        )
    for proposal in sorted(step_root.glob("proposal_*")):
        _archive_and_remove(
            proposal, audit_root / "step-artifacts" / proposal.name
        )
    _archive_and_remove(
        root / "private_test_selection" / f"step_{expected_step:02d}",
        audit_root / "private-test-selection",
    )
    validation_step = root / "validation-cells" / f"step_{expected_step:02d}"
    if validation_step.is_dir():
        for proposal_journal in sorted(validation_step.glob("*proposal_*")):
            _archive_and_remove(
                proposal_journal,
                audit_root / "validation-cells" / proposal_journal.name,
            )
    _archive_and_remove(
        root / f"agent_r{expected_step}", audit_root / f"agent_r{expected_step}"
    )
    for candidate in sorted(root.glob(f"candidate_r{expected_step}_k*")):
        _archive_and_remove(candidate, audit_root / "candidates" / candidate.name)

    current = root / "agent_current"
    replacement = root / ".agent_current.resume-replacement"
    if replacement.exists():
        shutil.rmtree(replacement)
    shutil.copytree(boundary_harness, replacement)
    if current.exists():
        shutil.rmtree(current)
    os.replace(replacement, current)

    try:
        boundary_state = json.loads((boundary / "state.json").read_text())
        present = boundary_state["files"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RoundResumeValidationError(
            f"invalid training boundary state: {exc}"
        ) from exc
    if set(present) != set(_BOUNDARY_FILES) or not all(
        isinstance(value, bool) for value in present.values()
    ):
        raise RoundResumeValidationError(
            "invalid training boundary file manifest"
        )
    for relative, existed in present.items():
        destination = root / relative
        if existed:
            source = boundary / "files" / relative
            if not source.is_file():
                raise RoundResumeValidationError(
                    f"missing training boundary file: {relative}"
                )
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        elif destination.exists():
            destination.unlink()
    if harness_tree_sha256(current) != checkpoint.harness_sha256:
        raise RoundResumeValidationError(
            "restored harness does not match checkpoint"
        )
    rollback: dict[str, Any] = {
        "schema_version": 1,
        "step": expected_step,
        "checkpoint": Path(path).resolve().relative_to(root).as_posix(),
        "partial_meta_tokens": int(usage["tokens"]),
        "partial_meta_cost_usd": float(usage["cost_usd"]),
        "partial_meta_calls": int(usage["calls"]),
        "meta_tokens": int(prior_usage["tokens"]) + int(usage["tokens"]),
        "meta_cost_usd": float(prior_usage["cost_usd"])
        + float(usage["cost_usd"]),
        "meta_calls": int(prior_usage["calls"]) + int(usage["calls"]),
        "status": "rolled_back_to_training_complete",
    }
    if stored_code_sha256 is not None:
        rollback["stored_code_sha256"] = stored_code_sha256
    if resumed_code_sha256 is not None:
        rollback["resumed_code_sha256"] = resumed_code_sha256
    ArtifactStore(root).write_json(audit_root / "rollback.json", rollback)
    return {**rollback, "audit_path": audit_root.relative_to(root).as_posix()}


def rollback_failed_training_step(
    path: Path | str,
    *,
    run_dir: Path | str,
    expected_step: int,
    expected_generation: int,
    expected_task_ids: list[str],
    expected_cfg: RunConfig,
    expected_schedule_sha256: str,
    expected_provenance: dict[str, Any],
    preserve_audit: bool = True,
    stored_code_sha256: str | None = None,
    resumed_code_sha256: str | None = None,
) -> dict[str, int | float | str]:
    """Remove contaminated training and reopen the step for fresh rollout."""
    root = Path(run_dir).resolve()
    decision = (
        root
        / "meta_workspace"
        / "archive"
        / f"step_{expected_step:02d}"
        / "decision.json"
    )
    if not is_resumable_training_infrastructure_decision(decision):
        raise RoundResumeValidationError(
            "cannot reopen a step without a training infrastructure decision"
        )

    rollback = rollback_to_training_boundary(
        path,
        run_dir=root,
        expected_step=expected_step,
        expected_generation=expected_generation,
        expected_task_ids=expected_task_ids,
        expected_cfg=expected_cfg,
        expected_schedule_sha256=expected_schedule_sha256,
        expected_provenance=expected_provenance,
        stored_code_sha256=stored_code_sha256,
        resumed_code_sha256=resumed_code_sha256,
    )
    audit_root = root / str(rollback["audit_path"])
    step_root = root / "meta_workspace" / "archive" / f"step_{expected_step:02d}"
    journal = training_cell_journal_path(root, expected_step)
    if not journal.is_file():
        _archive_and_remove(step_root, audit_root / "failed-training-step")
    _archive_and_remove(
        Path(path).resolve().parent, audit_root / "training-checkpoint"
    )

    (root / "training-evidence-current.json").unlink(missing_ok=True)
    updated = {
        **rollback,
        "status": "rolled_back_before_failed_training",
    }
    if preserve_audit:
        ArtifactStore(root).write_json(audit_root / "rollback.json", updated)
    else:
        shutil.rmtree(audit_root)
        for directory in (audit_root.parent, audit_root.parent.parent):
            try:
                directory.rmdir()
            except OSError:
                break
    return {**updated, "audit_path": audit_root.relative_to(root).as_posix()}


def rollback_uncheckpointed_training_step(
    *,
    run_dir: Path | str,
    expected_step: int,
    expected_generation: int,
    stored_code_sha256: str | None = None,
    resumed_code_sha256: str | None = None,
) -> dict[str, int | float | str]:
    """Archive a legacy partial step which predates training checkpoints."""
    root = Path(run_dir).resolve()
    if expected_step < 1 or expected_generation < 0:
        raise RoundResumeValidationError(
            "invalid uncheckpointed rollback boundary"
        )
    step_root = root / "meta_workspace" / "archive" / f"step_{expected_step:02d}"
    if not step_root.is_dir():
        raise RoundResumeValidationError(
            "uncheckpointed step directory is missing"
        )
    if (step_root / "decision.json").exists():
        raise RoundResumeValidationError(
            "cannot rollback a committed round decision"
        )
    boundary = root / f"agent_r{expected_generation}"
    if not boundary.is_dir():
        raise RoundResumeValidationError(
            "last committed harness snapshot is missing"
        )

    audit_parent = (
        root / "audit" / "resume-rollbacks" / f"step_{expected_step:02d}"
    )
    audit_parent.mkdir(parents=True, exist_ok=True)
    index = 0
    while (audit_parent / f"rollback_{index:02d}").exists():
        index += 1
    audit_root = audit_parent / f"rollback_{index:02d}"
    audit_root.mkdir()
    usage = _partial_meta_usage(step_root)

    for relative in _BOUNDARY_FILES:
        _copy_partial_file(
            root / relative, audit_root / "partial-files" / relative
        )
    _archive_and_remove(step_root, audit_root / "uncheckpointed-step")
    _archive_and_remove(
        root / "private_test_selection" / f"step_{expected_step:02d}",
        audit_root / "private-test-selection",
    )
    _archive_and_remove(
        root / "validation-cells" / f"step_{expected_step:02d}",
        audit_root / "validation-cells",
    )
    for candidate in sorted(root.glob(f"candidate_r{expected_step}_k*")):
        _archive_and_remove(candidate, audit_root / "candidates" / candidate.name)
    for snapshot in sorted(root.glob("agent_r*")):
        suffix = snapshot.name.removeprefix("agent_r")
        if suffix.isdigit() and int(suffix) >= expected_step:
            _archive_and_remove(
                snapshot, audit_root / "future-snapshots" / snapshot.name
            )

    current = root / "agent_current"
    replacement = root / ".agent_current.resume-replacement"
    if replacement.exists():
        shutil.rmtree(replacement)
    shutil.copytree(boundary, replacement)
    if current.exists():
        shutil.rmtree(current)
    os.replace(replacement, current)
    if harness_tree_sha256(current) != harness_tree_sha256(boundary):
        raise RoundResumeValidationError(
            "restored committed harness hash mismatch"
        )

    for relative in ("meta_workspace/ledger.jsonl", "audit/ledger.full.jsonl"):
        path = root / relative
        if not path.is_file():
            raise RoundResumeValidationError(
                f"missing committed ledger: {relative}"
            )
        committed: list[str] = []
        for line in path.read_text().splitlines():
            try:
                value = json.loads(line)
                round_no = int(value["round"])
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                raise RoundResumeValidationError(
                    f"invalid ledger row during rollback: {relative}: {exc}"
                ) from exc
            if round_no < expected_step:
                committed.append(line)
        if [int(json.loads(line)["round"]) for line in committed] != list(
            range(1, expected_step)
        ):
            raise RoundResumeValidationError(
                f"ledger committed prefix is not contiguous: {relative}"
            )
        path.write_text("\n".join(committed) + ("\n" if committed else ""))

    activation = (
        root
        / "meta_workspace"
        / "archive"
        / f"step_{expected_step - 1:02d}"
        / "state-activation.json"
    )
    if activation.is_file():
        shutil.copy2(activation, root / "agent-current-activation.json")
    (root / "training-evidence-current.json").unlink(missing_ok=True)

    rollback: dict[str, Any] = {
        "schema_version": 1,
        "step": expected_step,
        "generation": expected_generation,
        "partial_meta_tokens": int(usage["tokens"]),
        "partial_meta_cost_usd": float(usage["cost_usd"]),
        "partial_meta_calls": int(usage["calls"]),
        "status": "rolled_back_uncheckpointed_training_step",
    }
    if stored_code_sha256 is not None:
        rollback["stored_code_sha256"] = stored_code_sha256
    if resumed_code_sha256 is not None:
        rollback["resumed_code_sha256"] = resumed_code_sha256
    ArtifactStore(root).write_json(audit_root / "rollback.json", rollback)
    return {**rollback, "audit_path": audit_root.relative_to(root).as_posix()}


def discover_pending_training_checkpoint(run_dir: Path | str) -> Path | None:
    """Return the only incomplete step checkpoint, rejecting ambiguity."""
    root = Path(run_dir)
    candidates: list[Path] = []
    for path in sorted(
        (root / "checkpoints").glob("step_*/training-complete.json")
    ):
        try:
            step = int(path.parent.name.removeprefix("step_"))
        except ValueError as exc:
            raise RoundResumeValidationError(
                f"invalid checkpoint directory: {path.parent.name}"
            ) from exc
        decision = (
            root
            / "meta_workspace"
            / "archive"
            / f"step_{step:02d}"
            / "decision.json"
        )
        if not decision.is_file() or is_resumable_infrastructure_decision(
            decision
        ):
            candidates.append(path)
    if len(candidates) > 1:
        raise RoundResumeValidationError(
            "multiple incomplete training checkpoints require manual audit"
        )
    return candidates[0] if candidates else None


def discover_pending_training_cell_journal(run_dir: Path | str) -> Path | None:
    """Return the only interrupted pre-Meta TRAIN journal."""
    root = Path(run_dir)
    candidates: list[Path] = []
    for path in sorted((root / "training-cells").glob("step_*/manifest.json")):
        try:
            step = int(path.parent.name.removeprefix("step_"))
        except ValueError as exc:
            raise RoundResumeValidationError(
                f"invalid training cell journal directory: {path.parent.name}"
            ) from exc
        decision = (
            root
            / "meta_workspace"
            / "archive"
            / f"step_{step:02d}"
            / "decision.json"
        )
        complete = checkpoint_path(root, step)
        if not decision.is_file() and not complete.is_file():
            candidates.append(path)
    if len(candidates) > 1:
        raise RoundResumeValidationError(
            "multiple interrupted training cell journals require manual audit"
        )
    return candidates[0] if candidates else None


# --- Crash Recovery Point (c): Candidate validation cell journals -----------


def candidate_validation_cell_journal_path(
    run_dir: Path | str,
    *,
    step: int,
    proposal_index: int | None = None,
    selection_source: str = "test",
) -> Path:
    label = (
        f"{selection_source}_baseline"
        if proposal_index is None
        else f"{selection_source}_proposal_{int(proposal_index):02d}"
    )
    return (
        Path(run_dir)
        / "validation-cells"
        / f"step_{int(step):02d}"
        / label
        / "manifest.json"
    )


def _validation_cell_identity(
    *,
    step: int,
    generation: int,
    harness_dir: Path | str,
    task_ids: list[str],
    repeats: int,
    cfg: RunConfig,
    proposal_index: int | None,
    selection_source: str,
    schedule_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": VALIDATION_CELL_SCHEMA_VERSION,
        "phase": "candidate_validation_in_progress",
        "step": int(step),
        "generation": int(generation),
        "proposal_index": (
            int(proposal_index) if proposal_index is not None else None
        ),
        "selection_source": str(selection_source),
        "harness_sha256": harness_tree_sha256(harness_dir),
        "task_ids": list(task_ids),
        "repeats": int(repeats),
        "config_sha256": config_fingerprint(cfg),
        "schedule_sha256": str(schedule_sha256),
        "provenance_sha256": provenance_fingerprint(cfg._provenance or {}),
    }


def prepare_candidate_validation_cell_journal(
    run_dir: Path | str,
    *,
    step: int,
    generation: int,
    harness_dir: Path | str,
    task_ids: list[str],
    repeats: int,
    cfg: RunConfig,
    proposal_index: int | None = None,
    selection_source: str = "test",
    schedule_sha256: str = "",
) -> Path:
    """Create or fail-closed revalidate a candidate validation cell journal."""
    path = candidate_validation_cell_journal_path(
        run_dir,
        step=step,
        proposal_index=proposal_index,
        selection_source=selection_source,
    )
    expected = _validation_cell_identity(
        step=step,
        generation=generation,
        harness_dir=harness_dir,
        task_ids=task_ids,
        repeats=repeats,
        cfg=cfg,
        proposal_index=proposal_index,
        selection_source=selection_source,
        schedule_sha256=schedule_sha256,
    )
    if path.is_file():
        raw = _load_json_object(path, "candidate validation cell journal")
        comparable = dict(expected)
        if raw.get("config_sha256") != comparable["config_sha256"]:
            resumed = cfg._resume_checkpoint_config_sha256
            if resumed and raw.get("config_sha256") == resumed:
                comparable["config_sha256"] = resumed
        if raw.get("provenance_sha256") != comparable["provenance_sha256"]:
            resumed = cfg._resume_checkpoint_provenance_sha256
            if resumed and raw.get("provenance_sha256") == resumed:
                comparable["provenance_sha256"] = resumed
        if raw != comparable:
            raise RoundResumeValidationError(
                "candidate validation cell journal identity does not match the resumed run"
            )
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    ArtifactStore(Path(run_dir)).write_json(path, expected)
    return path


def write_candidate_validation_cell_checkpoint(
    journal: Path | str,
    *,
    run_dir: Path | str,
    key: tuple[str, int],
    outcome: tuple[TaskScore, list[InfrastructureAttempt]],
) -> Path:
    """Atomically publish one completed or infra-attempted validation cell."""
    score, attempts = outcome
    task_id, repeat_index = str(key[0]), int(key[1])
    if (score.task_id, int(score.repeat_index)) != (task_id, repeat_index):
        raise RoundResumeValidationError(
            f"validation cell key mismatch: {key} vs {(score.task_id, score.repeat_index)}"
        )
    digest_key = hashlib.sha256(
        f"{task_id}\0{repeat_index}".encode("utf-8")
    ).hexdigest()
    destination = Path(journal).parent / "cells" / f"{digest_key}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": VALIDATION_CELL_SCHEMA_VERSION,
        "task_id": task_id,
        "repeat_index": repeat_index,
        "score": asdict(score),
        "infra_attempts": [asdict(attempt) for attempt in attempts],
    }
    ArtifactStore(Path(run_dir).resolve()).write_json(destination, payload)
    return destination


def load_candidate_validation_cell_journal(
    journal: Path | str,
    *,
    run_dir: Path | str,
    expected_step: int,
    expected_generation: int,
    expected_harness_dir: Path | str,
    expected_task_ids: list[str],
    expected_repeats: int,
    expected_cfg: RunConfig,
    expected_proposal_index: int | None = None,
    expected_selection_source: str = "test",
    expected_schedule_sha256: str = "",
    expected_provenance: dict[str, Any] | None = None,
) -> tuple[
    dict[tuple[str, int], tuple[TaskScore, list[InfrastructureAttempt]]],
    dict[tuple[str, int], list[InfrastructureAttempt]],
]:
    """Validate and load reusable clean validation cells and prior infra attempts."""
    del run_dir
    path = Path(journal)
    raw = _load_json_object(path, "candidate validation cell journal")
    expected = _validation_cell_identity(
        step=expected_step,
        generation=expected_generation,
        harness_dir=expected_harness_dir,
        task_ids=expected_task_ids,
        repeats=expected_repeats,
        cfg=expected_cfg,
        proposal_index=expected_proposal_index,
        selection_source=expected_selection_source,
        schedule_sha256=expected_schedule_sha256,
    )
    if expected_provenance is not None:
        expected["provenance_sha256"] = provenance_fingerprint(
            expected_provenance
        )
    if raw.get("config_sha256") != expected["config_sha256"]:
        resumed = expected_cfg._resume_checkpoint_config_sha256
        if resumed and raw.get("config_sha256") == resumed:
            expected["config_sha256"] = resumed
    if raw.get("provenance_sha256") != expected["provenance_sha256"]:
        resumed = expected_cfg._resume_checkpoint_provenance_sha256
        if resumed and raw.get("provenance_sha256") == resumed:
            expected["provenance_sha256"] = resumed
    if raw != expected:
        raise RoundResumeValidationError(
            "candidate validation cell journal identity does not match the resumed run"
        )
    expected_keys = {
        (task_id, repeat_index)
        for task_id in expected_task_ids
        for repeat_index in range(max(1, int(expected_repeats)))
    }
    resume_outcomes: dict[
        tuple[str, int], tuple[TaskScore, list[InfrastructureAttempt]]
    ] = {}
    prior_infra_attempts: dict[tuple[str, int], list[InfrastructureAttempt]] = {}
    for cell_path in sorted((path.parent / "cells").glob("*.json")):
        value = _load_json_object(cell_path, "candidate validation cell")
        if value.get("schema_version") != VALIDATION_CELL_SCHEMA_VERSION:
            raise RoundResumeValidationError(
                "unsupported candidate validation cell schema"
            )
        try:
            key = (str(value["task_id"]), int(value["repeat_index"]))
            score = TaskScore(**dict(value["score"]))
            attempts = [
                InfrastructureAttempt(**dict(item))
                for item in value.get("infra_attempts", [])
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise RoundResumeValidationError(
                f"invalid candidate validation cell: {exc}"
            ) from exc
        if (
            key not in expected_keys
            or key in resume_outcomes
            or key in prior_infra_attempts
        ):
            raise RoundResumeValidationError(
                f"unexpected/duplicate candidate validation cell {key}"
            )
        if (score.task_id, int(score.repeat_index)) != key:
            raise RoundResumeValidationError(
                f"candidate validation cell identity mismatch {key}"
            )
        if is_infrastructure_failure(score.error) or is_task_invalid_failure(
            score.error
        ):
            if attempts:
                prior_infra_attempts[key] = attempts
            continue
        resume_outcomes[key] = (score, attempts)
    return resume_outcomes, prior_infra_attempts


def discover_pending_candidate_validation_cell_journals(
    run_dir: Path | str,
) -> list[Path]:
    """Return candidate validation journals whose step has not committed."""
    root = Path(run_dir)
    pending: list[Path] = []
    for path in sorted(
        (root / "validation-cells").glob("step_*/*/manifest.json")
    ):
        step_name = path.parent.parent.name
        try:
            step = int(step_name.removeprefix("step_"))
        except ValueError as exc:
            raise RoundResumeValidationError(
                f"invalid validation cell journal directory: {step_name}"
            ) from exc
        decision = (
            root
            / "meta_workspace"
            / "archive"
            / f"step_{step:02d}"
            / "decision.json"
        )
        if not decision.is_file() or is_resumable_infrastructure_decision(
            decision
        ):
            pending.append(path)
    return pending


# --- Pi source-evolution TRAIN journals & crash recovery points (b), (d) ----

PI_SOURCE_TRAINING_PHASES = ("baseline-pool", "mixed-refresh")


def _pi_source_phase(phase: str) -> str:
    if phase not in PI_SOURCE_TRAINING_PHASES:
        raise RoundResumeValidationError(
            f"unknown Pi source training phase {phase!r}"
        )
    return phase


def pi_source_training_cell_journal_path(
    run_dir: Path | str, *, round_no: int, phase: str
) -> Path:
    return (
        Path(run_dir)
        / "pi-source-training-cells"
        / f"round_{int(round_no):02d}"
        / _pi_source_phase(phase)
        / "manifest.json"
    )


def prepare_pi_source_training_cell_journal(
    run_dir: Path | str,
    *,
    round_no: int,
    phase: str,
    generation: int,
    harness_dir: Path | str,
    task_ids: list[str],
    cfg: RunConfig,
    schedule_sha256: str,
) -> Path:
    """Create the source-mode identity marker before the first TRAIN cell."""
    return _prepare_training_cell_journal_at(
        pi_source_training_cell_journal_path(
            run_dir, round_no=round_no, phase=phase
        ),
        run_dir=run_dir,
        step=round_no,
        generation=generation,
        harness_dir=harness_dir,
        task_ids=task_ids,
        cfg=cfg,
        schedule_sha256=schedule_sha256,
        phase=f"pi_source_training_in_progress:{_pi_source_phase(phase)}",
    )


def load_pi_source_training_cell_journal(
    journal: Path | str,
    *,
    run_dir: Path | str,
    round_no: int,
    phase: str,
    generation: int,
    harness_dir: Path | str,
    task_ids: list[str],
    cfg: RunConfig,
    schedule_sha256: str,
    provenance: dict[str, Any],
) -> dict[tuple[str, int], TrainingCellOutcome]:
    """Load only durable, clean source-mode task×repeat checkpoints."""
    return load_training_cell_journal(
        journal,
        run_dir=run_dir,
        expected_step=round_no,
        expected_generation=generation,
        expected_harness_dir=harness_dir,
        expected_task_ids=task_ids,
        expected_cfg=cfg,
        expected_schedule_sha256=schedule_sha256,
        expected_provenance=provenance,
        expected_phase=f"pi_source_training_in_progress:{_pi_source_phase(phase)}",
    )


def pi_source_round_decision_path(run_dir: Path | str, round_no: int) -> Path:
    return (
        Path(run_dir)
        / "pi-source-evolution"
        / "rounds"
        / f"round-{int(round_no):02d}"
        / "decision.json"
    )


def discover_pending_pi_source_training_cell_journals(
    run_dir: Path | str,
) -> list[Path]:
    """Return every source TRAIN journal whose round never reached a decision."""
    root = Path(run_dir)
    pending: list[Path] = []
    for path in sorted(
        (root / "pi-source-training-cells").glob("round_*/*/manifest.json")
    ):
        try:
            round_no = int(path.parent.parent.name.removeprefix("round_"))
        except ValueError as exc:
            raise RoundResumeValidationError(
                "invalid Pi source training cell journal directory: "
                f"{path.parent.parent.name}"
            ) from exc
        if not pi_source_round_decision_path(root, round_no).is_file():
            pending.append(path)
    return pending


def pi_source_training_cell_journal_round(journal: Path | str) -> int:
    path = Path(journal)
    try:
        return int(path.parent.parent.name.removeprefix("round_"))
    except ValueError as exc:
        raise RoundResumeValidationError(
            f"invalid Pi source training cell journal path: {path}"
        ) from exc


def checkpointed_training_cell_artifacts(journal: Path | str) -> set[str]:
    """Return the run-relative artifact paths of every checkpointed cell."""
    paths: set[str] = set()
    for cell_path in sorted((Path(journal).parent / "cells").glob("*.json")):
        value = _load_json_object(cell_path, "training cell checkpoint")
        relative = value.get("artifact_relative_path")
        if not isinstance(relative, str) or not relative:
            raise RoundResumeValidationError(
                f"invalid training cell checkpoint artifact path: {cell_path}"
            )
        paths.add(relative)
    return paths


def archive_uncheckpointed_training_cell_artifacts(
    journal: Path | str,
    *,
    run_dir: Path | str,
    artifact_root: Path | str,
) -> dict[str, Any]:
    """Quarantine half-written cell artifacts left behind by a hard kill."""
    root = Path(run_dir).resolve()
    journal_path = Path(journal)
    base = Path(artifact_root)
    if not base.is_dir():
        return {"archived": [], "attempt": None}
    keep = checkpointed_training_cell_artifacts(journal_path)
    stale: list[Path] = []
    for path in sorted(base.glob("*/repeat_*")):
        if not path.is_dir():
            continue
        try:
            relative = path.resolve().relative_to(root).as_posix()
        except ValueError as exc:
            raise RoundResumeValidationError(
                "training cell artifacts escape the run directory"
            ) from exc
        if relative not in keep:
            stale.append(path)
    if not stale:
        return {"archived": [], "attempt": None}
    discarded_root = journal_path.parent / "discarded"
    attempt = 1 + len(
        [item for item in discarded_root.glob("attempt-*") if item.is_dir()]
    )
    destination_root = discarded_root / f"attempt-{attempt:02d}"
    archived: list[str] = []
    for path in stale:
        relative = path.resolve().relative_to(root)
        destination = destination_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            shutil.rmtree(destination)
        shutil.move(str(path), str(destination))
        archived.append(relative.as_posix())
    ArtifactStore(root).write_json(
        destination_root / "archived.json",
        {
            "schema_version": 1,
            "reason": "uncheckpointed_training_cell_artifacts",
            "journal": journal_path.resolve().relative_to(root).as_posix(),
            "archived_relative_paths": archived,
        },
    )
    return {"archived": archived, "attempt": attempt}


# --- Crash Recovery Point (b): Interrupted Meta edit worktree rollback ------


def discover_interrupted_pi_source_meta_edit(
    run_dir: Path | str,
) -> int | None:
    """Return the interrupted round number if a Pi-source Meta worktree is dirty."""
    root = Path(run_dir)
    decision_paths = sorted(
        (root / "pi-source-evolution" / "rounds").glob("round-*/decision.json")
    )
    rounds: list[int] = []
    for path in decision_paths:
        suffix = path.parent.name.removeprefix("round-")
        if not suffix.isdigit():
            return None
        rounds.append(int(suffix))
    if rounds != list(range(1, len(rounds) + 1)):
        return None
    interrupted_round = len(rounds) + 1
    controller = root / "pi-source-evolution" / "controller"
    candidate = (
        controller
        / "records"
        / f"round-{interrupted_round:02d}"
        / "candidate.json"
    )
    worktree = (
        controller
        / "worktrees"
        / "candidates"
        / f"round-{interrupted_round:02d}"
    )
    if candidate.is_file() and worktree.is_dir():
        try:
            value = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            return None
        if value.get("status") == "editing":
            return interrupted_round
    audit_root = root / "audit" / "pi-source-interrupted-meta-resume"
    for resume_path in sorted(
        audit_root.glob("attempt-*/resume.json"), reverse=True
    ):
        try:
            value = json.loads(resume_path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            continue
        if int(value.get("interrupted_round") or 0) == interrupted_round:
            return interrupted_round
    return None


def rollback_interrupted_pi_source_meta_edit(
    run_dir: Path | str,
    *,
    round_no: int,
    audit_dir: Path | str | None = None,
    stored_code_sha256: str = "",
    resumed_code_sha256: str = "",
    config_drift: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Archive and roll back an interrupted Pi-source Meta edit worktree."""
    root = Path(run_dir).resolve()
    if round_no < 1:
        raise RoundResumeValidationError(
            "interrupted Meta round number must be positive"
        )
    if pi_source_round_decision_path(root, round_no).is_file():
        raise RoundResumeValidationError(
            f"cannot rollback committed Pi-source round {round_no}"
        )
    controller = root / "pi-source-evolution" / "controller"
    candidate_id = f"round-{int(round_no):02d}"
    record = controller / "records" / candidate_id
    candidate_worktree = controller / "worktrees" / "candidates" / candidate_id
    build_root = controller / "worktrees" / "build" / candidate_id
    artifacts = controller / "artifacts" / candidate_id
    candidate_meta: dict[str, Any] = {}
    if (record / "candidate.json").is_file():
        candidate_meta = _load_json_object(
            record / "candidate.json", "interrupted Pi source candidate"
        )

    if audit_dir is None:
        audit_parent = root / "audit" / "pi-source-interrupted-meta-resume"
        attempt = 1 + len(
            [item for item in audit_parent.glob("attempt-*") if item.is_dir()]
        )
        audit = audit_parent / f"attempt-{attempt:02d}"
    else:
        audit = Path(audit_dir)
    audit.mkdir(parents=True, exist_ok=False)

    if record.is_dir():
        shutil.copytree(record, audit / "record")
    if candidate_worktree.is_dir():
        for label, argv in (
            ("working-tree-status.txt", ("status", "--short")),
            ("working-tree.patch", ("diff", "--binary", "HEAD")),
        ):
            completed = subprocess.run(
                ["git", "-C", str(candidate_worktree), *argv],
                text=True,
                capture_output=True,
                check=False,
            )
            (audit / label).write_text(completed.stdout, encoding="utf-8")

    git_dir = controller / "source.git"
    cleanup_paths = [candidate_worktree]
    if build_root.is_dir():
        cleanup_paths.extend(
            path for path in build_root.iterdir() if path.is_dir()
        )
    for worktree in cleanup_paths:
        if not worktree.exists():
            continue
        if git_dir.exists():
            completed = subprocess.run(
                [
                    "git",
                    f"--git-dir={git_dir}",
                    "worktree",
                    "remove",
                    "--force",
                    str(worktree),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            if completed.returncode != 0 and worktree.exists():
                shutil.rmtree(worktree)
        else:
            shutil.rmtree(worktree)
    for path in (record, build_root, artifacts):
        if path.exists():
            shutil.rmtree(path)
    if git_dir.exists():
        subprocess.run(
            ["git", f"--git-dir={git_dir}", "worktree", "prune"],
            check=True,
            capture_output=True,
            text=True,
        )
        for prefix in ("refs/rsibench/candidates/", "refs/rsibench/rejected/"):
            subprocess.run(
                [
                    "git",
                    f"--git-dir={git_dir}",
                    "update-ref",
                    "-d",
                    prefix + candidate_id,
                ],
                check=True,
                capture_output=True,
                text=True,
            )

    discarded_journals: list[str] = []
    mixed_refresh = (
        root
        / "pi-source-training-cells"
        / f"round_{int(round_no):02d}"
        / "mixed-refresh"
    )
    if mixed_refresh.is_dir():
        destination = audit / "discarded-training-journals" / "mixed-refresh"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(mixed_refresh), str(destination))
        discarded_journals.append(f"round_{int(round_no):02d}/mixed-refresh")

    summary = {
        "schema_version": 1,
        "interrupted_round": int(round_no),
        "candidate_id": candidate_meta.get("candidate_id", candidate_id),
        "base_commit": candidate_meta.get("base_commit"),
        "stored_code_sha256": stored_code_sha256,
        "resumed_code_sha256": resumed_code_sha256,
        "config_drift": dict(config_drift or {}),
        "discarded_training_journals": discarded_journals,
        "policy": "archive_partial_candidate_and_rerun_same_meta_round",
    }
    ArtifactStore(root).write_json(audit / "resume.json", summary)
    return {**summary, "audit_path": audit.relative_to(root).as_posix()}


archive_interrupted_pi_source_candidate = rollback_interrupted_pi_source_meta_edit


# --- Crash Recovery Point (d): Post-accept() half-committed round completion -


def discover_pending_pi_source_commit_replay(
    run_dir: Path | str,
    *,
    expected_steps: int,
) -> Any | None:
    """Return a validated CommitReplayPlan when ``accept()`` landed before decision."""
    from .pi_source.commit_resume import CommitResumeError, commit_replay_plan

    try:
        return commit_replay_plan(run_dir, expected_steps=int(expected_steps))
    except CommitResumeError:
        return None


def prepare_pi_source_commit_resume(
    run_dir: Path | str,
    *,
    cfg: RunConfig,
    schedule: dict[str, Any],
    splits: dict[str, list[str]],
    current_provenance: dict[str, Any],
    expected_steps: int,
    allow_infra_patch_resume: bool = False,
) -> tuple[list[RoundRecord], Any, RoundRecord]:
    """Validate provenance and reconstruct an accepted round missing its commit tail."""
    from .pi_source.commit_resume import (
        CommitResumeError,
        archive_commit_replay,
        commit_replay_plan,
        reconstruct_round_record,
    )

    root = Path(run_dir)
    stored_config = _load_json_object(
        root / "config.resolved.json", "Pi source commit resume config"
    )
    if _load_json_object(
        root / "training-schedule.json", "Pi source commit resume schedule"
    ) != schedule:
        raise RoundResumeValidationError(
            "Pi source commit resume schedule changed"
        )
    if _load_json_object(
        root / "splits.resolved.json", "Pi source commit resume split"
    ) != splits:
        raise RoundResumeValidationError(
            "Pi source commit resume task ids changed"
        )
    stored_provenance = _load_json_object(
        root / "provenance.json", "Pi source commit resume provenance"
    )
    provenance_audit = validate_resume_provenance(
        stored_provenance,
        current_provenance,
        allow_infra_patch_resume=allow_infra_patch_resume,
        stored_config=stored_config,
        current_cfg=cfg,
        stable_fields=(
            "code_sha256",
            "meta_workbench_sha256",
            "split_sha256",
            "runtime_versions",
            "train_task_ids_sha256",
            "test_task_ids_sha256",
            "evaluation_protocol_sha256",
            "evaluator_runtime_sha256",
            "task_definitions_sha256",
        ),
    )
    try:
        plan = commit_replay_plan(root, expected_steps=int(expected_steps))
    except CommitResumeError as exc:
        raise RoundResumeValidationError(
            f"Pi source commit resume refused: {exc}"
        ) from exc

    decisions = [
        RoundRecord.from_json(
            _load_json_object(path, f"Pi source decision {path.parent.name}")
        )
        for path in sorted(
            (root / "pi-source-evolution" / "rounds").glob("round-*/decision.json")
        )
    ]
    if [record.round for record in decisions] != list(range(1, plan.round_no)):
        raise RoundResumeValidationError(
            "Pi source commit resume did not preserve the clean prefix"
        )
    record, evidence = reconstruct_round_record(
        root,
        plan,
        provenance=dict(stored_provenance),
        budget_tokens=int(cfg.budget_tokens),
    )
    evidence["stored_code_sha256"] = provenance_audit["stored_code_sha256"]
    evidence["resumed_code_sha256"] = provenance_audit["resumed_code_sha256"]
    evidence["allow_infra_patch_resume"] = provenance_audit[
        "allow_infra_patch_resume"
    ]
    audit = archive_commit_replay(root, plan, evidence=evidence)
    ArtifactStore(root).write_json(audit / "round-record.json", record.to_json())
    return decisions, plan, record


def complete_accepted_pi_source_round(
    plan: Any,
    state: Any,
    usage_meter: Any,
    ledger: Any,
    cfg: Any,
    *,
    controller: Any,
    record: RoundRecord,
) -> RoundRecord:
    """Complete a Pi-source round that crashed after ``controller.accept()``."""
    from .pi_source.round import (
        complete_accepted_pi_source_round as _complete_accepted_pi_source_round,
    )

    return _complete_accepted_pi_source_round(
        plan,
        state,
        usage_meter,
        ledger,
        cfg,
        controller=controller,
        record=record,
    )
