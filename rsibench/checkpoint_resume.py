"""Auditable continuation checkpoints for staged RSI runs.

This module deliberately has no CLI or transition dependency. It validates a
completed source run, identifies the accepted harness state at a round boundary,
and materializes the evidence required by a future continuation integration.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping

from .config import RunConfig
from .provenance import _canonical_effective_config
from .types import RoundRecord


SCHEMA_VERSION = 3


class CheckpointValidationError(ValueError):
    """The source run is incomplete, inconsistent, or has changed."""


@dataclass(frozen=True)
class FileEvidence:
    relative_path: str
    sha256: str
    size_bytes: int
    kind: str


@dataclass(frozen=True)
class ContinuationCheckpoint:
    schema_version: int
    source_run: str
    source_run_id: str
    completed_step: int
    source_step: int
    generation: int
    accepted_steps: tuple[int, ...]
    schedule_sha256: str
    harness_relative_path: str
    harness_sha256: str
    source_provenance: dict[str, Any]
    source_config_sha256: str
    resolved_split_sha256: str
    evidence: tuple[FileEvidence, ...]
    archive_roots: tuple[str, ...]
    private_selection_roots: tuple[str, ...]
    trajectory_refs: tuple[str, ...]

    def to_json(self) -> dict[str, Any]:
        value = asdict(self)
        value["accepted_steps"] = list(self.accepted_steps)
        value["evidence"] = [asdict(item) for item in self.evidence]
        value["archive_roots"] = list(self.archive_roots)
        value["private_selection_roots"] = list(
            self.private_selection_roots
        )
        value["trajectory_refs"] = list(self.trajectory_refs)
        return value


def load_resolved_run_config(path: Path | str) -> RunConfig:
    """Load the frozen effective config without process-environment overrides."""
    value = _load_json(Path(path), "resolved config")
    known = {field.name for field in fields(RunConfig) if field.init}
    unknown = set(value) - known - {"same_model_roles"}
    if unknown:
        raise _fail(f"resolved config contains unknown keys: {sorted(unknown)}")
    data = {key: item for key, item in value.items() if key in known}
    if isinstance(data.get("banned_imports"), list):
        data["banned_imports"] = tuple(data["banned_imports"])
    if isinstance(data.get("web_allowlist"), list):
        data["web_allowlist"] = tuple(data["web_allowlist"])
    try:
        config = RunConfig(**data)
    except (TypeError, ValueError) as exc:
        raise _fail(f"resolved config cannot be restored: {exc}") from exc
    if _canonical_json_sha256(config.to_json()) != _canonical_json_sha256(value):
        raise _fail("resolved config is not a complete canonical RunConfig")
    return config


def load_round_records(result: dict[str, Any]) -> list[RoundRecord]:
    value = result.get("rounds")
    if not isinstance(value, list):
        raise _fail("result rounds must be a list")
    try:
        return [RoundRecord.from_json(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise _fail(f"result round record cannot be restored: {exc}") from exc


def _fail(message: str) -> CheckpointValidationError:
    return CheckpointValidationError(message)


def _require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise _fail(f"missing {label}: {path}")
    return path


def _require_dir(path: Path, label: str) -> Path:
    if not path.is_dir():
        raise _fail(f"missing {label}: {path}")
    return path


def _load_json(path: Path, label: str) -> dict[str, Any]:
    _require_file(path, label)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _fail(f"invalid {label} JSON at {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise _fail(f"{label} must be a JSON object: {path}")
    return value


def _load_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    _require_file(path, label)
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise _fail(f"cannot read {label} at {path}: {exc}") from exc
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise _fail(
                f"invalid {label} JSONL at {path}:{line_no}: {exc}"
            ) from exc
        if not isinstance(row, dict):
            raise _fail(f"{label} row {line_no} must be a JSON object")
        rows.append(row)
    return rows


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_sha256(root: Path) -> str:
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise _fail(f"harness is not a directory: {root}")
    digest = hashlib.sha256()
    files = 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            try:
                target = path.resolve(strict=True)
                target.relative_to(root)
            except (OSError, ValueError) as exc:
                raise _fail(
                    f"symlink escapes or is broken in harness: {path}"
                ) from exc
            if target.is_dir():
                raise _fail(
                    f"directory symlink is ambiguous in harness: {path}"
                )
        if not path.is_file():
            continue
        files += 1
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    if files == 0:
        raise _fail(f"harness contains no files: {root}")
    return digest.hexdigest()


def _canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _relative(root: Path, path: Path) -> str:
    try:
        return (
            path.resolve(strict=True)
            .relative_to(root.resolve(strict=True))
            .as_posix()
        )
    except ValueError as exc:
        raise _fail(f"artifact escapes source run: {path}") from exc


def _validate_splits(
    split: dict[str, Any], result: dict[str, Any]
) -> None:
    buckets: dict[str, list[str]] = {}
    for key in ("train", "test"):
        value = split.get(key)
        if not isinstance(value, list) or not value:
            raise _fail(f"resolved split {key!r} must be a non-empty list")
        if not all(isinstance(item, str) and item for item in value):
            raise _fail(f"resolved split {key!r} contains an invalid task ID")
        if len(value) != len(set(value)):
            raise _fail(f"resolved split {key!r} contains duplicate task IDs")
        buckets[key] = value
    overlap = set(buckets["train"]) & set(buckets["test"])
    if overlap:
        raise _fail(
            f"resolved split buckets train/test overlap: {sorted(overlap)[:3]}"
        )
    expected = {
        "n_train": len(buckets["train"]),
        "n_test": len(buckets["test"]),
    }
    for key, value in expected.items():
        if result.get(key) != value:
            raise _fail(
                f"result {key}={result.get(key)!r} disagrees with resolved split {value}"
            )


def _validate_result_config(
    result: dict[str, Any], config: dict[str, Any], completed_round: int
) -> list[dict[str, Any]]:
    if result.get("invalid") is not False:
        raise _fail(
            "source run is invalid and cannot be continued: "
            + str(result.get("invalid_reason") or "invalid=true")
        )
    if result.get("fatal_infrastructure_error") is not None:
        raise _fail("source run has a fatal infrastructure error")
    if result.get("rounds_run") != completed_round:
        raise _fail(
            f"source run completed {result.get('rounds_run')!r} rounds; "
            f"checkpoint boundary is {completed_round}"
        )
    rounds = result.get("rounds")
    if not isinstance(rounds, list) or len(rounds) != completed_round:
        raise _fail("result rounds do not match rounds_run")
    for expected_round, row in enumerate(rounds, start=1):
        if not isinstance(row, dict) or row.get("round") != expected_round:
            raise _fail("result rounds must be contiguous and one-based")

    scalar_pairs = {
        "model": "model",
        "condition": "condition",
        "starting_state": "starting_state",
        "select": "select",
        "shuffle_seed": "shuffle_seed",
        "task_model_id": "task_model_id",
        "meta_model_id": "meta_model_id",
        "same_model_roles": "same_model_roles",
    }
    for result_key, config_key in scalar_pairs.items():
        if result.get(result_key) != config.get(config_key):
            raise _fail(
                f"result {result_key} disagrees with config {config_key}"
            )
    if "fixed_meta_agent" in result and (
        bool(result.get("fixed_meta_agent", False))
        != bool(config.get("fixed_meta_agent", False))
    ):
        raise _fail("result fixed_meta_agent disagrees with config fixed_meta_agent")
    configured_rounds = int(config.get("num_steps", 0))
    if configured_rounds != completed_round:
        raise _fail(
            f"resolved config describes {configured_rounds} rounds, not {completed_round}"
        )
    return rounds


def _audit_row(round_row: dict[str, Any]) -> dict[str, Any]:
    value = dict(round_row)
    value.pop("selection_task_ids", None)
    return value


def _expected_visible_ledger(
    audit_rows: list[dict[str, Any]], condition: str
) -> list[dict[str, Any]]:
    if condition == "no_update":
        return []
    if condition == "accepted_ledger":
        return audit_rows
    if condition != "accepted_only":
        raise _fail(f"unknown feedback condition: {condition!r}")
    visible: list[dict[str, Any]] = []
    for row in audit_rows:
        accepted = [
            outcome
            for outcome in row.get("outcomes", [])
            if isinstance(outcome, dict) and outcome.get("accepted") is True
        ]
        if not accepted:
            continue
        item = dict(row)
        item["outcomes"] = accepted
        item["note"] = ""
        visible.append(item)
    return visible


def _decision_roots(
    root: Path, rounds: list[dict[str, Any]]
) -> tuple[list[Path], list[Path]]:
    decisions: dict[int, tuple[Path, dict[str, Any]]] = {}
    archive = _require_dir(root / "meta_workspace" / "archive", "meta archive")
    for path in sorted(archive.glob("step_*/decision.json")):
        value = _load_json(path, "round decision")
        round_no = value.get("round")
        if not isinstance(round_no, int) or round_no < 1:
            raise _fail(f"decision has invalid round: {path}")
        if round_no in decisions:
            raise _fail(f"multiple decisions found for round {round_no}")
        decisions[round_no] = (path, value)

    archive_roots: list[Path] = []
    selection_roots: list[Path] = []
    for row in rounds:
        round_no = int(row["round"])
        if round_no not in decisions:
            raise _fail(f"missing archive decision for round {round_no}")
        path, decision = decisions[round_no]
        if decision != row:
            raise _fail(
                f"archive decision disagrees with result round {round_no}"
            )
        round_root = path.parent
        archive_roots.append(round_root)
        private_root = root / "private_test_selection" / round_root.name
        gate_ran = (
            row.get("selection_current") is not None
            or row.get("selection_candidate") is not None
        )
        if row.get("selection_source") == "test" and gate_ran:
            _require_dir(
                private_root, f"round {round_no} private test selection"
            )
            selection_roots.append(private_root)
    return archive_roots, selection_roots


def _accepted_proposal_harness(root: Path, row: dict[str, Any]) -> Path:
    accepted = [
        item
        for item in row.get("outcomes", [])
        if isinstance(item, dict) and item.get("accepted") is True
    ]
    if len(accepted) != 1:
        raise _fail(
            f"accepted round {row.get('round')} must have exactly one accepted outcome"
        )
    candidates: list[Path] = []
    for reference in accepted[0].get("artifact_refs", []):
        if not isinstance(reference, str) or not reference:
            raise _fail("accepted outcome has an invalid artifact reference")
        candidate = root / reference / "task-agent" / "harness"
        if candidate.is_dir():
            candidates.append(candidate)
    if len(candidates) != 1:
        raise _fail(
            f"accepted round {row.get('round')} does not identify one archived harness"
        )
    return candidates[0]


def _validate_state_chain(
    root: Path,
    rounds: list[dict[str, Any]],
    provenance: dict[str, Any],
) -> dict[int, str]:
    hashes: dict[int, str] = {}
    initial = _require_dir(root / "agent_r0", "A0 harness")
    hashes[0] = _tree_sha256(initial)
    if hashes[0] != provenance.get("initial_harness_sha256"):
        raise _fail("A0 harness hash disagrees with provenance")
    previous = hashes[0]
    for row in rounds:
        round_no = int(row["round"])
        snapshot = _require_dir(
            root / f"agent_r{round_no}", f"round {round_no} frozen harness"
        )
        digest = _tree_sha256(snapshot)
        hashes[round_no] = digest
        if row.get("accepted") is True:
            archived = _accepted_proposal_harness(root, row)
            if _tree_sha256(archived) != digest:
                raise _fail(
                    f"round {round_no} frozen harness does not match accepted proposal"
                )
        elif digest != previous:
            raise _fail(f"rejected round {round_no} changed the frozen harness")
        previous = digest

    current = _require_dir(root / "agent_current", "current harness")
    if _tree_sha256(current) != previous:
        raise _fail("agent_current disagrees with the final frozen harness")
    return hashes


def _resolve_reference(root: Path, owner: Path, value: str) -> Path:
    if Path(value).is_absolute():
        raise _fail(f"absolute artifact reference is not portable: {value}")
    run_relative_prefixes = (
        "meta_workspace/",
        "private_test_selection/",
        "audit/",
        "agent_r",
        "best_harness",
    )
    candidate = (
        root / value if value.startswith(run_relative_prefixes) else owner / value
    )
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise _fail(
            f"missing or escaping artifact reference {value!r} in {owner}"
        ) from exc
    return resolved


def _json_references(root: Path, path: Path) -> list[Path]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _fail(f"invalid archive metadata JSON at {path}: {exc}") from exc
    references: list[Path] = []

    def visit(item: Any, key: str | None = None) -> None:
        if key == "artifact_refs":
            if not isinstance(item, list):
                raise _fail(f"artifact_refs must be a list in {path}")
            for reference in item:
                if not isinstance(reference, str) or not reference:
                    raise _fail(f"invalid artifact_refs entry in {path}")
                references.append(_resolve_reference(root, path.parent, reference))
            return
        if key in {"artifact", "trajectory"} and item is not None:
            if not isinstance(item, str) or not item:
                raise _fail(f"invalid {key} reference in {path}")
            references.append(_resolve_reference(root, path.parent, item))
            return
        if isinstance(item, dict):
            for child_key, child in item.items():
                visit(child, str(child_key))
        elif isinstance(item, list):
            for child in item:
                visit(child, key)

    visit(value)
    return references


def _iter_files(paths: Iterable[Path]) -> Iterable[Path]:
    for path in paths:
        if path.is_file():
            yield path
        elif path.is_dir():
            yield from (
                item for item in sorted(path.rglob("*")) if item.is_file()
            )
        else:
            raise _fail(f"missing evidence path: {path}")


def _collect_evidence(
    root: Path,
    archive_roots: list[Path],
    selection_roots: list[Path],
) -> tuple[tuple[FileEvidence, ...], tuple[str, ...]]:
    fixed = [
        root / "result.json",
        root / "provenance.json",
        root / "config.resolved.json",
        root / "splits.resolved.json",
        root / "audit" / "ledger.full.jsonl",
        root / "meta_workspace" / "AGENT.md",
        root / "meta_workspace" / "ledger.jsonl",
        root / "training-evidence-current.json",
        root / "training-schedule.json",
    ]
    gate_cache = root / "test-gate-cache.json"
    if gate_cache.is_file():
        fixed.append(gate_cache)
    for path in fixed:
        _require_file(path, "continuation evidence")

    all_files = set(_iter_files([*fixed, *archive_roots, *selection_roots]))
    trajectories: set[str] = set()
    pending_json = [path for path in all_files if path.suffix == ".json"]
    visited_json: set[Path] = set()
    while pending_json:
        path = pending_json.pop()
        if path in visited_json:
            continue
        visited_json.add(path)
        for reference in _json_references(root, path):
            added = list(_iter_files([reference]))
            for item in added:
                if item not in all_files and item.suffix == ".json":
                    pending_json.append(item)
                all_files.add(item)
                if item.name == "trajectory.jsonl":
                    trajectories.add(_relative(root, item))

    for path in sorted(all_files):
        if path.name == "score.json" and "repeat_" in path.parent.name:
            score = _load_json(path, "task score")
            trajectory = score.get("trajectory")
            if not isinstance(trajectory, str) or not trajectory:
                raise _fail(
                    f"full task trajectory is not referenced by {path}"
                )

    repeat_trajectories = {
        _relative(root, path)
        for path in all_files
        if path.name == "trajectory.jsonl" and "repeat_" in path.parent.name
    }
    if not repeat_trajectories:
        raise _fail("source run has no complete repeat trajectory evidence")
    trajectories.update(repeat_trajectories)

    evidence: list[FileEvidence] = []
    for path in sorted(all_files, key=lambda item: _relative(root, item)):
        relative = _relative(root, path)
        if relative.startswith("meta_workspace/archive/"):
            kind = "archive"
        elif relative.startswith("private_test_selection/"):
            kind = "private_test_selection"
        elif relative.endswith("ledger.jsonl") or "ledger.full" in relative:
            kind = "ledger"
        else:
            kind = "run_metadata"
        evidence.append(
            FileEvidence(
                relative_path=relative,
                sha256=_sha256_file(path),
                size_bytes=path.stat().st_size,
                kind=kind,
            )
        )
    return tuple(evidence), tuple(sorted(trajectories))


def validate_continuation_resume(
    checkpoint: ContinuationCheckpoint,
    *,
    current_provenance: Mapping[str, Any],
    current_cfg: RunConfig | Mapping[str, Any],
    allow_infra_patch_resume: bool = False,
) -> dict[str, Any]:
    """Fail-closed validation before resuming from a ContinuationCheckpoint.

    Checks symmetric (bidirectional) ``fixed_meta_agent`` compatibility and
    ``code_sha256`` drift (requiring ``allow_infra_patch_resume=True`` and
    recording old/new hashes).
    """
    source_root = Path(checkpoint.source_run)
    stored_config = _load_json(
        source_root / "config.resolved.json", "checkpoint resolved config"
    )
    stored_fixed = bool(stored_config.get("fixed_meta_agent", False))
    current_fixed = (
        bool(current_cfg.get("fixed_meta_agent", False))
        if isinstance(current_cfg, Mapping)
        else current_cfg.fixed_meta_agent
    )
    if stored_fixed != current_fixed:
        raise _fail(
            "continuation fixed_meta_agent mismatch: "
            f"stored={stored_fixed!r}, resumed={current_fixed!r}"
        )
    pi_evol = checkpoint.source_provenance.get("pi_source_evolution")
    if isinstance(pi_evol, Mapping) and "fixed_meta_agent" in pi_evol:
        if bool(pi_evol["fixed_meta_agent"]) != current_fixed:
            raise _fail(
                "continuation provenance fixed_meta_agent disagrees with resumed config"
            )
    stored_code = str(checkpoint.source_provenance.get("code_sha256") or "")
    resumed_code = str(current_provenance.get("code_sha256") or "")
    if stored_code != resumed_code and not allow_infra_patch_resume:
        raise _fail(
            "continuation controller code_sha256 changed; pass "
            "--allow-infra-patch-resume to override"
        )
    return {
        "stored_code_sha256": stored_code,
        "resumed_code_sha256": resumed_code,
        "code_sha256_changed": stored_code != resumed_code,
        "allow_infra_patch_resume": bool(allow_infra_patch_resume),
        "fixed_meta_agent": current_fixed,
    }


def build_continuation_checkpoint(
    run_dir: Path | str, *, completed_step: int
) -> ContinuationCheckpoint:
    """Validate a completed staged run and return an immutable checkpoint."""
    if completed_step < 1:
        raise _fail("completed_step must be positive")
    root = Path(run_dir).resolve(strict=True)
    _require_dir(root, "source run")
    result = _load_json(root / "result.json", "run result")
    provenance = _load_json(root / "provenance.json", "run provenance")
    config = _load_json(root / "config.resolved.json", "resolved config")
    split = _load_json(root / "splits.resolved.json", "resolved split")

    if result.get("provenance") != provenance:
        raise _fail("result provenance disagrees with provenance.json")
    effective_hash = hashlib.sha256(
        _canonical_effective_config(config)
    ).hexdigest()
    if provenance.get("effective_config_sha256") != effective_hash:
        raise _fail("resolved config hash disagrees with provenance")
    _validate_splits(split, result)
    rounds = _validate_result_config(result, config, completed_step)
    pi_evol = provenance.get("pi_source_evolution")
    if isinstance(pi_evol, Mapping):
        cfg_fixed = bool(config.get("fixed_meta_agent", False))
        if (
            "fixed_meta_agent" in pi_evol
            and bool(pi_evol.get("fixed_meta_agent")) != cfg_fixed
        ):
            raise _fail(
                "provenance pi_source_evolution.fixed_meta_agent disagrees with config"
            )
        if (
            "meta_runtime_follows_accepted_generation" in pi_evol
            and bool(pi_evol.get("meta_runtime_follows_accepted_generation"))
            != (not cfg_fixed)
        ):
            raise _fail(
                "provenance meta_runtime_follows_accepted_generation disagrees with fixed_meta_agent"
            )

    schedule = _load_json(root / "training-schedule.json", "training schedule")
    from .training_schedule import generate_training_schedule

    expected_schedule = generate_training_schedule(
        split["train"],
        train_batch_size=int(config["train_batch_size"]),
        num_steps=completed_step,
        train_rollouts_per_task=int(config["train_rollouts_per_task"]),
        shuffle_seed=int(config["shuffle_seed"]),
        without_replacement_until_exhausted=bool(
            config["without_replacement_until_exhausted"]
        ),
    ).to_json()
    if schedule != expected_schedule:
        raise _fail(
            "training schedule does not match the frozen split and B/T sampling contract"
        )
    if schedule.get("num_steps") != completed_step:
        raise _fail("training schedule is not frozen at completed_step")
    schedule_sha256 = schedule.get("schedule_sha256")
    if not isinstance(schedule_sha256, str) or not schedule_sha256:
        raise _fail("training schedule has no schedule_sha256")
    scheduled_batches = schedule.get("steps")
    if (
        not isinstance(scheduled_batches, list)
        or len(scheduled_batches) != completed_step
    ):
        raise _fail("training schedule steps do not match completed_step")
    for row, scheduled in zip(rounds, scheduled_batches, strict=True):
        if row.get("train_task_ids") != scheduled.get("task_ids"):
            raise _fail(
                f"step {row.get('round')} disagrees with training schedule"
            )

    audit_path = root / "audit" / "ledger.full.jsonl"
    visible_path = root / "meta_workspace" / "ledger.jsonl"
    audit_rows = _load_jsonl(audit_path, "audit ledger")
    if audit_rows != [_audit_row(row) for row in rounds]:
        raise _fail("audit ledger disagrees with result rounds")
    visible_rows = _load_jsonl(visible_path, "agent-visible ledger")
    expected_visible = _expected_visible_ledger(
        audit_rows, str(config.get("condition"))
    )
    if visible_rows != expected_visible:
        raise _fail("agent-visible ledger violates the feedback condition")

    accepted_from_rounds = tuple(
        int(row["round"]) for row in rounds if row.get("accepted") is True
    )
    raw_accepted = result.get("accepted_steps")
    if raw_accepted != list(accepted_from_rounds):
        raise _fail("accepted_steps disagrees with step decisions")
    source_round = accepted_from_rounds[-1] if accepted_from_rounds else 0
    generation = len(accepted_from_rounds)

    from .training_batch import training_evidence_from_json

    training_evidence = _load_json(
        root / "training-evidence-current.json", "current training evidence"
    )
    try:
        evidence_generation, evidence_source_round, evidence_evaluation = (
            training_evidence_from_json(training_evidence)
        )
    except ValueError as exc:
        raise _fail(f"current training evidence is invalid: {exc}") from exc
    if (
        evidence_generation != generation
        or evidence_source_round != completed_step
    ):
        raise _fail("current training evidence disagrees with completed steps")
    if not evidence_evaluation.task_ids:
        raise _fail("current training evidence has no task IDs")

    archive_roots, selection_roots = _decision_roots(root, rounds)
    state_hashes = _validate_state_chain(root, rounds, provenance)
    harness_hash = state_hashes[source_round]

    manifest = _load_json(root / "best_harness.json", "best harness manifest")
    expected_manifest = {
        "selection_source": config.get("select"),
        "source_step": source_round,
        "source_round": source_round,
        "generation": generation,
        "accepted_steps": list(accepted_from_rounds),
        "accepted_rounds": list(accepted_from_rounds),
        "path": "best_harness",
    }
    if manifest != expected_manifest:
        raise _fail("best_harness.json disagrees with accepted generations")
    if (
        _tree_sha256(_require_dir(root / "best_harness", "best harness"))
        != harness_hash
    ):
        raise _fail(
            "best_harness contents disagree with selected frozen harness"
        )

    evidence, trajectories = _collect_evidence(
        root, archive_roots, selection_roots
    )
    return ContinuationCheckpoint(
        schema_version=SCHEMA_VERSION,
        source_run=str(root),
        source_run_id=root.name,
        completed_step=completed_step,
        source_step=source_round,
        generation=generation,
        accepted_steps=accepted_from_rounds,
        schedule_sha256=schedule_sha256,
        harness_relative_path=f"agent_r{source_round}",
        harness_sha256=harness_hash,
        source_provenance=provenance,
        source_config_sha256=_canonical_json_sha256(config),
        resolved_split_sha256=_canonical_json_sha256(split),
        evidence=evidence,
        archive_roots=tuple(_relative(root, path) for path in archive_roots),
        private_selection_roots=tuple(
            _relative(root, path) for path in selection_roots
        ),
        trajectory_refs=trajectories,
    )


def _copy_file(
    source: Path, destination: Path, mode: Literal["copy", "hardlink"]
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        os.link(source, destination)
    else:
        shutil.copy2(source, destination)


def _checkpoint_source_path(
    source_root: Path, relative_path: str, *, directory: bool
) -> Path:
    if not relative_path or Path(relative_path).is_absolute():
        raise _fail(f"invalid checkpoint-relative path: {relative_path!r}")
    try:
        path = (source_root / relative_path).resolve(strict=True)
        path.relative_to(source_root)
    except (OSError, ValueError) as exc:
        raise _fail(
            f"checkpoint path escapes or is missing: {relative_path}"
        ) from exc
    if directory and not path.is_dir():
        raise _fail(f"checkpoint directory is missing: {relative_path}")
    if not directory and not path.is_file():
        raise _fail(f"checkpoint file is missing: {relative_path}")
    return path


def materialize_continuation(
    checkpoint: ContinuationCheckpoint,
    destination: Path | str,
    *,
    file_mode: Literal["copy", "hardlink"] = "copy",
) -> Path:
    """Atomically materialize a verified continuation bundle."""
    if checkpoint.schema_version != SCHEMA_VERSION:
        raise _fail(
            f"unsupported checkpoint schema {checkpoint.schema_version}"
        )
    if file_mode not in {"copy", "hardlink"}:
        raise _fail(f"unsupported materialization mode: {file_mode!r}")
    source_root = Path(checkpoint.source_run).resolve(strict=True)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(
            f"continuation directory already exists: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)

    harness_source = _checkpoint_source_path(
        source_root, checkpoint.harness_relative_path, directory=True
    )
    if _tree_sha256(harness_source) != checkpoint.harness_sha256:
        raise _fail("checkpoint harness changed after checkpoint creation")
    for evidence in checkpoint.evidence:
        path = _checkpoint_source_path(
            source_root, evidence.relative_path, directory=False
        )
        if (
            path.stat().st_size != evidence.size_bytes
            or _sha256_file(path) != evidence.sha256
        ):
            raise _fail(
                f"checkpoint evidence changed after creation: {evidence.relative_path}"
            )

    temp = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-", dir=destination.parent
        )
    )
    try:
        for path in _iter_files([harness_source]):
            relative = path.relative_to(harness_source)
            _copy_file(path, temp / "harness" / relative, file_mode)
        for evidence in checkpoint.evidence:
            _copy_file(
                _checkpoint_source_path(
                    source_root, evidence.relative_path, directory=False
                ),
                temp / "source" / evidence.relative_path,
                file_mode,
            )
        if _tree_sha256(temp / "harness") != checkpoint.harness_sha256:
            raise _fail("materialized harness hash verification failed")
        for evidence in checkpoint.evidence:
            copied = temp / "source" / evidence.relative_path
            if (
                copied.stat().st_size != evidence.size_bytes
                or _sha256_file(copied) != evidence.sha256
            ):
                raise _fail(
                    f"materialized evidence hash verification failed: "
                    f"{evidence.relative_path}"
                )
        (temp / "checkpoint.json").write_text(
            json.dumps(checkpoint.to_json(), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        os.replace(temp, destination)
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return destination
