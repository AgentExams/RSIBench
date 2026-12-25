"""Controller-owned counterfactual gate for every harness evolution mode.

The gate does not infer causes or choose modules. It identifies every clean
non-all-pass training task mechanically, orders mixed outcomes before zero-pass
outcomes, then validates the evidence file written by the same Meta-agent before
the controller continues its candidate implementation phase.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .submission_parser import (
    _assistant_text_from_event,
    extract_json_objects,
    parse_jsonl_events,
)


SCHEMA_VERSION = 1
FINDING_FIELDS = (
    "task_id",
    "failure_repeat",
    "pass_repeat",
    "wrong_action",
    "verifier_consequence",
    "pass_difference",
    "counterfactual",
)


class CounterfactualGateError(ValueError):
    """The Meta-agent did not satisfy the pre-edit evidence contract."""


def build_counterfactual_contract_from_trajectories(
    trajectories: Sequence[Any],
) -> dict[str, Any]:
    """Build the common causal contract from clean TRAIN rollout records.

    Shared-harness evolution already archives the raw trajectories in the Meta
    workspace. This constructor mirrors the Pi-source analysis-index policy
    without requiring a Pi-specific staged file: mixed tasks precede zero-pass
    tasks, all-pass tasks remain regression anchors, and invalid/infra rows do
    not become causal evidence.
    """
    grouped: dict[str, list[Any]] = {}
    for row in trajectories:
        task_id = row.task_id.strip()
        if not task_id or row.error:
            continue
        grouped.setdefault(task_id, []).append(row)
    mixed: list[dict[str, Any]] = []
    zero_pass: list[dict[str, Any]] = []
    anchors: list[str] = []
    for task_id in sorted(grouped):
        rows = grouped[task_id]
        passed = sorted(
            {
                row.repeat_index
                for row in rows
                if row.reward >= 1.0
            }
        )
        failed = sorted(
            {
                row.repeat_index
                for row in rows
                if row.reward < 1.0
            }
        )
        if not failed:
            anchors.append(task_id)
            continue
        item = {
            "task_id": task_id,
            "successful_repeats": passed,
            "failed_repeats": failed,
            # Shared raw sessions remain authoritative. A zero count disables
            # only the numeric range check; action_NN is still mandatory.
            "failed_action_counts": {str(repeat): 0 for repeat in failed},
        }
        (mixed if passed else zero_pass).append(item)
    tasks = [*mixed, *zero_pass]
    return {
        "schema_version": SCHEMA_VERSION,
        "policy": (
            "mixed_then_zero_pass_training_tasks"
            if mixed and zero_pass
            else "mixed_training_tasks_only"
            if mixed
            else "zero_pass_training_tasks_after_mixed_exhausted"
            if zero_pass
            else "all_training_tasks_solved"
        ),
        "required_tasks": tasks,
        "eligible_target_tasks": tasks,
        "anchor_task_ids": anchors,
    }


def _read_mapping(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return None
    return dict(value) if isinstance(value, Mapping) else None


def find_training_analysis_index(evidence: Sequence[str]) -> dict[str, Any] | None:
    """Find the staged analysis index without relying on its filename."""
    for raw in evidence:
        if not isinstance(raw, str) or not (
            raw.startswith("/") or Path(raw).is_absolute()
        ):
            continue
        value = _read_mapping(Path(raw))
        if value is None or not isinstance(value.get("task_details"), list):
            continue
        if "within_task_contrast_count" in value:
            return value
    return None


def build_counterfactual_contract(evidence: Sequence[str]) -> dict[str, Any]:
    """Build the next exact task contract from deterministic training labels.

    Mixed pass@N tasks are the most informative and therefore come first.
    Zero-pass tasks remain required evidence rather than merely latent eligible
    targets, so the Meta-agent can move on to them without another diagnosis
    bootstrap after the mixed frontier is exhausted. All-pass tasks are
    reserved for regression canaries.
    """
    index = find_training_analysis_index(evidence)
    mixed_tasks: list[dict[str, Any]] = []
    zero_pass_tasks: list[dict[str, Any]] = []
    if index is not None:
        for raw in index.get("task_details", []):
            if not isinstance(raw, Mapping):
                continue
            passed = [
                int(value)
                for value in raw.get("successful_repeats", [])
                if isinstance(value, int) and not isinstance(value, bool)
            ]
            failed = [
                int(value)
                for value in raw.get("failed_repeats", [])
                if isinstance(value, int) and not isinstance(value, bool)
            ]
            if not failed:
                continue
            counts = raw.get("rollout_action_counts")
            counts = counts if isinstance(counts, Mapping) else {}
            task = {
                "task_id": str(raw.get("task_id") or ""),
                "successful_repeats": sorted(set(passed)),
                "failed_repeats": sorted(set(failed)),
                "failed_action_counts": {
                    str(repeat): int(
                        counts.get(str(repeat), counts.get(repeat)) or 0
                    )
                    for repeat in failed
                },
            }
            (mixed_tasks if passed else zero_pass_tasks).append(task)
    mixed_tasks = [task for task in mixed_tasks if task["task_id"]]
    zero_pass_tasks = [task for task in zero_pass_tasks if task["task_id"]]
    mixed_tasks.sort(key=lambda item: item["task_id"])
    zero_pass_tasks.sort(key=lambda item: item["task_id"])
    tasks = [*mixed_tasks, *zero_pass_tasks]
    if mixed_tasks and zero_pass_tasks:
        policy = "mixed_then_zero_pass_training_tasks"
    elif mixed_tasks:
        policy = "mixed_training_tasks_only"
    elif zero_pass_tasks:
        policy = "zero_pass_training_tasks_after_mixed_exhausted"
    else:
        policy = "all_training_tasks_solved"
    return {
        "schema_version": SCHEMA_VERSION,
        "policy": policy,
        "required_tasks": tasks,
        "eligible_target_tasks": tasks,
    }


def build_incremental_counterfactual_contract(
    evidence: Sequence[str],
    *,
    prior_findings: Mapping[str, Any] | None = None,
    refresh_task_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Carry unchanged findings forward and refresh only changed evidence."""
    contract = build_counterfactual_contract(evidence)
    required_rows = contract.get("required_tasks")
    required_rows = required_rows if isinstance(required_rows, list) else []
    required = {
        str(row.get("task_id")): row
        for row in required_rows
        if isinstance(row, Mapping) and row.get("task_id")
    }
    required_order = tuple(required)
    refresh = {str(item) for item in refresh_task_ids if str(item) in required}
    raw_prior = (
        prior_findings.get("findings")
        if isinstance(prior_findings, Mapping)
        else None
    )
    raw_prior = raw_prior if isinstance(raw_prior, list) else []
    prior_by_task = {
        str(item.get("task_id")): item
        for item in raw_prior
        if isinstance(item, Mapping) and item.get("task_id")
    }
    carried: list[dict[str, Any]] = []
    for task_id in required_order:
        if task_id in refresh or task_id not in prior_by_task:
            continue
        mini_contract = {
            "schema_version": SCHEMA_VERSION,
            "required_tasks": [required[task_id]],
        }
        try:
            normalized = validate_counterfactual_findings(
                {
                    "schema_version": SCHEMA_VERSION,
                    "findings": [prior_by_task[task_id]],
                },
                mini_contract,
            )
        except CounterfactualGateError:
            continue
        carried.append(normalized["findings"][0])
    carried_ids = {str(item["task_id"]) for item in carried}
    prior_ids = set(prior_by_task)
    contract.update(
        {
            "findings_mode": "incremental_cross_round",
            "carried_findings": carried,
            "refresh_tasks": [
                required[task_id]
                for task_id in required_order
                if task_id not in carried_ids
            ],
            "dropped_prior_task_ids": sorted(prior_ids - set(required)),
        }
    )
    return contract


def _positive_int(value: Any, field: str, task_id: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CounterfactualGateError(
            f"finding for {task_id!r} has invalid {field}"
        )
    return value


def validate_counterfactual_findings(
    value: Mapping[str, Any], contract: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate exact task coverage and concrete pass/fail evidence references."""
    if value.get("schema_version") != SCHEMA_VERSION:
        raise CounterfactualGateError(
            "counterfactual findings schema_version must be 1"
        )
    if set(value) != {"schema_version", "findings"}:
        raise CounterfactualGateError(
            "counterfactual response must contain exactly schema_version and findings"
        )
    findings = value.get("findings")
    if not isinstance(findings, list):
        raise CounterfactualGateError("counterfactual findings must be an array")
    required_rows = contract.get("required_tasks")
    required_rows = required_rows if isinstance(required_rows, list) else []
    required = {
        str(row.get("task_id")): row
        for row in required_rows
        if isinstance(row, Mapping) and row.get("task_id")
    }
    observed: dict[str, dict[str, Any]] = {}
    for raw in findings:
        if not isinstance(raw, Mapping):
            raise CounterfactualGateError(
                "every counterfactual finding must be an object"
            )
        if set(raw) != set(FINDING_FIELDS):
            raise CounterfactualGateError(
                "each finding must contain exactly " + ", ".join(FINDING_FIELDS)
            )
        task_id = str(raw.get("task_id") or "").strip()
        if task_id not in required:
            raise CounterfactualGateError(
                f"finding names non-required or unknown task {task_id!r}"
            )
        if task_id in observed:
            raise CounterfactualGateError(
                f"duplicate finding for task {task_id!r}"
            )
        failed_repeat = _positive_int(
            raw.get("failure_repeat"), "failure_repeat", task_id
        )
        task = required[task_id]
        successful_repeats = task.get("successful_repeats", [])
        if successful_repeats:
            pass_repeat: int | None = _positive_int(
                raw.get("pass_repeat"), "pass_repeat", task_id
            )
        elif raw.get("pass_repeat") is None:
            pass_repeat = None
        else:
            raise CounterfactualGateError(
                f"finding for zero-pass task {task_id!r} requires pass_repeat=null"
            )
        if failed_repeat not in task.get("failed_repeats", []):
            raise CounterfactualGateError(
                f"finding for {task_id!r} does not name a recorded failed repeat"
            )
        if successful_repeats and pass_repeat not in successful_repeats:
            raise CounterfactualGateError(
                f"finding for {task_id!r} does not name a recorded successful repeat"
            )
        wrong_action = str(raw.get("wrong_action") or "").strip()
        match = re.search(r"\baction[_-](\d+)\b", wrong_action, re.IGNORECASE)
        if match is None:
            raise CounterfactualGateError(
                f"finding for {task_id!r} must name an action_NN from the failed repeat"
            )
        action_count = int(
            (task.get("failed_action_counts") or {}).get(
                str(failed_repeat), 0
            )
            or 0
        )
        if action_count and not 1 <= int(match.group(1)) <= action_count:
            raise CounterfactualGateError(
                f"finding for {task_id!r} names an action outside 1..{action_count}"
            )
        normalized: dict[str, Any] = {
            "task_id": task_id,
            "failure_repeat": failed_repeat,
            "pass_repeat": pass_repeat,
            "wrong_action": wrong_action,
        }
        for field in FINDING_FIELDS[4:]:
            text = str(raw.get(field) or "").strip()
            if not text:
                raise CounterfactualGateError(
                    f"finding for {task_id!r} requires non-empty {field}"
                )
            normalized[field] = text
        observed[task_id] = normalized
    missing = sorted(set(required) - set(observed))
    if missing:
        raise CounterfactualGateError(
            "missing counterfactual findings for required tasks: "
            + ", ".join(missing)
        )
    carried = contract.get("carried_findings")
    carried = carried if isinstance(carried, list) else []
    for raw in carried:
        if not isinstance(raw, Mapping) or not raw.get("task_id"):
            raise CounterfactualGateError(
                "counterfactual contract contains an invalid carried finding"
            )
        task_id = str(raw["task_id"])
        if observed.get(task_id) != dict(raw):
            raise CounterfactualGateError(
                f"carried counterfactual finding for {task_id!r} must remain unchanged"
            )
    return {
        "schema_version": SCHEMA_VERSION,
        # Preserve the controller's causal priority: mixed tasks first, then
        # zero-pass tasks. Alphabetical normalization would silently erase it.
        "findings": [observed[task_id] for task_id in required],
    }


def validate_candidate_uses_findings(
    failure_evidence: Sequence[str],
    evidence_basis: str,
    findings: Mapping[str, Any],
) -> tuple[str, ...]:
    """Require the submitted causal contract to cite its gated findings."""
    rows = findings.get("findings")
    rows = rows if isinstance(rows, list) else []
    known = {
        str(row.get("task_id"))
        for row in rows
        if isinstance(row, Mapping) and row.get("task_id")
    }
    if not known:
        return ()
    cited: set[str] = set()
    for citation in failure_evidence:
        for part in str(citation).split(";"):
            key, separator, value = part.partition("=")
            if separator and key.strip() == "task" and value.strip() in known:
                cited.add(value.strip())
    diagnostics: list[str] = []
    if not cited:
        diagnostics.append(
            "candidate must cite at least one controller-validated required-task "
            "counterfactual finding"
        )
    if evidence_basis == "cross_task_pattern" and len(cited) < 2:
        diagnostics.append(
            "cross_task_pattern requires citations to counterfactual findings from "
            "at least two distinct required tasks"
        )
    return tuple(diagnostics)


def embedded_json_objects(text: str) -> list[dict[str, Any]]:
    """Every top-level JSON object in ``text``, via ``rsibench.submission_parser``."""
    return extract_json_objects(text)


def assistant_json_objects_from_events(stdout: str) -> list[dict[str, Any]]:
    """Every top-level JSON object in an event stream's assistant messages.

    Wired directly to :mod:`rsibench.submission_parser` so host and sandbox
    extract the exact same JSON objects from Pi / Claude / Codex event streams.
    """
    values: list[dict[str, Any]] = []
    for event in parse_jsonl_events(stdout):
        text = _assistant_text_from_event(event)
        if text:
            values.extend(embedded_json_objects(text))
    return values


def _assistant_json_objects(events_path: Path) -> list[dict[str, Any]]:
    return assistant_json_objects_from_events(
        events_path.read_text(encoding="utf-8", errors="replace")
    )


def validate_events(
    contract_path: Path, events_path: Path, output_path: Path
) -> None:
    contract = _read_mapping(contract_path)
    if contract is None:
        raise CounterfactualGateError(
            "counterfactual contract is missing or invalid"
        )
    candidates = _assistant_json_objects(events_path)
    last_error = "Meta-agent emitted no counterfactual JSON object"
    for value in reversed(candidates):
        try:
            normalized = validate_counterfactual_findings(value, contract)
        except CounterfactualGateError as exc:
            last_error = str(exc)
            continue
        output_path.write_text(
            json.dumps(normalized, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return
    raise CounterfactualGateError(last_error)


def validate_findings_file(
    contract_path: Path, findings_path: Path, output_path: Path
) -> None:
    """Validate and normalize the findings file written by the Meta-agent."""
    contract = _read_mapping(contract_path)
    if contract is None:
        raise CounterfactualGateError(
            "counterfactual contract is missing or invalid"
        )
    findings = _read_mapping(findings_path)
    if findings is None:
        raise CounterfactualGateError(
            "Meta-agent did not write a valid counterfactual findings JSON file"
        )
    normalized = validate_counterfactual_findings(findings, contract)
    output_path.write_text(
        json.dumps(normalized, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _validate_json_schema(
    value: Any, schema: Mapping[str, Any], path: str = "$"
) -> None:
    """Validate the small, strict JSON-Schema subset used by Meta submissions."""
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(value, Mapping):
            raise CounterfactualGateError(f"{path} must be an object")
        properties = schema.get("properties")
        properties = properties if isinstance(properties, Mapping) else {}
        required = schema.get("required")
        required = required if isinstance(required, list) else []
        missing = [str(key) for key in required if key not in value]
        if missing:
            raise CounterfactualGateError(
                f"{path} is missing required fields: " + ", ".join(missing)
            )
        if schema.get("additionalProperties") is False:
            unexpected = sorted(
                str(key) for key in value if key not in properties
            )
            if unexpected:
                raise CounterfactualGateError(
                    f"{path} contains unsupported fields: "
                    + ", ".join(unexpected)
                )
        for key, child_schema in properties.items():
            if key in value and isinstance(child_schema, Mapping):
                _validate_json_schema(
                    value[key], child_schema, f"{path}.{key}"
                )
    elif expected == "array":
        if not isinstance(value, list):
            raise CounterfactualGateError(f"{path} must be an array")
        minimum = schema.get("minItems")
        if isinstance(minimum, int) and len(value) < minimum:
            raise CounterfactualGateError(
                f"{path} must contain at least {minimum} item(s)"
            )
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for index, item in enumerate(value):
                _validate_json_schema(item, item_schema, f"{path}[{index}]")
    elif expected == "string":
        if not isinstance(value, str):
            raise CounterfactualGateError(f"{path} must be a string")
        minimum = schema.get("minLength")
        if isinstance(minimum, int) and len(value) < minimum:
            raise CounterfactualGateError(
                f"{path} must contain at least {minimum} character(s)"
            )
    elif expected == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise CounterfactualGateError(f"{path} must be an integer")
    elif expected is not None:
        raise CounterfactualGateError(
            f"controller does not support JSON-Schema type {expected!r} at {path}"
        )

    if "const" in schema and value != schema["const"]:
        raise CounterfactualGateError(f"{path} must equal {schema['const']!r}")
    enum = schema.get("enum")
    if isinstance(enum, list) and value not in enum:
        raise CounterfactualGateError(
            f"{path} must be one of " + ", ".join(repr(item) for item in enum)
        )


def validate_submission_events(
    schema_path: Path, events_path: Path, output_path: Path
) -> None:
    """Persist the latest assistant object satisfying the staged response schema."""
    schema = _read_mapping(schema_path)
    if schema is None:
        raise CounterfactualGateError(
            "Meta submission response schema is missing or invalid"
        )
    candidates = _assistant_json_objects(events_path)
    last_error = "Meta-agent emitted no final JSON object"
    saw_candidate = False
    for value in reversed(candidates):
        try:
            _validate_json_schema(value, schema)
        except CounterfactualGateError as exc:
            if not saw_candidate:
                last_error = str(exc)
            saw_candidate = True
            continue
        output_path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return
    raise CounterfactualGateError(last_error)


def _main() -> int:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--contract", type=Path)
    source.add_argument("--schema", type=Path)
    payload = parser.add_mutually_exclusive_group(required=True)
    payload.add_argument("--events", type=Path)
    payload.add_argument("--findings", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.contract is not None:
            if args.findings is not None:
                validate_findings_file(
                    args.contract, args.findings, args.output
                )
            elif args.events is not None:
                validate_events(args.contract, args.events, args.output)
            else:  # pragma: no cover - argparse enforces the payload group
                raise CounterfactualGateError("counterfactual input is missing")
        else:
            if args.events is None:
                raise CounterfactualGateError(
                    "Meta submission schema validation requires --events"
                )
            validate_submission_events(args.schema, args.events, args.output)
    except CounterfactualGateError as exc:
        parser.exit(1, str(exc) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
