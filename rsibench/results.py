"""Suite result collection and paper-ready JSON/CSV/table summaries."""

from __future__ import annotations

import csv
import io
import json
import re
import signal
from pathlib import Path
from typing import Any


FIELDS = (
    "suite_run_id", "bench", "benchmark", "model", "agent", "backend", "select", "condition",
    "shuffle_seed", "status", "reason", "returncode", "num_steps",
    "completed_steps", "train_batch_size", "effective_train_batch_size",
    "proposals_per_step",
    "without_replacement_until_exhausted", "train_rollouts_per_task",
    "test_rollouts_per_task",
    "training_schedule_sha256", "total_train_rollouts",
    "completed_train_rollouts", "candidate_train_rollouts",
    "total_training_set_rollouts", "effective_train_epochs",
    "task_model_id", "meta_model_id",
    "provenance", "n_train", "n_test",
    "V_test_A0", "V_test_AT", "delta_test",
    "V_test_Astar",
    "generation", "mean_reward", "input_tokens", "output_tokens", "total_tokens",
    "actual_usd", "actual_usd_status", "actual_usd_source",
    "reward_A0", "reward_AT", "reward_delta_test", "rsi_slope",
    "reward_Astar",
    "reward_rsi_slope", "improvement_auc", "time_to_90pct_final_lift",
    "acceptance_rate", "accepted_steps", "meta_agent_tokens",
    "meta_agent_usd", "round_task_agent_tokens", "round_task_agent_usd",
    "whole_experiment_tokens", "whole_experiment_cost_usd",
    "whole_experiment_reported_cost_usd", "whole_experiment_usage",
    "state_curve_task_agent_tokens", "state_curve_task_agent_usd",
    "shared_module_ablation_status", "shared_module_ablation_task_agent_tokens",
    "shared_module_ablation_task_agent_usd", "pi_source_module_ablation_status",
    "pi_source_module_ablation_task_agent_tokens",
    "pi_source_module_ablation_task_agent_usd",
    "fatal_infrastructure_error", "infrastructure_error_count",
    "physical_infra_attempt_count", "recovered_infra_attempt_count",
    "recovered_provider_retry_count",
    "infra_attempt_classification_counts",
    "invalid_task_count", "invalid_task_ids", "scored_test_task_count",
    "round_infrastructure_errors", "invalid", "invalid_reason",
)

_REASON_LIMIT = 500
_LOG_TAIL_LIMIT = 64 * 1024
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)(\b(?:api[_ -]?key|authorization|access[_ -]?token|token|password|secret)\b"
    r"[\"']?\s*[:=]\s*[\"']?)([^\s\"',;}]+)"
)
_BEARER = re.compile(r"(?i)\bBearer\s+[^\s\"',;}]+")
_KEY_TOKEN = re.compile(r"\b(?:sk|e2b)_[A-Za-z0-9_-]{12,}\b")
_ERROR_LINE = re.compile(
    r"(?i)(API\s+Error\s*:|HTTP\s*\d{3}|\b(?:error|exception|failed|timeout|timed out)\b)"
)
# Lines that match ``_ERROR_LINE`` without describing a failure of this cell.
# A Python warning is emitted on the way *into* work that then succeeded, and
# the source line a traceback echoes below ``File "..."`` is code, not a
# diagnosis.
_BENIGN_LOG_LINE = re.compile(
    r"(?i)"
    r"(?:\b(?:User|Deprecation|PendingDeprecation|Future|Runtime|Resource|Syntax)"
    r"Warning\b"
    r"|^\s*warning\s*:"
    r"|^\s*File\s+\"[^\"]+\",\s+line\s+\d+"
    r"|\bwarnings?\.warn\b"
    r"|\berror[_-]?(?:handler|policy|code|count|rate|budget)\b"
    r"|\b(?:0|no)\s+(?:errors?|failures?)\b"
    r"|\berrors?\s*[:=]\s*0\b)"
)
_TRACEBACK_FRAME = re.compile(r"^\s*(?:File\s+\"[^\"]+\",\s+line\s+\d+|\.{3})")

_SCORING_FIELDS = (
    "V_test_A0", "V_test_AT", "delta_test",
    "V_test_Astar",
    "mean_reward",
    "reward_A0", "reward_AT", "reward_delta_test",
    "reward_Astar",
    "rsi_slope", "reward_rsi_slope", "improvement_auc",
    "time_to_90pct_final_lift",
)


def _sanitize_reason(value: object, *, limit: int = _REASON_LIMIT) -> str:
    text = " ".join(str(value).split())
    text = _BEARER.sub("Bearer [REDACTED]", text)
    text = _SECRET_ASSIGNMENT.sub(r"\1[REDACTED]", text)
    text = _KEY_TOKEN.sub("[REDACTED]", text)
    if len(text) > limit:
        text = text[: limit - 3].rstrip() + "..."
    return text


def _structured_reason(path: Path | None) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return ""
    if not isinstance(value, dict):
        return ""
    for key in (
        "invalid_reason", "reason", "error", "fatal_infrastructure_error",
        "agent_error",
    ):
        reason = value.get(key)
        if reason:
            return _sanitize_reason(reason)
    errors = value.get("round_infrastructure_errors")
    if isinstance(errors, list) and errors:
        return _sanitize_reason(errors[0])
    return ""


def _log_reason(path: Path | None, *, errors_only: bool = False) -> str:
    """Most recent log line that plausibly describes why this cell failed."""
    if path is None or not path.is_file():
        return ""
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            size = stream.tell()
            stream.seek(max(0, size - _LOG_TAIL_LIMIT))
            text = stream.read(_LOG_TAIL_LIMIT).decode("utf-8", errors="replace")
    except OSError:
        return ""
    raw_lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    candidates = [
        raw.strip()
        for raw in raw_lines
        if not _TRACEBACK_FRAME.match(raw) and not _BENIGN_LOG_LINE.search(raw.strip())
    ]
    error_line = next(
        (line for line in reversed(candidates) if _ERROR_LINE.search(line)), ""
    )
    if error_line:
        return _sanitize_reason(error_line)
    if errors_only:
        return ""
    return _sanitize_reason(candidates[-1]) if candidates else ""


def failure_reason(
    *, result_path: Path | None, log_path: Path | None, returncode: int | None,
) -> str:
    """Return a bounded, redacted reason, preferring structured cell output."""
    reason = _structured_reason(result_path)
    if reason:
        return reason
    if returncode is not None and int(returncode) < 0:
        signal_number = -int(returncode)
        name = signal.Signals(signal_number).name if signal_number in {
            item.value for item in signal.Signals
        } else f"signal {signal_number}"
        detail = _log_reason(log_path, errors_only=True)
        killed = f"cell process was killed by {name}"
        return f"{killed}; last log error: {detail}" if detail else killed
    reason = _log_reason(log_path)
    if reason:
        return reason
    if returncode is not None:
        return f"cell process exited with code {returncode}"
    return "cell failed without a structured reason"


def _latest_attempt_log(cell_dir: Path) -> Path | None:
    logs = list((cell_dir / "logs").glob("attempt-*.log"))
    if not logs:
        return None

    def number(path: Path) -> int:
        suffix = path.stem.removeprefix("attempt-")
        return int(suffix) if suffix.isdigit() else -1

    return max(logs, key=number)


def _normalize_cell_row(
    root: Path,
    row: dict[str, Any],
    *,
    suite_run_id: str,
    suite_backend: Any,
    suite_select: str,
) -> dict[str, Any]:
    from .infra_retry import unrecovered_infrastructure_attempt_count

    merged = dict(row)
    merged["suite_run_id"] = suite_run_id
    merged["backend"] = row.get("backend") or suite_backend
    merged["select"] = row.get("select") or suite_select
    result_rel = str(row.get("result", ""))
    result_path = root / result_rel if result_rel else None
    if row.get("returncode"):
        merged["status"] = "failed"
    # A previous attempt can leave a result even if this attempt failed or was skipped.
    can_score = merged.get("status") in {None, "completed", "passed"}
    if can_score and result_path is not None and result_path.is_file():
        result_value = json.loads(result_path.read_text(encoding="utf-8"))
        merged.update(result_value)
        curve = result_value.get("state_curve")
        if isinstance(curve, list):
            generations = [item for item in curve if isinstance(item, dict)]
            if generations:
                final_generation = max(
                    generations, key=lambda item: int(item.get("generation", -1))
                )
                for field in (
                    "generation", "mean_reward", "input_tokens", "output_tokens",
                    "total_tokens", "actual_usd", "actual_usd_status",
                    "actual_usd_source",
                ):
                    merged[field] = final_generation.get(field)
        unrecovered_attempts = unrecovered_infrastructure_attempt_count(merged)
        if unrecovered_attempts > 0:
            merged["invalid"] = True
            merged["invalid_reason"] = merged.get("invalid_reason") or (
                f"{unrecovered_attempts} unrecovered infrastructure attempt(s) "
                "observed; no valid terminal score is available"
            )
        merged["status"] = "invalid" if merged.get("invalid") else "passed"
        if merged["status"] == "invalid":
            for field in _SCORING_FIELDS:
                merged[field] = None
    merged["benchmark"] = merged.get("bench")
    if merged.get("status") in {"failed", "invalid", "skipped_preflight"}:
        structured = _structured_reason(result_path)
        log_path = _latest_attempt_log(result_path.parent) if result_path else None
        merged["reason"] = (
            structured
            or merged.get("invalid_reason")
            or merged.get("reason")
            or failure_reason(
                result_path=None,
                log_path=log_path,
                returncode=merged.get("returncode"),
            )
        )
    return {field: merged.get(field) for field in FIELDS}


def collect_suite(root: Path | str) -> list[dict[str, Any]]:
    root = Path(root)
    suite = root / "suite.json"
    if suite.is_file():
        suite_value = json.loads(suite.read_text(encoding="utf-8"))
        rows = suite_value.get("cells", [])
        suite_run_id = str(suite_value.get("run_id") or root.name)
        suite_backend = suite_value.get("backend")
        suite_select = str(suite_value.get("select") or "train")
    elif (root / "result.json").is_file():
        single = json.loads((root / "result.json").read_text(encoding="utf-8"))
        rows = [
            {
                "bench": single.get("bench"),
                "model": single.get("model"),
                "agent": single.get("agent"),
                "backend": (
                    (single.get("provenance") or {}).get("evaluator_runtime", {}).get("backend")
                    if isinstance(single.get("provenance"), dict)
                    else None
                ),
                "select": single.get("select", "train"),
                "status": "invalid" if single.get("invalid") else "passed",
                "result": "result.json",
            }
        ]
        suite_run_id = root.name
        suite_backend = rows[0]["backend"]
        suite_select = str(rows[0]["select"] or "train")
    else:
        return []

    out = [
        _normalize_cell_row(
            root,
            row,
            suite_run_id=suite_run_id,
            suite_backend=suite_backend,
            suite_select=suite_select,
        )
        for row in rows
    ]
    return sorted(
        out,
        key=lambda row: (str(row["bench"]), str(row["model"]), str(row["agent"])),
    )


def write_summaries(root: Path | str, rows: list[dict[str, Any]]) -> None:
    root = Path(root)
    (root / "summary.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def format_results_json(rows: list[dict[str, Any]]) -> str:
    return json.dumps(rows, indent=2)


def format_results_csv(rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    fieldnames = list(rows[0]) if rows else list(FIELDS)
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().rstrip("\r\n")


def format_results_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "(no results)"
    lines = [
        f"{'BENCH':<24} {'MODEL':<20} {'AGENT':<12} {'STATUS':<16} "
        f"{'A0':>8} {'AT':>8} {'DELTA':>8}"
    ]
    for row in rows:
        def _num(key: str) -> str:
            val = row.get(key)
            return f"{float(val):.4f}" if isinstance(val, (int, float)) else "-"

        lines.append(
            f"{str(row.get('bench') or ''):<24} "
            f"{str(row.get('model') or ''):<20} "
            f"{str(row.get('agent') or ''):<12} "
            f"{str(row.get('status') or ''):<16} "
            f"{_num('V_test_A0'):>8} "
            f"{_num('V_test_AT'):>8} "
            f"{_num('delta_test'):>8}"
        )
    return "\n".join(lines)
