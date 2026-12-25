"""Fail-closed readiness checks for benchmark packages.

Static discovery means a YAML file is enough to register a benchmark. Formal
readiness checks the package needed for a formal-budget run, while smoke
readiness also audits local dynamic evidence.
"""

from __future__ import annotations

import json
import math
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from ..catalog import BenchConfig
from ..providers.harbor_local import _toml_field


_READY_STATUSES = {"complete", "completed", "passed", "qualified", "ready"}
_PLACEHOLDER_VERIFIER = "verifier not wired offline"
_SFORGE_VERSION = "1.0.0"
_SPLIT_SCHEMA = ("train", "test")


def _programbench_positive_gate_issues(value: dict[str, Any]) -> list[str]:
    positive = value.get("positive_gate")
    if not isinstance(positive, dict):
        return ["ProgramBench official verifier has no expected-nonzero positive gate"]
    checks = {
        "status=passed": positive.get("status") == "passed",
        "backend=e2b": str(positive.get("backend", "")).lower() == "e2b",
        "gate_reward>0": isinstance(positive.get("gate_reward"), (int, float))
        and float(positive["gate_reward"]) > 0.0,
        "test_split_used=false": positive.get("test_split_used") is False,
        "agent_exposed_to_source=false": (
            positive.get("agent_exposed_to_source") is False
        ),
    }
    failed = [name for name, passed in checks.items() if not passed]
    return (
        ["ProgramBench official verifier positive gate failed: " + ", ".join(failed)]
        if failed
        else []
    )


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _positive_calibration_signal(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    if str(value.get("status", "")).strip().lower() in _READY_STATUSES:
        return True
    positive = value.get("positive_gate")
    return (
        isinstance(positive, dict)
        and positive.get("status") == "passed"
        and _finite_number(positive.get("gate_reward"))
        and float(positive["gate_reward"]) > 0.0
    )


def _ordinary_smoke_has_scoring_signal(value: Any) -> bool:
    """A zero score is evidence only when a verifier reports a real test count."""
    if isinstance(value, dict):
        for key in (
            "reward",
            "official_reward",
            "gate_reward",
            "mean_reward",
            "V_test_A0",
            "V_test_AT",
        ):
            score = value.get(key)
            if _finite_number(score) and float(score) > 0.0:
                return True
        for key in ("total", "total_tests", "total_valid"):
            total = value.get(key)
            if _finite_number(total) and float(total) > 0.0:
                return True
        return any(_ordinary_smoke_has_scoring_signal(child) for child in value.values())
    if isinstance(value, list):
        return any(_ordinary_smoke_has_scoring_signal(child) for child in value)
    return False


def _edge_smoke_has_scoring_signal(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    result = value.get("result")
    if not isinstance(result, dict):
        return False
    mechanism = result.get("mechanism_evidence")
    if not isinstance(mechanism, dict):
        return False
    sforge = mechanism.get("sforge")
    return isinstance(sforge, dict) and _finite_number(sforge.get("best_score"))


def _artifact_ref_issues(root: Path, smoke_path: Path, smoke: Any) -> list[str]:
    findings: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if "artifact_ref" in value:
                ref = value["artifact_ref"]
                if not isinstance(ref, str) or not ref.strip():
                    findings.add(f"invalid artifact_ref={ref!r}")
                else:
                    path = Path(ref)
                    candidates = (
                        (path,)
                        if path.is_absolute()
                        else (root / path, smoke_path.parent / path)
                    )
                    if not any(candidate.exists() for candidate in candidates):
                        findings.add(f"artifact_ref does not exist: {ref}")
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(smoke)
    return sorted(findings)


def _sforge_runtime_issue() -> str | None:
    try:
        version = importlib_metadata.version("sforge")
    except importlib_metadata.PackageNotFoundError:
        return f"SForge {_SFORGE_VERSION} is not installed"
    if version != _SFORGE_VERSION:
        return f"SForge version is {version}, expected {_SFORGE_VERSION}"
    return None


def _selected_split_ids(split: Any) -> set[str]:
    if not isinstance(split, dict):
        raise ValueError("top level must be an object")

    bucket_keys = {str(key) for key in split if not str(key).startswith("_")}
    schema = _SPLIT_SCHEMA
    if bucket_keys != set(schema):
        expected = "{" + ",".join(schema) + "}"
        raise ValueError(
            f"bucket schema is {sorted(bucket_keys)}, expected exactly {expected}"
        )

    by_bucket: dict[str, set[str]] = {}
    for bucket in schema:
        values = split[bucket]
        if not isinstance(values, list):
            raise ValueError(f"split bucket {bucket!r} must be a list")
        if any(not isinstance(task_id, str) or not task_id.strip() for task_id in values):
            raise ValueError(
                f"split bucket {bucket!r} must contain non-empty string task IDs"
            )
        ids = set(values)
        if len(ids) != len(values):
            raise ValueError(f"split bucket {bucket!r} contains duplicate task IDs")
        if not ids:
            raise ValueError(f"split bucket {bucket!r} must be non-empty")
        by_bucket[bucket] = ids

    for index, left in enumerate(schema):
        for right in schema[index + 1:]:
            overlap = by_bucket[left] & by_bucket[right]
            if overlap:
                raise ValueError(
                    f"split buckets {left!r} and {right!r} overlap: "
                    f"{sorted(overlap)[:3]}"
                )
    return set().union(*by_bucket.values())


def _package_task_ids(package: Path) -> set[str]:
    """Names by which a Harbor package can appear in a frozen split."""
    ids = {package.name}
    task_toml = package / "task.toml"
    if not task_toml.is_file():
        return ids
    try:
        name = _toml_field(task_toml.read_text(encoding="utf-8"), "name")
    except OSError:
        return ids
    if isinstance(name, str) and name.strip():
        normalized = (
            name.removeprefix("rsibench/")
            if name.startswith("rsibench/")
            else name.replace("/", "-")
        )
        ids.add(normalized)
    return ids


def _available_task_ids(bench: BenchConfig, tasks_root: Path) -> set[str]:
    if bench.provider == "edgebench":
        ids: set[str] = set()
        for path in tasks_root.glob("*.json"):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            task_id = value.get("task_id") if isinstance(value, dict) else None
            if isinstance(task_id, str) and task_id.strip():
                ids.add(f"edgebench-{task_id}")
        if ids:
            return ids

    ids = set()
    for package in tasks_root.iterdir():
        if package.is_dir():
            ids.update(_package_task_ids(package))
    return ids


def _scienceagentbench_manifest_issues(
    tasks_root: Path, selected_ids: set[str] | None
) -> list[str]:
    manifest_path = tasks_root.parent / "packages.json"
    if not manifest_path.is_file():
        return ["ScienceAgentBench package manifest is missing: data/scienceagentbench/packages.json"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"invalid ScienceAgentBench package manifest: {exc}"]
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "1.0":
        return ["unsupported ScienceAgentBench package manifest schema"]
    packages = manifest.get("packages")
    if not isinstance(packages, dict):
        return ["invalid ScienceAgentBench packages mapping"]
    if selected_ids is not None:
        missing = sorted(selected_ids - set(packages))
        if missing:
            return [
                f"ScienceAgentBench packages.json missing split task(s): {missing[:10]}"
            ]
    return []


def _smoke_runtime_issues(smoke: Any, *, has_scoring_signal: bool) -> list[str]:
    """Find task-owned runtime failures across supported smoke artifact shapes."""
    findings: dict[str, set[str]] = {}

    def visit(value: Any, inherited_task_id: str | None = None) -> None:
        if isinstance(value, dict):
            raw_task_id = value.get("task_id", inherited_task_id)
            task_id = str(raw_task_id) if raw_task_id else "unknown task"
            agent_error = value.get("agent_error")
            if agent_error is not None and str(agent_error).strip():
                findings.setdefault(task_id, set()).add(
                    f"agent_error={str(agent_error).strip()}"
                )
            if value.get("timed_out") is True:
                valid_exhaustion = value.get("valid_budget_exhaustion") is True
                if not valid_exhaustion or not has_scoring_signal:
                    detail = "timed_out=true"
                    if valid_exhaustion and not has_scoring_signal:
                        detail += " without a valid scoring signal"
                    findings.setdefault(task_id, set()).add(detail)
            for child in value.values():
                visit(child, task_id if raw_task_id else inherited_task_id)
        elif isinstance(value, list):
            for child in value:
                visit(child, inherited_task_id)

    visit(smoke)
    return [
        f"smoke runtime readiness failed for {task_id}: {', '.join(sorted(details))}"
        for task_id, details in sorted(findings.items())
    ]


def bench_readiness_issues(
    repo_root: Path | str,
    bench: BenchConfig,
    *,
    readiness: str = "smoke",
) -> list[str]:
    """Return release-gate issues for ``bench``.

    ``smoke`` audits local calibration and smoke evidence. ``formal`` is the
    static admission gate for a formal-budget run and intentionally ignores
    those local dynamic artifacts.
    """
    if readiness not in {"formal", "smoke"}:
        raise ValueError("readiness must be 'formal' or 'smoke'")
    integration_status = str(
        bench.values.get("integration-status", "ready")
    ).strip().lower()
    if integration_status != "ready":
        return [
            f"benchmark integration status is {integration_status}; "
            "wait for a reviewed repository update before running this benchmark"
        ]
    root = Path(repo_root)
    tasks_root = root / bench.tasks
    split_path = root / bench.split
    issues: list[str] = []
    if not tasks_root.is_dir():
        issue = f"task package is missing: {bench.tasks}"
        if bench.tasks.rstrip("/") == "data/scienceagentbench/tasks":
            issue += "; run python scripts/materialize_scienceagentbench.py"
        issues.append(issue)
        return issues
    if not split_path.is_file():
        issues.append(f"split file is missing: {bench.split}")

    if bench.provider == "edgebench":
        if runtime_issue := _sforge_runtime_issue():
            issues.append(runtime_issue)

    selected_ids: set[str] | None = None
    if split_path.is_file():
        try:
            split = json.loads(split_path.read_text(encoding="utf-8"))
            selected_ids = _selected_split_ids(split)
            if not selected_ids:
                raise ValueError("split selects no tasks")
        except (OSError, ValueError, TypeError) as exc:
            issues.append(f"invalid split file {bench.split}: {exc}")
            # Invalid or empty selection must inspect every package rather than
            # silently treating every verifier as unselected.
            selected_ids = None

    if bench.tasks.rstrip("/") == "data/scienceagentbench/tasks":
        issues.extend(_scienceagentbench_manifest_issues(tasks_root, selected_ids))

    if selected_ids is not None:
        available_ids = _available_task_ids(bench, tasks_root)
        missing_ids = selected_ids - available_ids
        if missing_ids:
            issues.append(
                f"split references missing task(s) under {bench.tasks}: "
                f"{sorted(missing_ids)[:10]}"
            )

    # Prepared Harbor datasets carry calibration evidence. It is audited by
    # smoke qualification, but is not a prerequisite for a formal run.
    calibration = tasks_root.parent / "calibration.json"
    calibration_signal = False
    if readiness == "smoke" and calibration.is_file():
        try:
            value = json.loads(calibration.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            issues.append(f"invalid calibration file {calibration.relative_to(root)}: {exc}")
        else:
            status = str(value.get("status", "")).strip().lower()
            calibration_signal = _positive_calibration_signal(value)
            if bench.name == "repo-reconstruction" or bench.tasks.rstrip("/") == (
                "data/programbench/tasks"
            ):
                issues.extend(_programbench_positive_gate_issues(value))
            if status not in _READY_STATUSES:
                smoke = tasks_root.parent / "smoke.json"
                smoke_status = ""
                smoke_backend = ""
                if smoke.is_file():
                    try:
                        smoke_value = json.loads(smoke.read_text(encoding="utf-8"))
                        smoke_status = str(smoke_value.get("status", "")).lower()
                        smoke_backend = str(smoke_value.get("backend", "")).lower()
                    except (OSError, ValueError):
                        smoke_status = "invalid"
                if smoke_status != "smoke_qualified" or smoke_backend != "e2b":
                    issues.append(
                        f"calibration status is {status or 'missing'} and smoke "
                        f"status/backend is {smoke_status or 'missing'}/"
                        f"{smoke_backend or 'missing'} (expected smoke_qualified/e2b) in "
                        f"{calibration.parent.relative_to(root)}"
                    )

    # Smoke artifacts remain auditable even after a calibration is qualified:
    # stale references and invalid timeouts must never be hidden by status.
    smoke = tasks_root.parent / "smoke.json"
    smoke_value: dict[str, Any] | None = None
    if readiness == "smoke" and smoke.is_file():
        try:
            smoke_value = json.loads(smoke.read_text(encoding="utf-8"))
            if not isinstance(smoke_value, dict):
                raise ValueError("top level must be an object")
        except (OSError, ValueError, TypeError) as exc:
            issues.append(
                f"invalid smoke file {smoke.relative_to(root)}: {exc}"
            )
        else:
            issues.extend(_artifact_ref_issues(root, smoke, smoke_value))
            if bench.provider == "edgebench":
                smoke_signal = _edge_smoke_has_scoring_signal(smoke_value)
                if not smoke_signal:
                    issues.append(
                        "EdgeBench smoke has no numeric SForge best_score "
                        "(numeric zero is valid; null is not)"
                    )
                effective_signal = smoke_signal
            else:
                smoke_signal = _ordinary_smoke_has_scoring_signal(smoke_value)
                effective_signal = smoke_signal or calibration_signal
                if not effective_signal:
                    issues.append(
                        "smoke has no valid verifier scoring signal: reward=0 "
                        "with total=0 requires an independent positive calibration"
                    )
            issues.extend(
                _smoke_runtime_issues(
                    smoke_value,
                    has_scoring_signal=effective_signal,
                )
            )

    placeholders = []
    for verifier in tasks_root.glob("*/tests/test.sh"):
        if (
            selected_ids is not None
            and _package_task_ids(verifier.parents[1]).isdisjoint(selected_ids)
        ):
            continue
        try:
            if _PLACEHOLDER_VERIFIER in verifier.read_text(encoding="utf-8", errors="replace").lower():
                placeholders.append(verifier)
        except OSError as exc:
            issues.append(f"cannot read verifier {verifier.relative_to(root)}: {exc}")
    if placeholders:
        issues.append(
            f"{len(placeholders)} verifier(s) are placeholders under {bench.tasks}"
        )
    return issues


def selected_bench_readiness_issues(
    repo_root: Path | str,
    benches: list[BenchConfig],
    *,
    readiness: str = "smoke",
) -> dict[str, list[str]]:
    return {
        bench.name: issues
        for bench in benches
        if (issues := bench_readiness_issues(repo_root, bench, readiness=readiness))
    }
