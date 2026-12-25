"""Pure runtime-budget resolution from benchmark task metadata.

This module deliberately does not create sandboxes or mutate configuration.  It
turns a catalog bench plus its resolved run configuration into auditable,
per-task timeout records that capacity preflight code can consume later.
"""

from __future__ import annotations

import json
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

SANDBOX_CLEANUP_BUFFER_SECONDS = 900

if TYPE_CHECKING:
    from .catalog import BenchConfig
    from .config import RunConfig


@dataclass(frozen=True)
class ResolvedTimeout:
    """One timeout and the configuration source that selected it."""

    seconds: int
    source: str


@dataclass(frozen=True)
class TaskRuntimeBudget:
    """Resolved timeout components for one benchmark task."""

    task_id: str
    build: ResolvedTimeout | None
    agent: ResolvedTimeout
    verifier: ResolvedTimeout | None
    judge: ResolvedTimeout | None
    work_sandbox_seconds: int
    judge_sandbox_seconds: int | None
    longest_continuous_sandbox_seconds: int


@dataclass(frozen=True)
class RuntimeMaximum:
    """Maximum value for a component, including the task that requires it."""

    seconds: int
    task_id: str
    source: str


@dataclass(frozen=True)
class RuntimeBudget:
    """Structured runtime budget for all task packages in one benchmark."""

    bench_name: str
    runtime_kind: str
    tasks: tuple[TaskRuntimeBudget, ...]
    build_max: RuntimeMaximum | None
    agent_max: RuntimeMaximum
    verifier_max: RuntimeMaximum | None
    judge_max: RuntimeMaximum | None
    longest_continuous_sandbox: RuntimeMaximum


def resolve_runtime_budget(
    bench: "BenchConfig",
    repo_root: Path | str,
    cfg: "RunConfig",
    *,
    split_file: Path | str | None = None,
) -> RuntimeBudget:
    """Resolve official task timeouts and the longest continuous sandbox budget."""

    root = Path(repo_root)
    tasks_root = _resolve_from_repo(root, bench.tasks)
    split_source = bench.split if split_file is None else split_file
    selected_ids = _split_task_ids(_resolve_from_repo(root, split_source))
    if bench.provider == "edgebench" or cfg.task_agent_backend == "sforge":
        return _resolve_edge(bench, tasks_root, cfg, selected_ids)
    return _resolve_harbor(bench, tasks_root, cfg, selected_ids)


def required_sandbox_lease_seconds(budget: RuntimeBudget, cfg: "RunConfig") -> int:
    """Return minimum continuous sandbox lease needed for task and meta trials."""
    required = budget.longest_continuous_sandbox.seconds
    if cfg.num_steps > 0:
        meta_timeout = _required_seconds(
            cfg.meta_run_timeout or 1800,
            "resolved RunConfig.meta_run_timeout",
        )
        setup_seconds = _required_seconds(
            cfg.cli_setup_timeout,
            "resolved RunConfig.cli_setup_timeout",
        )
        meta_sandbox = setup_seconds + meta_timeout + 120 + SANDBOX_CLEANUP_BUFFER_SECONDS
        required = max(required, meta_sandbox)
    return required


def validate_sandbox_timeout(budget: RuntimeBudget, cfg: "RunConfig") -> int:
    """Validate that configured sandbox_timeout covers the required lease."""
    required = required_sandbox_lease_seconds(budget, cfg)
    sandbox_timeout = _required_seconds(
        cfg.e2b_sandbox_timeout,
        "resolved RunConfig.e2b_sandbox_timeout",
    )
    if sandbox_timeout < required:
        raise ValueError(
            f"sandbox_timeout ({sandbox_timeout}s) is shorter than required lease "
            f"({required}s)"
        )
    return required


def _resolve_harbor(
    bench: "BenchConfig",
    tasks_root: Path,
    cfg: "RunConfig",
    selected_ids: set[str] | None,
) -> RuntimeBudget:
    paths = sorted(tasks_root.rglob("task.toml"))
    if selected_ids is not None:
        paths = [
            path for path in paths
            if _matches_split_id(path.parent.name, selected_ids)
        ]
    if not paths:
        raise ValueError(f"benchmark {bench.name!r} has no task.toml under {tasks_root}")

    agent_override = _resolved_override(cfg.cli_run_timeout, "cli_run_timeout")
    verifier_override = _resolved_override(cfg.verifier_timeout, "verifier_timeout")
    setup_seconds = _required_seconds(
        cfg.cli_setup_timeout,
        "resolved RunConfig.cli_setup_timeout",
    )
    rows: list[TaskRuntimeBudget] = []
    for path in paths:
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
        task_id = path.parent.name
        build_seconds = _optional_seconds(
            (raw.get("environment") or {}).get("build_timeout_sec"),
            path,
            "environment.build_timeout_sec",
        )
        build = (
            ResolvedTimeout(build_seconds, "task.toml:environment.build_timeout_sec")
            if build_seconds is not None
            else None
        )

        if agent_override is not None:
            agent = ResolvedTimeout(agent_override, "run_config:cli_run_timeout")
        else:
            agent_seconds = _optional_seconds(
                (raw.get("agent") or {}).get("timeout_sec"),
                path,
                "agent.timeout_sec",
            )
            if agent_seconds is None:
                raise ValueError(
                    f"task {task_id!r} has no agent.timeout_sec and no explicit "
                    "cli_run_timeout override"
                )
            agent = ResolvedTimeout(agent_seconds, "task.toml:agent.timeout_sec")

        if verifier_override is not None:
            verifier = ResolvedTimeout(
                verifier_override, "run_config:verifier_timeout"
            )
        else:
            verifier_seconds = _optional_seconds(
                (raw.get("verifier") or {}).get("timeout_sec"),
                path,
                "verifier.timeout_sec",
            )
            verifier = (
                ResolvedTimeout(
                    verifier_seconds, "task.toml:verifier.timeout_sec"
                )
                if verifier_seconds is not None
                else None
            )

        continuous = setup_seconds + agent.seconds
        continuous += verifier.seconds if verifier else 0
        continuous += SANDBOX_CLEANUP_BUFFER_SECONDS
        rows.append(
            TaskRuntimeBudget(
                task_id=task_id,
                build=build,
                agent=agent,
                verifier=verifier,
                judge=None,
                work_sandbox_seconds=continuous,
                judge_sandbox_seconds=None,
                longest_continuous_sandbox_seconds=continuous,
            )
        )
    return _summarize(bench.name, "harbor", rows)


def _resolve_edge(
    bench: "BenchConfig",
    tasks_root: Path,
    cfg: "RunConfig",
    selected_ids: set[str] | None,
) -> RuntimeBudget:
    agent_seconds = _required_seconds(
        cfg.cli_run_timeout,
        "resolved RunConfig.cli_run_timeout",
    )
    setup_seconds = _required_seconds(
        cfg.cli_setup_timeout,
        "resolved RunConfig.cli_setup_timeout",
    )
    judge_override = _resolved_override(cfg.verifier_timeout, "verifier_timeout")
    rows: list[TaskRuntimeBudget] = []
    for path in sorted(tasks_root.rglob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid EdgeBench task JSON {path}: {exc}") from exc
        if not isinstance(raw, dict) or "judge" not in raw:
            continue
        task_id = str(raw.get("task_id") or path.stem)
        if selected_ids is not None and not _matches_split_id(task_id, selected_ids):
            continue
        judge_raw = raw.get("judge") or {}
        official_judge_seconds = _required_seconds(
            judge_raw.get("eval_timeout"),
            f"{path}: judge.eval_timeout",
        )
        judge_seconds = (
            min(official_judge_seconds, judge_override)
            if judge_override is not None
            else official_judge_seconds
        )
        agent = ResolvedTimeout(agent_seconds, "run_config:cli_run_timeout")
        judge = ResolvedTimeout(
            judge_seconds,
            (
                "run_config:verifier_timeout"
                if judge_override is not None
                and judge_override < official_judge_seconds
                else "edge_json:judge.eval_timeout"
            ),
        )
        rows.append(
            TaskRuntimeBudget(
                task_id=task_id,
                build=None,
                agent=agent,
                verifier=None,
                judge=judge,
                work_sandbox_seconds=(
                    setup_seconds + agent.seconds + SANDBOX_CLEANUP_BUFFER_SECONDS
                ),
                judge_sandbox_seconds=(
                    judge.seconds + SANDBOX_CLEANUP_BUFFER_SECONDS
                ),
                longest_continuous_sandbox_seconds=max(
                    setup_seconds + agent.seconds + SANDBOX_CLEANUP_BUFFER_SECONDS,
                    judge.seconds + SANDBOX_CLEANUP_BUFFER_SECONDS,
                ),
            )
        )
    if not rows:
        raise ValueError(f"benchmark {bench.name!r} has no EdgeBench task JSON under {tasks_root}")
    return _summarize(bench.name, "edge", rows)


def _summarize(
    bench_name: str, runtime_kind: str, rows: list[TaskRuntimeBudget]
) -> RuntimeBudget:
    ordered = tuple(sorted(rows, key=lambda row: row.task_id))
    return RuntimeBudget(
        bench_name=bench_name,
        runtime_kind=runtime_kind,
        tasks=ordered,
        build_max=_component_max(ordered, "build"),
        agent_max=_component_max(ordered, "agent"),
        verifier_max=_component_max(ordered, "verifier"),
        judge_max=_component_max(ordered, "judge"),
        longest_continuous_sandbox=max(
            (
                RuntimeMaximum(
                    row.longest_continuous_sandbox_seconds,
                    row.task_id,
                    "harbor:setup+agent+verifier+cleanup"
                    if runtime_kind == "harbor"
                    else (
                        "edge:work-agent"
                        if row.work_sandbox_seconds >= (row.judge_sandbox_seconds or 0)
                        else "edge:judge"
                    ),
                )
                for row in ordered
            ),
            key=lambda item: (item.seconds, item.task_id),
        ),
    )


def _component_max(
    rows: tuple[TaskRuntimeBudget, ...], field_name: str
) -> RuntimeMaximum | None:
    values = []
    for row in rows:
        timeout = getattr(row, field_name)
        if timeout is not None:
            values.append(RuntimeMaximum(timeout.seconds, row.task_id, timeout.source))
    if not values:
        return None
    return max(values, key=lambda item: (item.seconds, item.task_id))


def _resolved_override(value: int | None, attribute: str) -> int | None:
    if value is None:
        return None
    return _required_seconds(value, f"resolved RunConfig.{attribute}")


def _resolve_from_repo(repo_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repo_root / path


def _split_task_ids(path: Path) -> set[str] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid benchmark split {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"benchmark split must be a mapping: {path}")
    ids: set[str] = set()
    for key in ("train", "test", "held_in", "held_out"):
        values = raw.get(key)
        if values is None:
            continue
        if not isinstance(values, list) or not all(
            isinstance(value, str) for value in values
        ):
            raise ValueError(f"benchmark split {path} has invalid {key!r} IDs")
        ids.update(values)
    return ids or None


def _matches_split_id(task_id: str, selected_ids: set[str]) -> bool:
    return any(
        candidate in selected_ids
        for candidate in (
            task_id,
            f"terminal-bench-{task_id}",
            f"edgebench-{task_id}",
        )
    )


def _optional_seconds(value: Any, path: Path, field_name: str) -> int | None:
    if value is None:
        return None
    return _required_seconds(value, f"{path}: {field_name}")


def _required_seconds(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a positive number, got {value!r}")
    if not math.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f"{label} must be a positive number, got {value!r}")
    return math.ceil(float(value))
