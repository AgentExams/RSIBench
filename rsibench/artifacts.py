"""Append-only, replayable artifacts for one RSIBench run."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


def _safe_id(value: str) -> str:
    value = str(value)
    if not value or value in {".", ".."} or "/" in value or "\\" in value or "\0" in value:
        raise ValueError(f"unsafe artifact id: {value!r}")
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in value)


def create_run_dir(path: Path | str) -> Path:
    """Atomically create a new run root; existing runs are immutable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir()
    except FileExistsError as exc:
        raise FileExistsError(f"run directory already exists: {path}") from exc
    return path


def _atomic_text(path: Path | str, text: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(name, target)
    finally:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass
    return target


@dataclass(frozen=True)
class BatchPaths:
    root: Path

    @property
    def task_agent(self) -> Path:
        return self.root / "task-agent"

    @property
    def task_harness(self) -> Path:
        return self.task_agent / "harness"

    @property
    def current_problems(self) -> Path:
        return self.task_agent / "problems"


@dataclass(frozen=True)
class ProposalPaths:
    root: Path

    @property
    def task_harness(self) -> Path:
        return self.root / "task-agent" / "harness"

    @property
    def problems(self) -> Path:
        return self.root / "problems"

    @property
    def summary(self) -> Path:
        return self.root / "summary.md"

    @property
    def selection(self) -> Path:
        return self.root / "selection.json"


class ArtifactStore:
    def __init__(self, run_dir: Path | str):
        self.run_dir = Path(run_dir)
        self.archive = self.run_dir / "meta_workspace" / "archive"

    def step(self, step: int) -> BatchPaths:
        if step < 1:
            raise ValueError("step is one-based")
        return BatchPaths(self.archive / f"step_{step:02d}")

    def proposal(self, step: int, index: int) -> ProposalPaths:
        if index < 0:
            raise ValueError("proposal index must be non-negative")
        return ProposalPaths(self.step(step).root / f"proposal_{index:02d}")

    def task_trajectory(self, step: int, problem_id: str, repeat: int) -> Path:
        pid = _safe_id(problem_id)
        return self.step(step).current_problems / pid / f"repeat_{repeat:02d}" / "trajectory.jsonl"

    def private_selection_root(self, step: int, source: str) -> Path:
        if step < 1:
            raise ValueError("step is one-based")
        directory = f"private_{_safe_id(source)}_selection"
        return self.run_dir / directory / f"step_{step:02d}"

    def selection_trajectory(
        self,
        step: int,
        problem_id: str,
        proposal_index: int | None,
        repeat: int,
        *,
        source: str,
    ) -> Path:
        pid = _safe_id(problem_id)
        side = "baseline" if proposal_index is None else f"proposal_{proposal_index:02d}"
        return (
            self.private_selection_root(step, source)
            / side
            / pid
            / f"repeat_{repeat:02d}"
            / "trajectory.jsonl"
        )

    def write_json(self, path: Path | str, value: Any) -> Path:
        return _atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    def write_jsonl(self, path: Path | str, rows: Iterable[Any]) -> Path:
        return _atomic_text(
            path,
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        )

    def snapshot_harness(self, source: Path | str, destination: Path | str) -> Path:
        src = Path(source)
        dst = Path(destination)
        if dst.exists():
            raise FileExistsError(f"artifact already exists: {dst}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        return dst

    def relative(self, path: Path | str) -> str:
        resolved_root = self.run_dir.resolve()
        candidate = Path(path)
        if not candidate.is_absolute():
            # Interpret unrooted relative paths relative to run_dir if they do not exist under CWD
            if not candidate.exists() and (resolved_root / candidate).exists():
                candidate = resolved_root / candidate
        return candidate.resolve().relative_to(resolved_root).as_posix()


def normalize_trajectory(source: Path | str, destination: Path | str) -> Path:
    """Normalize ATIF JSON or existing JSONL without dropping any steps."""
    source, destination = Path(source), Path(destination)
    text = source.read_text(encoding="utf-8", errors="replace")
    rows: list[Any]
    try:
        value = json.loads(text)
    except ValueError:
        rows = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                rows.append({"raw": line})
    else:
        if isinstance(value, dict) and isinstance(value.get("steps"), list):
            rows = value["steps"]
        elif isinstance(value, list):
            rows = value
        else:
            rows = [value]
    return _atomic_text(
        destination,
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
    )


def copy_trial_trajectory(trial_dir: Path | str, destination: Path | str) -> Path | None:
    """Copy the richest complete task-agent trajectory from a trial directory."""
    from .pi_source.evidence import find_official_pi_session

    agent = Path(trial_dir) / "agent"
    pi_session = find_official_pi_session(trial_dir)
    if pi_session is not None:
        return normalize_trajectory(pi_session, destination)
    for name in ("trajectory.json", "trajectory.jsonl", "pi_trajectory.jsonl"):
        source = agent / name
        if source.is_file():
            return normalize_trajectory(source, destination)
    for name in ("codex.txt", "claude-code.txt", "pi.txt"):
        source = agent / name
        if source.is_file():
            return _atomic_text(
                Path(destination),
                json.dumps({"raw": source.read_text(encoding="utf-8", errors="replace")}) + "\n",
            )
    return None
