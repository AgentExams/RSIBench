"""Agent state A_t = (M, H_t, L_t, B_t), eq (1).

M (the model) is fixed for a run; H_t is an editable directory of harness
source files; L_t is the proposal ledger; B_t is the remaining budget
(tracked by the shared BudgetMeter). This module manages the harness
directory: snapshots per round, candidate application, and adoption of
accepted successors so that updates persist into A_{t+1}.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Iterable

#: File extensions the agent may have in a mini-harness.
HARNESS_EXTENSIONS = {".py", ".md", ".txt", ".json"}

#: Broader surface for CLI-agent harnesses (real agent config + source): TOML
#: settings, shell wrappers, YAML/MCP config, TS/JS glue. Still text-only.
CLI_HARNESS_EXTENSIONS = HARNESS_EXTENSIONS | {
    ".toml", ".yaml", ".yml", ".sh", ".cfg", ".ini", ".mjs", ".js", ".ts",
    ".rules",
}


def _harness_tree_sha256(root: Path | str) -> str:
    """Hash every regular harness file by POSIX path and bytes."""
    directory = Path(root)
    if not directory.is_dir():
        raise FileNotFoundError(f"harness directory is missing: {directory}")
    digest = hashlib.sha256()
    files = sorted(
        (path for path in directory.rglob("*") if path.is_file() and "__pycache__" not in path.parts),
        key=lambda p: p.relative_to(directory).as_posix(),
    )
    for path in files:
        relative = path.relative_to(directory).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def is_cli_agent_dir(harness_dir: Path) -> bool:
    """True if the harness manifest declares kind 'cli-agent'."""
    mf = Path(harness_dir) / "manifest.json"
    if not mf.exists():
        return False
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("kind") == "cli-agent"
    except (ValueError, OSError):
        return False


def extensions_for(harness_dir: Path) -> set[str]:
    return CLI_HARNESS_EXTENSIONS if is_cli_agent_dir(harness_dir) else HARNESS_EXTENSIONS


def harness_files(harness_dir: Path) -> dict[str, str]:
    """All editable harness files as {relative_path: content}, sorted.

    The editable surface widens automatically for CLI-agent harnesses.
    """
    exts = extensions_for(harness_dir)
    out: dict[str, str] = {}
    for path in sorted(harness_dir.rglob("*")):
        if path.is_file() and path.suffix in exts and "__pycache__" not in path.parts:
            try:
                out[path.relative_to(harness_dir).as_posix()] = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue  # skip binaries (e.g. images in a bundle)
    return out


def _safe_child(root: Path, rel: str) -> Path:
    base = root.resolve()
    target = (base / rel).resolve()
    if target != base and base not in target.parents:
        raise ValueError(f"path escapes harness directory: {rel!r}")
    return target


def write_harness_files(harness_dir: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        dest = _safe_child(harness_dir, rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")


class AgentState:
    """The mutable-per-round part of A_t: the harness working tree."""

    def __init__(self, run_dir: Path, initial_harness: Path, *, overwrite: bool = True):
        self.run_dir = Path(run_dir)
        self.initial_harness = Path(initial_harness)
        self._overwrite = overwrite
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.current_dir = self.run_dir / "agent_current"
        if self.current_dir.exists():
            if not overwrite:
                raise FileExistsError(f"run state already exists: {self.current_dir}")
            shutil.rmtree(self.current_dir)
        shutil.copytree(initial_harness, self.current_dir)
        self._snapshot(0)
        self.generation = 0

    @classmethod
    def resume(cls, run_dir: Path, *, generation: int) -> "AgentState":
        """Attach to an existing run without creating A0."""
        root = Path(run_dir)
        current = root / "agent_current"
        if not current.is_dir():
            raise FileNotFoundError(f"missing resumable agent state: {current}")
        state = cls.__new__(cls)
        state.run_dir = root
        state.initial_harness = root / "agent_r0"
        state.current_dir = current
        state.generation = int(generation)
        state._overwrite = False
        return state

    def _snapshot(self, t: int) -> Path:
        snap = self.run_dir / f"agent_r{t}"
        if snap.exists():
            if not snap.is_dir():
                raise FileExistsError(
                    f"snapshot path exists but is not a directory: {snap}"
                )
            if _harness_tree_sha256(snap) == _harness_tree_sha256(self.current_dir):
                return snap
            if self._overwrite:
                shutil.rmtree(snap)
            else:
                raise FileExistsError(
                    f"snapshot already exists with different bytes: {snap}"
                )
        shutil.copytree(self.current_dir, snap)
        return snap

    def files(self) -> dict[str, str]:
        return harness_files(self.current_dir)

    def make_candidate(
        self,
        t: int,
        k: int,
        new_files: dict[str, str],
        deletes: Iterable[str] = (),
        renames: dict[str, str] | None = None,
    ) -> Path:
        """A*_t = U(A_t, Delta_t), eq (7): copy current harness, apply deletes/renames/writes."""
        cand = self.run_dir / f"candidate_r{t}_k{k}"
        if cand.exists():
            shutil.rmtree(cand)
        shutil.copytree(self.current_dir, cand)
        for rel in deletes or ():
            target = _safe_child(cand, rel)
            if target.is_file() or target.is_symlink():
                target.unlink()
        for source, destination in (renames or {}).items():
            src = _safe_child(cand, source)
            dst = _safe_child(cand, destination)
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.rename(dst)
        write_harness_files(cand, new_files)
        return cand

    def adopt(self, candidate_dir: Path, t: int) -> None:
        """Accepted update persists into A_{t+1}, eq (10)."""
        shutil.rmtree(self.current_dir)
        shutil.copytree(candidate_dir, self.current_dir)
        self.generation = t
        self._snapshot(t)

    def freeze_round(self, t: int) -> Path:
        """Persist the actual state after round ``t``, including rejections."""
        return self._snapshot(t)

    def snapshot_path(self, t: int) -> Path:
        return self.run_dir / f"agent_r{t}"
