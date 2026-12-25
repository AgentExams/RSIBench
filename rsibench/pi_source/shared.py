"""Bridge Pi source candidates and the task-harness shared resources.

Pi source evolution keeps the six cross-agent resources in the candidate Git
tree so that their changes are committed, attributed, and ablatable. Task
execution, however, loads those resources from ``workspace`` in the harness.
This module is the single explicit projection between those two layouts.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from ..shared_modules import SharedModuleReport, inspect_shared_modules


@dataclass(frozen=True)
class PiSharedSurface:
    source_path: str
    harness_path: str


PI_SHARED_SURFACES = (
    PiSharedSurface(".pi/APPEND_SYSTEM.md", "workspace/.pi/APPEND_SYSTEM.md"),
    PiSharedSurface("AGENTS.md", "workspace/AGENTS.md"),
    PiSharedSurface(".pi/skills", "workspace/.pi/skills"),
    PiSharedSurface(
        ".pi/extensions/hooks",
        "workspace/.pi/extensions/hooks",
    ),
    PiSharedSurface(
        ".pi/extensions/mcp",
        "workspace/.pi/extensions/mcp",
    ),
    PiSharedSurface(".pi/prompts", "workspace/.pi/prompts"),
)


def pi_shared_baseline_overlays(
    harness_dir: Path | str,
) -> dict[str, Path | None]:
    """Map every source-owned resource surface to its A0 harness counterpart.

    Missing harness surfaces are represented explicitly so initialization also
    removes unrelated upstream examples (for example Pi's repository-local
    prompts) from the experiment baseline.
    """

    harness = Path(harness_dir).resolve()
    return {
        item.source_path: (
            harness / item.harness_path
            if (harness / item.harness_path).exists()
            else None
        )
        for item in PI_SHARED_SURFACES
    }


def _replace_surface(source: Path | None, destination: Path) -> None:
    if destination.is_symlink() or destination.is_file():
        destination.unlink()
    elif destination.is_dir():
        shutil.rmtree(destination)
    if source is None or not source.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, destination)
    else:
        shutil.copy2(source, destination)


def rematerialize_pi_append_system(
    source: Path | str,
    target_workspace: Path | str,
) -> Path | None:
    """Re-materialize rendered ``.pi/APPEND_SYSTEM.md`` at the execution boundary.

    Accepts a source tree (containing ``.pi/APPEND_SYSTEM.md``), a harness
    directory (containing ``workspace/.pi/APPEND_SYSTEM.md``), or a direct
    prompt file path, and writes those exact bytes to
    ``<target_workspace>/.pi/APPEND_SYSTEM.md``.
    """

    src = Path(source).resolve()
    workspace = Path(target_workspace).resolve()
    destination = workspace / ".pi" / "APPEND_SYSTEM.md"
    if src.is_file():
        resolved_src: Path | None = src
    else:
        direct = src / ".pi" / "APPEND_SYSTEM.md"
        nested = src / "workspace" / ".pi" / "APPEND_SYSTEM.md"
        resolved_src = direct if direct.is_file() else nested if nested.is_file() else None
    _replace_surface(resolved_src, destination)
    return destination if destination.is_file() else None


def materialize_pi_shared_harness(
    base_harness: Path | str,
    source_tree: Path | str,
    destination: Path | str,
) -> SharedModuleReport:
    """Create a task harness whose six shared modules come from ``source_tree``."""

    base = Path(base_harness).resolve()
    source = Path(source_tree).resolve()
    target = Path(destination).resolve()
    if target.exists():
        raise FileExistsError(f"Pi shared-resource harness already exists: {target}")
    shutil.copytree(base, target)
    try:
        for item in PI_SHARED_SURFACES:
            candidate = source / item.source_path
            _replace_surface(
                candidate if candidate.exists() else None, target / item.harness_path
            )
        report = inspect_shared_modules(target)
        if not report.ok:
            raise ValueError(
                "Pi shared-resource projection failed preflight: "
                + "; ".join(report.diagnostics)
            )
        return report
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise
