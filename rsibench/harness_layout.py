"""Canonical on-disk layout and edit policy for CLI task-agent harnesses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


_AGENT_ALIASES = {
    "claude-code": "claude-code",
    "codex": "codex",
    "pi": "pi",
    "pi-agent": "pi",
}


def normalize_agent_name(value: str) -> str:
    """Return the registry name used by runtime adapters."""
    try:
        return _AGENT_ALIASES[value]
    except KeyError as exc:
        raise ValueError(f"unsupported CLI agent in manifest: {value!r}") from exc


def agent_from_files(files: dict[str, str]) -> str | None:
    """Read an immutable agent identity from a harness file mapping."""
    raw = files.get("manifest.json")
    if raw is None:
        return None
    try:
        manifest = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(manifest, dict) or manifest.get("kind") != "cli-agent":
        return None
    value = manifest.get("agent")
    if not isinstance(value, str):
        return None
    try:
        return normalize_agent_name(value)
    except ValueError:
        return None


def path_is_editable(agent: str, rel: str) -> bool:
    """Whether an agent-specific proposal may write ``rel``."""
    if "\\" in rel:
        return False
    path = PurePosixPath(rel)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        return False
    if path.parts[0] == "workspace":
        return True
    # Pi project extensions may import project-owned TypeScript from this
    # sibling directory. The official Pi package itself stays immutable.
    return agent == "pi" and path.parts[0] == "source_code"


@dataclass(frozen=True)
class HarnessLayout:
    root: Path
    agent: str
    workspace: Path
    source_code: Path

    @classmethod
    def from_dir(cls, root: Path | str) -> "HarnessLayout":
        root = Path(root)
        manifest_path = root / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ValueError(f"harness is missing manifest.json: {root}") from exc
        except (OSError, ValueError) as exc:
            raise ValueError(f"invalid harness manifest: {manifest_path}") from exc
        if not isinstance(manifest, dict) or manifest.get("kind") != "cli-agent":
            raise ValueError(f"harness is not kind='cli-agent': {manifest_path}")
        value = manifest.get("agent")
        if not isinstance(value, str):
            raise ValueError(f"harness manifest has no string agent: {manifest_path}")
        return cls(
            root=root,
            agent=normalize_agent_name(value),
            workspace=root / "workspace",
            source_code=root / "source_code",
        )

    @property
    def editable_roots(self) -> tuple[str, ...]:
        return ("workspace",)

    @property
    def meta_visible_roots(self) -> tuple[str, ...]:
        return self.editable_roots
