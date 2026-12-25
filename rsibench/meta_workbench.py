"""Frozen, hashed resources supplied to the RSI meta-agent."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml


DEFAULT_WORKBENCH_DIR = Path("rsibench/runtime/meta-workbench")

_SKILLS = (
    "trajectory-diagnosis",
    "claude-harness-engineering",
    "codex-harness-engineering",
    "pi-resource-engineering",
    "proposal-verification",
    "regression-analysis",
)
_SCRIPTS = (
    "candidate_check.py",
    "inspect_trajectories.py",
    "proposal_guard.py",
    "diff_scope_check.py",
    "pi_resource_check.mjs",
    "mechanism_evidence_check.py",
    "meta_runtime_check.py",
    "shared_runtime_check.py",
    "meta_workspace_check.py",
    "time_budget.py",
)
_OPTIONAL_SCRIPTS = ("time_budget_reminder.py",)
_COMMON_SKILLS = (
    "trajectory-diagnosis",
    "proposal-verification",
    "regression-analysis",
)
_AGENT_SKILLS = {
    "claude-code": ("claude-harness-engineering",),
    "codex": ("codex-harness-engineering",),
    "pi": ("pi-resource-engineering",),
}
_AGENT_DOC_DIRECTORIES = {
    "claude-code": "claude-code",
    "codex": "codex",
    "pi": "pi",
}

_GENERATED_DIRECTORY_NAMES = {"__pycache__"}
_GENERATED_SUFFIXES = {".pyc", ".pyo"}


def _is_generated(path: Path, root: Path) -> bool:
    relative = path.relative_to(root)
    return bool(
        _GENERATED_DIRECTORY_NAMES.intersection(relative.parts)
        or path.suffix in _GENERATED_SUFFIXES
    )


def _hash_tree(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(
        item
        for item in root.rglob("*")
        if item.is_file() and not _is_generated(item, root)
    ):
        if path.is_symlink():
            raise ValueError(f"meta workbench cannot contain symlinks: {path}")
        relative = path.relative_to(root).as_posix().encode()
        digest.update(relative)
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _validate_skill(name: str, path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n") or "\n---\n" not in text[4:]:
        raise ValueError(f"skill lacks YAML frontmatter: {path}")
    frontmatter = text.split("\n---\n", 1)[0][4:]
    value = yaml.safe_load(frontmatter)
    if not isinstance(value, dict) or value.get("name") != name:
        raise ValueError(f"skill frontmatter name must be {name!r}: {path}")
    description = value.get("description")
    if not isinstance(description, str) or not description.startswith("Use when"):
        raise ValueError(f"skill description must start with 'Use when': {path}")


def _resolve_workbench_root(root: Path | str | None) -> Path:
    package_default = Path(__file__).resolve().parent / "runtime" / "meta-workbench"
    if root is None or str(root).strip() == "":
        return package_default.resolve()
    candidate = Path(root)
    if not candidate.exists() and Path(root).as_posix() == DEFAULT_WORKBENCH_DIR.as_posix():
        if package_default.is_dir():
            return package_default.resolve()
    return candidate.resolve()


@dataclass(frozen=True)
class MetaWorkbench:
    root: Path
    agent_md: Path
    settings: Path
    skills: dict[str, Path]
    scripts: tuple[Path, ...]
    docs: dict[str, tuple[Path, ...]]
    sha256: str

    @classmethod
    def load(cls, root: Path | str | None = DEFAULT_WORKBENCH_DIR) -> "MetaWorkbench":
        resolved = _resolve_workbench_root(root)
        agent_md = resolved / "AGENT.md"
        settings = resolved / ".claude" / "settings.json"
        required = [agent_md, settings]
        skills = {
            name: resolved / ".claude" / "skills" / name / "SKILL.md"
            for name in _SKILLS
        }
        required_scripts = tuple(resolved / "scripts" / name for name in _SCRIPTS)
        optional_scripts = tuple(
            path
            for name in _OPTIONAL_SCRIPTS
            if (path := resolved / "scripts" / name).is_file()
        )
        scripts = (*required_scripts, *optional_scripts)
        docs = {
            agent: tuple(
                sorted(
                    (resolved / "docs" / directory).glob("*.md"),
                    key=lambda path: path.name,
                )
            )
            for agent, directory in _AGENT_DOC_DIRECTORIES.items()
        }
        required.extend(skills.values())
        required.extend(required_scripts)
        for agent, paths in docs.items():
            if not paths or not any(path.name == "overview.md" for path in paths):
                raise FileNotFoundError(
                    f"missing frozen {agent} overview under {resolved / 'docs'}"
                )
            required.extend(paths)
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(f"missing frozen meta workbench resource: {path}")
        for name, path in skills.items():
            _validate_skill(name, path)
        return cls(
            root=resolved,
            agent_md=agent_md,
            settings=settings,
            skills=skills,
            scripts=scripts,
            docs=docs,
            sha256=_hash_tree(resolved),
        )

    def container_uploads(
        self, *, agent: str = "claude-code"
    ) -> tuple[tuple[Path, str], ...]:
        if agent not in {"claude-code", "codex", "pi"}:
            raise ValueError(f"unsupported meta-agent workbench target: {agent}")
        uploads: list[tuple[Path, str]] = [
            (self.agent_md, "/app/meta-workbench/AGENT.md"),
            (self.settings, "/app/meta-workbench/.claude/settings.json"),
        ]
        selected_skills = (*_COMMON_SKILLS, *_AGENT_SKILLS[agent])
        uploads.extend(
            (self.skills[name], f"/app/meta-workbench/skills/{name}/SKILL.md")
            for name in selected_skills
        )
        uploads.extend(
            (path, f"/app/meta-workbench/scripts/{path.name}")
            for path in self.scripts
        )
        directory = _AGENT_DOC_DIRECTORIES[agent]
        uploads.extend(
            (path, f"/app/meta-workbench/docs/{directory}/{path.name}")
            for path in self.docs[agent]
        )
        return tuple(uploads)

    def assert_hash(self, expected: str) -> None:
        if self.sha256 != expected:
            raise ValueError(
                "frozen meta workbench hash changed: "
                f"expected {expected}, got {self.sha256}"
            )

    def snapshot(self, destination: Path | str) -> "MetaWorkbench":
        """Create an immutable per-run copy of this workbench."""
        target = Path(destination).resolve()
        if target.exists():
            existing = type(self).load(target)
            existing.assert_hash(self.sha256)
            return existing
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent)
        )
        try:
            shutil.copytree(
                self.root,
                temporary,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
            )
            copied = type(self).load(temporary)
            copied.assert_hash(self.sha256)
            os.replace(temporary, target)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        return type(self).load(target)
