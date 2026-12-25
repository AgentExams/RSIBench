"""Local Harbor task packages provider for RSIBench.

Loads any directory of Harbor-format tasks (materialized under ``data/<bench>/tasks``
or any third-party Harbor task set) and normalizes each package into a
``TaskRecord`` the provider runner can build, drive, and grade
(``environment/Dockerfile`` + agent workspace; ``tests/`` staged to ``/tests``;
``solution/`` staged for the oracle path).

    from rsibench.providers import get_provider
    p = get_provider("harbor-local")
    tasks = p.tasks(root="data/terminal-bench-2-1/tasks")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import BenchmarkProvider, TaskRecord


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def _toml_field(text: str, key: str) -> str | None:
    import re

    m = re.search(rf'^\s*{re.escape(key)}\s*=\s*"((?:[^"\\]|\\.)*)"', text, re.MULTILINE)
    return m.group(1) if m else None


def _normalize_image_ref(ref: str) -> str:
    """Normalize a Docker image ref to ``registry/namespace/repository:tag``."""
    ref = ref.strip()
    if not ref:
        return ref
    tag = "latest"
    path = ref
    last = ref.rsplit("/", 1)[-1]
    if ":" in last:
        path, tag = ref.rsplit(":", 1)
    parts = path.split("/")
    # A leading segment with a '.' or ':' (or 'localhost') is a registry host.
    has_registry = len(parts) >= 2 and ("." in parts[0] or ":" in parts[0]
                                        or parts[0] == "localhost")
    if has_registry:
        registry, namespace, repository = parts[0], "/".join(parts[1:-1]), parts[-1]
        namespace = namespace or "library"
    elif len(parts) >= 2:
        registry, namespace, repository = "docker.io", "/".join(parts[:-1]), parts[-1]
    else:
        registry, namespace, repository = "docker.io", "library", parts[0]
    return f"{registry}/{namespace}/{repository}:{tag}"


class HarborLocal(BenchmarkProvider):
    """Any local directory of Harbor task packages."""

    name = "harbor-local"

    def tasks(self, limit: int = 0, root: str | Path = "harbor_export/tasks",
              **_: Any) -> list[TaskRecord]:
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(
                f"harbor-local: {root} is not a directory "
                "(pass root=<dir of Harbor task packages>)"
            )
        records: list[TaskRecord] = []
        for task_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            toml_path = task_dir / "task.toml"
            if not toml_path.exists():
                continue
            toml_text = _read(toml_path)
            name = _toml_field(toml_text, "name") or task_dir.name
            # RSIBench-generated Harbor packages use the Harbor-required
            # org/name form while their frozen split retains the official
            # upstream instance id.
            stripped = name.removeprefix("rsibench/")
            task_id = (
                stripped
                if name.startswith("rsibench/") and task_dir.name == stripped
                else name.replace("/", "-")
            )
            category = _toml_field(toml_text, "category") or "harbor"
            instruction = _read(task_dir / "instruction.md").strip()
            if not instruction:
                instruction = _toml_field(toml_text, "description") or task_dir.name

            env_dir = task_dir / "environment"
            has_dockerfile = (env_dir / "Dockerfile").exists()
            # Prebuilt image (Terminal-Bench 2.0 style): task.toml names a
            # published docker_image; the task workspace is baked into that image.
            docker_image = _toml_field(toml_text, "docker_image")
            docker_image = _normalize_image_ref(docker_image) if docker_image else None
            if not has_dockerfile and not docker_image:
                continue  # nothing to run locally

            # Stage every verifier/oracle file explicitly by its container
            # destination; all values are local Paths, so grading never needs
            # the network.
            assets: dict[str, Any] = {}
            tests_dir = task_dir / "tests"
            if (tests_dir / "test.sh").exists():
                assets["verifier"] = tests_dir / "test.sh"
            for f in sorted(tests_dir.glob("*")) if tests_dir.is_dir() else []:
                if f.is_file() and f.name != "test.sh":
                    assets[f"tests/{f.name}"] = f
            sol_dir = task_dir / "solution"
            if (sol_dir / "solve.sh").exists():
                assets["oracle"] = sol_dir / "solve.sh"
            for f in sorted(sol_dir.glob("*")) if sol_dir.is_dir() else []:
                if f.is_file() and f.name != "solve.sh":
                    assets[f"solution/{f.name}"] = f

            records.append(TaskRecord(
                task_id=task_id,
                source=self.name,
                category=category,
                instruction=instruction,
                docker_image=docker_image,
                build_dir=str(env_dir) if has_dockerfile else None,
                trusted_assets=assets,
                grade=["bash /tests/test.sh"],
                score_schema="pass_fraction",
                agent_contract="repo_edit",
                metadata={"harbor_dir": str(task_dir), "harbor_name": name},
            ))
            if limit and len(records) >= limit:
                break
        if not records:
            raise FileNotFoundError(f"harbor-local: no Harbor task packages under {root}")
        return records
