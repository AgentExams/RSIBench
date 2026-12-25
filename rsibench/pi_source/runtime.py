"""Bind one locally-built Pi source generation to a frozen harness snapshot.

The source controller owns the build. This module only records which exact
runtime a harness snapshot must execute and resolves that record immediately
before a task-agent launch. Missing or stale local artifacts fail closed;
source-evolution runs must never silently fall back to the published Pi package.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import RunConfig


RUNTIME_MARKER = Path("workspace/.rsibench/pi-source-runtime.json")


class PiSourceRuntimeError(RuntimeError):
    """A frozen harness does not resolve to its declared local Pi runtime."""


@dataclass(frozen=True)
class PiSourceRuntimeBinding:
    generation: int
    source_commit: str
    package_root: Path
    node_executable: Path

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "mode": "pi_source_evolution",
            "generation": self.generation,
            "source_commit": self.source_commit,
            "local_runtime_package_root": str(self.package_root.resolve()),
            "local_node_executable": str(self.node_executable.resolve()),
            "fail_closed": True,
        }


def _resolve_node(node_executable: str | Path = "node") -> Path:
    value = str(node_executable)
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        found = shutil.which(value)
        if not found:
            raise PiSourceRuntimeError(f"Pi source runtime Node is missing: {value}")
        resolved = Path(found).resolve()
    if not resolved.is_file():
        raise PiSourceRuntimeError(
            f"Pi source runtime Node is not a file: {resolved}"
        )
    return resolved


def bind_pi_source_runtime(
    harness_dir: Path | str,
    *,
    generation: int,
    source_commit: str,
    package_root: Path | str,
    node_executable: str | Path = "node",
) -> Path:
    """Write the controller-owned runtime identity into one harness snapshot."""

    harness = Path(harness_dir).resolve()
    package = Path(package_root).resolve()
    cli = package / "dist/cli.js"
    if not cli.is_file():
        raise PiSourceRuntimeError(f"locally-built Pi CLI is missing: {cli}")
    if generation < 0:
        raise ValueError("Pi source generation must be nonnegative")
    commit = str(source_commit).strip()
    if not commit:
        raise ValueError("Pi source commit cannot be blank")
    binding = PiSourceRuntimeBinding(
        generation=generation,
        source_commit=commit,
        package_root=package,
        node_executable=_resolve_node(node_executable),
    )
    destination = harness / RUNTIME_MARKER
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(binding.to_json(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def read_pi_source_runtime(
    harness_dir: Path | str,
) -> PiSourceRuntimeBinding | None:
    """Resolve and validate a harness runtime marker, if present."""

    marker = Path(harness_dir).resolve() / RUNTIME_MARKER
    if not marker.is_file():
        return None
    try:
        value = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PiSourceRuntimeError(f"invalid Pi source runtime marker: {marker}") from exc
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != 1
        or value.get("mode") != "pi_source_evolution"
        or value.get("fail_closed") is not True
    ):
        raise PiSourceRuntimeError(f"unsupported Pi source runtime marker: {marker}")
    generation = value.get("generation")
    source_commit = value.get("source_commit")
    package_value = value.get("local_runtime_package_root")
    node_value = value.get("local_node_executable")
    if (
        not isinstance(generation, int)
        or isinstance(generation, bool)
        or generation < 0
        or not isinstance(source_commit, str)
        or not source_commit.strip()
        or not isinstance(package_value, str)
        or not package_value.strip()
        or not isinstance(node_value, str)
        or not node_value.strip()
    ):
        raise PiSourceRuntimeError(f"invalid Pi source runtime schema: {marker}")
    package = Path(package_value).resolve()
    if not (package / "dist/cli.js").is_file():
        raise PiSourceRuntimeError(
            "frozen Pi source runtime is missing; refusing published-package "
            f"fallback: {package}"
        )
    return PiSourceRuntimeBinding(
        generation=generation,
        source_commit=source_commit,
        package_root=package,
        node_executable=_resolve_node(node_value),
    )


def config_for_pi_source_runtime(
    harness_dir: Path | str,
    cfg: RunConfig,
) -> tuple[RunConfig, PiSourceRuntimeBinding | None]:
    """Return a per-launch config pinned to the harness generation runtime."""

    binding = read_pi_source_runtime(harness_dir)
    if binding is None:
        return cfg, None
    if cfg.pi_source_runtime_override:
        # Controller-owned paired gates deliberately run another local package
        # against the same frozen harness resources. The override is never
        # serialized into the evolvable harness and is therefore not editable.
        return cfg, binding
    updated = copy.copy(cfg)
    updated.pi_package_root = str(binding.package_root)
    # Controller-only fields are intentionally not part of RunConfig's
    # serialized public protocol. The immutable marker carries provenance.
    updated.pi_source_node_executable = str(binding.node_executable)
    updated.pi_source_commit = binding.source_commit
    updated.pi_source_generation = binding.generation
    return updated, binding


def package_pi_source_runtime(
    package_root: Path | str,
    destination: Path | str,
    *,
    npm_executable: str = "npm",
    node_archive: Path | str | None = None,
    expected_node_sha256: str | None = None,
) -> tuple[Path, ...]:
    """Create one self-contained Pi sandbox bundle.

    The workspace tarballs do not include third-party transitive dependencies.
    Resolve that closure once on the controller and archive the installed
    production tree so sandboxes never need registry or npm-cache access.
    """

    coding_agent = Path(package_root).resolve()
    if coding_agent.name != "coding-agent" or not (coding_agent / "dist/cli.js").is_file():
        raise PiSourceRuntimeError(
            f"invalid locally-built Pi coding-agent package: {coding_agent}"
        )
    packages_root = coding_agent.parent
    sources = tuple(packages_root / name for name in ("ai", "agent", "tui", "coding-agent"))
    for source in sources:
        if not (source / "package.json").is_file() or not (source / "dist").is_dir():
            raise PiSourceRuntimeError(f"built Pi workspace package is incomplete: {source}")
    output = Path(destination).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Pi source runtime bundle is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    archive_source = Path(node_archive).resolve() if node_archive else None
    expected_node = str(expected_node_sha256 or "").strip().lower()
    if archive_source is None or not archive_source.is_file():
        raise PiSourceRuntimeError(
            f"pinned Pi source Node archive is missing: {archive_source}"
        )
    actual_node = hashlib.sha256(archive_source.read_bytes()).hexdigest()
    if not expected_node or actual_node != expected_node:
        raise PiSourceRuntimeError(
            "pinned Pi source Node archive checksum mismatch: "
            f"expected {expected_node or 'missing'}, found {actual_node}"
        )
    # Container terminal images are guaranteed to have gzip-capable tar, but
    # some intentionally minimal images omit the external `xz` executable.
    # Repack the already checksum-verified official archive locally so sandbox
    # setup needs neither public networking nor a package-manager bootstrap.
    archive = output / "node-v22.19.0-linux-x64.tar.gz"
    try:
        with tarfile.open(archive_source, "r:xz") as source_tar, tarfile.open(
            archive, "w:gz"
        ) as destination_tar:
            for member in source_tar:
                stream = source_tar.extractfile(member) if member.isfile() else None
                destination_tar.addfile(member, stream)
    except (OSError, tarfile.TarError) as exc:
        raise PiSourceRuntimeError(
            f"cannot repack pinned Pi source Node archive: {archive_source}"
        ) from exc
    repacked_sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
    npm_path = Path(npm_executable).expanduser()
    # Keep the executable's distribution-level path instead of resolving the
    # usual ``bin/npm -> ../lib/.../npm-cli.js`` symlink. npm's shebang uses
    # ``/usr/bin/env node``; resolving the symlink loses the adjacent pinned
    # Node binary and makes candidate runtime packaging depend on ambient PATH.
    npm = (
        str(npm_path.absolute())
        if npm_path.is_file()
        else shutil.which(npm_executable)
    )
    npm_bin = Path(npm).parent if npm is not None else None
    if npm is None:
        locked_node = str(
            os.environ.get("RSIBENCH_PI_SOURCE_NODE_EXECUTABLE", "")
        ).strip()
        locked_npm = (
            Path(locked_node).expanduser().resolve().parent / "npm"
            if locked_node
            else None
        )
        if locked_npm is not None and locked_npm.is_file():
            npm = str(locked_npm)
            npm_bin = locked_npm.parent
    if npm is None:
        host_node = shutil.which("node")
        host_npm = Path(host_node).resolve().parent / "npm" if host_node else None
        if host_npm is not None and host_npm.is_file():
            npm = str(host_npm)
            npm_bin = host_npm.parent
    if npm is None:
        raise PiSourceRuntimeError(f"npm executable is missing: {npm_executable}")
    packed: list[Path] = []
    npm_env = os.environ.copy()
    if npm_bin is not None:
        npm_env["PATH"] = str(npm_bin) + os.pathsep + npm_env.get("PATH", "")
    npm_cache = str(
        os.environ.get("RSIBENCH_TOOLCHAIN_PI_NPM_CACHE_ROOT", "")
    ).strip()
    if npm_cache:
        npm_env["npm_config_cache"] = npm_cache
    for source in sources:
        completed = subprocess.run(
            [npm, "pack", "--ignore-scripts", "--pack-destination", str(output), str(source)],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=npm_env,
        )
        if completed.returncode != 0:
            raise PiSourceRuntimeError(
                f"npm pack failed for {source}: {(completed.stderr or completed.stdout)[-4000:]}"
            )
        names = [line.strip() for line in completed.stdout.splitlines() if line.strip().endswith(".tgz")]
        if not names:
            raise PiSourceRuntimeError(f"npm pack returned no tarball for {source}")
        tarball = output / names[-1]
        if not tarball.is_file():
            raise PiSourceRuntimeError(f"npm pack tarball is missing: {tarball}")
        packed.append(tarball)
    runtime_build = output / ".runtime-build"
    completed = subprocess.run(
        [
            npm,
            "install",
            "--prefix",
            str(runtime_build),
            "--ignore-scripts",
            "--omit=dev",
            "--no-audit",
            "--no-fund",
            "--offline",
            *(str(path) for path in packed),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=npm_env,
    )
    if completed.returncode != 0:
        shutil.rmtree(runtime_build, ignore_errors=True)
        raise PiSourceRuntimeError(
            "npm failed to resolve the Pi production runtime on the controller: "
            f"{(completed.stderr or completed.stdout)[-4000:]}"
        )
    runtime_cli = runtime_build / (
        "node_modules/@earendil-works/pi-coding-agent/dist/cli.js"
    )
    if not runtime_cli.is_file():
        shutil.rmtree(runtime_build, ignore_errors=True)
        raise PiSourceRuntimeError(
            f"resolved Pi production runtime has no CLI: {runtime_cli}"
        )
    runtime_archive = output / "pi-runtime-linux-x64.tar.gz"
    try:
        with tarfile.open(runtime_archive, "w:gz") as stream:
            for name in ("node_modules", "package.json", "package-lock.json"):
                source = runtime_build / name
                if source.exists():
                    stream.add(source, arcname=name, recursive=True)
    except (OSError, tarfile.TarError) as exc:
        raise PiSourceRuntimeError("cannot archive the Pi production runtime") from exc
    finally:
        shutil.rmtree(runtime_build, ignore_errors=True)
    runtime_sha256 = hashlib.sha256(runtime_archive.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 3,
        "node_runtime": {
            "version": "22.19.0",
            "platform": "linux-x64",
            "file": archive.name,
            "sha256": repacked_sha256,
            "size_bytes": archive.stat().st_size,
            "source_file": archive_source.name,
            "source_sha256": actual_node,
        },
        "packages": [
            {
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size_bytes": path.stat().st_size,
            }
            for path in packed
        ],
        "runtime_archive": {
            "file": runtime_archive.name,
            "sha256": runtime_sha256,
            "size_bytes": runtime_archive.stat().st_size,
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return tuple(packed)
