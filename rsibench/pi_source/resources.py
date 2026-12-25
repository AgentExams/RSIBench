"""Fail-closed project-resource validation through official Pi's loader."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..config import RunConfig
from ..toolchain import ToolchainError, load_lock, resolve_lock_path


class PiResourceInfrastructureError(RuntimeError):
    """The pinned Node/Pi preflight toolchain could not run reliably."""


@dataclass(frozen=True)
class PiResourceReport:
    ok: bool
    version: str
    extensions: tuple[str, ...]
    tools: tuple[str, ...]
    skills: tuple[str, ...]
    diagnostics: tuple[str, ...]
    harness_sha256: str = ""
    module_sha256: dict[str, str] = field(default_factory=dict)
    module_files: dict[str, tuple[str, ...]] = field(default_factory=dict)
    fixed_sha256: str = ""

    def to_json(self) -> dict[str, Any]:
        value = asdict(self)
        for key in ("extensions", "tools", "skills", "diagnostics"):
            value[key] = list(value[key])
        value["module_files"] = {
            name: list(paths) for name, paths in self.module_files.items()
        }
        return value


def _redact(text: str) -> str:
    redacted = text
    secrets = sorted(
        {
            value
            for name, value in os.environ.items()
            if value
            and any(
                token in name.upper()
                for token in ("KEY", "TOKEN", "PASSWORD", "SECRET")
            )
        },
        key=len,
        reverse=True,
    )
    for value in secrets:
        redacted = redacted.replace(value, "[REDACTED]")
    return redacted


def _report_from_payload(payload: Any) -> PiResourceReport:
    if not isinstance(payload, dict):
        raise PiResourceInfrastructureError("Pi resource probe returned invalid JSON object")
    sequence_keys = ("extensions", "tools", "skills", "diagnostics")
    if (
        not isinstance(payload.get("ok"), bool)
        or not isinstance(payload.get("version"), str)
        or any(
            not isinstance(payload.get(key), list)
            or any(not isinstance(value, str) for value in payload[key])
            for key in sequence_keys
        )
    ):
        raise PiResourceInfrastructureError(
            "Pi resource probe returned invalid JSON schema"
        )
    module_sha256 = payload.get("module_sha256") or {}
    module_files = payload.get("module_files") or {}
    if (
        not isinstance(module_sha256, dict)
        or any(
            not isinstance(name, str) or not isinstance(digest, str)
            for name, digest in module_sha256.items()
        )
        or not isinstance(module_files, dict)
        or any(
            not isinstance(name, str)
            or not isinstance(paths, list)
            or any(not isinstance(path, str) for path in paths)
            for name, paths in module_files.items()
        )
    ):
        raise PiResourceInfrastructureError(
            "Pi resource probe returned invalid module fingerprint schema"
        )
    try:
        return PiResourceReport(
            ok=payload["ok"],
            version=payload["version"],
            extensions=tuple(sorted(payload["extensions"])),
            tools=tuple(sorted(payload["tools"])),
            skills=tuple(sorted(payload["skills"])),
            diagnostics=tuple(_redact(value) for value in payload["diagnostics"]),
            harness_sha256=str(payload.get("harness_sha256") or ""),
            module_sha256={
                str(name): str(digest)
                for name, digest in module_sha256.items()
            },
            module_files={
                str(name): tuple(str(path) for path in paths)
                for name, paths in module_files.items()
            },
            fixed_sha256=str(payload.get("fixed_sha256") or ""),
        )
    except (KeyError, TypeError) as exc:
        raise PiResourceInfrastructureError(
            f"Pi resource probe returned invalid JSON schema: {exc}"
        ) from exc


def _probe_environment(agent_dir: Path) -> dict[str, str]:
    env = {
        "HOME": str(agent_dir),
        "PI_OFFLINE": "1",
        "TMPDIR": str(agent_dir),
    }
    if os.environ.get("PATH"):
        env["PATH"] = os.environ["PATH"]
    return env


def _manifest_node_executable(package_root: Path, requested: str) -> str:
    if requested != "node" or len(package_root.parents) < 4:
        return requested
    manifest_path = package_root.parents[3] / "toolchains.json"
    if not manifest_path.is_file():
        return requested
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        value = (manifest.get("node") or {}).get("binary")
    except (OSError, ValueError, AttributeError) as exc:
        raise PiResourceInfrastructureError(
            f"invalid toolchain manifest: {manifest_path}"
        ) from exc
    binary = Path(str(value or ""))
    if not binary.is_absolute() or not binary.is_file():
        raise PiResourceInfrastructureError(
            f"manifest Node binary is missing: {binary}"
        )
    return str(binary.resolve())


def resolve_pi_node_executable(
    package_root: Path | str, requested: str = "node"
) -> str:
    """Resolve the pinned Node binary recorded beside the offline Pi package."""
    return _manifest_node_executable(Path(package_root).resolve(), requested)


def resolve_resource_preflight_script(repo_root: Path | str | None = None) -> Path:
    """Locate ``rsibench/runtime/pi/resource_preflight.mjs``."""

    if repo_root is not None:
        explicit = (
            Path(repo_root).resolve()
            / "rsibench"
            / "runtime"
            / "pi"
            / "resource_preflight.mjs"
        )
        if explicit.is_file():
            return explicit
    package_script = (
        Path(__file__).resolve().parents[1] / "runtime" / "pi" / "resource_preflight.mjs"
    )
    if package_script.is_file():
        return package_script
    repo_fallback = (
        Path(__file__).resolve().parents[2]
        / "rsibench"
        / "runtime"
        / "pi"
        / "resource_preflight.mjs"
    )
    if repo_fallback.is_file():
        return repo_fallback
    return package_script


def _pinned_pi_version(repo_root: Path | str | None = None) -> str:
    """Read and validate the pinned Pi version from ``toolchain.lock.json``."""

    lock_path = resolve_lock_path(repo_root)
    if not lock_path.is_file():
        return "0.82.1"
    try:
        lock = load_lock(repo_root, lock_path=lock_path)
    except ToolchainError as exc:
        raise PiResourceInfrastructureError(
            f"invalid Pi toolchain lock {lock_path}: {exc}"
        ) from exc
    pi_spec = (lock.get("components") or {}).get("pi_source") or {}
    version = str(pi_spec.get("version") or "").strip()
    if not version:
        raise PiResourceInfrastructureError(
            f"toolchain lock is missing components.pi_source.version: {lock_path}"
        )
    return version


def preserve_pi_activation_report(
    report: PiResourceReport,
    destination: Path | str,
    *,
    post_run_report: PiResourceReport | None = None,
    post_run_path: Path | str | None = None,
) -> Path:
    """Write ``pi-resource-preflight.json`` without overwriting an existing one.

    At execution boundaries, an activation report captured before task-agent
    execution must remain authoritative even if the agent modifies harness files
    or exits non-zero. Any post-run diagnostic snapshot is written separately.
    """

    activation_path = Path(destination)
    activation_path.parent.mkdir(parents=True, exist_ok=True)
    if not activation_path.is_file():
        activation_path.write_text(
            json.dumps(report.to_json(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if post_run_report is not None and post_run_path is not None:
        post_path = Path(post_run_path)
        post_path.parent.mkdir(parents=True, exist_ok=True)
        post_path.write_text(
            json.dumps(post_run_report.to_json(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return activation_path


def preflight_pi_resources(
    workspace: Path | str,
    cfg: RunConfig,
    *,
    source_code: Path | str | None = None,
    artifact_path: Path | str | None = None,
    node_executable: str = "node",
    timeout: float = 30.0,
    repo_root: Path | str | None = None,
    script_path: Path | str | None = None,
    preserve_existing: bool = False,
) -> PiResourceReport:
    """Load a candidate workspace with the pinned official Pi resource loader.

    Exit code 2 represents candidate-caused resource diagnostics and returns a
    failed report. Missing/mismatched toolchains, timeouts, and malformed output
    are infrastructure failures and raise instead of being blamed on a proposal.
    """
    workspace = Path(workspace).resolve()
    package_value = cfg.pi_package_root.strip()
    if not package_value:
        raise PiResourceInfrastructureError("official Pi package root is not configured")
    package_root = Path(package_value).resolve()
    if not package_root.is_dir():
        raise PiResourceInfrastructureError(
            f"official Pi package root does not exist: {package_root}"
        )
    if not workspace.is_dir():
        raise PiResourceInfrastructureError(f"Pi workspace does not exist: {workspace}")
    source_dir = Path(source_code).resolve() if source_code is not None else None
    if source_dir is not None and not source_dir.is_dir():
        raise PiResourceInfrastructureError(
            f"Pi project source directory does not exist: {source_dir}"
        )
    pinned_version = _pinned_pi_version(repo_root)
    expected = cfg.pi_agent_version.strip()
    if expected != pinned_version:
        raise PiResourceInfrastructureError(
            f"Pi resource probe requires pinned version {pinned_version}, got {expected or 'blank'}"
        )
    node_executable = _manifest_node_executable(package_root, node_executable)

    script = (
        Path(script_path).resolve()
        if script_path is not None
        else resolve_resource_preflight_script(repo_root)
    )
    if not script.is_file():
        raise PiResourceInfrastructureError(
            f"Pi resource preflight script is missing: {script}"
        )
    dependency_root = package_root.parents[1] if len(package_root.parents) > 1 else package_root
    with tempfile.TemporaryDirectory(
        prefix=".pi-preflight-", dir=workspace.parent
    ) as preflight_root_name:
        preflight_root = Path(preflight_root_name).resolve()
        staged_workspace = preflight_root / "workspace"
        shutil.copytree(workspace, staged_workspace, symlinks=True)
        if source_dir is not None:
            # Mirror the task container, where workspace is uploaded to /app
            # and project source lives at /app/source_code. A bootstrap under
            # /app/.pi/extensions can therefore use the same ../../source_code
            # import during preflight and during a task trial. The source
            # tree contains the pinned node_modules and can be hundreds of MB;
            # expose it read-only through a symlink instead of cloning it once
            # per rollout preflight (falling back to copytree on unprivileged Windows).
            link_target = staged_workspace / "source_code"
            try:
                link_target.symlink_to(source_dir, target_is_directory=True)
            except OSError:
                shutil.copytree(source_dir, link_target, symlinks=True)
        # Pi auto-discovers skills up to a git root. A local sentinel keeps that
        # search inside the isolated copy instead of probing host ancestors.
        git_sentinel = staged_workspace / ".git"
        if not git_sentinel.exists():
            git_sentinel.mkdir()
        agent_dir = preflight_root / "agent"
        agent_dir.mkdir()
        command = [
            node_executable,
            "--permission",
            f"--allow-fs-read={script}",
            f"--allow-fs-read={dependency_root}",
            f"--allow-fs-read={preflight_root}",
            *([f"--allow-fs-read={source_dir}"] if source_dir is not None else []),
            f"--allow-fs-write={agent_dir}",
            str(script),
            str(package_root),
            str(staged_workspace),
            str(agent_dir),
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=_probe_environment(agent_dir),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise PiResourceInfrastructureError(
                f"Pi resource probe timed out after {timeout:g}s"
            ) from exc
        except OSError as exc:
            raise PiResourceInfrastructureError(
                f"Pi resource probe could not start: {exc}"
            ) from exc

    try:
        payload = json.loads(completed.stdout.strip())
    except json.JSONDecodeError as exc:
        # A Node that rejects the probe's own startup flags (``--permission``
        # needs >=20) writes nothing to stdout and the whole reason to stderr,
        # so a bare "invalid JSON" hides a pinned-toolchain misconfiguration
        # behind a retry that can only repeat it. Keep the leading marker
        # verbatim -- ``failure_policy`` matches it -- and append the redacted
        # exit code and stderr so the operator sees which Node ran.
        detail = _redact(completed.stderr.strip())[:600]
        raise PiResourceInfrastructureError(
            "Pi resource probe returned invalid JSON "
            f"(exit {completed.returncode}, node {node_executable}): "
            f"{detail or 'no stderr'}"
        ) from exc
    report = _report_from_payload(payload)
    stderr = _redact(completed.stderr.strip())
    if completed.returncode == 2:
        diagnostics = report.diagnostics + ((stderr,) if stderr else ())
        report = PiResourceReport(
            ok=False,
            version=report.version,
            extensions=report.extensions,
            tools=report.tools,
            skills=report.skills,
            diagnostics=diagnostics,
            harness_sha256=report.harness_sha256,
            module_sha256=report.module_sha256,
            module_files=report.module_files,
            fixed_sha256=report.fixed_sha256,
        )
    elif completed.returncode != 0:
        detail = stderr or "; ".join(report.diagnostics) or "no diagnostic"
        raise PiResourceInfrastructureError(
            f"Pi resource probe failed (exit {completed.returncode}, "
            f"version {report.version or 'unknown'}): {detail}"
        )
    elif not report.ok:
        raise PiResourceInfrastructureError(
            "Pi resource probe returned ok=false with a successful exit"
        )

    if artifact_path is not None:
        destination = Path(artifact_path)
        if preserve_existing:
            preserve_pi_activation_report(report, destination)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                json.dumps(report.to_json(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    return report
