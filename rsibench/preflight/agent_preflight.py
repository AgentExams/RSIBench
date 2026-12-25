"""Agent harness, toolchain lock, and runtime qualification preflight."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ..agents import get_agent_spec
from ..catalog import ConfigCatalog, EndpointConfig
from ..config import RunConfig
from ..harness_layout import HarnessLayout
from ..pi_source.resources import (
    PiResourceInfrastructureError,
    PiResourceReport,
    _pinned_pi_version,
    preflight_pi_resources,
    resolve_resource_preflight_script,
)
from ..providers import get_provider
from ..toolchain import (
    AGENT_COMPONENTS,
    ToolchainError,
    load_lock,
    lock_digest,
    resolve_lock_path,
    verify_offline,
)


_TASK_ID = "runtime-qualification"


@contextmanager
def _resolved_endpoint_environment(endpoint: EndpointConfig):
    """Give fixed qualification the same controller env as a suite cell."""
    values = {
        "RSIBENCH_AGENT_API_KEY": endpoint.api_key,
        "RSIBENCH_AGENT_BASE_URL": endpoint.agent_base_url,
        "RSIBENCH_AGENT_MODEL_ID": endpoint.model_id,
        "RSIBENCH_API_KEY": endpoint.api_key,
        "RSIBENCH_BASE_URL": endpoint.base_url,
        "RSIBENCH_MODEL_ID": endpoint.model_id,
        "RSIBENCH_MODEL_PROTOCOL": endpoint.protocol,
    }
    previous = {key: os.environ.get(key) for key in values}
    try:
        for key, value in values.items():
            if value:
                os.environ[key] = str(value)
            else:
                os.environ.pop(key, None)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@dataclass(frozen=True)
class AgentPreflightResult:
    model: str
    agent: str
    ok: bool
    error: str = ""
    reward: float = 0.0
    tokens: int = 0
    trial_id: str | None = None
    trajectory_path: str | None = None


@dataclass(frozen=True)
class AgentToolchainPreflightResult:
    agent: str
    ok: bool
    errors: tuple[str, ...] = ()
    lock_path: str = ""
    lock_sha256: str = ""
    harness_dir: str = ""
    resource_script: str = ""
    pi_resource_report: PiResourceReport | None = None
    verified_components: dict[str, str] = field(default_factory=dict)


def _catalog_root(root: Path) -> Path:
    return root / "configs"


def _qualification_root(root: Path) -> Path:
    return root / "rsibench" / "runtime" / "harbor" / "runtime-qualification"


def preflight_agent_harness(
    root: Path | str,
    *,
    agent: str,
    verify_offline_cache: bool = False,
    cache_root: str | Path | None = None,
    assets_dir: str | Path | None = None,
    pi_package_root: str | Path | None = None,
) -> AgentToolchainPreflightResult:
    """Validate agent config, ``rsibench/runtime/toolchain.lock.json``, and harness layout.

    When ``pi_package_root`` (or ``RSIBENCH_PI_PACKAGE_ROOT``) is supplied for
    the ``pi`` agent, also runs ``rsibench.pi_source.resources.preflight_pi_resources``.
    """
    root_path = Path(root).resolve()
    errors: list[str] = []
    lock_path = resolve_lock_path(root_path)
    lock_sha = ""
    verified_components: dict[str, str] = {}
    harness_dir = ""
    resource_script = ""
    pi_report: PiResourceReport | None = None

    try:
        catalog = ConfigCatalog.load(_catalog_root(root_path))
        agent_config = catalog.agents[agent]
    except Exception as exc:  # noqa: BLE001
        return AgentToolchainPreflightResult(
            agent=agent,
            ok=False,
            errors=(f"agent config: {exc}",),
            lock_path=str(lock_path),
        )

    try:
        get_agent_spec(agent)
    except ValueError as exc:
        errors.append(f"agent spec: {exc}")

    try:
        lock = load_lock(root_path, lock_path=lock_path)
        lock_sha = lock_digest(root_path, lock_path=lock_path)
        components = lock.get("components") or {}
        expected_components = AGENT_COMPONENTS.get(agent, ())
        missing = [name for name in expected_components if name not in components]
        if missing:
            errors.append(f"toolchain lock missing components for {agent}: {missing}")
        version_key = {
            "pi": "pi_source",
            "claude-code": "claude_code",
            "codex": "codex",
        }.get(agent)
        if version_key and version_key in components:
            locked_version = str((components[version_key] or {}).get("version") or "")
            if agent_config.version and locked_version != agent_config.version:
                errors.append(
                    f"agent {agent} version {agent_config.version!r} != "
                    f"toolchain lock {locked_version!r}"
                )
        if verify_offline_cache:
            verified_components = verify_offline(
                root_path,
                agent=agent,
                cache_root=cache_root,
                assets_dir=assets_dir,
                lock_path=lock_path,
            )
    except ToolchainError as exc:
        errors.append(f"toolchain lock: {exc}")

    harness_path = root_path / agent_config.harness
    harness_dir = str(harness_path)
    try:
        layout = HarnessLayout.from_dir(harness_path)
        if layout.agent != agent:
            errors.append(
                f"harness manifest agent {layout.agent!r} != {agent!r}"
            )
        if not layout.workspace.is_dir():
            errors.append(f"harness workspace missing: {layout.workspace}")
    except (OSError, ValueError) as exc:
        layout = None
        errors.append(f"harness layout: {exc}")

    if agent == "pi":
        script_path = resolve_resource_preflight_script(root_path)
        resource_script = str(script_path)
        if not script_path.is_file():
            errors.append(f"Pi resource preflight script missing: {script_path}")
        try:
            pinned = _pinned_pi_version(root_path)
            if agent_config.version and pinned != agent_config.version:
                errors.append(
                    f"Pi config version {agent_config.version!r} != pinned {pinned!r}"
                )
        except PiResourceInfrastructureError as exc:
            errors.append(str(exc))

        pkg_root = (
            str(pi_package_root)
            if pi_package_root is not None
            else os.environ.get("RSIBENCH_PI_PACKAGE_ROOT", "").strip()
        )
        if pkg_root and layout is not None and layout.workspace.is_dir():
            cfg = RunConfig(
                harness_name=agent,
                pi_agent_version=agent_config.version or "0.82.1",
                pi_package_root=pkg_root,
            )
            try:
                pi_report = preflight_pi_resources(
                    layout.workspace,
                    cfg,
                    source_code=(
                        layout.source_code if layout.source_code.is_dir() else None
                    ),
                    repo_root=root_path,
                    script_path=script_path,
                )
                if not pi_report.ok:
                    errors.append(
                        "Pi resource preflight diagnostics: "
                        + "; ".join(pi_report.diagnostics)
                    )
            except PiResourceInfrastructureError as exc:
                errors.append(str(exc))

    return AgentToolchainPreflightResult(
        agent=agent,
        ok=not errors,
        errors=tuple(errors),
        lock_path=str(lock_path),
        lock_sha256=lock_sha,
        harness_dir=harness_dir,
        resource_script=resource_script,
        pi_resource_report=pi_report,
        verified_components=verified_components,
    )


preflight_agent_toolchain = preflight_agent_harness


def preflight_agent_runtime(
    root: Path, *, model: str, agent: str, backend: str = "e2b"
) -> AgentPreflightResult:
    """Run one trivial real-agent task outside every benchmark split."""
    root = Path(root).resolve()
    toolchain_check = preflight_agent_harness(root, agent=agent)
    if not toolchain_check.ok:
        return AgentPreflightResult(
            model,
            agent,
            False,
            "; ".join(toolchain_check.errors),
        )

    from ..integrations.harbor_task_agent import run_harbor_task_agent

    try:
        catalog = ConfigCatalog.load(_catalog_root(root))
        tasks = get_provider("harbor-local").tasks(
            root=_qualification_root(root)
        )
        task = next(item for item in tasks if item.task_id == _TASK_ID)
        model_config = catalog.models[model]
        agent_config = catalog.agents[agent]
        backend_config = catalog.backends[backend]
    except Exception as exc:
        return AgentPreflightResult(model, agent, False, f"qualification config: {exc}")

    endpoint = model_config.resolve_endpoint()
    output = root / "output" / "agent-qualification" / model / agent
    output.mkdir(parents=True, exist_ok=True)
    cfg = RunConfig.from_cell(
        catalog.benches["terminal"],
        model_config,
        agent_config,
        backend_config,
        base_url=endpoint.base_url,
        model_id=endpoint.model_id,
        model_protocol=endpoint.protocol,
        task_agent_backend="harbor",
        harbor_trials_dir=str(output / "trials"),
        infra_retries=0,
    )
    harness = root / agent_config.harness
    try:
        with _resolved_endpoint_environment(endpoint):
            result = run_harbor_task_agent(harness, task, cfg, capture=True)
    except Exception as exc:
        result_error = f"{type(exc).__name__}: {exc}"
        qualified = AgentPreflightResult(model, agent, False, result_error)
        report = {
            **asdict(qualified),
            "backend": backend,
            "infra_retries": 0,
            "qualified_at": datetime.now(timezone.utc).isoformat(),
        }
        (output / "latest.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        return qualified
    artifacts = result.artifacts
    trajectory = artifacts.trajectory_path if artifacts else None
    trial_id = artifacts.trial_id if artifacts else None
    errors = [value for value in (result.error, result.agent_error) if value]
    if result.reward != 1.0:
        errors.append(f"qualification reward is {result.reward!r}, expected 1.0")
    tokens = int(result.tokens or 0)
    if tokens <= 0:
        errors.append("qualification reported no model tokens")
    if not trajectory:
        errors.append("qualification trajectory is missing")
    qualified = AgentPreflightResult(
        model=model,
        agent=agent,
        ok=not errors,
        error="; ".join(errors),
        reward=float(result.reward),
        tokens=tokens,
        trial_id=trial_id,
        trajectory_path=trajectory,
    )
    report = {
        **asdict(qualified),
        "backend": backend,
        "infra_retries": 0,
        "qualified_at": datetime.now(timezone.utc).isoformat(),
    }
    (output / "latest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return qualified
