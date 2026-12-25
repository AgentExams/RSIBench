"""Native-Harbor task-agent execution.

This is the canonical task-agent path: the evolvable harness (A_t) runs through
a real coding-agent CLI **inside a native Harbor trial**.
Harbor owns the docker/E2B environment, CLI install, timeout, logs, ATIF,
verifier, and reward; RSIBench contributes only:

  * thin wrappers around Harbor's installed Claude Code, Codex, and Pi agents
    that inject the current harness workspace in ``setup()``; and
  * ``run_harbor_task_agent(harness_dir, task, cfg)`` -- builds the ``TrialConfig``
    (local task path, Docker/E2B env, this custom agent, credentials + system prompt),
    runs the trial, and normalizes the result into ``ProviderResult``.

Credentials never live in the harness files: they are passed through
``AgentConfig.env`` (merged over every in-container exec by Harbor's installed-
agent base).
"""

from __future__ import annotations

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows controller import safety
    fcntl = None  # type: ignore[assignment]
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..agents.base import capture_git_patch_command, record_git_head_command
from ..agents.factory import get_agent_spec
from ..config import RunConfig
from ..failure_policy import FailureDisposition, classify_failure
from ..harness_layout import HarnessLayout
from ..pi_source.evidence import pi_provider_error_summary
from ..pi_source.resources import (
    PiResourceInfrastructureError,
    PiResourceReport,
    preflight_pi_resources,
    preserve_pi_activation_report,
    resolve_pi_node_executable,
)
from ..pi_source.shared import rematerialize_pi_append_system
from ..providers.base import TaskRecord
from ..shared_modules import SharedModuleReport, inspect_shared_modules
from ..task_result import ProviderResult
from ..tasks import Task
from . import harbor_backend as _hb
from .codex_transport import (
    codex_http_provider_flags,
    codex_uses_local_account,
    prepare_codex_http_transport,
    resolve_codex_auth_json,
)
from .harbor_remote_docker import remote_docker_enabled


_PI_PREFLIGHT_CACHE: dict[tuple[str, str, str, str, str], PiResourceReport] = {}
_PI_PREFLIGHT_LOCK = threading.Lock()
_TASK_PACKAGE_LOCK = threading.Lock()
_CLAUDE_BASE_URL_LOCK = threading.Lock()
_CLAUDE_BASE_URL_ACTIVE = 0
_CLAUDE_BASE_URL_VALUE: str | None = None
_CLAUDE_BASE_URL_ORIGINAL: str | None = None
_CLAUDE_BASE_URL_ORIGINALLY_SET = False
_RUNTIME_ROOT = Path(__file__).resolve().parents[1] / "runtime"
_BUILTIN_BRIDGE_OVERLAY = _RUNTIME_ROOT / "harbor-egress-builtin-bridge.yaml"
_SEPARATE_VERIFIER_NO_NETWORK_OVERLAY = (
    _RUNTIME_ROOT / "harbor-separate-verifier-no-network.yaml"
)
_PI_RESOURCE_PREFLIGHT_SCRIPT = _RUNTIME_ROOT / "pi" / "resource_preflight.mjs"
_PI_REMOTE_RESOURCE_PREFLIGHT_SCRIPT = "/tmp/rsibench-pi-resource-preflight.mjs"
_PI_RESOURCE_ACTIVATION_REPORT = "pi-resource-preflight.json"
_PI_RESOURCE_POST_RUN_REPORT = "pi-resource-postrun.json"
_PI_E2B_PACKAGE_ROOT = "/opt/rsibench-pi/node_modules/@earendil-works/pi-coding-agent"
_PI_E2B_NODE_EXECUTABLE = "/opt/rsibench-node/bin/node"
_PI_SOURCE_REMOTE_BUNDLE = "/opt/rsibench-pi-source-packages"
_PI_SOURCE_NODE_ARCHIVE = "node-v22.19.0-linux-x64.tar.xz"
_PI_SOURCE_NODE_BUNDLE_ARCHIVE = "node-v22.19.0-linux-x64.tar.gz"
_PI_SOURCE_NODE_SHA256 = (
    "c0649af18e6a24f6fe5535a3e86b341dd49a8e71117c8b68bde973ef834f16f2"
)
_CLAUDE_STREAM_GUARD = _RUNTIME_ROOT / "claude" / "stream_guard.sh"
_CLAUDE_REMOTE_STREAM_GUARD = "/tmp/rsibench-claude-stream-guard.sh"
_CLAUDE_SESSION_RETRY_ENV = "RSIBENCH_CLAUDE_SESSION_RETRIES"
_CLAUDE_SESSION_RETRY_DEFAULT = 3


class PiProviderResponseError(RuntimeError):
    """Pi completed its JSON stream with an explicit provider error."""


_pi_provider_error_summary = pi_provider_error_summary


def _claude_session_retry_limit(env: dict[str, str]) -> int:
    """Return the bounded number of in-session Claude transport retries."""

    raw = str(env.get(_CLAUDE_SESSION_RETRY_ENV, "")).strip()
    if not raw:
        return _CLAUDE_SESSION_RETRY_DEFAULT
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{_CLAUDE_SESSION_RETRY_ENV} must be an integer, got {raw!r}"
        ) from exc
    if not 0 <= value <= 10:
        raise ValueError(
            f"{_CLAUDE_SESSION_RETRY_ENV} must be between 0 and 10, got {value}"
        )
    return value


def _inspect_runtime_shared_modules(harness_dir: Path) -> SharedModuleReport:
    """Fingerprint the exact native Shared-6 resources uploaded to a sandbox."""

    return inspect_shared_modules(harness_dir)


def _is_retryable_claude_session_error(error: BaseException | str) -> bool:
    """Retry only bounded, classified Claude transport failures."""

    detail = (
        str(error)
        if isinstance(error, str)
        else f"{type(error).__name__}: {error}"
    )
    terminal = detail[-12_000:]
    disposition = classify_failure(terminal)
    if disposition not in {
        FailureDisposition.INFRA_RETRYABLE,
        FailureDisposition.PROVIDER_API_429,
        FailureDisposition.PROVIDER_TPM_LIMIT,
        FailureDisposition.PROVIDER_STREAM_ERROR,
    }:
        return False
    lowered = " ".join(terminal.lower().split())
    explicit_transport_markers = (
        "econnreset",
        "unable to connect to api",
        "api connection error",
        "api response stalled",
        "networkconnectionerror",
        "connection reset",
        "connection closed",
        "request timed out",
        "request timeout",
        "response stalled",
        "temporarily overloaded",
        "temporarily unavailable",
        "too many requests",
        "stream disconnected before completion",
    )
    if any(marker in lowered for marker in explicit_transport_markers):
        return True
    return bool(
        re.search(
            r"(?:api\s+error|http(?:\s+error)?|status(?:\s+code)?)"
            r"\s*[:=]?\s*(?:408|429|5[0-9]{2})\b",
            terminal,
            re.IGNORECASE,
        ) or re.search(r"api(?:ratelimit|_rate_limit)error|too many requests", lowered)
    )


def _populate_pi_context_from_jsonl(output_file: Path, context: Any) -> None:
    """Recover Pi usage from a possibly truncated UTF-8 JSONL stream."""
    if not output_file.exists():
        return

    total_input_tokens = 0
    total_output_tokens = 0
    total_cache_read_tokens = 0
    total_cost = 0.0
    terminal_provider_error: str | None = None

    for line in output_file.read_text(
        encoding="utf-8", errors="replace"
    ).splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
            if event.get("type") != "message_end":
                continue
            message = event.get("message") or {}
            if message.get("role") != "assistant":
                continue
            terminal_provider_error = _pi_provider_error_summary(message)
            usage = message.get("usage") or {}
            total_input_tokens += usage.get("input", 0)
            total_output_tokens += usage.get("output", 0)
            total_cache_read_tokens += usage.get("cacheRead", 0)
            cost = usage.get("cost") or {}
            total_cost += cost.get("total", 0.0)
        except (json.JSONDecodeError, AttributeError, TypeError):
            continue

    context.n_input_tokens = total_input_tokens + total_cache_read_tokens
    context.n_output_tokens = total_output_tokens
    context.n_cache_tokens = total_cache_read_tokens
    context.cost_usd = total_cost if total_cost > 0 else None
    if terminal_provider_error is not None:
        raise PiProviderResponseError(terminal_provider_error)


def _pi_e2b_runtime_env() -> dict[str, str]:
    return {
        "RSIBENCH_PI_PACKAGE_ROOT": _PI_E2B_PACKAGE_ROOT,
        "RSIBENCH_PI_NODE_EXECUTABLE": _PI_E2B_NODE_EXECUTABLE,
        "PI_OFFLINE": "1",
    }


@contextmanager
def _harbor_claude_base_url(env: dict[str, str], enabled: bool):
    """Bridge a Harbor 0.20 Claude-Code env propagation defect safely."""
    global _CLAUDE_BASE_URL_ACTIVE
    global _CLAUDE_BASE_URL_VALUE
    global _CLAUDE_BASE_URL_ORIGINAL
    global _CLAUDE_BASE_URL_ORIGINALLY_SET

    desired = env.get("ANTHROPIC_BASE_URL", "").strip() if enabled else ""
    if not desired:
        yield
        return
    with _CLAUDE_BASE_URL_LOCK:
        if _CLAUDE_BASE_URL_ACTIVE and _CLAUDE_BASE_URL_VALUE != desired:
            raise RuntimeError(
                "concurrent Harbor Claude trials use different ANTHROPIC_BASE_URL values"
            )
        if _CLAUDE_BASE_URL_ACTIVE == 0:
            _CLAUDE_BASE_URL_ORIGINALLY_SET = "ANTHROPIC_BASE_URL" in os.environ
            _CLAUDE_BASE_URL_ORIGINAL = os.environ.get("ANTHROPIC_BASE_URL")
            os.environ["ANTHROPIC_BASE_URL"] = desired
            _CLAUDE_BASE_URL_VALUE = desired
        _CLAUDE_BASE_URL_ACTIVE += 1
    try:
        yield
    finally:
        with _CLAUDE_BASE_URL_LOCK:
            _CLAUDE_BASE_URL_ACTIVE -= 1
            if _CLAUDE_BASE_URL_ACTIVE == 0:
                if _CLAUDE_BASE_URL_ORIGINALLY_SET:
                    assert _CLAUDE_BASE_URL_ORIGINAL is not None
                    os.environ["ANTHROPIC_BASE_URL"] = _CLAUDE_BASE_URL_ORIGINAL
                else:
                    os.environ.pop("ANTHROPIC_BASE_URL", None)
                _CLAUDE_BASE_URL_VALUE = None
                _CLAUDE_BASE_URL_ORIGINAL = None
                _CLAUDE_BASE_URL_ORIGINALLY_SET = False


def _task_workdir(environment: Any) -> str:
    """Return the task's declared project root, falling back to Harbor's norm."""
    config = getattr(environment, "task_env_config", None)
    value = getattr(config, "workdir", None) or getattr(environment, "_workdir", None)
    root = str(value or "/app").strip()
    if not root.startswith("/") or root == "/":
        raise ValueError(f"unsafe task workdir for harness injection: {root!r}")
    return root.rstrip("/")


def _capture_task_diff_command(task_root: str) -> str:
    """Read tracked task edits without mutating the repository or Git index."""
    quoted_root = shlex.quote(task_root)
    return (
        f"cd {quoted_root} 2>/dev/null && "
        "git diff --binary > /logs/agent/rsibench-diff.patch 2>/dev/null || true"
    )


def _capture_model_patch_command(task_root: str) -> str:
    """Capture tracked edits, untracked new files, and deletions via a temp index."""
    return capture_git_patch_command(
        task_root,
        output_path="/logs/artifacts/model.patch",
        start_head_file="/tmp/rsibench-task-start-head",
        binary=True,
    )


def _record_task_start_head_command(task_root: str) -> str:
    """Record the repository's starting HEAD commit for complete patch capture."""
    return record_git_head_command(
        task_root,
        output_path="/tmp/rsibench-task-start-head",
    )


def _harbor_task_requires_model_patch(harbor_dir: Path | str) -> bool:
    """Return whether the task declares the SWE model.patch artifact contract."""
    task_toml = Path(harbor_dir) / "task.toml"
    try:
        return "/logs/artifacts/model.patch" in task_toml.read_text(encoding="utf-8")
    except OSError:
        return False


def _claude_config_dir() -> str:
    """Container path Harbor's ClaudeCode uses for $CLAUDE_CONFIG_DIR."""

    from harbor.models.trial.paths import EnvironmentPaths

    return (EnvironmentPaths.agent_dir / "sessions").as_posix()


def _make_rsibench_claude_code_cls() -> type:
    """Build ``RSIBenchClaudeCode`` lazily so the module imports without Harbor."""
    from harbor.agents.installed.base import with_prompt_template
    from harbor.agents.installed.claude_code import ClaudeCode
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext
    from harbor.models.trial.paths import EnvironmentPaths

    class RSIBenchClaudeCode(ClaudeCode):
        """Claude Code + injected RSIBench harness snapshot (the evolvable A_t)."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            harness = kwargs.pop("rsibench_harness_dir", None)
            self._rsibench_harness_dir = Path(harness) if harness else None
            self._rsibench_capture = bool(kwargs.pop("rsibench_capture", False))
            self._rsibench_capture_model_patch = bool(
                kwargs.pop("rsibench_capture_model_patch", False)
            ) or os.environ.get("RSIBENCH_CAPTURE_MODEL_PATCH", "").strip() == "1"
            self._rsibench_e2b_runtime_baked = bool(
                kwargs.pop("rsibench_e2b_runtime_baked", False)
            )
            offline = kwargs.pop("rsibench_claude_offline_dir", None)
            self._rsibench_claude_offline_dir = Path(offline) if offline else None
            self._rsibench_claude_require_offline = bool(
                kwargs.pop("rsibench_claude_require_offline", False)
            )
            self._rsibench_claude_version = str(kwargs.get("version") or "").strip()
            super().__init__(*args, **kwargs)

        async def install(self, environment: BaseEnvironment) -> None:
            if self._rsibench_e2b_runtime_baked:
                result = await environment.exec(
                    command="/usr/local/bin/claude --version"
                )
                if result.return_code != 0 or self._rsibench_claude_version not in (
                    result.stdout or ""
                ):
                    raise RuntimeError(
                        "pinned Claude Code is missing from the E2B template"
                    )
                return
            if await self._installed_claude_satisfies_version(environment):
                return
            offline_dir = self._rsibench_claude_offline_dir
            version = self._rsibench_claude_version
            if offline_dir is not None and version:
                source = offline_dir / f"claude-{version}-linux-x64"
                if source.is_file():
                    source = source.resolve(strict=True)
                    uploaded = f"/tmp/rsibench-claude-{version}"
                    await environment.upload_file(source, uploaded)
                    await self.exec_as_agent(
                        environment,
                        command=(
                            'mkdir -p "$HOME/.local/bin" && '
                            f"cp {shlex.quote(uploaded)} \"$HOME/.local/bin/claude\" && "
                            'chmod 0755 "$HOME/.local/bin/claude" && '
                            'export PATH="$HOME/.local/bin:$PATH" && claude --version'
                        ),
                    )
                    return
                if self._rsibench_claude_require_offline:
                    raise RuntimeError(f"pinned Claude Code binary is missing: {source}")
            try:
                await super().install(environment)
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"
                if "apt-get" not in error_text or "404" not in error_text:
                    raise
                refresh = await environment.exec(
                    command=(
                        "rm -rf /var/lib/apt/lists/* && apt-get clean && "
                        "apt-get update"
                    ),
                    user="root",
                )
                if refresh.return_code != 0:
                    raise
                await super().install(environment)

        async def setup(self, environment: BaseEnvironment) -> None:
            await super().setup(environment)
            await environment.upload_file(
                _CLAUDE_STREAM_GUARD, _CLAUDE_REMOTE_STREAM_GUARD
            )
            await environment.exec(
                command=f"chmod 0755 {_CLAUDE_REMOTE_STREAM_GUARD}", user="root"
            )
            await self._inject_harness(environment)

        async def _inject_harness(self, environment: BaseEnvironment) -> None:
            hd = self._rsibench_harness_dir
            if hd is None or not hd.is_dir():
                return
            workspace = hd / "workspace"
            if not workspace.is_dir():
                workspace = hd
            task_root = _task_workdir(environment)
            await environment.exec(
                command=f"mkdir -p {shlex.quote(task_root)}",
                user="root",
            )
            await environment.upload_dir(workspace, task_root)
            await environment.exec(
                command=(
                    f"find {shlex.quote(task_root)}/.claude/hooks -type f "
                    "-name '*.sh' -exec chmod 0755 {} + 2>/dev/null || true"
                ),
                user="root",
            )

        @with_prompt_template
        async def run(
            self, instruction: str, environment: BaseEnvironment, context: AgentContext
        ) -> None:
            task_root = _task_workdir(environment)
            if self._rsibench_capture_model_patch:
                await environment.exec(
                    command=_record_task_start_head_command(task_root), user="root"
                )
            try:
                env = self.extra_env
                base_url = str(env.get("ANTHROPIC_BASE_URL", "")).strip()
                auth_token = str(env.get("ANTHROPIC_AUTH_TOKEN", "")).strip()
                api_key = str(env.get("ANTHROPIC_API_KEY", "")).strip()
                if not auth_token and not api_key:
                    raise RuntimeError("Claude Code has no configured API credential")
                if not base_url:
                    raise RuntimeError("Claude Code has no configured ANTHROPIC_BASE_URL")
                if self.model_name:
                    env.setdefault("ANTHROPIC_MODEL", self.model_name)
                model = str(env.get("ANTHROPIC_MODEL", "")).strip()
                if model:
                    for key in (
                        "ANTHROPIC_DEFAULT_SONNET_MODEL",
                        "ANTHROPIC_DEFAULT_OPUS_MODEL",
                        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                        "CLAUDE_CODE_SUBAGENT_MODEL",
                    ):
                        env[key] = model
                env.update(
                    {
                        "FORCE_AUTO_BACKGROUND_TASKS": "1",
                        "ENABLE_BACKGROUND_TASKS": "1",
                        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                        "IS_SANDBOX": "1",
                        "CLAUDE_CONFIG_DIR": (
                            EnvironmentPaths.agent_dir / "sessions"
                        ).as_posix(),
                    }
                )
                env.update(self._resolved_env_vars)

                parsed_base = urlsplit(base_url)
                self.logs_dir.mkdir(parents=True, exist_ok=True)
                (self.logs_dir / "rsibench-routing.json").write_text(
                    json.dumps(
                        {
                            "base_url_configured": bool(parsed_base.hostname),
                            "base_url_scheme": parsed_base.scheme or None,
                            "base_url_host": parsed_base.hostname,
                            "base_url_port": parsed_base.port,
                            "base_url_path": parsed_base.path or "",
                            "auth_token_configured": bool(auth_token or api_key),
                            "auth_mode": "bearer" if auth_token else "x-api-key",
                            "model": model or None,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )

                setup_command = (
                    "mkdir -p $CLAUDE_CONFIG_DIR/debug "
                    "$CLAUDE_CONFIG_DIR/projects/-app "
                    "$CLAUDE_CONFIG_DIR/shell-snapshots "
                    "$CLAUDE_CONFIG_DIR/statsig $CLAUDE_CONFIG_DIR/todos "
                    "$CLAUDE_CONFIG_DIR/skills && "
                    "if [ -d ~/.claude/skills ]; then "
                    "cp -r ~/.claude/skills/. $CLAUDE_CONFIG_DIR/skills/ "
                    "2>/dev/null || true; fi"
                )
                for command in (
                    self._build_register_skills_command(),
                    self._build_register_memory_command(),
                    self._build_register_mcp_servers_command(),
                ):
                    if command:
                        setup_command += f" && {command}"
                await self.exec_as_agent(environment, command=setup_command, env=env)

                cli_flags = self.build_cli_flags()
                extra_flags = (cli_flags + " ") if cli_flags else ""
                session_retries = _claude_session_retry_limit(env)
                session_id = str(uuid.uuid4())
                retry_log = self.logs_dir / "rsibench-session-retries.jsonl"
                for attempt in range(session_retries + 1):
                    prompt = instruction
                    if attempt:
                        prompt = (
                            "The previous model request ended because of a transient "
                            "API transport failure. Continue the same task from the "
                            "current workspace and session state. Inspect existing "
                            "work before making further changes, finish the "
                            "implementation, and verify it."
                        )
                    instruction_shell_var = (
                        f"harbor_claude_code_instruction_{uuid.uuid4().hex}"
                    )
                    instruction_env_var = instruction_shell_var.upper()
                    run_env = {**env, instruction_env_var: prompt}
                    if self._resume:
                        session_flag = "--continue "
                        resumed_session = True
                    elif attempt == 0:
                        session_flag = f"--session-id {session_id} "
                        resumed_session = False
                    else:
                        session_probe = await environment.exec(
                            command=(
                                'find "$CLAUDE_CONFIG_DIR/projects" -type f '
                                f"-name {shlex.quote(session_id + '.jsonl')} "
                                "-print -quit"
                            ),
                            env=env,
                        )
                        resumed_session = bool(
                            session_probe.return_code == 0
                            and str(session_probe.stdout or "").strip()
                        )
                        session_flag = (
                            f"--resume {session_id} "
                            if resumed_session
                            else f"--session-id {session_id} "
                        )
                    attempt_log = (
                        f"/logs/agent/claude-code.attempt-{attempt:02d}.txt"
                    )
                    try:
                        await self.exec_as_agent(
                            environment,
                            command=(
                                'export PATH="$HOME/.local/bin:$PATH"; '
                                f'{instruction_shell_var}="${instruction_env_var}"; '
                                f"unset {instruction_env_var}; "
                                f'printf "%s" "${instruction_shell_var}" | '
                                f"{_CLAUDE_REMOTE_STREAM_GUARD} {attempt_log} "
                                "claude --verbose --output-format=stream-json "
                                f"{extra_flags}{session_flag}--print"
                            ),
                            env=run_env,
                        )
                        await environment.exec(
                            command=(
                                f"cp {attempt_log} /logs/agent/claude-code.txt"
                            ),
                            user="root",
                        )
                        break
                    except Exception as exc:
                        await environment.exec(
                            command=(
                                f"if [ -f {attempt_log} ]; then "
                                f"cp {attempt_log} /logs/agent/claude-code.txt; fi"
                            ),
                            user="root",
                        )
                        if (
                            attempt >= session_retries
                            or not _is_retryable_claude_session_error(exc)
                        ):
                            raise
                        with retry_log.open("a", encoding="utf-8") as stream:
                            stream.write(
                                json.dumps(
                                    {
                                        "attempt": attempt + 1,
                                        "max_retries": session_retries,
                                        "category": "infra_retryable",
                                        "session_id": session_id,
                                        "failed_attempt_used_resume": resumed_session,
                                        "retry_action": "resume_same_session",
                                        "error_type": type(exc).__name__,
                                        "error": (
                                            f"{type(exc).__name__}: {exc}"
                                        )[-4_000:],
                                        "timestamp_unix": time.time(),
                                    }
                                )
                                + "\n"
                            )
                        await environment.exec(
                            command=f"sleep {min(30, 2 ** attempt * 5)}",
                            user="root",
                        )
            finally:
                if self._rsibench_capture:
                    await environment.exec(
                        command=_capture_task_diff_command(task_root),
                        user="root",
                    )
                if self._rsibench_capture_model_patch:
                    await environment.exec(
                        command=_capture_model_patch_command(task_root),
                        user="root",
                    )
    return RSIBenchClaudeCode


def _make_rsibench_codex_cls() -> type:
    """Build Harbor's native Codex adapter with the same harness contract."""
    from harbor.agents.installed.codex import Codex
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext

    class RSIBenchCodex(Codex):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            harness = kwargs.pop("rsibench_harness_dir", None)
            self._rsibench_harness_dir = Path(harness) if harness else None
            self._rsibench_capture = bool(kwargs.pop("rsibench_capture", False))
            self._rsibench_capture_model_patch = bool(
                kwargs.pop("rsibench_capture_model_patch", False)
            ) or os.environ.get("RSIBENCH_CAPTURE_MODEL_PATCH", "").strip() == "1"
            executable = kwargs.pop("rsibench_codex_executable", None)
            self._rsibench_codex_executable = Path(executable) if executable else None
            code_mode_host = kwargs.pop(
                "rsibench_codex_code_mode_host_executable", None
            )
            self._rsibench_codex_code_mode_host_executable = (
                Path(code_mode_host) if code_mode_host else None
            )
            node = kwargs.pop("rsibench_node_executable", None)
            self._rsibench_node_executable = Path(node) if node else None
            super().__init__(*args, **kwargs)

        async def install(self, environment: BaseEnvironment) -> None:
            if codex_uses_local_account():
                ca_result = await environment.exec(
                    command=(
                        "if [ -s /etc/ssl/certs/ca-certificates.crt ]; then exit 0; "
                        "elif command -v apt-get >/dev/null 2>&1; then "
                        "apt-get update && apt-get install -y --no-install-recommends "
                        "ca-certificates && rm -rf /var/lib/apt/lists/*; "
                        "elif command -v apk >/dev/null 2>&1; then "
                        "apk add --no-cache ca-certificates; "
                        "elif command -v yum >/dev/null 2>&1; then "
                        "yum install -y ca-certificates; else exit 66; fi; "
                        "test -s /etc/ssl/certs/ca-certificates.crt"
                    ),
                    user="root",
                )
                if ca_result.return_code != 0:
                    raise RuntimeError(
                        "could not provision a system CA bundle for the Codex transport"
                    )
            source = self._rsibench_codex_executable
            if source is None or not source.is_file():
                raise RuntimeError(
                    "pinned Codex executable is missing; prepare rsibench/runtime/toolchain.lock.json"
                )
            code_mode_host = self._rsibench_codex_code_mode_host_executable
            if code_mode_host is None or not code_mode_host.is_file():
                raise RuntimeError(
                    "pinned Codex code-mode host is missing; prepare "
                    "rsibench/runtime/toolchain.lock.json"
                )
            node = self._rsibench_node_executable
            if node is None or not node.is_file():
                raise RuntimeError(
                    "pinned Node executable is missing; prepare rsibench/runtime/toolchain.lock.json"
                )
            remote = "/tmp/rsibench-codex"
            await environment.upload_file(source, remote)
            await environment.upload_file(
                code_mode_host, "/tmp/rsibench-codex-code-mode-host"
            )
            await environment.upload_file(node, "/tmp/rsibench-codex-node")
            await environment.exec(
                command="chmod 0755 /tmp/rsibench-codex-node", user="root"
            )
            result = await environment.exec(
                command=(
                    f"cp {remote} /usr/local/bin/codex && "
                    "cp /tmp/rsibench-codex-code-mode-host "
                    "/usr/local/bin/codex-code-mode-host && "
                    "chmod 0755 /usr/local/bin/codex && "
                    "chmod 0755 /usr/local/bin/codex-code-mode-host && "
                    "/usr/local/bin/codex-code-mode-host --help >/dev/null && "
                    "/usr/local/bin/codex --version"
                ),
                user="root",
            )
            if result.return_code != 0 or "0.147.0" not in (result.stdout or ""):
                raise RuntimeError("uploaded Codex executable failed version verification")

        def build_cli_flags(self) -> str:
            """Use an explicit HTTP-only provider for non-WebSocket gateways."""
            flags = super().build_cli_flags().strip()
            if codex_uses_local_account():
                return f"{flags} --dangerously-bypass-hook-trust".strip()
            return (
                f"{flags} {codex_http_provider_flags()} "
                "--dangerously-bypass-hook-trust"
            ).strip()

        async def setup(self, environment: BaseEnvironment) -> None:
            await super().setup(environment)
            if not codex_uses_local_account():
                await prepare_codex_http_transport(self, environment)
            hd = self._rsibench_harness_dir
            if hd is None or not hd.is_dir():
                return
            workspace = hd / "workspace"
            if not workspace.is_dir():
                workspace = hd
            task_root = _task_workdir(environment)
            await environment.exec(
                command=f"mkdir -p {shlex.quote(task_root)} /logs/agent", user="root"
            )
            await environment.upload_dir(workspace, task_root)
            await environment.exec(
                command=(
                    f"find {shlex.quote(task_root)}/.codex/hooks -type f "
                    "-name '*.sh' -exec chmod 0755 {} + 2>/dev/null || true"
                ),
                user="root",
            )

        async def run(
            self, instruction: str, environment: BaseEnvironment, context: AgentContext
        ) -> None:
            task_root = _task_workdir(environment)
            if self._rsibench_capture_model_patch:
                await environment.exec(
                    command=_record_task_start_head_command(task_root), user="root"
                )
            try:
                await super().run(instruction, environment, context)
            finally:
                if self._rsibench_capture:
                    await environment.exec(
                        command=_capture_task_diff_command(task_root),
                        user="root",
                    )
                if self._rsibench_capture_model_patch:
                    await environment.exec(
                        command=_capture_model_patch_command(task_root),
                        user="root",
                    )

    return RSIBenchCodex


try:  # pragma: no cover - depends on host having Harbor
    RSIBenchClaudeCode = _make_rsibench_claude_code_cls()
except ImportError:
    RSIBenchClaudeCode = None  # type: ignore[assignment]

try:  # pragma: no cover - depends on host having Harbor
    RSIBenchCodex = _make_rsibench_codex_cls()
except ImportError:
    RSIBenchCodex = None  # type: ignore[assignment]


_IMPORT_PATH = "rsibench.integrations.harbor_task_agent:RSIBenchClaudeCode"
_CODEX_IMPORT_PATH = "rsibench.integrations.harbor_task_agent:RSIBenchCodex"
_PI_IMPORT_PATH = "rsibench.integrations.harbor_task_agent:RSIBenchPi"


@dataclass(frozen=True)
class HarborAdapter:
    agent: str
    import_path: str
    env: dict[str, str]
    model_name: str | None = None
    pi_base_url: str | None = None
    pi_models_config: dict[str, Any] | None = None


def _normalize_openai_base_url(value: str) -> str:
    base = value.strip().rstrip("/")
    if not base:
        raise ValueError("Pi requires a task-agent base URL")
    while base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    return base + "/v1"


def _pi_api_protocol() -> str:
    protocol = os.environ.get(
        "RSIBENCH_PI_API_PROTOCOL", "openai-completions"
    ).strip()
    if protocol not in {"openai-completions", "anthropic-messages"}:
        raise ValueError(
            "RSIBENCH_PI_API_PROTOCOL must be openai-completions or "
            f"anthropic-messages, got {protocol!r}"
        )
    return protocol


def _pi_forces_adaptive_thinking(_model_id: str = "") -> bool:
    """Decide whether Pi should force ``thinking.type=adaptive`` via explicit env."""

    return os.environ.get("RSIBENCH_PI_FORCE_ADAPTIVE_THINKING", "").strip() == "1"


def _normalize_pi_base_url(value: str, protocol: str) -> str:
    if protocol == "openai-completions":
        return _normalize_openai_base_url(value)
    base = value.strip().rstrip("/")
    if not base:
        raise ValueError("Pi requires a task-agent base URL")
    while base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    return base


def _pi_models_config(
    base_url: str,
    model_id: str,
    max_output_tokens: int,
    cost: dict[str, float] | None = None,
) -> dict[str, Any]:
    model_id = model_id.strip()
    if not model_id:
        raise ValueError("Pi requires a task-agent model id")
    protocol = _pi_api_protocol()
    provider: dict[str, Any] = {
        "baseUrl": _normalize_pi_base_url(base_url, protocol),
        "api": protocol,
        "apiKey": "$RSIBENCH_PI_API_KEY",
        "authHeader": protocol == "openai-completions",
        "compat": {
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": False,
        },
        "models": [
            {
                "id": model_id,
                "name": model_id,
                "reasoning": protocol == "anthropic-messages",
                "input": ["text"],
                "cost": {
                    key: float((cost or {}).get(key, 0.0))
                    for key in ("input", "output", "cacheRead", "cacheWrite")
                },
                "contextWindow": 200000,
                "maxTokens": max_output_tokens,
            }
        ],
    }
    if protocol == "anthropic-messages" and os.environ.get(
        "RSIBENCH_PI_AUTH_BEARER", ""
    ).strip() == "1":
        provider["headers"] = {
            "Authorization": "Bearer $RSIBENCH_PI_API_KEY"
        }
    if protocol == "anthropic-messages" and _pi_forces_adaptive_thinking(model_id):
        model_compat = provider["models"][0].setdefault("compat", {})
        model_compat["forceAdaptiveThinking"] = True
    if os.environ.get("RSIBENCH_PI_REQUIRE_X_API_KEY", "").strip() == "1":
        provider.setdefault("headers", {})["X-API-Key"] = "$RSIBENCH_PI_API_KEY"
    return {"providers": {"rsibench": provider}}


def _pi_provider_values(cfg: RunConfig) -> tuple[str, str, str]:
    key = (
        os.environ.get("RSIBENCH_AGENT_API_KEY")
        or os.environ.get("RSIBENCH_API_KEY")
        or os.environ.get("API_KEY")
        or ""
    ).strip()
    if not key:
        raise ValueError("Pi requires a task-agent API key")
    base_url = (
        os.environ.get("RSIBENCH_PI_BASE_URL")
        or os.environ.get("RSIBENCH_AGENT_BASE_URL")
        or os.environ.get("RSIBENCH_BASE_URL")
        or os.environ.get("BASE_URL")
        or cfg.base_url
        or ""
    )
    model_id = (
        os.environ.get("RSIBENCH_AGENT_MODEL_ID")
        or os.environ.get("RSIBENCH_MODEL_ID")
        or os.environ.get("MODEL_NAME")
        or cfg.model_id
        or ""
    )
    protocol = _pi_api_protocol()
    return key, _normalize_pi_base_url(str(base_url), protocol), str(model_id).strip()


def _pi_meta_provider_values(cfg: RunConfig) -> tuple[str, str, str]:
    """Resolve the Pi Meta-agent route independently from the task-agent."""

    task_key, task_base_url, task_model_id = _pi_provider_values(cfg)
    same_model_roles = cfg.same_model_roles
    key = (os.environ.get("RSIBENCH_META_AGENT_API_KEY") or task_key).strip()
    base_url = (
        os.environ.get("RSIBENCH_META_AGENT_BASE_URL")
        or (None if same_model_roles else cfg.meta_base_url)
        or task_base_url
    )
    model_id = (
        os.environ.get("RSIBENCH_META_AGENT_MODEL_ID")
        or (None if same_model_roles else cfg.meta_model_id)
        or task_model_id
    )
    if not key:
        raise ValueError("Pi requires a Meta-agent API key")
    protocol = _pi_api_protocol()
    return key, _normalize_pi_base_url(str(base_url), protocol), str(model_id).strip()


def _protect_harbor_outputs_from_short_pi_key_scrubbing(agent: Any) -> None:
    """Prevent Harbor's literal scrubber from corrupting structured outputs."""

    extra_env = getattr(agent, "_extra_env", None)
    if not isinstance(extra_env, dict):
        return
    value = extra_env.get("RSIBENCH_PI_API_KEY")
    if isinstance(value, str) and 0 < len(value) < 8:
        extra_env.pop("RSIBENCH_PI_API_KEY", None)


def select_harbor_adapter(harness_dir: Path | str, cfg: RunConfig) -> HarborAdapter:
    """Select the native Harbor adapter from the immutable manifest."""
    harness_dir = Path(harness_dir)
    manifest = harness_dir / "manifest.json"
    if manifest.is_file():
        layout = HarnessLayout.from_dir(harness_dir)
        agent = layout.agent
    else:
        agent = "claude-code"

    if agent == "claude-code":
        spec = get_agent_spec(agent)
        env = spec.env(cfg, cfg.model_id)
        if not _hb.uses_unmounted_sandbox(cfg):
            env = _hb.apply_offline_claude_env(env, cfg)
        return HarborAdapter(agent, _IMPORT_PATH, env, cfg.model_id)
    if agent == "codex":
        spec = get_agent_spec(agent)
        model_name = cfg.model_id
        env = spec.env(cfg, model_name)
        if codex_uses_local_account():
            auth_path = resolve_codex_auth_json()
            model_name = (
                os.environ.get("RSIBENCH_CODEX_LOCAL_MODEL_ID", "").strip()
                or model_name
            )
            env.pop("OPENAI_API_KEY", None)
            env.pop("OPENAI_BASE_URL", None)
            env["CODEX_AUTH_JSON_PATH"] = str(auth_path)
            if model_name:
                env["CODEX_MODEL"] = str(model_name)
        return HarborAdapter(agent, _CODEX_IMPORT_PATH, env, model_name)

    if agent != "pi":
        raise ValueError(f"unsupported native Harbor agent: {agent}")

    key, base_url, model_id = _pi_provider_values(cfg)
    models_config = _pi_models_config(
        base_url,
        model_id,
        cfg.max_output_tokens,
        cost=cfg.price_details_for(model_id),
    )
    return HarborAdapter(
        agent=agent,
        import_path=_PI_IMPORT_PATH,
        env={
            "RSIBENCH_PI_API_KEY": key,
            **(
                _pi_e2b_runtime_env()
                if _hb.uses_e2b(cfg) or remote_docker_enabled()
                else {}
            ),
        },
        model_name=f"rsibench/{model_id}",
        pi_base_url=base_url,
        pi_models_config=models_config,
    )


def _make_rsibench_pi_cls() -> type:
    """Build the thin RSIBench wrapper around Harbor's official Pi agent."""
    from harbor.agents.installed.pi import Pi
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext

    class RSIBenchPi(Pi):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            harness = kwargs.pop("rsibench_harness_dir", None)
            self._rsibench_harness_dir = Path(harness) if harness else None
            self._rsibench_capture = bool(kwargs.pop("rsibench_capture", False))
            self._rsibench_capture_model_patch = bool(
                kwargs.pop("rsibench_capture_model_patch", False)
            ) or os.environ.get("RSIBENCH_CAPTURE_MODEL_PATCH", "").strip() == "1"
            self._rsibench_e2b_runtime_baked = bool(
                kwargs.pop("rsibench_e2b_runtime_baked", False)
            )
            self._rsibench_pi_models_config = kwargs.pop(
                "rsibench_pi_models_config", None
            )
            self._rsibench_pi_followup_instruction = str(
                kwargs.pop("rsibench_pi_followup_instruction", "") or ""
            ).strip()
            package_root = kwargs.pop("rsibench_pi_package_root", None)
            node_executable = kwargs.pop("rsibench_pi_node_executable", None)
            source_bundle = kwargs.pop("rsibench_pi_source_bundle", None)
            source_identity = kwargs.pop("rsibench_pi_source_identity", None)
            self._rsibench_pi_package_root = (
                Path(package_root) if package_root else None
            )
            self._rsibench_pi_node_executable = (
                Path(node_executable) if node_executable else None
            )
            self._rsibench_pi_source_bundle = (
                Path(source_bundle) if source_bundle else None
            )
            self._rsibench_pi_source_identity = (
                dict(source_identity) if source_identity else None
            )
            super().__init__(*args, **kwargs)

        async def exec_as_agent(
            self,
            environment: BaseEnvironment,
            command: str,
            env: dict[str, str] | None = None,
            cwd: str | None = None,
            timeout_sec: int | None = None,
        ) -> Any:
            """Keep Pi's JSON log without streaming its unbounded lines to Harbor."""
            pi_run = "pi --print --mode json" in command
            harness = self._rsibench_harness_dir
            if pi_run and harness is not None and harness.is_dir():
                task_root = _task_workdir(environment)
                await self._write_dynamic_resource_report(
                    environment, task_root, _PI_RESOURCE_ACTIVATION_REPORT
                )
            if (
                pi_run
                and (
                    "tee /logs/agent/" in command
                    or "tee -a /logs/agent/" in command
                )
                and not command.rstrip().endswith(">/dev/null")
            ):
                command = f"{command} >/dev/null"
            optional: dict[str, Any] = {"env": env}
            if cwd is not None:
                optional["cwd"] = cwd
            if timeout_sec is not None:
                optional["timeout_sec"] = timeout_sec
            try:
                return await super().exec_as_agent(
                    environment, command=command, **optional
                )
            finally:
                if pi_run and harness is not None and harness.is_dir():
                    try:
                        await self._write_dynamic_resource_report(
                            environment,
                            _task_workdir(environment),
                            _PI_RESOURCE_POST_RUN_REPORT,
                        )
                    except Exception:
                        logging.getLogger(__name__).warning(
                            "Failed to capture post-run Pi resource report", exc_info=True
                        )

        def populate_context_post_run(self, context: AgentContext) -> None:
            """Parse Pi usage without letting a truncated log mask its exit."""
            _populate_pi_context_from_jsonl(
                self.logs_dir / self._OUTPUT_FILENAME, context
            )

        async def _write_dynamic_resource_report(
            self,
            environment: BaseEnvironment,
            task_root: str,
            report_name: str = _PI_RESOURCE_ACTIVATION_REPORT,
        ) -> None:
            """Prove the dynamically installed Pi loaded this harness generation."""
            await environment.upload_file(
                _PI_RESOURCE_PREFLIGHT_SCRIPT,
                _PI_REMOTE_RESOURCE_PREFLIGHT_SCRIPT,
            )
            destination = f"/logs/agent/{report_name}"
            if report_name == _PI_RESOURCE_ACTIVATION_REPORT:
                write_cmd = (
                    f'if [ ! -f {destination} ]; then '
                    f'mv {destination}.tmp {destination}; '
                    f'else rm -f {destination}.tmp; fi'
                )
                target = f"{destination}.tmp"
            else:
                write_cmd = ":"
                target = destination
            if self._rsibench_pi_source_identity is not None:
                command = (
                    "set -eu; "
                    'mkdir -p /logs/agent "$HOME/.pi/agent"; '
                    f'test -r "{_PI_E2B_PACKAGE_ROOT}/dist/cli.js"; '
                    f'test -x "{_PI_E2B_NODE_EXECUTABLE}"; '
                    f'"{_PI_E2B_NODE_EXECUTABLE}" '
                    f"{_PI_REMOTE_RESOURCE_PREFLIGHT_SCRIPT} "
                    f'"{_PI_E2B_PACKAGE_ROOT}" {shlex.quote(task_root)} '
                    f'"$HOME/.pi/agent" > {target}; '
                    f"{write_cmd}"
                )
            else:
                command = (
                    "set -eu; "
                    'mkdir -p /logs/agent "$HOME/.pi/agent"; '
                    '. "$HOME/.nvm/nvm.sh"; '
                    'PI_BIN="$(command -v pi)"; '
                    'PACKAGE_ROOT="$(dirname "$(dirname "$(readlink -f "$PI_BIN")")")"; '
                    'NODE_BIN="$(command -v node)"; '
                    'test -n "$PI_BIN"; test -d "$PACKAGE_ROOT"; test -x "$NODE_BIN"; '
                    f'"$NODE_BIN" {_PI_REMOTE_RESOURCE_PREFLIGHT_SCRIPT} '
                    f'"$PACKAGE_ROOT" {shlex.quote(task_root)} "$HOME/.pi/agent" '
                    f"> {target}; "
                    f"{write_cmd}"
                )
            await self.exec_as_agent(environment, command=command)

        async def _record_source_runtime_identity(
            self, environment: BaseEnvironment
        ) -> None:
            identity = self._rsibench_pi_source_identity
            if identity is None:
                return
            with tempfile.NamedTemporaryFile(
                "w", suffix="_pi_source_identity.json", delete=False, encoding="utf-8"
            ) as tmp:
                json.dump(identity, tmp, ensure_ascii=False, indent=2)
                tmp.write("\n")
                identity_path = Path(tmp.name)
            try:
                await environment.upload_file(
                    identity_path, "/tmp/rsibench-pi-source-runtime.json"
                )
            finally:
                identity_path.unlink(missing_ok=True)
            await self.exec_as_agent(
                environment,
                command=(
                    "mkdir -p /logs/agent; "
                    "cp /tmp/rsibench-pi-source-runtime.json "
                    "/logs/agent/pi-source-runtime.json"
                ),
            )

        async def install(self, environment: BaseEnvironment) -> None:
            """Use the prevalidated offline runtime, or Harbor's pinned E2B install."""
            if self._rsibench_e2b_runtime_baked:
                result = await environment.exec(command="/usr/local/bin/pi --version")
                if result.return_code != 0 or str(self._version) not in (
                    result.stdout or ""
                ):
                    raise RuntimeError("pinned Pi is missing from the E2B template")
                await self.exec_as_agent(
                    environment,
                    command=(
                        'mkdir -p "$HOME/.nvm"; '
                        'printf %s "# RSIBench baked Pi runtime\\n" '
                        '> "$HOME/.nvm/nvm.sh"'
                    ),
                )
                return
            if self._rsibench_pi_source_bundle is not None:
                await self._install_uploaded_source_runtime(environment)
                return
            package = self._rsibench_pi_package_root
            node = self._rsibench_pi_node_executable
            if package is None or node is None:
                await super().install(environment)
                return
            cli = package / "dist" / "cli.js"
            wrapper = (
                "#!/bin/sh\n"
                f"exec {shlex.quote(str(node))} {shlex.quote(str(cli))} \"$@\"\n"
            )
            await environment.exec(
                command=(
                    "set -eu; "
                    f"test -x {shlex.quote(str(node))}; "
                    f"test -r {shlex.quote(str(cli))}; "
                    "mkdir -p /usr/local/bin; "
                    f"printf %s {shlex.quote(wrapper)} > /usr/local/bin/pi; "
                    "chmod 0755 /usr/local/bin/pi; pi --version"
                ),
                user="root",
            )
            await self.exec_as_agent(
                environment,
                command=(
                    'mkdir -p "$HOME/.nvm"; '
                    'printf %s "# RSIBench offline Pi runtime\\n" '
                    '> "$HOME/.nvm/nvm.sh"'
                ),
            )

        async def _install_uploaded_source_runtime(
            self, environment: BaseEnvironment
        ) -> None:
            """Install one controller-built Pi generation in an unmounted sandbox."""
            bundle = self._rsibench_pi_source_bundle
            identity = self._rsibench_pi_source_identity
            if bundle is None or identity is None:
                raise RuntimeError("Pi source sandbox runtime identity is incomplete")
            manifest = bundle / "manifest.json"
            tarballs = tuple(sorted(bundle.glob("*.tgz")))
            manifest_value = json.loads(manifest.read_text(encoding="utf-8"))
            node_runtime = manifest_value.get("node_runtime")
            runtime = manifest_value.get("runtime_archive")
            if not isinstance(node_runtime, dict):
                raise RuntimeError(f"Pi source sandbox Node manifest is missing: {bundle}")
            if not isinstance(runtime, dict):
                raise RuntimeError(f"Pi source sandbox runtime manifest is missing: {bundle}")
            node_file = str(node_runtime.get("file") or "")
            node_sha256 = str(node_runtime.get("sha256") or "")
            runtime_file = str(runtime.get("file") or "")
            runtime_sha256 = str(runtime.get("sha256") or "")
            node_archive = bundle / node_file
            runtime_archive = bundle / runtime_file
            if (
                not manifest.is_file()
                or len(tarballs) != 4
                or not node_archive.is_file()
                or not runtime_archive.is_file()
            ):
                raise RuntimeError(f"Pi source sandbox bundle is incomplete: {bundle}")
            if node_archive.name != _PI_SOURCE_NODE_BUNDLE_ARCHIVE or not re.fullmatch(
                r"[0-9a-f]{64}", node_sha256
            ):
                raise RuntimeError(f"Pi source sandbox Node manifest is invalid: {bundle}")
            if runtime_archive.name != "pi-runtime-linux-x64.tar.gz" or not re.fullmatch(
                r"[0-9a-f]{64}", runtime_sha256
            ):
                raise RuntimeError(f"Pi source sandbox runtime manifest is invalid: {bundle}")

            await environment.exec(
                command=(
                    f"rm -rf {_PI_SOURCE_REMOTE_BUNDLE}; "
                    f"mkdir -p {_PI_SOURCE_REMOTE_BUNDLE} /opt/rsibench-pi "
                    "/opt/rsibench-node"
                ),
                user="root",
            )
            await environment.upload_file(
                manifest, f"{_PI_SOURCE_REMOTE_BUNDLE}/manifest.json"
            )
            await environment.upload_file(
                node_archive, f"{_PI_SOURCE_REMOTE_BUNDLE}/{node_archive.name}"
            )
            await environment.upload_file(
                runtime_archive,
                f"{_PI_SOURCE_REMOTE_BUNDLE}/{runtime_archive.name}",
            )
            for tarball in tarballs:
                await environment.upload_file(
                    tarball, f"{_PI_SOURCE_REMOTE_BUNDLE}/{tarball.name}"
                )
            expected_version = str(self._version)
            command = f"""
set -euo pipefail
NODE_ARCHIVE={_PI_SOURCE_REMOTE_BUNDLE}/{_PI_SOURCE_NODE_BUNDLE_ARCHIVE}
echo '{node_sha256}  '"$NODE_ARCHIVE" | sha256sum -c -
rm -rf /opt/rsibench-node/*
tar -xzf "$NODE_ARCHIVE" --strip-components=1 -C /opt/rsibench-node
test "$(/opt/rsibench-node/bin/node --version)" = "v22.19.0"
RUNTIME_ARCHIVE={_PI_SOURCE_REMOTE_BUNDLE}/pi-runtime-linux-x64.tar.gz
echo '{runtime_sha256}  '"$RUNTIME_ARCHIVE" | sha256sum -c -
/opt/rsibench-node/bin/node - <<'NODE'
const fs = require('fs');
const crypto = require('crypto');
const root = '{_PI_SOURCE_REMOTE_BUNDLE}';
const manifest = JSON.parse(fs.readFileSync(`${{root}}/manifest.json`, 'utf8'));
if (!Array.isArray(manifest.packages) || manifest.packages.length !== 4) process.exit(71);
for (const item of manifest.packages) {{
  const data = fs.readFileSync(`${{root}}/${{item.file}}`);
  const actual = crypto.createHash('sha256').update(data).digest('hex');
  if (actual !== item.sha256 || data.length !== item.size_bytes) process.exit(72);
}}
NODE
rm -rf /opt/rsibench-pi/*
tar -xzf "$RUNTIME_ARCHIVE" -C /opt/rsibench-pi
PACKAGE=/opt/rsibench-pi/node_modules/@earendil-works/pi-coding-agent
test -r "$PACKAGE/dist/cli.js"
printf '%s\n' '#!/bin/sh' \
  'exec /opt/rsibench-node/bin/node /opt/rsibench-pi/node_modules/@earendil-works/pi-coding-agent/dist/cli.js "$@"' \
  > /usr/local/bin/pi
chmod 0755 /usr/local/bin/pi
test "$(/usr/local/bin/pi --version)" = {shlex.quote(expected_version)}
""".strip()
            result = await environment.exec(
                command=command, user="root", timeout_sec=600
            )
            if result.return_code != 0:
                raise RuntimeError(
                    "controller-built Pi source runtime install failed: "
                    f"{result.stderr or result.stdout}"
                )
            await self.exec_as_agent(
                environment,
                command=(
                    'mkdir -p "$HOME/.nvm"; '
                    'printf %s "# RSIBench source Pi runtime\\n" '
                    '> "$HOME/.nvm/nvm.sh"'
                ),
            )

        def build_cli_flags(self) -> str:
            """Trust the injected project while retaining Harbor's Pi runner."""
            flags = super().build_cli_flags().strip()
            return f"{flags} --approve".strip()

        async def _rematerialize_append_system_at_boundary(
            self,
            environment: BaseEnvironment,
            harness_dir: Path,
            workspace: Path,
            task_root: str,
        ) -> None:
            """Re-materialize rendered ``.pi/APPEND_SYSTEM.md`` at execution boundary."""
            source_code = harness_dir / "source_code"
            source_prompt = source_code / ".pi" / "APPEND_SYSTEM.md"
            harness_prompt = workspace / ".pi" / "APPEND_SYSTEM.md"
            if source_prompt.is_file():
                append_source = source_code
            elif harness_prompt.is_file():
                append_source = harness_dir
            else:
                return
            with tempfile.TemporaryDirectory(prefix="rsibench-pi-append-") as tmp_dir:
                written = rematerialize_pi_append_system(append_source, tmp_dir)
                if written is not None and written.is_file():
                    await environment.exec(
                        command=f"mkdir -p {shlex.quote(task_root + '/.pi')}",
                        user="root",
                    )
                    await environment.upload_file(
                        written, f"{task_root}/.pi/APPEND_SYSTEM.md"
                    )

        async def setup(self, environment: BaseEnvironment) -> None:
            await super().setup(environment)
            await self._record_source_runtime_identity(environment)
            hd = self._rsibench_harness_dir
            task_root = _task_workdir(environment)
            if hd is not None and hd.is_dir():
                workspace = hd / "workspace"
                if not workspace.is_dir():
                    workspace = hd
                await environment.exec(
                    command=f"mkdir -p {shlex.quote(task_root)}", user="root"
                )
                await environment.upload_dir(workspace, task_root)
                await environment.exec(
                    command=(
                        f"find {shlex.quote(task_root)}/.pi/extensions/hooks -type f "
                        "-name '*.sh' -exec chmod 0755 {} + 2>/dev/null || true"
                    ),
                    user="root",
                )
                source_code = hd / "source_code"
                if source_code.is_dir():
                    await environment.upload_dir(
                        source_code, f"{task_root}/source_code"
                    )
                await self._rematerialize_append_system_at_boundary(
                    environment, hd, workspace, task_root
                )

            if self._rsibench_pi_models_config is None:
                raise ValueError("Pi requires an RSIBench models.json config")

            with tempfile.NamedTemporaryFile(
                "w", suffix="_pi_models.json", delete=False, encoding="utf-8"
            ) as tmp:
                json.dump(self._rsibench_pi_models_config, tmp)
                tmp_path = Path(tmp.name)
            try:
                await environment.upload_file(
                    tmp_path, "/tmp/rsibench-pi-models.json"
                )
            finally:
                tmp_path.unlink(missing_ok=True)
            await environment.exec(
                command=(
                    'mkdir -p "$HOME/.pi/agent" && '
                    'cp /tmp/rsibench-pi-models.json "$HOME/.pi/agent/models.json"'
                )
            )
            if self._rsibench_e2b_runtime_baked:
                await environment.upload_file(
                    _PI_RESOURCE_PREFLIGHT_SCRIPT,
                    _PI_REMOTE_RESOURCE_PREFLIGHT_SCRIPT,
                )
                await self.exec_as_agent(
                    environment,
                    command=(
                        'set -eu; mkdir -p /logs/agent "$HOME/.pi/agent"; '
                        'test -d "$RSIBENCH_PI_PACKAGE_ROOT"; '
                        'test -x "$RSIBENCH_PI_NODE_EXECUTABLE"; '
                        'printf \'package_root=%s\\nnode_executable=%s\\npi_offline=%s\\n\' '
                        '"$RSIBENCH_PI_PACKAGE_ROOT" "$RSIBENCH_PI_NODE_EXECUTABLE" '
                        '"$PI_OFFLINE" > /logs/agent/pi-runtime-contract.txt; '
                        '"$RSIBENCH_PI_NODE_EXECUTABLE" '
                        f"{_PI_REMOTE_RESOURCE_PREFLIGHT_SCRIPT} "
                        f'"$RSIBENCH_PI_PACKAGE_ROOT" {shlex.quote(task_root)} "$HOME/.pi/agent" '
                        f"> /logs/agent/{_PI_RESOURCE_ACTIVATION_REPORT}"
                    ),
                )
            elif (
                self._rsibench_pi_package_root is None
                and self._rsibench_pi_node_executable is None
            ):
                await self._write_dynamic_resource_report(environment, task_root)

        async def run(
            self, instruction: str, environment: BaseEnvironment, context: AgentContext
        ) -> None:
            task_root = _task_workdir(environment)
            if self._rsibench_capture_model_patch:
                await environment.exec(
                    command=_record_task_start_head_command(task_root),
                    user="root",
                )
            try:
                safe_instruction = (
                    f"Task instruction follows:\n{instruction}"
                    if instruction.startswith("-")
                    else instruction
                )
                await super().run(safe_instruction, environment, context)
                if self._rsibench_pi_followup_instruction:
                    await environment.exec(
                        command=(
                            "test -s /logs/agent/pi.txt && "
                            "cp /logs/agent/pi.txt /logs/agent/pi-session-write.txt"
                        ),
                        user="root",
                    )
                    await super().run(
                        self._rsibench_pi_followup_instruction,
                        environment,
                        context,
                    )
            finally:
                if self._rsibench_capture:
                    await environment.exec(
                        command=_capture_task_diff_command(task_root),
                        user="root",
                    )
                if self._rsibench_capture_model_patch:
                    await environment.exec(
                        command=_capture_model_patch_command(task_root),
                        user="root",
                    )
                _protect_harbor_outputs_from_short_pi_key_scrubbing(self)

    return RSIBenchPi


try:  # pragma: no cover - depends on host having Harbor
    RSIBenchPi = _make_rsibench_pi_cls()
except ImportError:
    RSIBenchPi = None  # type: ignore[assignment]


def _valid_harbor_package_name(value: str) -> bool:
    """Return whether ``value`` satisfies Harbor 0.20's ``org/name`` rule."""
    segment = r"(?!\.)(?!.*\.\.)[A-Za-z0-9][A-Za-z0-9._-]*"
    return re.fullmatch(fr"{segment}/{segment}", value) is not None


def _normalized_package_name(task_id: str) -> str:
    leaf = re.sub(r"[^A-Za-z0-9._-]+", "-", task_id).strip(".-")
    leaf = leaf.replace("..", ".") or "task"
    return f"rsibench/{leaf}"


def _rewrite_task_name(text: str, name: str) -> str:
    lines = text.splitlines(keepends=True)
    in_task = False
    task_header_index: int | None = None
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if in_task:
                lines.insert(index, f'name = {json.dumps(name)}\n')
                return "".join(lines)
            in_task = stripped == "[task]"
            if in_task:
                task_header_index = index
            continue
        if in_task and re.match(r"^\s*name\s*=", line):
            newline = "\n" if line.endswith("\n") else ""
            lines[index] = f'name = {json.dumps(name)}{newline}'
            return "".join(lines)
    if task_header_index is not None:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        lines.append(f'name = {json.dumps(name)}\n')
        return "".join(lines)
    suffix = "" if not text or text.endswith("\n") else "\n"
    return text + suffix + f'\n[task]\nname = {json.dumps(name)}\n'


def _link_or_copy(source: str, destination: str) -> str:
    try:
        os.link(source, destination)
        return destination
    except OSError:
        return shutil.copy2(source, destination)


def _programbench_spec(package: Path) -> Path | None:
    spec = package / "tests" / "verifier_spec.json"
    if not spec.is_file():
        return None
    try:
        value = json.loads(spec.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if str(value.get("adapter_version", "")).startswith("rsibench-programbench-"):
        return spec
    return None


def _install_no_network_for_separate_verifier(package: Path) -> None:
    """Keep Harbor's separately built verifier entirely offline."""
    tests = package / "tests"
    if not (tests / "Dockerfile").is_file():
        return
    compose = tests / "docker-compose.yaml"
    if compose.exists():
        raise RuntimeError(
            f"refusing to replace task-authored verifier Compose file: {compose}"
        )
    compose.write_text(
        _SEPARATE_VERIFIER_NO_NETWORK_OVERLAY.read_text(encoding="utf-8"),
        encoding="utf-8",
    )


def _force_phase_no_network(text: str, phase: str) -> str:
    """Force one shadow-package phase to deny-all."""
    header = f"[{phase}]"
    match = re.search(rf"(?m)^\[{re.escape(phase)}\][ \t]*$", text)
    if match is None:
        return text.rstrip() + f'\n\n{header}\nnetwork_mode = "no-network"\n'
    next_section = re.search(r"(?m)^\[[^\n]+\][ \t]*$", text[match.end() :])
    section_end = (
        match.end() + next_section.start() if next_section is not None else len(text)
    )
    section = text[match.end() : section_end]
    policy = re.search(r"(?m)^[ \t]*network_mode[ \t]*=.*$", section)
    if policy is not None:
        start = match.end() + policy.start()
        end = match.end() + policy.end()
        text = text[:start] + 'network_mode = "no-network"' + text[end:]
    else:
        text = text[: match.end()] + '\nnetwork_mode = "no-network"' + text[match.end() :]

    match = re.search(rf"(?m)^\[{re.escape(phase)}\][ \t]*$", text)
    assert match is not None
    next_section = re.search(r"(?m)^\[[^\n]+\][ \t]*$", text[match.end() :])
    section_end = (
        match.end() + next_section.start() if next_section is not None else len(text)
    )
    section = re.sub(
        r"(?m)^[ \t]*allowed_hosts[ \t]*=.*(?:\n|$)",
        "",
        text[match.end() : section_end],
    )
    return text[: match.end()] + section + text[section_end:]


def _force_agent_no_network(text: str) -> str:
    return _force_phase_no_network(text, "agent")


def _force_verifier_no_network(text: str) -> str:
    return _force_phase_no_network(text, "verifier")


def _harbor_dir_for(task: Task | TaskRecord, cfg: RunConfig) -> str:
    harbor_dir = None if isinstance(task, Task) else task.metadata.get("harbor_dir")
    if not harbor_dir:
        raise _hb.HarborUnavailable(
            f"task {task.task_id} has no metadata['harbor_dir']; "
            "native Harbor needs a complete task package path"
        )
    source = Path(str(harbor_dir)).resolve()
    task_toml = source / "task.toml"
    if not task_toml.is_file():
        return str(source)

    text = task_toml.read_text(encoding="utf-8")
    match = re.search(
        r"(?ms)^\[task\]\s*$.*?^\s*name\s*=\s*[\"']([^\"']+)[\"']",
        text,
    )
    reuse_bridge = cfg.harbor_reuse_builtin_bridge
    if (
        match
        and _valid_harbor_package_name(match.group(1))
        and not reuse_bridge
    ):
        return str(source)

    normalized_name = _normalized_package_name(str(task.task_id))
    environment_name = _hb.configured_environment_name(cfg)
    fingerprint = hashlib.sha256(
        (
            str(source)
            + "\0"
            + text
            + "\0"
            + normalized_name
            + f"\0reuse-bridge={reuse_bridge}\0environment={environment_name}\0shadow-v14"
        ).encode()
    ).hexdigest()[:20]
    cache_root = Path(cfg.harbor_trials_dir) / "_task_packages"
    destination = cache_root / fingerprint
    with _TASK_PACKAGE_LOCK:
        if destination.is_dir():
            return str(destination.resolve())
        cache_root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{fingerprint}-", dir=cache_root))
        try:
            shutil.copytree(
                source,
                temporary,
                dirs_exist_ok=True,
                symlinks=True,
                copy_function=_link_or_copy,
            )
            copied_toml = temporary / "task.toml"
            copied_toml.unlink()
            normalized_toml = _rewrite_task_name(text, normalized_name)
            if reuse_bridge:
                normalized_toml = _force_agent_no_network(normalized_toml)
                normalized_toml = _force_verifier_no_network(normalized_toml)
            copied_toml.write_text(normalized_toml, encoding="utf-8")
            if reuse_bridge:
                _install_no_network_for_separate_verifier(temporary)
            try:
                os.replace(temporary, destination)
            except FileExistsError:
                shutil.rmtree(temporary)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
    return str(destination.resolve())


def _pi_source_runtime_bundle(cfg: RunConfig) -> Path:
    """Cache one immutable controller-built Pi bundle for E2B."""
    from ..pi_source.runtime import package_pi_source_runtime

    package_value = str(cfg.pi_package_root or "").strip()
    if not package_value:
        raise RuntimeError("Pi source runtime package root is missing")
    package_root = Path(package_value).resolve()
    cli = package_root / "dist/cli.js"
    if not cli.is_file():
        raise RuntimeError(f"Pi source runtime CLI is missing: {cli}")
    source_node = str(
        cfg.pi_source_node_executable
        or os.environ.get("RSIBENCH_PI_SOURCE_NODE_EXECUTABLE", "")
    ).strip()
    npm_executable = (
        str(Path(source_node).expanduser().resolve().parent / "npm")
        if source_node
        else "npm"
    )
    archive_value = str(
        cfg.pi_source_node_archive
        or os.environ.get("RSIBENCH_PI_SOURCE_NODE_ARCHIVE", "")
    ).strip()
    if archive_value:
        node_archive = Path(archive_value).expanduser().resolve()
    else:
        nvm_root = str(os.environ.get("NVM_DIR", "") or "").strip()
        node_archive = (
            Path(nvm_root).expanduser()
            / ".cache/bin/node-v22.19.0-linux-x64"
            / _PI_SOURCE_NODE_ARCHIVE
        ).resolve()
    if not node_archive.is_file():
        raise RuntimeError(
            "pinned Pi source Node archive is missing; set "
            f"RSIBENCH_PI_SOURCE_NODE_ARCHIVE: {node_archive}"
        )
    node_sha256 = hashlib.sha256(node_archive.read_bytes()).hexdigest()
    if node_sha256 != _PI_SOURCE_NODE_SHA256:
        raise RuntimeError(
            "pinned Pi source Node archive checksum mismatch: "
            f"expected {_PI_SOURCE_NODE_SHA256}, found {node_sha256}"
        )
    source_hasher = hashlib.sha256()
    for package_name in ("ai", "agent", "tui", "coding-agent"):
        package_dir = package_root.parent / package_name
        for source in sorted(
            path
            for path in package_dir.rglob("*")
            if path.is_file() and "node_modules" not in path.parts
        ):
            source_hasher.update(
                source.relative_to(package_root.parent).as_posix().encode()
            )
            source_hasher.update(b"\0")
            source_hasher.update(hashlib.sha256(source.read_bytes()).digest())
    source_key = hashlib.sha256(
        (
            source_hasher.hexdigest()
            + "\0"
            + node_sha256
            + "\0runtime-bundle-schema-3"
        ).encode()
    ).hexdigest()[:20]
    bundle_cache = (
        Path(cfg.harbor_trials_dir)
        / "_pi_source_runtime_bundles"
        / source_key
    )
    with _TASK_PACKAGE_LOCK:
        bundle_cache.parent.mkdir(parents=True, exist_ok=True)
        lock_path = bundle_cache.parent / f".{source_key}.lock"
        with lock_path.open("a+b") as lock_stream:
            if fcntl is not None:
                fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
            if not (bundle_cache / "manifest.json").is_file():
                temporary_bundle = Path(
                    tempfile.mkdtemp(prefix=f".{source_key}-", dir=bundle_cache.parent)
                )
                try:
                    package_pi_source_runtime(
                        package_root,
                        temporary_bundle,
                        npm_executable=npm_executable,
                        node_archive=node_archive,
                        expected_node_sha256=_PI_SOURCE_NODE_SHA256,
                    )
                    os.replace(temporary_bundle, bundle_cache)
                except Exception:
                    shutil.rmtree(temporary_bundle, ignore_errors=True)
                    raise
    return bundle_cache.resolve()


def _encode_pi_source_commit(source_commit: str) -> list[str]:
    """Keep secrets scrubbers from corrupting a commit embedded in TrialConfig."""
    value = str(source_commit or "").strip()
    if not value:
        return []
    return list(value)


def _decode_pi_source_commit(identity: Any) -> str:
    """Decode the scrubber-safe identity, accepting schema-v1 trial logs."""
    if not isinstance(identity, dict):
        return ""
    encoded = identity.get("source_commit_chars")
    if encoded is not None:
        if not isinstance(encoded, list) or not all(
            isinstance(item, str) and len(item) == 1 for item in encoded
        ):
            return ""
        return "".join(encoded).strip()
    return str(identity.get("source_commit") or "").strip()


def _pi_source_runtime_identity(cfg: RunConfig, bundle: Path) -> dict[str, Any]:
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    source_commit = str(cfg.pi_source_commit or "").strip()
    return {
        "schema_version": 2,
        "mode": "pi_source_evolution",
        "source_commit_encoding": "character-array-v1",
        "source_commit_chars": _encode_pi_source_commit(source_commit),
        "generation": int(cfg.pi_source_generation),
        "bundle_manifest_sha256": hashlib.sha256(
            (bundle / "manifest.json").read_bytes()
        ).hexdigest(),
        "packages": manifest.get("packages", []),
        "node_runtime": manifest.get("node_runtime"),
        "runtime_archive": manifest.get("runtime_archive"),
        "runtime_package_root": _PI_E2B_PACKAGE_ROOT,
        "node_executable": _PI_E2B_NODE_EXECUTABLE,
        "fail_closed": True,
    }


def _e2b_runtime_package(
    package: Path, adapter: HarborAdapter, cfg: RunConfig
) -> Path:
    """Build an immutable shadow package with the pinned CLI in its E2B image."""
    dockerfile = package / "environment" / "Dockerfile"
    if adapter.agent not in {"claude-code", "pi"}:
        return package
    task_toml = package / "task.toml"
    task_text = task_toml.read_text(encoding="utf-8") if task_toml.is_file() else ""
    if dockerfile.is_file():
        original = dockerfile.read_text(encoding="utf-8")
    else:
        image_match = re.search(
            r'(?m)^\s*docker_image\s*=\s*["\']([^"\']+)["\']\s*$', task_text
        )
        if image_match is None:
            return package
        original = f"FROM {image_match.group(1)}\n"
    user_matches = re.findall(r"(?im)^\s*USER\s+([^\s#]+)", original)
    restore_user = user_matches[-1] if user_matches else ""
    dependency_install = (
        "    if ! command -v curl >/dev/null 2>&1 || "
        "! command -v bash >/dev/null 2>&1 || "
        "! command -v xz >/dev/null 2>&1; then \\\n"
        "      if command -v apt-get >/dev/null 2>&1; then "
        "apt-get update && apt-get install -y --no-install-recommends "
        "curl bash ca-certificates xz-utils && rm -rf /var/lib/apt/lists/*; "
        "elif command -v apk >/dev/null 2>&1; then "
        "apk add --no-cache curl bash ca-certificates xz; else exit 66; fi; \\\n"
        "    fi; \\\n"
    )
    source_bundle: Path | None = None
    source_bundle_manifest = ""
    source_runtime = bool(
        adapter.agent == "pi"
        and (
            str(cfg.pi_source_commit or "").strip()
            or cfg.pi_source_runtime_package
        )
    )
    if source_runtime:
        source_bundle = _pi_source_runtime_bundle(cfg)
        source_bundle_manifest = (source_bundle / "manifest.json").read_text(
            encoding="utf-8"
        )

    layer = "\n# RSIBench pinned E2B task-agent runtime.\nUSER root\n"
    if adapter.agent == "pi":
        layer += (
            "COPY rsibench-pi-resource-preflight.mjs "
            "/opt/rsibench-pi/resource_preflight.mjs\n"
        )
        if source_runtime:
            layer += (
                "COPY rsibench-pi-source-packages/ "
                "/opt/rsibench-pi-source-packages/\n"
            )
    layer += "RUN set -eux; \\\n"
    layer += dependency_install
    if adapter.agent == "claude-code":
        version = str(cfg.claude_code_version or "").strip()
        if not version:
            raise RuntimeError("Claude Code version must be pinned for E2B templates")
        layer += (
            f"    curl --retry 3 --retry-all-errors -fsSL -o /tmp/claude "
            f"https://downloads.claude.ai/claude-code-releases/{version}/linux-x64/claude; \\\n"
            "    echo 'b1a5b89469862adee0e4dc28cab5a8314bc4d0117e19ab26a7b7ff7ce9b59bd5  "
            "/tmp/claude' | sha256sum -c -; \\\n"
            "    install -m 0755 /tmp/claude /usr/local/bin/claude; \\\n"
            "    rm /tmp/claude; \\\n"
            "    claude --version\n"
        )
    else:
        version = str(cfg.pi_agent_version or "").strip()
        if version != "0.82.1":
            raise RuntimeError(f"unsupported pinned Pi E2B version: {version!r}")
        install_target = (
            "/opt/rsibench-pi-source-packages/*.tgz"
            if source_runtime
            else "@earendil-works/pi-coding-agent@0.82.1"
        )
        node_bootstrap = (
            "    cp /opt/rsibench-pi-source-packages/"
            f"{_PI_SOURCE_NODE_BUNDLE_ARCHIVE} /tmp/node.tar.gz; \\\n"
            if source_runtime
            else (
                "    curl --retry 3 --retry-all-errors -fsSL -o /tmp/node.tar.xz "
                "https://nodejs.org/dist/v22.19.0/"
                "node-v22.19.0-linux-x64.tar.xz; \\\n"
            )
        )
        node_unpack = (
            "    echo '"
            + str(json.loads(source_bundle_manifest)["node_runtime"]["sha256"])
            + "  /tmp/node.tar.gz' | sha256sum -c -; \\\n"
            + "    tar -xzf /tmp/node.tar.gz --strip-components=1 -C /opt/rsibench-node; \\\n"
            + "    rm /tmp/node.tar.gz; \\\n"
            if source_runtime
            else (
                "    echo 'c0649af18e6a24f6fe5535a3e86b341dd49a8e71117c8b68bde973ef834f16f2  "
                "/tmp/node.tar.xz' | sha256sum -c -; \\\n"
                "    tar -xJf /tmp/node.tar.xz --strip-components=1 -C /opt/rsibench-node; \\\n"
                "    rm /tmp/node.tar.xz; \\\n"
            )
        )
        layer += (
            "    mkdir -p /opt/rsibench-node /opt/rsibench-pi; \\\n"
            + node_bootstrap
            + node_unpack
            + "    export PATH=/opt/rsibench-node/bin:$PATH; \\\n"
            "    /opt/rsibench-node/bin/npm install --ignore-scripts --omit=dev "
            "--no-audit --no-fund --prefix /opt/rsibench-pi "
            f"{install_target}; \\\n"
            "    printf '%s\\n' '#!/bin/sh' "
            "'exec /opt/rsibench-node/bin/node "
            "/opt/rsibench-pi/node_modules/@earendil-works/pi-coding-agent/dist/cli.js \"$@\"' "
            "> /usr/local/bin/pi; \\\n"
            "    chmod 0755 /usr/local/bin/pi; \\\n"
            "    pi --version\n"
        )
    if restore_user and restore_user.lower() != "root":
        layer += f"USER {restore_user}\n"
    fingerprint = hashlib.sha256(
        (
            str(package.resolve())
            + "\0"
            + original
            + "\0"
            + layer
            + (
                _PI_RESOURCE_PREFLIGHT_SCRIPT.read_text(encoding="utf-8")
                if adapter.agent == "pi"
                else ""
            )
            + source_bundle_manifest
            + "\0e2b-runtime-shadow-v3-sandbox-pi-preflight"
        ).encode()
    ).hexdigest()[:20]
    cache_root = (
        Path(cfg.harbor_trials_dir)
        / "_e2b_task_packages"
    )
    destination = cache_root / fingerprint
    with _TASK_PACKAGE_LOCK:
        if destination.is_dir():
            return destination.resolve()
        cache_root.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{fingerprint}-", dir=cache_root))
        try:
            shutil.copytree(
                package,
                temporary,
                dirs_exist_ok=True,
                symlinks=True,
                copy_function=_link_or_copy,
            )
            copied = temporary / "environment" / "Dockerfile"
            copied.parent.mkdir(parents=True, exist_ok=True)
            if adapter.agent == "pi":
                shutil.copy2(
                    _PI_RESOURCE_PREFLIGHT_SCRIPT,
                    copied.parent / "rsibench-pi-resource-preflight.mjs",
                )
                if source_bundle is not None:
                    shutil.copytree(
                        source_bundle,
                        copied.parent / "rsibench-pi-source-packages",
                        copy_function=_link_or_copy,
                    )
            copied.unlink(missing_ok=True)
            copied.write_text(original.rstrip() + "\n" + layer, encoding="utf-8")
            copied_toml = temporary / "task.toml"
            if copied_toml.is_file():
                copied_task_text = copied_toml.read_text(encoding="utf-8")
                copied_task_text = re.sub(
                    r"(?m)^\s*docker_image\s*=\s*[^\n]+\n?",
                    "",
                    copied_task_text,
                )
                copied_toml.unlink()
                copied_toml.write_text(copied_task_text, encoding="utf-8")
            try:
                os.replace(temporary, destination)
            except FileExistsError:
                shutil.rmtree(temporary)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
    return destination.resolve()


def _agent_env(harness_dir: Path, cfg: RunConfig) -> dict[str, str]:
    """Credentials/routing env for the in-container task agent."""
    return select_harbor_adapter(harness_dir, cfg).env


def _agent_gateway_hosts(adapter: HarborAdapter) -> list[str]:
    """Return only the configured model gateway host for Harbor allowlisting."""
    if adapter.agent == "codex" and codex_uses_local_account():
        return ["chatgpt.com", "api.openai.com", "auth.openai.com"]
    candidates = (
        adapter.env.get("ANTHROPIC_BASE_URL"),
        adapter.env.get("OPENAI_BASE_URL"),
        adapter.pi_base_url,
    )
    for value in candidates:
        if value:
            hostname = urlsplit(str(value)).hostname
            if hostname:
                return [hostname]
    return []


def _workspace_fingerprint(workspace: Path, source_code: Path | None = None) -> str:
    """Hash the complete project resource surface used by Pi's loader."""
    digest = hashlib.sha256()
    roots = [("workspace", workspace)]
    if source_code is not None and source_code.is_dir():
        roots.append(("source_code", source_code))
    for root_name, root in roots:
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
            relative = f"{root_name}/{path.relative_to(root).as_posix()}".encode()
            if path.is_symlink():
                digest.update(b"L\0" + relative + b"\0")
                digest.update(os.readlink(path).encode())
            elif path.is_file():
                digest.update(b"F\0" + relative + b"\0")
                digest.update(path.read_bytes())
            else:
                continue
            digest.update(b"\0")
    return digest.hexdigest()


def _preflight_pi_harness(harness_dir: Path, cfg: RunConfig) -> PiResourceReport:
    """Run one official-loader preflight per pinned harness snapshot."""
    workspace = harness_dir / "workspace"
    if not workspace.is_dir():
        workspace = harness_dir
    source_code = harness_dir / "source_code"
    if not source_code.is_dir():
        source_code = None
    package_root = str(cfg.pi_package_root or "").strip()
    source_node_executable = str(cfg.pi_source_node_executable or "").strip()
    version = str(cfg.pi_agent_version or "").strip()
    key = (
        str(workspace.resolve()),
        str(Path(package_root).resolve()) if package_root else "",
        version,
        source_node_executable or "node",
        _workspace_fingerprint(workspace, source_code),
    )
    with _PI_PREFLIGHT_LOCK:
        report = _PI_PREFLIGHT_CACHE.get(key)
        if report is None:
            preflight_kwargs = (
                {"node_executable": source_node_executable}
                if source_node_executable
                else {}
            )
            if source_code is None:
                report = preflight_pi_resources(workspace, cfg, **preflight_kwargs)
            else:
                report = preflight_pi_resources(
                    workspace,
                    cfg,
                    source_code=source_code,
                    **preflight_kwargs,
                )
            if not report.ok:
                detail = "; ".join(report.diagnostics) or "unknown resource load error"
                raise PiResourceInfrastructureError(detail)
            _PI_PREFLIGHT_CACHE[key] = report
    return report


def _pi_memory_followup_from_harness(harness_dir: Path) -> str | None:
    """Resolve the opt-in second-session memory check for an ordinary Pi run."""
    memory_config = harness_dir / "workspace" / ".pi" / "rsibench.json"
    if not memory_config.is_file():
        return None
    try:
        memory_value = json.loads(memory_config.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid Pi RSIBench runtime config: {exc}") from exc
    if not isinstance(memory_value, dict) or set(memory_value) - {
        "memory_followup"
    }:
        raise ValueError(
            "Pi RSIBench runtime config only accepts memory_followup"
        )
    followup = memory_value.get("memory_followup", False)
    if not isinstance(followup, bool):
        raise ValueError("Pi memory_followup must be boolean")
    if not followup:
        return None
    return (
        "This is a fresh Pi session in the same benchmark sandbox. "
        "Do not change the task solution or benchmark files. Confirm whether "
        "the project memory implementation retrieved and injected "
        "task-independent state written by the prior session; use its "
        "registered memory read tool when available, then stop."
    )


def run_harbor_task_agent(
    harness_dir: Path | str,
    task: Task | TaskRecord,
    cfg: RunConfig,
    *,
    capture: bool = False,
    pi_followup_instruction: str | None = None,
    verification_disabled: bool = False,
) -> "ProviderResult":
    """Run the evolvable harness on ``task`` through a native Harbor trial."""
    harness_dir = Path(harness_dir)
    reward_key = cfg.harbor_reward_key
    min_version = cfg.harbor_min_version

    try:
        hb = _hb.require_harbor(min_version)
    except _hb.HarborUnavailable as exc:
        return _infra_error(task, str(exc))

    try:
        environment_fields = _hb.environment_config_fields(hb, cfg)
    except _hb.HarborUnavailable as exc:
        return _infra_error(task, str(exc))

    try:
        harbor_dir = _harbor_dir_for(task, cfg)
    except _hb.HarborUnavailable as exc:
        return _infra_error(task, str(exc))
    require_model_patch = _harbor_task_requires_model_patch(harbor_dir)

    try:
        adapter = select_harbor_adapter(harness_dir, cfg)
    except ValueError as exc:
        return _infra_error(task, str(exc))
    try:
        expected_shared_modules: SharedModuleReport | None = None
        if (harness_dir / "workspace/.rsibench/shared-modules.json").is_file():
            expected_shared_modules = (
                _inspect_runtime_shared_modules(harness_dir)
                if adapter.agent == "pi"
                else inspect_shared_modules(harness_dir)
            )
    except ValueError as exc:
        return _agent_harness_error(task, f"invalid shared module contract: {exc}")
    if expected_shared_modules is not None and not expected_shared_modules.ok:
        return _agent_harness_error(
            task,
            "invalid shared module contract: "
            + "; ".join(expected_shared_modules.diagnostics),
        )

    env = adapter.env
    e2b_runtime_baked = False
    bake_remote_pi_runtime = remote_docker_enabled() and adapter.agent == "pi"
    if _hb.uses_e2b(cfg) or bake_remote_pi_runtime:
        try:
            source_package = Path(harbor_dir)
            runtime_package = _e2b_runtime_package(source_package, adapter, cfg)
            harbor_dir = str(runtime_package)
            e2b_runtime_baked = runtime_package != source_package
        except (OSError, RuntimeError) as exc:
            return _infra_error(task, f"sandbox runtime package failed: {exc}")
    agent_kwargs: dict[str, Any] = {
        "rsibench_harness_dir": str(harness_dir),
        "rsibench_capture": bool(capture),
        "rsibench_capture_model_patch": require_model_patch,
    }
    if adapter.agent == "pi" and pi_followup_instruction is None:
        try:
            pi_followup_instruction = _pi_memory_followup_from_harness(harness_dir)
        except ValueError as exc:
            return _agent_harness_error(task, str(exc))
    if adapter.agent == "pi" and pi_followup_instruction:
        agent_kwargs["rsibench_pi_followup_instruction"] = pi_followup_instruction
    if e2b_runtime_baked:
        agent_kwargs["rsibench_e2b_runtime_baked"] = True

    source_runtime = bool(
        adapter.agent == "pi"
        and str(cfg.pi_source_commit or "").strip()
    )
    if source_runtime:
        try:
            source_bundle = _pi_source_runtime_bundle(cfg)
            source_identity = _pi_source_runtime_identity(cfg, source_bundle)
        except (OSError, RuntimeError, ValueError) as exc:
            return _infra_error(task, f"Pi source runtime bundle failed: {exc}")
        if not _decode_pi_source_commit(source_identity):
            return _infra_error(task, "Pi source commit is missing")
        agent_kwargs["rsibench_pi_source_identity"] = source_identity
        if _hb.uses_unmounted_sandbox(cfg) and not _hb.uses_e2b(cfg):
            return _infra_error(
                task,
                "Pi source runtime injection is unsupported for the selected "
                "sandbox provider; refusing published-package fallback",
            )

    import_path = adapter.import_path
    if adapter.pi_models_config is not None:
        agent_kwargs["rsibench_pi_models_config"] = adapter.pi_models_config

    if adapter.agent == "pi":
        pi_version = str(cfg.pi_agent_version or "").strip()
        if not pi_version:
            return _infra_error(task, "Pi agent version must be pinned")
        agent_kwargs["version"] = pi_version
        if not _hb.uses_unmounted_sandbox(cfg) and not e2b_runtime_baked:
            package_value = str(cfg.pi_package_root or "").strip()
            if not package_value:
                return _infra_error(task, "Pi requires a pinned offline runtime package root")
            package_root = Path(package_value).resolve()
            if not (package_root / "dist" / "cli.js").is_file():
                return _infra_error(task, f"Pi offline runtime is incomplete: {package_root}")
            source_node = str(cfg.pi_source_node_executable or "").strip()
            try:
                node_executable = (
                    source_node
                    if source_node
                    else resolve_pi_node_executable(package_root)
                )
            except PiResourceInfrastructureError as exc:
                return _infra_error(task, f"Pi runtime resolution failed: {exc}")
            if not Path(node_executable).is_file():
                return _infra_error(
                    task, f"Pi pinned offline runtime Node is missing: {node_executable}"
                )
            agent_kwargs["rsibench_pi_package_root"] = str(package_root)
            agent_kwargs["rsibench_pi_node_executable"] = node_executable
    elif adapter.agent == "claude-code":
        offline_dir = str(cfg.claude_offline_dir or "").strip()
        if not offline_dir:
            executable = str(
                os.environ.get("RSIBENCH_TOOLCHAIN_CLAUDE_CODE_EXECUTABLE", "")
            ).strip()
            if executable:
                offline_dir = str(Path(executable).resolve().parent.parent / "offline")
        version = str(cfg.claude_code_version or "").strip()
        offline_binary = (
            Path(offline_dir) / f"claude-{version}-linux-x64"
            if offline_dir and version
            else None
        )
        offline_available = bool(offline_binary and offline_binary.is_file())
        agent_kwargs["rsibench_claude_offline_dir"] = offline_dir
        agent_kwargs["rsibench_claude_require_offline"] = (
            offline_available or cfg.claude_require_offline
        )
        if version:
            agent_kwargs["version"] = version
    elif adapter.agent == "codex":
        codex_version = str(cfg.codex_version or "").strip()
        if codex_version:
            agent_kwargs["version"] = codex_version
        agent_kwargs["rsibench_codex_executable"] = os.environ.get(
            "RSIBENCH_CODEX_EXECUTABLE", ""
        )
        agent_kwargs["rsibench_codex_code_mode_host_executable"] = os.environ.get(
            "RSIBENCH_CODEX_CODE_MODE_HOST_EXECUTABLE", ""
        )
        agent_kwargs["rsibench_node_executable"] = (
            str(cfg.pi_source_node_executable or "").strip()
            or os.environ.get("RSIBENCH_TOOLCHAIN_NODE_EXECUTABLE", "")
        )

    pi_resource_report: PiResourceReport | None = None
    if adapter.agent == "pi" and not _hb.uses_unmounted_sandbox(cfg):
        try:
            pi_resource_report = _preflight_pi_harness(harness_dir, cfg)
        except PiResourceInfrastructureError as exc:
            return _infra_error(task, f"Pi resource preflight failed: {exc}")

    agent_timeout = cfg.cli_run_timeout
    override_timeout = float(agent_timeout) if agent_timeout else None
    setup_timeout = cfg.cli_setup_timeout
    verifier_timeout = cfg.verifier_timeout
    verifier_max_timeout = cfg.verifier_max_timeout

    trials_dir = Path(cfg.harbor_trials_dir)
    trials_dir.mkdir(parents=True, exist_ok=True)

    mounts = (
        _hb.offline_claude_mounts(cfg)
        if adapter.agent == "claude-code" and not _hb.uses_unmounted_sandbox(cfg)
        else []
    )
    if "rsibench_pi_package_root" in agent_kwargs:
        package_root = Path(agent_kwargs["rsibench_pi_package_root"])
        mount_root = package_root.parents[3]
        mounts.append(
            {
                "type": "bind",
                "source": str(mount_root),
                "target": str(mount_root),
                "read_only": True,
            }
        )
        source_node = Path(
            str(agent_kwargs.get("rsibench_pi_node_executable") or "")
        )
        if bool(cfg.pi_source_commit) and source_node.is_file():
            node_root = source_node.resolve().parents[1]
            mounts.append(
                {
                    "type": "bind",
                    "source": str(node_root),
                    "target": str(node_root),
                    "read_only": True,
                }
            )

    config = hb.TrialConfig(
        task=hb.TaskConfig(path=Path(harbor_dir)),
        trials_dir=trials_dir,
        agent=hb.AgentConfig(
            import_path=import_path,
            model_name=adapter.model_name,
            env=env,
            extra_allowed_hosts=_agent_gateway_hosts(adapter),
            kwargs=agent_kwargs,
            override_timeout_sec=override_timeout,
            override_setup_timeout_sec=(
                float(setup_timeout) if setup_timeout else None
            ),
        ),
        environment=hb.EnvironmentConfig(
            **environment_fields,
            delete=cfg.harbor_delete_environment,
            force_build=cfg.harbor_force_build,
            mounts_json=mounts or None,
            extra_docker_compose=(
                [_BUILTIN_BRIDGE_OVERLAY]
                if not _hb.uses_unmounted_sandbox(cfg)
                and cfg.harbor_reuse_builtin_bridge
                else []
            ),
            override_memory_mb=cfg.harbor_override_memory_mb,
            override_cpus=cfg.harbor_override_cpus,
            override_storage_mb=cfg.harbor_override_storage_mb,
        ),
        verifier=hb.VerifierConfig(
            disable=verification_disabled,
            override_timeout_sec=(
                float(verifier_timeout) if verifier_timeout else None
            ),
            max_timeout_sec=(
                float(verifier_max_timeout) if verifier_max_timeout else None
            ),
        ),
    )

    try:
        with _harbor_claude_base_url(env, adapter.agent == "claude-code"):
            result = _hb.run_trial_sync(hb, config)
    except Exception as exc:
        if pi_resource_report is not None:
            candidate_trial = trials_dir / str(getattr(config, "trial_name", "") or "")
            if candidate_trial.is_dir():
                preserve_pi_activation_report(
                    pi_resource_report,
                    candidate_trial / "agent" / _PI_RESOURCE_ACTIVATION_REPORT,
                )
        detail = f"{type(exc).__name__}: {exc}"
        disposition = classify_failure(detail)
        if disposition is FailureDisposition.TASK_INVALID:
            return ProviderResult(
                task_id=task.task_id,
                reward=0.0,
                passed=0,
                total=0,
                error=f"task invalid: usage policy refusal: {detail}",
                events=[{
                    "kind": "task_invalid",
                    "category": FailureDisposition.TASK_INVALID.value,
                    "detail": detail,
                }],
            )
        if disposition is FailureDisposition.AGENT:
            return ProviderResult(
                task_id=task.task_id,
                reward=0.0,
                passed=0,
                total=0,
                error=None,
                agent_error=f"harbor agent failure: {detail}",
                events=[{
                    "kind": "agent_failure",
                    "category": FailureDisposition.AGENT.value,
                    "detail": f"harbor agent failure: {detail}",
                }],
                mechanism_evidence={
                    "agent_failure": {
                        "category": "context_or_agent_runtime",
                        "detail": f"harbor agent failure: {detail}",
                    }
                },
            )
        return _infra_error(task, f"harbor trial failed: {detail}")

    trial_dir = trials_dir / getattr(result, "trial_name", config.trial_name)
    if pi_resource_report is not None:
        report_path = trial_dir / "agent" / _PI_RESOURCE_ACTIVATION_REPORT
        preserve_pi_activation_report(pi_resource_report, report_path)
    normalized = _hb.normalize_result(
        task, result, reward_key=reward_key, trial_dir=trial_dir, capture=capture,
        require_pi_session=adapter.agent == "pi",
        require_model_patch=require_model_patch,
        verification_disabled=verification_disabled,
    )
    if (
        adapter.agent == "pi"
        and expected_shared_modules is not None
        and normalized.error is None
    ):
        report_path = trial_dir / "agent" / _PI_RESOURCE_ACTIVATION_REPORT
        try:
            runtime_report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return _infra_error(
                task, f"Pi runtime activation report is missing or invalid: {exc}"
            )
        actual = str(runtime_report.get("harness_sha256") or "")
        if actual != expected_shared_modules.harness_sha256:
            return _infra_error(
                task,
                "Pi runtime loaded a different Shared-6 generation: "
                f"expected {expected_shared_modules.harness_sha256}, got "
                f"{actual or 'missing hash'}",
            )
        activation = {
            "agent": "pi",
            "harness_sha256": actual,
            "module_sha256": dict(runtime_report.get("module_sha256") or {}),
            "verified": True,
        }
        post_run_path = trial_dir / "agent" / _PI_RESOURCE_POST_RUN_REPORT
        if post_run_path.is_file():
            try:
                post_run = json.loads(post_run_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                post_run = {}
            post_hash = str(post_run.get("harness_sha256") or "")
            if post_hash and post_hash != actual:
                activation["post_run_harness_sha256"] = post_hash
                activation["task_mutated_harness"] = True
                activation["post_run_module_sha256"] = dict(
                    post_run.get("module_sha256") or {}
                )
        normalized.mechanism_evidence["shared_module_activation"] = activation
    if source_runtime and normalized.error is None:
        source_report = trial_dir / "agent" / "pi-source-runtime.json"
        try:
            installed_source = json.loads(source_report.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return _infra_error(
                task, f"Pi source runtime identity is missing or invalid: {exc}"
            )
        expected_commit = str(cfg.pi_source_commit or "").strip()
        expected_generation = int(cfg.pi_source_generation)
        if (
            _decode_pi_source_commit(installed_source) != expected_commit
            or installed_source.get("generation") != expected_generation
            or installed_source.get("fail_closed") is not True
        ):
            return _infra_error(
                task,
                "Pi source runtime identity mismatch: "
                f"expected commit={expected_commit} generation={expected_generation}",
            )
        normalized.mechanism_evidence["pi_source_runtime"] = {
            "source_commit": expected_commit,
            "generation": expected_generation,
            "bundle_manifest_sha256": installed_source.get(
                "bundle_manifest_sha256"
            ),
            "verified": True,
        }
    return normalized


def _infra_error(task: Task | TaskRecord, msg: str) -> "ProviderResult":
    return ProviderResult(
        task_id=task.task_id,
        reward=0.0, passed=0, total=0, error=msg, tokens=0,
    )


def _agent_harness_error(task: Task | TaskRecord, msg: str) -> "ProviderResult":
    """Return a scored harness/config failure, never an infrastructure retry."""
    return ProviderResult(
        task_id=task.task_id,
        reward=0.0,
        passed=0,
        total=0,
        error=None,
        agent_error=msg,
        events=[{"kind": "agent_failure", "category": "harness", "detail": msg}],
        mechanism_evidence={
            "agent_failure": {"category": "harness", "detail": msg}
        },
    )
