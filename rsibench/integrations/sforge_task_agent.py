"""SForge task-agent execution (EdgeBench).

The EdgeBench counterpart of ``harbor_task_agent.py``. The RSI loop is
unchanged; only the task-agent execution subsystem differs: instead of a native
Harbor ``Trial`` this drives SForge's ``run_agent`` through the selected E2B or
Docker backend. RSIBench contributes only:

  * native SForge adapters for Claude Code, Codex, and Pi that run each
    harness's official CLI and overlay its current harness snapshot into the
    isolated work container; and
  * ``run_sforge_task_agent(harness_dir, task, cfg)`` -- loads the SForge
    ``TaskSpec`` from the vendored task JSON, builds an ``SForgeConfig`` carrying
    the RSIBench endpoint credentials, runs the agent against the external
    ``sforge serve`` judge, and normalizes ``RunResult`` into ``ProviderResult``.

Grading is outsourced to the judge server (held-out judge image + eval_cmd);
reward = ``RunResult.best_score`` (judge-side rescale to [0,1], best-of-all
submissions). A_t injection is bundled into the stop-hook install step (the only
SForge Agent hook with container access), so it requires the SForge stop hook to
be enabled (``sforge_disable_stop_hook=False``).
"""

from __future__ import annotations

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows controller import safety
    fcntl = None  # type: ignore[assignment]
import hashlib
import json
import os
import re
import shlex
import subprocess
import uuid
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from ..agents.base import iter_bundle_files
from ..agents.claude_code import ClaudeCodeAgent as _RSIBenchClaudeCodeSpec
from ..agents.codex import CodexAgent as _RSIBenchCodexSpec
from ..config import RunConfig
from ..failure_policy import (
    TRANSCRIPT_OVERFLOW_MARKER,
    FailureDisposition,
    classify_failure,
)
from ..harness_layout import HarnessLayout
from ..pi_source.evidence import pi_provider_error_summary
from ..providers.base import TaskRecord
from ..task_result import ProviderResult, TrialArtifacts
from ..tasks import Task
from .codex_transport import (
    codex_http_provider_flags,
    codex_uses_local_account,
    resolve_codex_auth_json,
)
from .sforge_claude_runtime import runtime_ensure_command
from .sforge_judge import ensure_local_judge

# SForge keeps its fixed Claude Code Stop hook in user scope; RSIBench stages
# the editable Shared-6 resources only in the project task root.
_HOME = "/home/agent"
_CFG_DIR = f"{_HOME}/.claude"
_CODEX_HOME = "/opt/rsibench-codex-home"
_RUNTIME_ROOT = Path(__file__).resolve().parents[1] / "runtime"
_CODEX_PROXY_SCRIPT = _RUNTIME_ROOT / "codex" / "http_header_proxy.mjs"
# The same guard the Harbor Claude path wraps every invocation in. SForge ran
# ``claude -p`` bare, so a provider that accepts the connection and then never
# streams burned the full API_TIMEOUT_MS (900s) per segment and got resumed:
# three such segments exhausted a 3600s task budget with zero model turns.
_CLAUDE_STREAM_GUARD = _RUNTIME_ROOT / "claude" / "stream_guard.sh"
_CLAUDE_REMOTE_STREAM_GUARD = "/tmp/rsibench-claude-stream-guard.sh"

# Env keys that are credentials/routing (already mapped onto SForgeConfig
# fields); everything else the RSIBench AgentSpec emits (tier aliases, auto
# compaction) rides along as agent_extra_env.
_CRED_ENV_KEYS = {
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_MODEL",
}
_CODEX_CRED_ENV_KEYS = {"OPENAI_API_KEY", "OPENAI_BASE_URL", "CODEX_MODEL"}


# --------------------------------------------------------------------------- #
# Custom SForge agent: overlay the RSIBench harness (A_t) into the work container
# --------------------------------------------------------------------------- #
def _make_rsibench_sforge_agent_cls() -> type:
    """Build ``RSIBenchSforgeClaudeCode`` lazily so the module imports without SForge."""
    from sforge.harness.agent.claude_code import ClaudeCodeAgent as _SforgeClaudeCode

    class RSIBenchSforgeClaudeCode(_SforgeClaudeCode):
        """SForge Claude Code + injected RSIBench harness snapshot (evolvable A_t)."""

        # E2B templates already contain this exact binary. Official Docker work
        # images do not, so the same command verifies E2B and installs only when
        # a plain Docker image is missing the pinned runtime.
        install_cmds = [runtime_ensure_command()]

        def __init__(
            self,
            config: Any,
            *,
            rsibench_harness_dir: Any = None,
        ) -> None:
            super().__init__(config)
            self._guard_installed = False
            self._guard_segment = 0
            self._harness_dir = (
                Path(rsibench_harness_dir) if rsibench_harness_dir else None
            )

        # The only SForge Agent hook that runs inside the container after install
        # and before the agent runs. Install the SForge stop hook first (never
        # stop), then overlay the harness bundle.
        def install_stop_hook(self, backend, handle, log_dir, logger) -> None:
            super().install_stop_hook(backend, handle, log_dir, logger)
            self._inject_stream_guard(backend, handle, logger)
            self._inject_harness(backend, handle, log_dir, logger)

        def _inject_stream_guard(self, backend, handle, logger) -> None:
            """Stage the stream guard so a silent provider cannot burn a segment."""
            if not _CLAUDE_STREAM_GUARD.is_file():
                raise RuntimeError(
                    f"Claude stream guard is missing: {_CLAUDE_STREAM_GUARD}"
                )
            remote = PurePosixPath(_CLAUDE_REMOTE_STREAM_GUARD)
            backend.copy_to_container(handle, _CLAUDE_STREAM_GUARD, remote)
            backend.exec_run(
                handle,
                f"chmod 0755 {shlex.quote(str(remote))}",
                user="root",
            )
            self._guard_installed = True
            if logger:
                logger.info("Installed Claude Code stream guard at %s", remote)

        def format_run_cmd(self, prompt_path, **kwargs) -> str:
            """Wrap the official invocation in the stream guard.

            SForge's own ``run_cmd``/``resume_cmd`` are preserved verbatim inside
            the wrapper, so the agent contract is unchanged: only the transport
            supervision is added. Each segment gets its own guard log because the
            guard decides "no model response yet" by scanning that log, and a log
            shared with a previous segment would carry stale assistant rows.
            """
            cmd = super().format_run_cmd(prompt_path, **kwargs)
            if not self._guard_installed:
                return cmd
            index = self._guard_segment
            self._guard_segment = index + 1
            guard_log = f"/tmp/rsibench-claude-stream.{index:03d}.log"
            # The guard materializes its prompt from stdin, which SForge does not
            # provide (the CLI reads the prompt file itself), so close it
            # immediately. ``2>&1`` is load-bearing: the guard announces a stall
            # on its own stderr, and that marker is the only trace of a killed
            # segment in the transcript ``_stalled_rollout_failure`` reads.
            return (
                f"{shlex.quote(_CLAUDE_REMOTE_STREAM_GUARD)} "
                f"{shlex.quote(guard_log)} "
                f"/bin/bash -c {shlex.quote(cmd)} </dev/null 2>&1"
            )

        def _inject_harness(self, backend, handle, log_dir, logger) -> None:
            hd = self._harness_dir
            if hd is None or not hd.is_dir():
                return
            root_result = backend.exec_run(
                handle,
                'printf %s "${SFORGE_PATCH_DIR:-/app}"',
                user="agent",
            )
            task_root = str(getattr(root_result, "output", "") or "/app").strip()
            if not task_root.startswith("/"):
                raise ValueError(
                    f"invalid SForge task root for Claude Code: {task_root!r}"
                )
            local_work_root = PurePosixPath(_RSIBenchClaudeCodeSpec.work_dir)
            log_dir = Path(log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            for index, bundle in enumerate(
                _RSIBenchClaudeCodeSpec().bundle_files(hd)
            ):
                declared = PurePosixPath(bundle.container_path)
                try:
                    relative = declared.relative_to(local_work_root)
                except ValueError as exc:
                    raise ValueError(
                        f"Claude Code bundle destination escapes work root: {declared}"
                    ) from exc
                destination = PurePosixPath(task_root) / relative
                backend.exec_run(
                    handle,
                    f"mkdir -p {shlex.quote(str(destination.parent))}",
                    user="root",
                )
                temporary = log_dir / f"_claude_at_{index}"
                temporary.write_text(bundle.text, encoding="utf-8")
                backend.copy_to_container(handle, temporary, destination)
                if bundle.executable:
                    backend.exec_run(
                        handle,
                        f"chmod 0755 {shlex.quote(str(destination))}",
                        user="root",
                    )
            backend.exec_run(
                handle,
                f"chown -R agent {shlex.quote(task_root)} {_CFG_DIR} "
                "2>/dev/null || true",
                user="root",
            )
            if logger:
                logger.info(
                    "Injected native Claude Code Shared-6 harness from %s into %s",
                    hd,
                    task_root,
                )

    return RSIBenchSforgeClaudeCode


def _make_rsibench_sforge_codex_cls() -> type:
    """Build a native Codex adapter for SForge's generic Agent contract."""
    from sforge.harness.agent.base import Agent as _SforgeAgent

    class RSIBenchSforgeCodex(_SforgeAgent):
        """Pinned official Codex CLI + project-native Shared-6 resources."""

        name = "codex"
        # The exact locked artifacts are copied in install_stop_hook, the first
        # SForge setup hook with access to the live work container.
        install_cmds: list[str] = []
        run_cmd = ""
        resume_cmd = None
        api_key_env = "OPENAI_API_KEY"
        api_base_env = "OPENAI_BASE_URL"
        model_env = "CODEX_MODEL"

        def __init__(
            self,
            config: Any,
            *,
            rsibench_harness_dir: Any,
            rsibench_codex_executable: Any,
            rsibench_codex_code_mode_host_executable: Any,
            rsibench_node_executable: Any,
        ) -> None:
            super().__init__(config)
            self._harness_dir = Path(rsibench_harness_dir)
            self._codex_executable = Path(rsibench_codex_executable)
            self._code_mode_host = Path(
                rsibench_codex_code_mode_host_executable
            )
            self._node_executable = Path(rsibench_node_executable)
            self._task_root: str | None = None
            # A ChatGPT-login run must have exactly one owner of auth.json.
            # In this mode we stage the controller's login into this one
            # sandbox and invoke the official Codex CLI directly; no API key
            # or RSIBench HTTP bridge is used.
            self._local_account = codex_uses_local_account()
            self._auth_json = (
                resolve_codex_auth_json() if self._local_account else None
            )

        @staticmethod
        def _require_artifact(path: Path, label: str) -> Path:
            if not path.is_file():
                raise FileNotFoundError(
                    f"pinned {label} is missing; prepare toolchain.lock.json: "
                    f"{path}"
                )
            return path.resolve()

        def _install_runtime(self, backend, handle, log_dir, logger) -> None:
            del log_dir
            codex = self._require_artifact(
                self._codex_executable, "Codex executable"
            )
            code_mode = self._require_artifact(
                self._code_mode_host, "Codex code-mode host"
            )
            node = self._require_artifact(self._node_executable, "Node executable")
            run_owner: str | None = None
            if self._local_account:
                owner_result = backend.exec_run(handle, "id -u; id -g")
                owner_status = int(
                    getattr(owner_result, "exit_code", 0) or 0
                )
                owner_parts = str(
                    getattr(owner_result, "output", "") or ""
                ).splitlines()
                if (
                    owner_status != 0
                    or len(owner_parts) != 2
                    or any(not value.isdigit() for value in owner_parts)
                ):
                    raise RuntimeError(
                        "failed to resolve the SForge sandbox run UID/GID for Codex"
                    )
                run_owner = f"{owner_parts[0]}:{owner_parts[1]}"
            uploads = [
                (codex, "/tmp/rsibench-codex"),
                (code_mode, "/tmp/rsibench-codex-code-mode-host"),
                (node, "/tmp/rsibench-codex-node"),
            ]
            if self._local_account:
                auth = self._auth_json
                if auth is None:
                    raise ValueError("local Codex mode resolved no auth.json")
                uploads.append((auth, "/tmp/rsibench-codex-auth.json"))
                config = auth.parent / "config.toml"
                if config.is_file():
                    uploads.append((config, "/tmp/rsibench-codex-config.toml"))
            else:
                proxy = self._require_artifact(
                    _CODEX_PROXY_SCRIPT, "Codex HTTP bridge"
                )
                uploads.append(
                    (proxy, "/tmp/rsibench-codex-http-header-proxy.mjs")
                )
            for source, destination in uploads:
                backend.copy_to_container(handle, source, PurePosixPath(destination))
            command = (
                "set -euo pipefail; "
                "install -m 0755 /tmp/rsibench-codex /usr/local/bin/codex; "
                "install -m 0755 /tmp/rsibench-codex-code-mode-host "
                "/usr/local/bin/codex-code-mode-host; "
                "chmod 0755 /tmp/rsibench-codex-node; "
                "/usr/local/bin/codex --version | grep -F 'codex-cli 0.147.0'; "
                "/usr/local/bin/codex-code-mode-host --help >/dev/null; "
            )
            if self._local_account:
                if run_owner is None:
                    raise AssertionError("local Codex mode has no sandbox run owner")
                run_uid, run_gid = run_owner.split(":", 1)
                command += (
                    f"install -d -m 0700 -o {run_uid} -g {run_gid} "
                    f"{_CODEX_HOME}; "
                    f"install -m 0600 -o {run_uid} -g {run_gid} "
                    "/tmp/rsibench-codex-auth.json "
                    f"{_CODEX_HOME}/auth.json; "
                    "if test -s /tmp/rsibench-codex-config.toml; then "
                    f"install -m 0600 -o {run_uid} -g {run_gid} "
                    "/tmp/rsibench-codex-config.toml "
                    f"{_CODEX_HOME}/config.toml; fi"
                )
            else:
                command += "test -s /tmp/rsibench-codex-http-header-proxy.mjs"
            result = backend.exec_run(handle, command, user="root")
            if int(getattr(result, "exit_code", 0) or 0) != 0:
                detail = str(getattr(result, "output", "") or "")[-4000:]
                raise RuntimeError(f"Codex SForge runtime install failed: {detail}")
            if logger:
                logger.info("Installed pinned Codex 0.147.0 runtime")

        def _inject_harness(self, backend, handle, log_dir, logger) -> None:
            root_result = backend.exec_run(
                handle,
                'printf %s "${SFORGE_PATCH_DIR:-/app}"',
                user="agent",
            )
            task_root = str(getattr(root_result, "output", "") or "/app").strip()
            if not task_root.startswith("/"):
                raise ValueError(f"invalid SForge task root for Codex: {task_root!r}")
            # Task images may expose a task-specific patch root while SForge's
            # generic default is /app. Reuse the probed root for Codex exec.
            self._task_root = task_root
            local_work_root = PurePosixPath(_RSIBenchCodexSpec.work_dir)
            log_dir = Path(log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            for index, bundle in enumerate(
                _RSIBenchCodexSpec().bundle_files(self._harness_dir)
            ):
                declared = PurePosixPath(bundle.container_path)
                try:
                    relative = declared.relative_to(local_work_root)
                except ValueError as exc:
                    raise ValueError(
                        f"Codex bundle destination escapes work root: {declared}"
                    ) from exc
                destination = PurePosixPath(task_root) / relative
                backend.exec_run(
                    handle,
                    f"mkdir -p {shlex.quote(str(destination.parent))}",
                    user="root",
                )
                temporary = log_dir / f"_codex_at_{index}"
                temporary.write_text(bundle.text, encoding="utf-8")
                backend.copy_to_container(handle, temporary, destination)
                if bundle.executable:
                    backend.exec_run(
                        handle,
                        f"chmod 0755 {shlex.quote(str(destination))}",
                        user="root",
                    )
            backend.exec_run(
                handle,
                f"chown -R agent {shlex.quote(task_root)} 2>/dev/null || true",
                user="root",
            )
            if logger:
                logger.info(
                    "Injected native Codex Shared-6 harness from %s into %s",
                    self._harness_dir,
                    task_root,
                )

        def _start_http_bridge(self, backend, handle) -> None:
            # Sandbox command sessions can reap background children when the
            # exec request closes. Start the proxy via detached execution and
            # probe it in a separate request.
            launch = (
                "set -eu; "
                "test -n \"${OPENAI_BASE_URL:-}\"; "
                "if test -s /tmp/rsibench-codex-http-header-proxy.pid; then "
                "kill $(cat /tmp/rsibench-codex-http-header-proxy.pid) "
                "2>/dev/null || true; fi; "
                "RSIBENCH_CODEX_UPSTREAM=\"$OPENAI_BASE_URL\" "
                "RSIBENCH_CODEX_UPSTREAM_MODEL=\"${CODEX_MODEL:-}\" "
                "nohup /tmp/rsibench-codex-node "
                "/tmp/rsibench-codex-http-header-proxy.mjs </dev/null "
                ">/tmp/rsibench-codex-http-header-proxy.log 2>&1 & "
                "echo $! >/tmp/rsibench-codex-http-header-proxy.pid"
            )
            backend.exec_run(handle, launch, user="agent", detach=True)
            probe = (
                "for attempt in 1 2 3 4 5 6 7 8 9 10; do "
                "/tmp/rsibench-codex-node -e "
                "\"fetch('http://127.0.0.1:18992/health')"
                ".then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))\" "
                "&& exit 0; sleep 0.2; done; "
                "cat /tmp/rsibench-codex-http-header-proxy.log >&2; exit 1"
            )
            result = backend.exec_run(handle, probe, user="agent")
            if int(getattr(result, "exit_code", 0) or 0) != 0:
                detail = str(getattr(result, "output", "") or "")[-4000:]
                raise RuntimeError(f"Codex HTTP bridge failed to start: {detail}")

        def install_stop_hook(self, backend, handle, log_dir, logger) -> None:
            # Codex has no SForge-specific stop-hook API. This setup hook still
            # installs its pinned official runtime and project-native harness.
            self._install_runtime(backend, handle, log_dir, logger)
            self._inject_harness(backend, handle, log_dir, logger)
            if not self._local_account:
                self._start_http_bridge(backend, handle)

        def format_run_cmd(
            self,
            prompt_path,
            *,
            model=None,
            cwd="",
            internet=True,
            resume=False,
        ) -> str:
            del internet, resume
            effective = str(model or self._config.agent_model or "").strip()
            model_flag = f" --model {shlex.quote(effective)}" if effective else ""
            run_root = self._task_root or str(cwd or "/app")
            if self._local_account:
                # Native ChatGPT OAuth mode: auth.json/config.toml are staged by
                # _install_runtime. Explicitly remove API routing variables so
                # a stale sandbox environment cannot silently switch transport.
                return (
                    f"export CODEX_HOME={_CODEX_HOME}; "
                    "unset OPENAI_API_KEY OPENAI_BASE_URL; "
                    f"cd {shlex.quote(run_root)} && "
                    "codex exec --json --dangerously-bypass-approvals-and-sandbox "
                    "--dangerously-bypass-hook-trust "
                    f"{model_flag} "
                    f'"$(cat {shlex.quote(str(prompt_path))})"'
                )
            return (
                f"cd {shlex.quote(run_root)} && "
                "codex exec --json --dangerously-bypass-approvals-and-sandbox "
                "--dangerously-bypass-hook-trust "
                f"{codex_http_provider_flags()}{model_flag} "
                f'"$(cat {shlex.quote(str(prompt_path))})"'
            )

    return RSIBenchSforgeCodex


def _make_rsibench_sforge_pi_cls() -> type:
    """Build a native Pi adapter for SForge's generic Agent contract."""
    from sforge.harness.agent.base import Agent as _SforgeAgent

    class RSIBenchSforgePi(_SforgeAgent):
        name = "pi"
        install_cmds = [
            (
                "sudo -E bash -c 'NODE_MIRROR=${SFORGE_NODEJS_MIRROR_URL:-"
                "https://nodejs.org/dist} && curl -fsSL "
                "$NODE_MIRROR/v22.19.0/node-v22.19.0-linux-x64.tar.xz | "
                "tar -xJ -C /usr/local --strip-components=1'"
            ),
            (
                "sudo -E npm install -g --ignore-scripts "
                "@earendil-works/pi-coding-agent@0.82.1"
            ),
        ]
        run_cmd = ""
        # Pi owns its internal turn loop. SForge's automatic CLI relaunch loop
        # can amplify a deterministic setup failure into 100 identical calls.
        resume_cmd = None
        api_key_env = "RSIBENCH_PI_API_KEY"
        api_base_env = None
        model_env = None

        def __init__(
            self,
            config: Any,
            *,
            rsibench_harness_dir: Any,
            rsibench_models_config: dict[str, Any],
            rsibench_pi_source_bundle: Any = None,
            rsibench_pi_source_identity: dict[str, Any] | None = None,
        ) -> None:
            super().__init__(config)
            self._harness_dir = Path(rsibench_harness_dir)
            self._models_config = rsibench_models_config
            self._source_bundle = (
                Path(rsibench_pi_source_bundle)
                if rsibench_pi_source_bundle is not None
                else None
            )
            self._source_identity = rsibench_pi_source_identity
            if self._source_bundle is not None:
                # Source evolution must never install the published package
                # before replacing it. The exact local bundle is uploaded and
                # installed in install_stop_hook, the first SForge hook with a
                # live work container.
                self.install_cmds = []

        def _install_source_runtime(self, backend, handle, log_dir, logger) -> None:
            from .harbor_task_agent import _decode_pi_source_commit

            bundle = self._source_bundle
            identity = self._source_identity
            if bundle is None:
                if identity is not None:
                    raise ValueError("Pi source identity has no local runtime bundle")
                return
            if not isinstance(identity, dict) or identity.get("fail_closed") is not True:
                raise ValueError(
                    "Pi source runtime identity is missing or not fail-closed"
                )
            manifest = bundle / "manifest.json"
            if not manifest.is_file():
                raise FileNotFoundError(
                    f"Pi source runtime manifest is missing: {manifest}"
                )
            log_dir = Path(log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            remote = PurePosixPath("/tmp/rsibench-pi-source")
            backend.exec_run(handle, f"mkdir -p {remote}", user="root")
            for source in sorted(bundle.iterdir()):
                if source.is_file():
                    backend.copy_to_container(handle, source, remote / source.name)

            node = identity.get("node_runtime") or {}
            packages = identity.get("packages") or []
            runtime = identity.get("runtime_archive") or {}
            if (
                not isinstance(node, dict)
                or not isinstance(packages, list)
                or not packages
                or not isinstance(runtime, dict)
            ):
                raise ValueError(
                    "Pi source runtime identity has no Node/package inventory"
                )
            inventory = [node, runtime, *packages]
            checks: list[str] = []
            for item in inventory:
                if not isinstance(item, dict):
                    raise ValueError("invalid Pi source runtime inventory entry")
                name = str(item.get("file") or "")
                digest = str(item.get("sha256") or "")
                if not name or not re.fullmatch(r"[A-Za-z0-9._+-]+", name):
                    raise ValueError(f"invalid Pi source runtime filename: {name!r}")
                if not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError(
                        f"invalid Pi source runtime digest for {name}"
                    )
                checks.append(f"{digest}  {remote / name}")
            node_file = shlex.quote(str(remote / str(node["file"])))
            runtime_file = shlex.quote(str(remote / str(runtime["file"])))
            source_commit = _decode_pi_source_commit(identity)
            expected_commit = shlex.quote(source_commit)
            expected_generation = int(identity.get("generation", -1))
            if expected_generation < 0 or expected_commit == "''":
                raise ValueError("invalid Pi source commit/generation identity")
            checks_file = log_dir / "_pi_source_sha256sums.txt"
            checks_file.write_text("\n".join(checks) + "\n", encoding="utf-8")
            backend.copy_to_container(
                handle, checks_file, remote / "sha256sums.txt"
            )
            identity_file = log_dir / "_pi_source_identity.json"
            identity_file.write_text(
                json.dumps(identity, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            backend.copy_to_container(
                handle, identity_file, remote / "identity.json"
            )
            command = (
                "set -euo pipefail; "
                f"sha256sum -c {remote / 'sha256sums.txt'}; "
                "rm -rf /opt/rsibench-node /opt/rsibench-pi; "
                "mkdir -p /opt/rsibench-node /opt/rsibench-pi; "
                f"tar -xzf {node_file} -C /opt/rsibench-node --strip-components=1; "
                f"tar -xzf {runtime_file} -C /opt/rsibench-pi; "
                "test -f /opt/rsibench-pi/node_modules/@earendil-works/"
                "pi-coding-agent/dist/cli.js; "
                "printf '%s\\n' '#!/bin/sh' "
                "'exec /opt/rsibench-node/bin/node /opt/rsibench-pi/"
                "node_modules/@earendil-works/pi-coding-agent/dist/cli.js \"$@\"' "
                "> /usr/local/bin/pi; chmod 0755 /usr/local/bin/pi; "
                "pi --version | grep -F '0.82.1'; "
                f"install -m 0444 {remote / 'identity.json'} "
                "/opt/rsibench-pi/source-runtime-identity.json; "
                "test \"$(/opt/rsibench-node/bin/node -e "
                + shlex.quote(
                    "const i=require(process.argv[1]);"
                    "process.stdout.write((i.source_commit_chars||[]).join('')"
                    "||(i.source_commit||''))"
                )
                + " /opt/rsibench-pi/source-runtime-identity.json)\" = "
                f"{expected_commit}"
            )
            result = backend.exec_run(handle, command, user="root")
            exit_code = int(getattr(result, "exit_code", 0) or 0)
            if exit_code != 0:
                detail = str(getattr(result, "output", "") or "")[-4000:]
                raise RuntimeError(
                    f"Pi source SForge runtime install failed ({exit_code}): {detail}"
                )
            if logger:
                logger.info(
                    "Installed local Pi source runtime commit=%s generation=%s",
                    source_commit,
                    expected_generation,
                )

        def install_stop_hook(self, backend, handle, log_dir, logger) -> None:
            """Inject native project resources at SForge's setup hook."""
            self._install_source_runtime(backend, handle, log_dir, logger)
            workspace = self._harness_dir / "workspace"
            if not workspace.is_dir():
                workspace = self._harness_dir
            owner_result = backend.exec_run(handle, "id -u; id -g")
            owner_status = int(getattr(owner_result, "exit_code", 0) or 0)
            owner_parts = str(
                getattr(owner_result, "output", "") or ""
            ).splitlines()
            if (
                owner_status != 0
                or len(owner_parts) != 2
                or any(not value.isdigit() for value in owner_parts)
            ):
                raise RuntimeError(
                    "failed to resolve the SForge sandbox run UID/GID"
                )
            run_owner = f"{owner_parts[0]}:{owner_parts[1]}"
            root_result = backend.exec_run(
                handle,
                'printf %s "${SFORGE_PATCH_DIR:-/app}"',
                user="agent",
            )
            task_root = str(getattr(root_result, "output", "") or "/app").strip()
            if not task_root.startswith("/"):
                raise ValueError(f"invalid SForge task root for Pi: {task_root!r}")
            log_dir = Path(log_dir)

            for source in iter_bundle_files(workspace):
                relative = source.relative_to(workspace).as_posix()
                destination = PurePosixPath(task_root) / relative
                backend.exec_run(
                    handle,
                    f"mkdir -p {shlex.quote(str(destination.parent))}",
                    user="root",
                )
                temporary = log_dir / f"_pi_at_{relative.replace('/', '_')}"
                temporary.parent.mkdir(parents=True, exist_ok=True)
                temporary.write_bytes(source.read_bytes())
                backend.copy_to_container(handle, temporary, destination)

            models_path = log_dir / "_pi_models.json"
            models_path.write_text(json.dumps(self._models_config, indent=2))
            backend.exec_run(handle, f"mkdir -p {_HOME}/.pi/agent", user="root")
            backend.copy_to_container(
                handle,
                models_path,
                PurePosixPath(f"{_HOME}/.pi/agent/models.json"),
            )
            ownership_result = backend.exec_run(
                handle,
                "mkdir -p /logs/agent/pi/sessions && "
                f"chmod a+rx {_HOME} && "
                f"chmod -R a+rX {shlex.quote(task_root)}/.pi {_HOME}/.pi && "
                "chmod -R a+rwX /logs/agent && "
                f"chown -R {run_owner} {shlex.quote(task_root)} "
                f"{_HOME} /logs/agent",
                user="root",
            )
            if int(getattr(ownership_result, "exit_code", 0) or 0) != 0:
                detail = str(
                    getattr(ownership_result, "output", "") or ""
                )[-4000:]
                raise RuntimeError(
                    "Pi SForge runtime ownership setup failed: " + detail
                )
            if logger:
                logger.info(
                    "Injected native Pi harness (A_t) from %s into %s",
                    self._harness_dir,
                    task_root,
                )

        def format_run_cmd(
            self,
            prompt_path,
            *,
            model=None,
            cwd="",
            internet=True,
            resume=False,
        ) -> str:
            del cwd, internet
            effective = str(model or self._config.agent_model or "")
            if "/" not in effective:
                raise ValueError("Pi SForge model must be provider/model")
            provider, model_id = effective.split("/", 1)
            instruction = (
                '"Continue working on the task, verify the result, and submit it."'
                if resume
                else f'"$(cat {shlex.quote(str(prompt_path))})"'
            )
            continuation = "--continue " if resume else ""
            # ``message_update`` re-serializes the entire accumulated assistant
            # message on every streamed delta, so a single long answer costs
            # O(n^2) bytes. Terminal-error parsing uses ``message_end``, so
            # filter ``message_update`` with ``--line-buffered``.
            return (
                f"export HOME={_HOME}; "
                f"export PI_CODING_AGENT_DIR={_HOME}/.pi/agent; "
                f"test -r {_HOME}/.pi/agent/models.json; "
                "mkdir -p /logs/agent/pi/sessions && "
                "pi --print --mode json "
                "--session-dir /logs/agent/pi/sessions "
                f"{continuation}--provider {shlex.quote(provider)} "
                f"--model {shlex.quote(model_id)} --approve {instruction} "
                "2>&1 </dev/null "
                "| grep --line-buffered -v '\"type\":\"message_update\"'"
            )

    return RSIBenchSforgePi


try:  # pragma: no cover - depends on SForge being importable
    RSIBenchSforgeClaudeCode = _make_rsibench_sforge_agent_cls()
except ImportError:
    RSIBenchSforgeClaudeCode = None  # type: ignore[assignment]

try:  # pragma: no cover - depends on SForge being importable
    RSIBenchSforgeCodex = _make_rsibench_sforge_codex_cls()
except ImportError:
    RSIBenchSforgeCodex = None  # type: ignore[assignment]

try:  # pragma: no cover - depends on SForge being importable
    RSIBenchSforgePi = _make_rsibench_sforge_pi_cls()
except ImportError:
    RSIBenchSforgePi = None  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def _err(task: Task | TaskRecord, msg: str) -> ProviderResult:
    return ProviderResult(
        task_id=task.task_id,
        reward=0.0,
        passed=0,
        total=0,
        error=msg,
        tokens=0,
    )


_MODEL_API_STATUS = re.compile(
    r"(?:api\s+error|unknownapierror|http|status(?:\s+code)?)\s*[:=]?\s*"
    r"(400|401|403|404|408|409|425|429|500|502|503|504)\b",
    re.IGNORECASE,
)
_FATAL_MODEL_STATUSES = {400, 401, 403, 404}
_TRANSIENT_MODEL_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504}


def _agent_failure(task: Task | TaskRecord, detail: str, *, reward: float = 0.0) -> ProviderResult:
    return ProviderResult(
        task_id=task.task_id,
        reward=max(0.0, min(1.0, float(reward))),
        passed=0,
        total=1,
        error=None,
        agent_error=detail,
        tokens=0,
        mechanism_evidence={
            "agent_failure": {"detail": detail, "retryable": False}
        },
    )


def _exception_result(task: Task | TaskRecord, exc: BaseException) -> ProviderResult:
    """Preserve agent failures while keeping tagged E2B failures auditable."""
    detail = f"{type(exc).__name__}: {exc}"
    if classify_failure(detail) is FailureDisposition.AGENT:
        return _agent_failure(task, f"SForge agent failure: {detail}")
    return _err(task, f"sforge run_agent failed: {detail}")


def _error_text(value: Any) -> list[str]:
    """Flatten structured error fields without stringifying containers."""
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        return [part for item in value for part in _error_text(item)]
    if isinstance(value, dict):
        parts: list[str] = []
        for key, item in value.items():
            values = _error_text(item)
            parts.extend(f"{key}={part}" for part in values)
        return parts
    if value is not None and not isinstance(value, (bool, int, float)):
        rendered = str(value).strip()
        return [rendered] if rendered else []
    if value is not None:
        return [str(value)]
    return []


def _terminal_agent_error_from_lines(lines: Iterable[str]) -> str | None:
    """Extract terminal Claude Code, Codex, or Pi errors from JSONL/plain lines."""
    structured_any = False
    plain_lines: list[str] = []
    terminal_results: list[dict[str, Any]] = []
    codex_terminal: tuple[str, str] | None = None
    pi_terminal: dict[str, Any] | None = None
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except (json.JSONDecodeError, TypeError):
            plain_lines.append(stripped)
            continue
        if not isinstance(row, dict):
            continue
        structured_any = True
        if row.get("type") == "result":
            terminal_results.append(row)
        elif row.get("type") == "message_end":
            # Pi's own JSON event stream.
            message = row.get("message")
            if isinstance(message, dict) and message.get("role") == "assistant":
                pi_terminal = message
        elif row.get("type") == "turn.completed":
            codex_terminal = ("completed", "")
        elif row.get("type") in {"turn.failed", "error"}:
            rendered = " | ".join(
                dict.fromkeys(
                    _error_text(row.get("error"))
                    + _error_text(row.get("message"))
                )
            )
            codex_terminal = (
                "failed",
                rendered or "no error detail was emitted",
            )

    # SForge can concatenate several Claude auto-resume segments. Earlier
    # segments may end in a transient API error and later recover, so only the
    # final terminal result determines whether the complete run failed.
    if terminal_results:
        final = terminal_results[-1]
        if final.get("is_error") is not True:
            return None
        terminal_errors: list[str] = []
        for key in ("result", "error", "errors"):
            terminal_errors.extend(_error_text(final.get(key)))
        rendered = " | ".join(dict.fromkeys(terminal_errors))
        if not rendered:
            rendered = "no error detail was emitted"
        return f"Claude Code terminal error: {rendered}"

    if codex_terminal is not None:
        status, rendered = codex_terminal
        if status == "completed":
            return None
        return f"Codex terminal error: {rendered}"

    # Only the last assistant message decides a Pi run.
    if pi_terminal is not None:
        return pi_provider_error_summary(pi_terminal)

    # Retain plain fallback only when no structured JSON objects appeared at all.
    if not structured_any and plain_lines:
        return "\n".join(plain_lines)
    return None


def _terminal_agent_error(detail: str) -> str | None:
    """Extract terminal Claude Code, Codex, or Pi errors from structured output.

    Tool results and task documents routinely contain strings such as
    ``HTTP 503`` or ``status: 404``. Treating the complete transcript as an
    exception message therefore creates false infrastructure failures. Claude
    Code reports an actual terminal failure in a ``type=result`` row with
    ``is_error=true``; Codex reports it via ``turn.failed``/``error``; Pi
    reports it in its final assistant ``message_end``; plain non-JSON output
    remains supported for older runtimes and direct exception strings.
    """
    return _terminal_agent_error_from_lines(detail.splitlines())


def _stalled_rollout_failure(trial_dir: Path | None) -> str | None:
    """Detect a rollout whose every agent segment ended in a provider stall.

    ``run_agent`` returns only a bounded transcript tail, so the ``type=result``
    rows of an early segment are routinely outside it. The on-disk log is
    therefore the complete record of how each segment settled. Returns the
    terminal detail only when *every* terminal row is an error whose disposition
    is already infrastructure. A single clean segment means the model was
    running and the timeout is a real budget exhaustion, which stays AGENT.
    """
    path = Path(trial_dir) / "agent_output.txt" if trial_dir is not None else None
    if path is None or not path.is_file():
        return None
    terminal_results: list[dict[str, Any]] = []
    guard_stall: str | None = None
    try:
        with path.open(errors="replace") as stream:
            for line in stream:
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("APIResponseStalledError:"):
                    guard_stall = stripped
                    continue
                try:
                    row = json.loads(stripped)
                except (json.JSONDecodeError, TypeError):
                    continue
                if isinstance(row, dict) and row.get("type") == "result":
                    terminal_results.append(row)
    except OSError:
        return None
    if not terminal_results:
        return guard_stall
    if any(row.get("is_error") is not True for row in terminal_results):
        return None
    errors: list[str] = []
    for key in ("result", "error", "errors"):
        errors.extend(_error_text(terminal_results[-1].get(key)))
    rendered = " | ".join(dict.fromkeys(errors)) or "no error detail was emitted"
    detail = f"Claude Code terminal error: {rendered}"
    if classify_failure(detail) in {
        FailureDisposition.INFRA_RETRYABLE,
        FailureDisposition.INFRA_FATAL,
        FailureDisposition.PROVIDER_API_429,
        FailureDisposition.PROVIDER_TPM_LIMIT,
        FailureDisposition.PROVIDER_STREAM_ERROR,
    }:
        return detail
    return None


def _settled_on_output_truncation(trial_dir: Path | None) -> str | None:
    """Detect a Pi rollout that gave up on a length-truncated final response."""
    path = Path(trial_dir) / "agent_output.txt" if trial_dir is not None else None
    if path is None or not path.is_file():
        return None
    settled = False
    final_assistant: dict[str, Any] | None = None
    try:
        with path.open(errors="replace") as stream:
            for line in stream:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(row, dict):
                    continue
                if row.get("type") == "agent_settled":
                    settled = True
                    continue
                if row.get("type") != "message_end":
                    continue
                message = row.get("message")
                if isinstance(message, dict) and message.get("role") == "assistant":
                    final_assistant = message
    except OSError:
        return None
    if not settled or final_assistant is None:
        return None
    if str(final_assistant.get("stopReason") or "").strip().lower() != "length":
        return None
    usage = final_assistant.get("usage")
    output_tokens = 0
    if isinstance(usage, dict):
        try:
            output_tokens = int(usage.get("output") or 0)
        except (TypeError, ValueError):
            output_tokens = 0
    if output_tokens > 0:
        return None
    return (
        "SForge agent output length exceeded: the task-agent settled on a "
        "length-truncated response that produced no output tokens and no "
        "submission"
    )


def _attach_backend_events(result: ProviderResult, backend: Any) -> ProviderResult:
    drain = getattr(backend, "drain_provider_events", None)
    if callable(drain):
        result.events.extend(drain())
    return result


def _run_result_failure(
    result: Any, *, trial_dir: Path | None = None
) -> tuple[str, str] | None:
    """Return (owner, detail) for a failed SForge run."""
    transcript = str(getattr(result, "agent_output", "") or "").strip()
    detail = _terminal_agent_error(transcript) if transcript else None
    if detail is None and trial_dir is not None:
        output_path = Path(trial_dir) / "agent_output.txt"
        if output_path.is_file():
            try:
                with output_path.open(errors="replace") as stream:
                    detail = _terminal_agent_error_from_lines(stream)
            except OSError:
                detail = None
    if not detail:
        return None

    # Backend errors are tagged before SForge catches them. Check this before
    # status parsing because a stale sandbox carries status_code=404 but is a
    # retryable lifecycle failure, not a model configuration error.
    if "SForge E2B operation failed" in detail:
        return "infra", detail
    # The patched agent loop aborted a runaway transcript. It is owned by
    # infrastructure, not scored as a model outcome, and must be resolved before
    # status parsing so its byte counts cannot be read as a provider status.
    if TRANSCRIPT_OVERFLOW_MARKER in detail.lower():
        return "infra", detail
    disposition = classify_failure(detail)
    if disposition is FailureDisposition.AGENT:
        return "agent", detail

    # A Pi summary is already normalized and credential-safe, and every marker it
    # emits is classified explicitly.
    if detail.startswith("Pi provider response error:") and disposition in {
        FailureDisposition.TASK_INVALID,
        FailureDisposition.INFRA_RETRYABLE,
        FailureDisposition.INFRA_FATAL,
        FailureDisposition.PROVIDER_API_429,
        FailureDisposition.PROVIDER_TPM_LIMIT,
        FailureDisposition.PROVIDER_STREAM_ERROR,
    }:
        return "infra", detail

    match = _MODEL_API_STATUS.search(detail)
    if match:
        status = int(match.group(1))
        if status in _FATAL_MODEL_STATUSES:
            return "infra", f"SForge model/API fatal HTTP {status}; original={detail}"
        if status in _TRANSIENT_MODEL_STATUSES:
            return (
                "infra",
                f"SForge model/API transient HTTP {status}; original={detail}",
            )
    if disposition in {
        FailureDisposition.TASK_INVALID,
        FailureDisposition.INFRA_RETRYABLE,
        FailureDisposition.INFRA_FATAL,
        FailureDisposition.PROVIDER_API_429,
        FailureDisposition.PROVIDER_TPM_LIMIT,
        FailureDisposition.PROVIDER_STREAM_ERROR,
    }:
        return "infra", detail
    if detail.startswith(
        (
            "Claude Code terminal error:",
            "Codex terminal error:",
            "Pi provider response error:",
        )
    ):
        return "infra", f"unclassified structured terminal failure: {detail}"
    return None


def _make_backend(cfg: RunConfig, sf_cfg: Any):
    """Create the SForge backend selected by the shared backend config."""
    del sf_cfg
    environment_type = str(cfg.harbor_environment_type).strip().lower()
    if environment_type == "e2b":
        from .sforge_e2b_backend import E2BBackend

        return E2BBackend(timeout=int(cfg.e2b_sandbox_timeout))
    if environment_type != "docker":
        raise ValueError(f"unsupported SForge backend: {environment_type!r}")
    from sforge.harness.backend.docker_backend import DockerBackend

    class DockerHostGatewayBackend(DockerBackend):
        def create_container(self, *args, extra_hosts=None, **kwargs):
            hosts = dict(extra_hosts or {})
            hosts["host.docker.internal"] = "host-gateway"
            return super().create_container(*args, extra_hosts=hosts, **kwargs)

    return DockerHostGatewayBackend()


def _apply_judge_timeout_override(task_spec: Any, cfg: RunConfig) -> None:
    """Cap Edge's remote judge only for an explicit bounded-run override."""
    override = cfg.verifier_timeout
    if override is None:
        return
    judge = getattr(task_spec, "judge", None)
    official = getattr(judge, "eval_timeout", None)
    if judge is None or official is None:
        return
    judge.eval_timeout = min(int(official), int(override))


def _enable_provider_network_preflight() -> None:
    """Skip SForge's Docker iptables probe for managed sandbox providers."""
    from sforge.harness import network_isolation

    network_isolation.check_iptables_permission = lambda: True


def _ensure_task_images(task_spec: Any, log_root: Path) -> tuple[bool, bool, bool]:
    """Pull the official content-addressed images once per local Docker host."""
    import docker
    from sforge.harness.docker_build import pull_all_images

    registry = os.environ.get("RSIBENCH_SFORGE_REGISTRY", "seededge").strip()
    safe_task = "".join(
        char if char.isalnum() or char in "-." else "_"
        for char in str(task_spec.task_id)
    )
    lock_path = log_root / f"image-pull-{safe_task}.lock"
    with lock_path.open("a+") as lock:
        if fcntl is not None:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        statuses = pull_all_images(task_spec, registry, docker.from_env())
    result = tuple(bool(value) for value in statuses)
    if len(result) != 3 or not all(result):
        raise RuntimeError(
            f"SForge image pull incomplete for {task_spec.task_id}: {result}"
        )
    return result  # type: ignore[return-value]


def _sforge_config(
    cfg: RunConfig,
    log_dir: Path,
    *,
    harness_dir: Path | None = None,
    agent_name: str = "claude-code",
):
    """Build an SForgeConfig carrying RSIBench endpoint credentials."""
    from sforge.harness.config import SForgeConfig

    local_codex_account = False
    if agent_name == "pi":
        if harness_dir is None:
            raise ValueError("Pi SForge config requires harness_dir")
        from .harbor_task_agent import select_harbor_adapter

        adapter = select_harbor_adapter(harness_dir, cfg)
        ag_env = dict(adapter.env)
        credential_keys = {"RSIBENCH_PI_API_KEY"}
        agent_model = adapter.model_name
        agent_base_url = adapter.pi_base_url
        models_config = adapter.pi_models_config
    elif agent_name == "codex":
        ag_env = _RSIBenchCodexSpec().env(
            cfg, cfg.model_id
        )
        local_codex_account = codex_uses_local_account()
        credential_keys = _CODEX_CRED_ENV_KEYS
        agent_model = ag_env.get("CODEX_MODEL")
        agent_base_url = ag_env.get("OPENAI_BASE_URL")
        if local_codex_account:
            resolve_codex_auth_json()
            local_model = os.environ.get(
                "RSIBENCH_CODEX_LOCAL_MODEL_ID", ""
            ).strip()
            if local_model:
                agent_model = local_model
                ag_env["CODEX_MODEL"] = local_model
            ag_env.pop("OPENAI_API_KEY", None)
            ag_env.pop("OPENAI_BASE_URL", None)
            agent_base_url = None
        models_config = None
    else:
        ag_env = _RSIBenchClaudeCodeSpec().env(
            cfg, cfg.model_id
        )
        credential_keys = _CRED_ENV_KEYS
        agent_model = ag_env.get("ANTHROPIC_MODEL")
        agent_base_url = ag_env.get("ANTHROPIC_BASE_URL")
        models_config = None
    extra = {k: v for k, v in ag_env.items() if k not in credential_keys}
    # Some TLS ingress chains are trusted by the container's system CA bundle
    # rather than by Node's embedded root set.
    extra.setdefault("NODE_OPTIONS", "--use-openssl-ca")
    extra.setdefault("NODE_EXTRA_CA_CERTS", "/etc/ssl/certs/ca-certificates.crt")
    if local_codex_account:
        extra["CODEX_HOME"] = _HOME + "/.codex"
    config = SForgeConfig(
        agent_api_key=(
            None
            if local_codex_account
            else (
                ag_env.get("RSIBENCH_PI_API_KEY")
                or ag_env.get("ANTHROPIC_AUTH_TOKEN")
                or ag_env.get("ANTHROPIC_API_KEY")
                or ag_env.get("OPENAI_API_KEY")
            )
        ),
        agent_api_base_url=(None if local_codex_account else agent_base_url),
        agent_model=agent_model,
        agent_timeout=int(cfg.cli_run_timeout or 3600),
        agent_extra_env=extra,
        log_dir=log_dir,
    )
    return (config, models_config) if agent_name == "pi" else config


def run_sforge_task_agent(
    harness_dir: Path | str,
    task: Task | TaskRecord,
    cfg: RunConfig,
    *,
    capture: bool = False,
) -> ProviderResult:
    """Run the evolvable harness on ``task`` through SForge ``run_agent``.

    Mirrors ``run_harbor_task_agent`` / ``run_cli_agent`` so the RSI evaluator,
    paired test selection and ledger are untouched.
    """
    global RSIBenchSforgeClaudeCode, RSIBenchSforgeCodex, RSIBenchSforgePi

    harness_dir = Path(harness_dir)
    meta = {} if isinstance(task, Task) else task.metadata
    task_json = meta.get("task_json")
    tasks_dir = meta.get("tasks_dir")
    if not task_json or not tasks_dir:
        return _err(
            task,
            "edgebench task missing metadata['task_json'/'tasks_dir']; "
            "reload via the edgebench provider",
        )

    judge_url = (
        cfg.sforge_judge_url
        or os.environ.get("RSIBENCH_EDGEBENCH_JUDGE_URL", "")
    ).strip()

    try:
        from sforge.harness.benchmark import load_benchmark
        from sforge.harness.run_agent import run_agent
        from sforge.harness.task_spec import make_task_spec
    except Exception as exc:
        return _err(task, f"sforge not importable: {type(exc).__name__}: {exc}")

    if RSIBenchSforgeClaudeCode is None:
        try:
            RSIBenchSforgeClaudeCode = _make_rsibench_sforge_agent_cls()
        except ImportError:
            RSIBenchSforgeClaudeCode = None  # type: ignore[assignment]
    if RSIBenchSforgeCodex is None:
        try:
            RSIBenchSforgeCodex = _make_rsibench_sforge_codex_cls()
        except ImportError:
            RSIBenchSforgeCodex = None  # type: ignore[assignment]
    if RSIBenchSforgePi is None:
        try:
            RSIBenchSforgePi = _make_rsibench_sforge_pi_cls()
        except ImportError:
            RSIBenchSforgePi = None  # type: ignore[assignment]

    try:
        requested_agent = HarnessLayout.from_dir(harness_dir).agent
    except ValueError as exc:
        return _err(task, f"invalid task-agent harness: {exc}")
    if requested_agent not in {"claude-code", "codex", "pi"}:
        return _err(
            task,
            "SForge task-agent adapter does not yet support "
            f"agent={requested_agent!r}; refusing to substitute Claude Code",
        )
    if requested_agent == "claude-code" and RSIBenchSforgeClaudeCode is None:
        return _err(
            task,
            "RSIBenchSforgeClaudeCode unavailable (sforge agent import failed)",
        )
    if requested_agent == "codex" and RSIBenchSforgeCodex is None:
        return _err(
            task,
            "RSIBenchSforgeCodex unavailable (sforge agent import failed)",
        )
    if cfg.sforge_disable_stop_hook:
        return _err(
            task,
            "SForge harness activation requires the setup/stop-hook phase; "
            "sforge_disable_stop_hook must be false",
        )

    try:
        benchmark = load_benchmark(Path(tasks_dir))
        task_spec = make_task_spec(Path(task_json), benchmark)
        _apply_judge_timeout_override(task_spec, cfg)
    except Exception as exc:
        return _err(
            task, f"failed to load SForge TaskSpec: {type(exc).__name__}: {exc}"
        )

    run_id = (
        f"rsibench_{datetime.now():%Y%m%d_%H%M%S_%f}_"
        f"{uuid.uuid4().hex[:8]}"
    )
    log_root = Path(cfg.sforge_trials_dir)
    log_root.mkdir(parents=True, exist_ok=True)

    environment_type = str(cfg.harbor_environment_type).strip().lower()
    use_remote_sandbox = environment_type == "e2b"
    if environment_type not in {"docker", "e2b"}:
        return _err(task, f"unsupported SForge backend: {environment_type!r}")
    if not use_remote_sandbox:
        try:
            _ensure_task_images(task_spec, log_root)
        except Exception as exc:
            return _err(
                task,
                f"failed to prepare official SForge Docker images: "
                f"{type(exc).__name__}: {exc}",
            )

    if not judge_url and use_remote_sandbox:
        return _err(
            task,
            "SForge e2b requires RSIBENCH_EDGEBENCH_JUDGE_URL pointing at the "
            "fixed E2B-backed judge service",
        )
    if not judge_url:
        try:
            judge_url = ensure_local_judge(
                tasks_dir,
                state_dir=log_root,
                wait_seconds=min(120, int(cfg.cli_setup_timeout)),
            )
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            return _err(
                task,
                f"failed to start local SForge Docker judge: "
                f"{type(exc).__name__}: {exc}",
            )

    configured = _sforge_config(
        cfg,
        log_root,
        harness_dir=harness_dir,
        agent_name=requested_agent,
    )
    if requested_agent == "pi":
        sf_cfg, pi_models_config = configured
        source_bundle = None
        source_identity = None
        if str(cfg.pi_source_commit or "").strip():
            from .harbor_task_agent import (
                _pi_source_runtime_bundle,
                _pi_source_runtime_identity,
            )

            try:
                source_bundle = _pi_source_runtime_bundle(cfg)
                source_identity = _pi_source_runtime_identity(cfg, source_bundle)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                return _err(
                    task,
                    "Pi source SForge runtime preparation failed; refusing "
                    f"published-package fallback: {type(exc).__name__}: {exc}",
                )
    else:
        sf_cfg = configured
        pi_models_config = None
        source_bundle = None
        source_identity = None
    try:
        backend = _make_backend(cfg, sf_cfg)
    except Exception as exc:
        return _err(
            task, f"failed to create SForge backend: {type(exc).__name__}: {exc}"
        )
    if use_remote_sandbox:
        _enable_provider_network_preflight()
    if requested_agent == "pi":
        if RSIBenchSforgePi is None:
            return _err(task, "RSIBenchSforgePi unavailable")
        agent = RSIBenchSforgePi(
            sf_cfg,
            rsibench_harness_dir=str(harness_dir),
            rsibench_models_config=pi_models_config,
            rsibench_pi_source_bundle=source_bundle,
            rsibench_pi_source_identity=source_identity,
        )
    elif requested_agent == "codex":
        codex_executable = os.environ.get("RSIBENCH_CODEX_EXECUTABLE", "").strip()
        code_mode_host = os.environ.get(
            "RSIBENCH_CODEX_CODE_MODE_HOST_EXECUTABLE", ""
        ).strip()
        node_executable = (
            os.environ.get("RSIBENCH_TOOLCHAIN_NODE_EXECUTABLE", "").strip()
            or str(cfg.pi_source_node_executable or "").strip()
        )
        missing = [
            label
            for label, value in (
                ("RSIBENCH_CODEX_EXECUTABLE", codex_executable),
                (
                    "RSIBENCH_CODEX_CODE_MODE_HOST_EXECUTABLE",
                    code_mode_host,
                ),
                ("RSIBENCH_TOOLCHAIN_NODE_EXECUTABLE", node_executable),
            )
            if not value or not Path(value).is_file()
        ]
        if missing:
            return _err(
                task,
                "Codex SForge adapter requires pinned local toolchain artifacts: "
                + ", ".join(missing),
            )
        agent = RSIBenchSforgeCodex(
            sf_cfg,
            rsibench_harness_dir=str(harness_dir),
            rsibench_codex_executable=codex_executable,
            rsibench_codex_code_mode_host_executable=code_mode_host,
            rsibench_node_executable=node_executable,
        )
    else:
        agent = RSIBenchSforgeClaudeCode(
            sf_cfg,
            rsibench_harness_dir=str(harness_dir),
        )

    try:
        result = run_agent(
            task_spec,
            agent,
            sf_cfg,
            backend,
            run_id,
            model=sf_cfg.agent_model,
            timeout=int(cfg.cli_run_timeout or 3600),
            judge_url=judge_url,
            eval_interval=int(cfg.sforge_eval_interval),
            disable_stop_hook=cfg.sforge_disable_stop_hook,
            disable_auto_eval=cfg.sforge_disable_auto_eval,
            disable_auto_resume=cfg.sforge_disable_auto_resume,
            internet=bool(getattr(task_spec, "internet", False)),
        )
    except Exception as exc:
        return _attach_backend_events(_exception_result(task, exc), backend)

    trial_dir = log_root / "runs" / run_id / str(task_spec.task_id)
    failure = _run_result_failure(result, trial_dir=trial_dir)
    detected_agent_error = None
    if failure is not None:
        owner, detail = failure
        if owner == "agent":
            detected_agent_error = f"SForge agent failure: {detail}"
        else:
            out = _err(task, detail)
            if trial_dir is not None:
                out.artifacts = TrialArtifacts(
                    trial_id=trial_dir.parent.name,
                    trial_dir=str(trial_dir),
                )
            return _attach_backend_events(out, backend)

    expected_budget_exhaustion = (
        not cfg.sforge_disable_stop_hook
        or not cfg.sforge_disable_auto_resume
    )
    normalized_score = None
    raw_best_score = getattr(result, "best_score", None)
    if raw_best_score is not None and getattr(task_spec.judge, "rescale", None):
        from sforge.harness.score_rescale import rescale_score

        score_0_100 = rescale_score(task_spec.judge.rescale, raw_best_score)
        if score_0_100 is not None:
            normalized_score = float(score_0_100) / 100.0
    normalized = _attach_backend_events(
        _normalize(
            task,
            result,
            capture=capture,
            trial_dir=trial_dir,
            expected_budget_exhaustion=expected_budget_exhaustion,
            normalized_score=normalized_score,
            detected_agent_error=detected_agent_error,
        ),
        backend,
    )
    if source_identity is not None:
        from .harbor_task_agent import _decode_pi_source_commit

        source_commit = _decode_pi_source_commit(source_identity)
        normalized.mechanism_evidence["pi_source_runtime"] = {
            "verified": True,
            "source_commit": source_commit,
            "generation": source_identity["generation"],
            "bundle_manifest_sha256": source_identity[
                "bundle_manifest_sha256"
            ],
            "runtime_package_root": source_identity["runtime_package_root"],
            "node_executable": source_identity["node_executable"],
            "fail_closed": True,
        }
    return normalized


def _normalize(
    task: Task | TaskRecord,
    result: Any,
    *,
    capture: bool,
    trial_dir: Path | None = None,
    expected_budget_exhaustion: bool = False,
    normalized_score: float | None = None,
    detected_agent_error: str | None = None,
) -> ProviderResult:
    """RunResult -> ProviderResult. reward = best_score (fallback best_pass_rate)."""
    best_score = getattr(result, "best_score", None)
    best_pass_rate = getattr(result, "best_pass_rate", 0.0) or 0.0
    if (
        detected_agent_error is None
        and best_score is None
        and float(best_pass_rate) == 0.0
        and not _has_completed_judge_evidence(trial_dir)
    ):
        # A rollout can reach this branch because the *model* settled on a
        # zero-output length truncation and never submitted, which is an agent
        # outcome rather than a judge outage.
        truncated = _settled_on_output_truncation(trial_dir)
        if truncated is not None:
            detected_agent_error = truncated
        else:
            out = _err(
                task,
                "verifier produced no authoritative judge completion evidence; "
                "SForge judge controller/history may have failed",
            )
            if trial_dir is not None:
                out.artifacts = TrialArtifacts(
                    trial_id=trial_dir.parent.name,
                    trial_dir=str(trial_dir),
                )
            return out
    reward = float(
        normalized_score
        if normalized_score is not None
        else best_score
        if best_score is not None
        else best_pass_rate
    )
    reward = max(0.0, min(1.0, reward))
    passed = 1 if reward >= 0.999 else 0
    evidence = {
        name: getattr(result, name, None)
        for name in (
            "best_score",
            "best_pass_rate",
            "best_round",
            "total_rounds",
            "agent_submissions",
            "auto_submissions",
            "timed_out",
            "runtime_seconds",
            "resume_count",
        )
    }
    evidence["normalized_score"] = normalized_score
    archive = getattr(result, "archive", None)
    if archive is not None:
        if isinstance(archive, bytes):
            evidence["archive"] = {
                "size_bytes": len(archive),
                "sha256": hashlib.sha256(archive).hexdigest(),
            }
        else:
            evidence["archive"] = archive
    timed_out = bool(evidence.get("timed_out"))
    submissions = int(evidence.get("agent_submissions") or 0) + int(
        evidence.get("auto_submissions") or 0
    )
    valid_budget_exhaustion = bool(
        timed_out and expected_budget_exhaustion and submissions > 0 and archive
    )
    evidence["expected_budget_exhaustion"] = expected_budget_exhaustion
    evidence["valid_budget_exhaustion"] = valid_budget_exhaustion
    evidence["termination_reason"] = (
        "expected_budget_exhaustion"
        if valid_budget_exhaustion
        else "unexpected_timeout"
        if timed_out
        else "agent_completed"
    )
    agent_error = detected_agent_error
    if timed_out:
        agent_error = "SForge agent reached its configured task timeout"
        if int(evidence.get("agent_submissions") or 0) == 0:
            stalled = _stalled_rollout_failure(trial_dir)
            if stalled is not None:
                out = _err(
                    task,
                    f"SForge agent segments stalled without producing a "
                    f"submission; every attempt ended in {stalled}",
                )
                out.mechanism_evidence["sforge"] = evidence
                evidence["termination_reason"] = "provider_stall_timeout"
                evidence["stalled_terminal_error"] = stalled
                usage = _claude_usage_from_trial(trial_dir)
                evidence["usage"] = usage["breakdown"]
                out.tokens = usage["input_tokens"] + usage["output_tokens"]
                out.input_tokens = usage["input_tokens"]
                out.output_tokens = usage["output_tokens"]
                out.actual_usd = usage["actual_usd"]
                out.actual_usd_status = usage["actual_usd_status"]
                out.actual_usd_source = usage["actual_usd_source"]
                if trial_dir is not None:
                    out.artifacts = TrialArtifacts(
                        trial_id=trial_dir.parent.name,
                        trial_dir=str(trial_dir),
                    )
                if capture:
                    out.stdout_excerpt = (
                        getattr(result, "agent_output", "") or ""
                    )[-8000:]
                return out
    usage = _claude_usage_from_trial(trial_dir)
    evidence["usage"] = usage["breakdown"]
    out = ProviderResult(
        task_id=task.task_id,
        reward=reward,
        passed=passed,
        total=1,
        tokens=usage["input_tokens"] + usage["output_tokens"],
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        actual_usd=usage["actual_usd"],
        actual_usd_status=usage["actual_usd_status"],
        actual_usd_source=usage["actual_usd_source"],
        agent_error=agent_error,
        mechanism_evidence={"sforge": evidence},
    )
    if agent_error:
        out.mechanism_evidence["agent_failure"] = {
            "detail": agent_error,
            "retryable": False,
        }
    if trial_dir is not None:
        out.artifacts = TrialArtifacts(
            trial_id=trial_dir.parent.name,
            trial_dir=str(trial_dir),
        )
    if capture:
        out.stdout_excerpt = (getattr(result, "agent_output", "") or "")[-8000:]
    return out


def _claude_usage_from_trial(trial_dir: Path | None) -> dict[str, Any]:
    """Aggregate Claude Code, Codex, or Pi JSONL usage without double counting."""
    messages: dict[str, dict[str, int | float | None]] = {}
    client_estimated_usd: float | None = None
    path = Path(trial_dir) / "agent_output.txt" if trial_dir is not None else None
    if path is not None and path.is_file():
        with path.open(errors="replace") as stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(row, dict):
                    continue
                if row.get("type") == "assistant" and isinstance(
                    row.get("message"), dict
                ):
                    message = row["message"]
                    usage = message.get("usage")
                    message_id = str(message.get("id") or "").strip()
                    if message_id and isinstance(usage, dict):
                        provider_usd = None
                        for key in ("cost_usd", "usage_cost_usd", "usd", "cost"):
                            try:
                                raw_cost = usage.get(key)
                                if raw_cost is not None:
                                    provider_usd = float(raw_cost)
                                    break
                            except (TypeError, ValueError):
                                continue
                        messages[message_id] = {
                            "uncached_input_tokens": int(
                                usage.get("input_tokens") or 0
                            ),
                            "cache_creation_input_tokens": int(
                                usage.get("cache_creation_input_tokens") or 0
                            ),
                            "cache_read_input_tokens": int(
                                usage.get("cache_read_input_tokens") or 0
                            ),
                            "output_tokens": int(usage.get("output_tokens") or 0),
                            "provider_usd": provider_usd,
                        }
                if row.get("type") == "message_end" and isinstance(
                    row.get("message"), dict
                ):
                    message = row["message"]
                    usage = message.get("usage")
                    message_id = str(
                        message.get("responseId")
                        or message.get("timestamp")
                        or row.get("timestamp")
                        or ""
                    ).strip()
                    if message_id and isinstance(usage, dict):
                        cost = usage.get("cost")
                        provider_usd = None
                        if isinstance(cost, dict) and cost.get("total") is not None:
                            try:
                                provider_usd = float(cost["total"])
                            except (TypeError, ValueError):
                                provider_usd = None
                        messages[f"pi:{message_id}"] = {
                            "uncached_input_tokens": int(usage.get("input") or 0),
                            "cache_creation_input_tokens": int(
                                usage.get("cacheWrite") or 0
                            ),
                            "cache_read_input_tokens": int(
                                usage.get("cacheRead") or 0
                            ),
                            "output_tokens": int(usage.get("output") or 0),
                            "provider_usd": provider_usd,
                        }
                if row.get("type") == "turn.completed" and isinstance(
                    row.get("usage"), dict
                ):
                    usage = row["usage"]
                    codex_input = int(
                        usage.get("input_tokens") or usage.get("input") or 0
                    )
                    codex_cached = int(
                        usage.get("cached_input_tokens")
                        or usage.get("cache_read_input_tokens")
                        or 0
                    )
                    messages[f"codex:{line_number}"] = {
                        "uncached_input_tokens": max(
                            0, codex_input - codex_cached
                        ),
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": codex_cached,
                        "output_tokens": int(
                            usage.get("output_tokens")
                            or usage.get("output")
                            or 0
                        ),
                        "provider_usd": None,
                    }
                if row.get("type") == "result":
                    try:
                        reported = row.get("total_cost_usd")
                        if reported is not None:
                            client_estimated_usd = float(reported)
                    except (TypeError, ValueError):
                        client_estimated_usd = None

    uncached = sum(item["uncached_input_tokens"] for item in messages.values())
    cache_creation = sum(
        item["cache_creation_input_tokens"] for item in messages.values()
    )
    cache_read = sum(item["cache_read_input_tokens"] for item in messages.values())
    output = sum(item["output_tokens"] for item in messages.values())
    input_tokens = uncached + cache_creation + cache_read
    provider_reported = bool(messages) and all(
        item["provider_usd"] is not None for item in messages.values()
    )
    if provider_reported:
        actual_usd = sum(float(item["provider_usd"]) for item in messages.values())
        actual_usd_status = "reported"
        actual_usd_source = "provider_usage"
    elif client_estimated_usd is not None:
        actual_usd = client_estimated_usd
        actual_usd_status = "client_estimated"
        actual_usd_source = "claude_code_total_cost_usd"
    else:
        actual_usd = None
        actual_usd_status = "missing_price"
        actual_usd_source = None
    return {
        "input_tokens": input_tokens,
        "output_tokens": output,
        "actual_usd": actual_usd,
        "actual_usd_status": actual_usd_status,
        "actual_usd_source": actual_usd_source,
        "breakdown": {
            "message_count": len(messages),
            "uncached_input_tokens": uncached,
            "cache_creation_input_tokens": cache_creation,
            "cache_read_input_tokens": cache_read,
            "input_tokens": input_tokens,
            "output_tokens": output,
            "total_tokens": input_tokens + output,
            "actual_usd": actual_usd,
            "actual_usd_status": actual_usd_status,
            "actual_usd_source": actual_usd_source,
        },
    }


def _has_completed_judge_evidence(trial_dir: Path | None) -> bool:
    if trial_dir is None:
        return False
    try:
        history = json.loads((trial_dir / "run_history.json").read_text())
    except (OSError, TypeError, ValueError):
        return False
    for entry in history.get("entries", []):
        if entry.get("type", "submission") not in ("submission", "game"):
            continue
        if entry.get("status") not in (None, "completed") or entry.get("error"):
            continue
        if any(
            key in entry
            for key in (
                "pass_rate",
                "score",
                "passed",
                "failed",
                "total_tests",
                "valid",
            )
        ):
            return True
    return False
