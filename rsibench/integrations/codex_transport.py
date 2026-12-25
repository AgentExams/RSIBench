"""HTTP transport bridge for Codex behind strict reverse-proxy ingress."""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


_LOCAL_BASE_URL = "http://127.0.0.1:18992/v1"
_REMOTE_SCRIPT = "/tmp/rsibench-codex-http-header-proxy.mjs"
_REMOTE_PID = "/tmp/rsibench-codex-http-header-proxy.pid"
_REMOTE_NODE = "/tmp/rsibench-codex-node"
_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "runtime"
    / "codex"
    / "http_header_proxy.mjs"
)


def codex_uses_local_account() -> bool:
    """Return whether Codex should use the controller's official CLI login.

    This mode is deliberately opt-in.  It bypasses RSIBench's HTTP provider
    bridge and lets Harbor stage ``auth.json`` through its existing temporary
    secret directory, which is removed after every agent run.
    """
    return os.environ.get("RSIBENCH_CODEX_AUTH_MODE", "").strip().lower() in {
        "chatgpt",
        "local-account",
    }


def resolve_codex_auth_json() -> Path:
    """Resolve exactly one small auth file without traversing CODEX_HOME."""
    configured = os.environ.get("CODEX_AUTH_JSON_PATH", "").strip()
    if configured:
        path = Path(configured).expanduser().resolve()
    else:
        codex_home = Path(os.environ.get("CODEX_HOME", "~/.codex")).expanduser()
        path = (codex_home / "auth.json").resolve()
    if not path.is_file():
        raise ValueError(
            "local Codex account mode requires CODEX_AUTH_JSON_PATH or "
            "$CODEX_HOME/auth.json"
        )
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("Codex auth.json exceeds the 1 MiB safety limit")
    return path


def codex_http_provider_flags() -> str:
    """Select HTTP Responses through the sandbox-local ingress bridge."""
    provider = (
        'model_providers.rsibench_http={ name = "RSIBench HTTP", '
        f'base_url = "{_LOCAL_BASE_URL}", env_key = "OPENAI_API_KEY", '
        'wire_api = "responses", supports_websockets = false }'
    )
    return " ".join(
        (
            "-c",
            shlex.quote('model_provider="rsibench_http"'),
            "-c",
            shlex.quote(provider),
            "--disable responses_websockets",
        )
    )


async def prepare_codex_http_transport(agent: Any, environment: Any) -> None:
    """Start the local header bridge before Harbor invokes Codex."""
    upstream = str(agent._get_env("OPENAI_BASE_URL") or "").rstrip("/")
    parsed = urlsplit(upstream)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Codex OPENAI_BASE_URL must be an absolute HTTP(S) URL")
    await environment.upload_file(_SCRIPT, _REMOTE_SCRIPT)
    await agent.exec_as_agent(
        environment,
        command=(
            "mkdir -p /logs/agent; "
            f"if [ -s {_REMOTE_PID} ]; then kill $(cat {_REMOTE_PID}) 2>/dev/null || true; fi; "
            f"nohup {_REMOTE_NODE} {_REMOTE_SCRIPT} </dev/null "
            ">/logs/agent/codex-http-header-proxy.log 2>&1 & "
            f"echo $! > {_REMOTE_PID}; "
            "for attempt in 1 2 3 4 5 6 7 8 9 10; do "
            f"{_REMOTE_NODE} -e "
            "\"fetch('http://127.0.0.1:18992/health')"
            ".then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))\" "
            "&& exit 0; sleep 0.2; done; "
            "cat /logs/agent/codex-http-header-proxy.log >&2; exit 1"
        ),
        env={
            "RSIBENCH_CODEX_UPSTREAM": upstream,
            # Harbor's Codex adapter intentionally shortens provider-qualified
            # names for the CLI.  Private gateways may require the complete
            # catalog id, so the local bridge restores it in the JSON body.
            "RSIBENCH_CODEX_UPSTREAM_MODEL": str(
                getattr(agent, "model_name", "") or ""
            ),
        },
    )
