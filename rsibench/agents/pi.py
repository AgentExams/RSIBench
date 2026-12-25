"""Pi coding agent as an evolvable CLI agent.

The editable surface (harness bundle A_t) spans Pi's native project resources
under ``workspace/`` (and, when source evolution is enabled, ``source_code/``):

    .pi/APPEND_SYSTEM.md       -> project system prompt append
    AGENTS.md                  -> project rules/instructions
    .pi/skills/**              -> project-native skill packages
    .pi/extensions/hooks/**    -> project-native lifecycle hook extensions
    .pi/extensions/mcp/**      -> project-native MCP adapter extensions
    .pi/prompts/**             -> project-native prompt templates / workflows
    .pi/settings.json          -> fixed retry/HTTP runtime settings
"""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any

from ..config import RunConfig
from .base import AgentSpec, BundleFile, ENSURE_NODE_PREREQS, iter_bundle_files

_NODE_VERSION = "22.19.0"
_NODE_SHA256 = "c0649af18e6a24f6fe5535a3e86b341dd49a8e71117c8b68bde973ef834f16f2"
_NODE_URL = (
    f"https://nodejs.org/dist/v{_NODE_VERSION}/"
    f"node-v{_NODE_VERSION}-linux-x64.tar.xz"
)
_PI_VERSION = "0.82.1"
_HOME = "/home/agent"


def _pi_api_protocol(cfg: RunConfig) -> str:
    env_proto = os.environ.get("RSIBENCH_PI_API_PROTOCOL", "").strip()
    if env_proto:
        protocol = env_proto
    else:
        cfg_proto = cfg.model_protocol.strip().lower()
        protocol = (
            "anthropic-messages"
            if cfg_proto == "anthropic"
            else "openai-completions"
        )
    if protocol not in {"openai-completions", "anthropic-messages"}:
        raise ValueError(
            "Pi API protocol must be openai-completions or "
            f"anthropic-messages, got {protocol!r}"
        )
    return protocol


def _normalize_pi_base_url(value: str, protocol: str) -> str:
    base = value.strip().rstrip("/")
    if not base:
        raise ValueError("Pi requires a task-agent base URL")
    while base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    return f"{base}/v1" if protocol == "openai-completions" else base


class PiAgent(AgentSpec):
    name = "pi"
    run_user = "agent"
    work_dir = f"{_HOME}/work"

    api_key_env = "RSIBENCH_PI_API_KEY"
    api_base_env = None
    model_env = None

    install_cmds = (
        ENSURE_NODE_PREREQS,
        "bash -lc 'set -eu; mkdir -p /opt/rsibench-node /opt/rsibench-pi; "
        f'if ! test -x /opt/rsibench-node/bin/node || test "$(/opt/rsibench-node/bin/node --version)" != "v{_NODE_VERSION}"; then '
        f"curl -fsSL -o /tmp/rsibench-node.tar.xz {_NODE_URL}; "
        f'echo "{_NODE_SHA256}  /tmp/rsibench-node.tar.xz" | sha256sum -c -; '
        "tar -xJf /tmp/rsibench-node.tar.xz --strip-components=1 -C /opt/rsibench-node; "
        "rm -f /tmp/rsibench-node.tar.xz; fi; "
        'PATH="/opt/rsibench-node/bin:$PATH" /opt/rsibench-node/bin/npm install '
        "--ignore-scripts --omit=dev --no-audit --no-fund --prefix /opt/rsibench-pi "
        f'"@earendil-works/pi-coding-agent@{_PI_VERSION}"; '
        'printf "%s\\n" "#!/bin/sh" '
        '\'exec /opt/rsibench-node/bin/node /opt/rsibench-pi/node_modules/@earendil-works/pi-coding-agent/dist/cli.js "$@"\' '
        "> /usr/local/bin/pi; chmod 0755 /usr/local/bin/pi; "
        f'pi --version | grep -F "{_PI_VERSION}"\'',
    )

    def models_config(self, cfg: RunConfig, model: str | None = None) -> dict[str, Any]:
        """Build Pi's ``~/.pi/agent/models.json`` provider entry."""
        base_url = (
            os.environ.get("RSIBENCH_PI_BASE_URL")
            or os.environ.get("RSIBENCH_AGENT_BASE_URL")
            or cfg.base_url
            or os.environ.get("RSIBENCH_BASE_URL")
            or os.environ.get("BASE_URL")
            or ""
        )
        model_id = str(
            model
            or os.environ.get("RSIBENCH_AGENT_MODEL_ID")
            or cfg.model_id
            or os.environ.get("RSIBENCH_MODEL_ID")
            or os.environ.get("MODEL_NAME")
            or ""
        ).strip()
        if not model_id:
            raise ValueError("Pi requires a task-agent model id")
        protocol = _pi_api_protocol(cfg)
        provider: dict[str, Any] = {
            "baseUrl": _normalize_pi_base_url(str(base_url), protocol),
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
                    "cost": cfg.price_details_for(model_id),
                    "contextWindow": 200000,
                    "maxTokens": cfg.max_output_tokens,
                }
            ],
        }
        return {"providers": {"rsibench": provider}}

    def bundle_files(self, harness_dir: Path) -> list[BundleFile]:
        """Map Pi's workspace resources and optional project source_code."""
        out: list[BundleFile] = []
        workspace = harness_dir / "workspace"
        if not workspace.is_dir():
            workspace = harness_dir

        agents_md = workspace / "AGENTS.md"
        if agents_md.is_file():
            out.append(
                BundleFile(
                    f"{self.work_dir}/AGENTS.md",
                    agents_md.read_text(encoding="utf-8"),
                )
            )

        for root in (workspace / ".pi", workspace / ".rsibench"):
            for item in iter_bundle_files(root):
                rel = item.relative_to(workspace).as_posix()
                out.append(
                    BundleFile(
                        f"{self.work_dir}/{rel}",
                        item.read_text(encoding="utf-8"),
                        executable=item.suffix == ".sh",
                    )
                )

        source_code = harness_dir / "source_code"
        for item in iter_bundle_files(source_code):
            if item.name == ".gitkeep":
                continue
            rel = item.relative_to(harness_dir).as_posix()
            out.append(
                BundleFile(
                    f"{self.work_dir}/{rel}",
                    item.read_text(encoding="utf-8"),
                    executable=item.suffix == ".sh",
                )
            )

        return out

    def setup_cmds(self) -> list[str]:
        cmds = super().setup_cmds()
        cmds.append(
            f"mkdir -p {_HOME}/.pi/agent && "
            f"chown -R {self.run_user} {_HOME}/.pi 2>/dev/null || true"
        )
        return cmds

    def run_command(self, prompt_path: str, workdir: str) -> str:
        return (
            f"cd {shlex.quote(workdir)} && "
            "pi --print --mode json --approve "
            f'"$(cat {shlex.quote(prompt_path)})"'
        )
