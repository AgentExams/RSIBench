"""Codex as an evolvable CLI agent.

Codex reads OpenAI-compatible endpoints (not Anthropic), so it routes through
an OpenAI-style ``/v1`` base URL and ``CODEX_MODEL``.

Editable surface (harness bundle A_t):

    AGENTS.md          -> project instructions in the work dir
    .codex/rules/**    -> project-native execution policy
    .agents/skills/**  -> project-native skills
    .codex/hooks.json  -> project-native lifecycle hooks
    .codex/hooks/**    -> project-native hook scripts
    .codex/config.toml -> project-native MCP configuration
    .codex/agents/**   -> project-native custom subagents
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

from .base import AgentSpec, BundleFile, iter_bundle_files

_CODEX_VERSION = "0.147.0"
_CODEX_SHA256 = "0246e2e773834e07f0fb5249ed6ebad12e4591e608f8c7bb97dd6a9690544c36"
_CODEX_URL = (
    "https://github.com/openai/codex/releases/download/rust-v0.147.0/"
    "codex-x86_64-unknown-linux-musl.tar.gz"
)
_HOME = "/home/agent"


class CodexAgent(AgentSpec):
    name = "codex"
    run_user = "agent"
    work_dir = f"{_HOME}/work"

    api_key_env = "OPENAI_API_KEY"
    api_base_env = "OPENAI_BASE_URL"
    model_env = "CODEX_MODEL"

    install_cmds = (
        "bash -lc 'set -eu; target=/usr/local/bin/codex; "
        'if ! test -x "$target" || ! codex --version | grep -F '
        f'"codex-cli {_CODEX_VERSION}"; then '
        "source=${RSIBENCH_CODEX_ARTIFACT:-}; "
        'if test -n "$source" && test -f "$source"; then cp "$source" /tmp/rsibench-codex.tar.gz; '
        f"else curl --retry 3 --retry-all-errors -fsSL -o /tmp/rsibench-codex.tar.gz {_CODEX_URL}; fi; "
        f'echo "{_CODEX_SHA256}  /tmp/rsibench-codex.tar.gz" | sha256sum -c -; '
        "tar -xzf /tmp/rsibench-codex.tar.gz -C /tmp; "
        'install -m 0755 /tmp/codex-x86_64-unknown-linux-musl "$target"; '
        "rm -f /tmp/rsibench-codex.tar.gz /tmp/codex-x86_64-unknown-linux-musl; fi; "
        f'codex --version | grep -F "codex-cli {_CODEX_VERSION}"\'',
    )

    def env(self, cfg: Any, model: str | None = None) -> dict[str, str]:
        env = super().env(cfg, model)
        if self.api_base_env:
            base = env.get(self.api_base_env, "")
            if base and not base.rstrip("/").endswith("/v1"):
                env[self.api_base_env] = base.rstrip("/") + "/v1"
        return env

    def bundle_files(self, harness_dir: Path) -> list[BundleFile]:
        out: list[BundleFile] = []
        workspace = harness_dir / "workspace"
        if not workspace.is_dir():
            workspace = harness_dir

        agents_md = workspace / "AGENTS.md"
        if agents_md.exists():
            out.append(
                BundleFile(
                    f"{self.work_dir}/AGENTS.md",
                    agents_md.read_text(encoding="utf-8"),
                )
            )

        for root in (
            workspace / ".codex" / "config.toml",
            workspace / ".agents" / "skills",
            workspace / ".codex" / "rules",
            workspace / ".codex" / "hooks",
            workspace / ".codex" / "agents",
        ):
            items = [root] if root.is_file() else iter_bundle_files(root)
            for item in items:
                rel = item.relative_to(workspace).as_posix()
                out.append(
                    BundleFile(
                        f"{self.work_dir}/{rel}",
                        item.read_text(encoding="utf-8"),
                        executable=item.suffix == ".sh",
                    )
                )
        hooks = workspace / ".codex" / "hooks.json"
        if hooks.is_file():
            out.append(
                BundleFile(
                    f"{self.work_dir}/.codex/hooks.json",
                    hooks.read_text(encoding="utf-8"),
                )
            )

        return out

    def setup_cmds(self) -> list[str]:
        cmds = super().setup_cmds()
        cmds.append(f"chown -R {self.run_user} {_HOME}/.codex 2>/dev/null || true")
        return cmds

    def run_command(self, prompt_path: str, workdir: str) -> str:
        return (
            f"cd {shlex.quote(workdir)} && "
            "codex exec --dangerously-bypass-approvals-and-sandbox "
            "--dangerously-bypass-hook-trust "
            f'"$(cat {shlex.quote(prompt_path)})"'
        )
