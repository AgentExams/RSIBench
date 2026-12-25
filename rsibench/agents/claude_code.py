"""Claude Code as an evolvable CLI agent.

The editable surface (harness bundle A_t) is Claude Code's native config files:

    CLAUDE.md           -> project instructions in the work dir
    .claude/settings.json -> project-native lifecycle hooks
    .claude/rules/**    -> scoped project rules
    .claude/skills/**   -> project-native skill packages
    .claude/hooks/**    -> project-native hook scripts
    .claude/agents/**   -> project-native subagent definitions
    .mcp.json           -> project-native MCP configuration

The RSI loop rewrites these between rounds; the CLI binary itself is fixed.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path

from ..config import RunConfig
from .base import AgentSpec, BundleFile, iter_bundle_files

_CLAUDE_VERSION = "2.1.87"
_CLAUDE_SHA256 = "b1a5b89469862adee0e4dc28cab5a8314bc4d0117e19ab26a7b7ff7ce9b59bd5"
_CLAUDE_URL = (
    "https://downloads.claude.ai/claude-code-releases/"
    f"{_CLAUDE_VERSION}/linux-x64/claude"
)
_HOME = "/home/agent"


class ClaudeCodeAgent(AgentSpec):
    name = "claude-code"
    run_user = "agent"
    work_dir = f"{_HOME}/work"

    api_key_env = "ANTHROPIC_AUTH_TOKEN"
    api_base_env = "ANTHROPIC_BASE_URL"
    model_env = "ANTHROPIC_MODEL"

    install_cmds = (
        "bash -lc 'set -eu; target=/usr/local/bin/claude; "
        f"expected={_CLAUDE_SHA256}; "
        'if ! test -x "$target" || ! echo "$expected  $target" | sha256sum -c -; then '
        "source=${RSIBENCH_CLAUDE_CODE_ARTIFACT:-}; "
        'if test -n "$source" && test -f "$source"; then cp "$source" /tmp/rsibench-claude; '
        f"else curl --retry 3 --retry-all-errors -fsSL -o /tmp/rsibench-claude {_CLAUDE_URL}; fi; "
        'echo "$expected  /tmp/rsibench-claude" | sha256sum -c -; '
        'install -m 0755 /tmp/rsibench-claude "$target"; rm -f /tmp/rsibench-claude; fi; '
        f"claude --version | grep -F {_CLAUDE_VERSION}'",
    )

    def augment_env(self, env: dict[str, str], cfg: RunConfig, model: str | None) -> None:
        # 200K-context models need explicit compaction defaults.
        env.setdefault("CLAUDE_CODE_AUTO_COMPACT_WINDOW", "200000")
        env.setdefault("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE", "80")
        env.setdefault(
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
            str(cfg.max_output_tokens),
        )
        # Bound request-level retries so an unhealthy long stream is surfaced
        # as infrastructure failure within the enclosing task timeout.
        env.setdefault(
            "API_TIMEOUT_MS",
            str(cfg.claude_request_timeout_ms),
        )
        env.setdefault(
            "CLAUDE_CODE_MAX_RETRIES",
            str(cfg.claude_max_retries),
        )
        env.setdefault(
            "RSIBENCH_CLAUDE_FIRST_RESPONSE_TIMEOUT_SEC",
            str(cfg.claude_first_response_timeout_sec),
        )
        env.setdefault(
            "RSIBENCH_CLAUDE_STREAM_IDLE_TIMEOUT_SEC",
            str(cfg.claude_stream_idle_timeout_sec),
        )
        extra_body = cfg.extra_body
        if extra_body:
            env.setdefault("CLAUDE_CODE_EXTRA_BODY", json.dumps(extra_body))
        # Route every internal tier to the pinned model so subagent calls
        # don't fall back to a default unpinned model alias.
        m = env.get(self.model_env) if self.model_env else None
        if m:
            for tier in (
                "ANTHROPIC_DEFAULT_OPUS_MODEL",
                "ANTHROPIC_DEFAULT_SONNET_MODEL",
                "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                "CLAUDE_CODE_SUBAGENT_MODEL",
            ):
                env[tier] = m

    def bundle_files(self, harness_dir: Path) -> list[BundleFile]:
        """Map the harness bundle's config files to their container paths."""
        out: list[BundleFile] = []
        workspace = harness_dir / "workspace"

        claude_md = workspace / "CLAUDE.md"
        if claude_md.exists():
            out.append(
                BundleFile(
                    f"{self.work_dir}/CLAUDE.md",
                    claude_md.read_text(encoding="utf-8"),
                )
            )

        # Keep project-scoped resources at their documented native paths.
        for root in (
            workspace / ".claude" / "settings.json",
            workspace / ".claude" / "rules",
            workspace / ".claude" / "skills",
            workspace / ".claude" / "hooks",
            workspace / ".claude" / "agents",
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
        mcp = workspace / ".mcp.json"
        if mcp.is_file():
            out.append(
                BundleFile(
                    f"{self.work_dir}/.mcp.json",
                    mcp.read_text(encoding="utf-8"),
                )
            )

        return out

    def setup_cmds(self) -> list[str]:
        cmds = super().setup_cmds()
        cmds.append(f"chown -R {self.run_user} {_HOME}/.claude 2>/dev/null || true")
        return cmds

    def run_command(self, prompt_path: str, workdir: str) -> str:
        parts = [
            "claude", "-p", f'"$(cat {shlex.quote(prompt_path)})"',
            "--output-format", "json",
            "--dangerously-skip-permissions",
        ]
        return f"cd {shlex.quote(workdir)} && " + " ".join(parts)
