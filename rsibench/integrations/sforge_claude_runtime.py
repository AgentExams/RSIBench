"""Pinned Claude Code runtime shared by the SForge E2B template and agent."""

from __future__ import annotations

import shlex


CLAUDE_VERSION = "2.1.87"
CLAUDE_SHA256 = "b1a5b89469862adee0e4dc28cab5a8314bc4d0117e19ab26a7b7ff7ce9b59bd5"
CLAUDE_BINARY = "/usr/local/bin/claude"
CLAUDE_URL = (
    "https://downloads.claude.ai/claude-code-releases/"
    f"{CLAUDE_VERSION}/linux-x64/claude"
)
CLAUDE_RUNTIME_ID = f"claude-{CLAUDE_VERSION}-linux-x64-{CLAUDE_SHA256}"


def template_install_command() -> str:
    """Install and verify the release binary while the E2B template is built."""
    return (
        "set -eux; "
        f"curl --retry 3 --retry-all-errors -fsSL -o /tmp/rsibench-claude {CLAUDE_URL}; "
        f'echo "{CLAUDE_SHA256}  /tmp/rsibench-claude" | sha256sum -c -; '
        f"install -m 0755 /tmp/rsibench-claude {CLAUDE_BINARY}; "
        "rm -f /tmp/rsibench-claude; "
        f"{CLAUDE_BINARY} --version"
    )


def runtime_verify_command() -> str:
    """Fail closed if a work template does not contain the pinned runtime."""
    return (
        "sudo -E bash -c 'set -eu; "
        f"test -x {CLAUDE_BINARY}; "
        f'echo "{CLAUDE_SHA256}  {CLAUDE_BINARY}" | sha256sum -c -; '
        f"{CLAUDE_BINARY} --version | grep -F {CLAUDE_VERSION}'"
    )


def runtime_ensure_command() -> str:
    """Verify the pinned runtime, installing it for plain Docker images."""
    verify = (
        f"test -x {CLAUDE_BINARY} && "
        f'echo "{CLAUDE_SHA256}  {CLAUDE_BINARY}" | sha256sum -c - && '
        f"{CLAUDE_BINARY} --version | grep -F {CLAUDE_VERSION}"
    )
    command = f"if {verify}; then :; else {template_install_command()}; fi"
    return "sudo -E bash -c " + shlex.quote(command)
