"""CLI agent specs: real coding-agent binaries as the evolvable harness H_t.

The RSI loop evolves an agent's editable surface (config/resources for Claude
Code and Codex; project resources and optionally source for Pi) while the
CLI binary and environment stay fixed.
"""

from __future__ import annotations

from .base import (
    AgentSpec,
    BundleFile,
    capture_git_patch,
    capture_git_patch_command,
    record_git_head_command,
)
from .factory import available, get_agent_spec

__all__ = [
    "AgentSpec",
    "BundleFile",
    "available",
    "capture_git_patch",
    "capture_git_patch_command",
    "get_agent_spec",
    "record_git_head_command",
]
