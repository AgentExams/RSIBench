"""AgentSpec registry for CLI agents."""

from __future__ import annotations

import importlib

from .base import AgentSpec

#: name -> "module:ClassName", imported lazily.
_REGISTRY: dict[str, str] = {
    "claude-code": "rsibench.agents.claude_code:ClaudeCodeAgent",
    "codex": "rsibench.agents.codex:CodexAgent",
    "pi": "rsibench.agents.pi:PiAgent",
}

_ALIASES: dict[str, str] = {
    "pi-agent": "pi",
}


def available() -> list[str]:
    return sorted(_REGISTRY)


def get_agent_spec(name: str) -> AgentSpec:
    canonical = _ALIASES.get(name, name)
    if canonical not in _REGISTRY:
        raise ValueError(
            f"unknown CLI agent {name!r}; available: {available()}"
        )
    mod_name, cls_name = _REGISTRY[canonical].split(":")
    cls = getattr(importlib.import_module(mod_name), cls_name)
    return cls()
