"""Unified editable-surface ablation grammar shared by both evolution stacks.

The Pi source-level stack (``rsibench/pi_source/*``) exposes up to
eighteen physical modules: twelve ``PI_SRC_*`` core-source owners plus the
six ``SHARED_*`` resource owners.  The shared/direct stack (claude-code,
codex, and Pi's own project resources) exposes exactly the six ``SHARED_*``
owners.  ``--edit-surface`` gives both stacks one human-typed spec:

``full``
    Every module the agent's stack exposes (default).
``source``
    The twelve ``PI_SRC_*`` physical source owners only.  Valid for the Pi
    agent alone -- there is no source layer for claude-code/codex.
comma-separated subset of resource and source-owner tokens
    Resource tokens: ``prompt, rules, skills, hooks, mcp, workflow``.
    Pi source-owner tokens (Pi only), one per ``PI_SRC_*`` module:
    ``agent-loop, harness-runtime, coding-session, observation, context,
    compaction, prompt-loader, skill-loader, resource-loader, tool-runtime,
    extension-runtime, provider-runtime``.  Tokens combine freely
    (``skills,skill-loader``), and ``source`` unions with any of them.
    Case-insensitive, whitespace-tolerant around commas, order-insensitive,
    and rejects duplicate tokens.  ``full`` cannot be combined with any
    other token.

For backward compatibility the legacy literals ``full-18`` and ``source-12``
are accepted as aliases for ``full`` and ``source`` respectively (``source-12``
remains Pi-only, matching the legacy CLI choice).
"""

from __future__ import annotations

from dataclasses import dataclass

from .pi_source.modules import PI_EVOLVABLE_MODULES, PI_SOURCE_MODULES
from .shared_modules import SHARED_MODULE_IDS

FULL = "full"
SOURCE = "source"

_TOKEN_TO_SHARED_ID = {
    "prompt": "SHARED_PROMPT",
    "rules": "SHARED_RULES",
    "skills": "SHARED_SKILLS",
    "hooks": "SHARED_HOOKS",
    "mcp": "SHARED_MCP",
    "workflow": "SHARED_WORKFLOW",
}

# One precise token per PI_SRC_* owner, derived from the registry so the
# grammar can never drift from the module catalog: PI_SRC_SKILL_LOADER ->
# "skill-loader".
_TOKEN_TO_SOURCE_ID = {
    item.module_id.removeprefix("PI_SRC_").lower().replace("_", "-"): item.module_id
    for item in PI_SOURCE_MODULES
}

RESOURCE_TOKENS = tuple(_TOKEN_TO_SHARED_ID)
SOURCE_OWNER_TOKENS = tuple(_TOKEN_TO_SOURCE_ID)
ALL_TOKENS = RESOURCE_TOKENS + (SOURCE,) + SOURCE_OWNER_TOKENS

_LEGACY_ALIASES = {
    "full-18": FULL,
    "source-12": SOURCE,
}

_PI_SOURCE_MODULE_IDS = frozenset(item.module_id for item in PI_SOURCE_MODULES)
_PI_FULL_MODULE_IDS = frozenset(item.module_id for item in PI_EVOLVABLE_MODULES)
_SHARED_MODULE_ID_SET = frozenset(SHARED_MODULE_IDS)


class EditSurfaceError(ValueError):
    """Raised when an edit-surface spec is malformed or invalid for an agent."""


@dataclass(frozen=True)
class EditSurface:
    """A parsed, agent-resolved editable-surface selection."""

    spec: str
    agent: str
    tokens: tuple[str, ...]
    module_ids: frozenset[str]

    @property
    def is_full(self) -> bool:
        return self.tokens == (FULL,)

    def describe(self) -> str:
        """Human-readable description of the resolved surface."""
        if self.is_full:
            return (
                f"full ({len(self.module_ids)} modules: "
                + ", ".join(sorted(self.module_ids))
                + ")"
            )
        return (
            f"{','.join(self.tokens)} ({len(self.module_ids)} modules: "
            + ", ".join(sorted(self.module_ids))
            + ")"
        )


def _allowed_tokens_for(agent: str) -> tuple[str, ...]:
    if agent == "pi":
        return ALL_TOKENS
    return RESOURCE_TOKENS


def normalize_spec(spec: str | None) -> str:
    """Normalize a raw CLI spec: trims whitespace and applies legacy aliases."""
    text = (spec or FULL).strip().lower()
    return _LEGACY_ALIASES.get(text, text)


def parse(spec: str | None) -> tuple[str, ...]:
    """Parse a raw spec string into an ordered, de-duplicated token tuple.

    Does not resolve per-agent validity -- see :func:`resolve`.
    """
    normalized = normalize_spec(spec)
    if normalized == "":
        raise EditSurfaceError("edit surface spec must not be empty")
    raw_tokens = [item.strip().lower() for item in normalized.split(",")]
    if any(token == "" for token in raw_tokens):
        raise EditSurfaceError(f"edit surface spec has an empty token: {spec!r}")
    if FULL in raw_tokens and len(raw_tokens) > 1:
        raise EditSurfaceError(
            f"edit surface {spec!r} combines 'full' with other tokens; "
            "'full' must be used alone"
        )
    seen: list[str] = []
    for token in raw_tokens:
        if token not in ALL_TOKENS and token != FULL:
            raise EditSurfaceError(
                f"edit surface {spec!r} has unknown token {token!r}; "
                f"allowed tokens are: {', '.join((FULL,) + ALL_TOKENS)}"
            )
        if token in seen:
            raise EditSurfaceError(
                f"edit surface {spec!r} repeats token {token!r}"
            )
        seen.append(token)
    return tuple(seen)


def resolve(spec: str | None, agent: str) -> EditSurface:
    """Parse and resolve a spec into a frozen module-id set for ``agent``."""
    tokens = parse(spec)
    allowed = _allowed_tokens_for(agent)
    for token in tokens:
        if token == FULL:
            continue
        if token not in allowed:
            raise EditSurfaceError(
                f"edit surface token {token!r} is not valid for agent {agent!r}; "
                f"allowed tokens for {agent!r} are: {', '.join((FULL,) + allowed)}"
            )

    if tokens == (FULL,):
        module_ids = _PI_FULL_MODULE_IDS if agent == "pi" else _SHARED_MODULE_ID_SET
    else:
        module_ids = set()
        for token in tokens:
            if token == SOURCE:
                module_ids |= _PI_SOURCE_MODULE_IDS
            elif token in _TOKEN_TO_SOURCE_ID:
                module_ids.add(_TOKEN_TO_SOURCE_ID[token])
            else:
                module_ids.add(_TOKEN_TO_SHARED_ID[token])

    return EditSurface(
        spec=normalize_spec(spec),
        agent=agent,
        tokens=tokens,
        module_ids=frozenset(module_ids),
    )


def to_legacy_pi_source_edit_surface(surface: EditSurface) -> str | None:
    """Internal ``"source-12"``/``"full-18"`` registry key for the Pi stack.

    Returns ``None`` when the resolved surface has no such key (an
    arbitrary subset); callers should fall back to passing modules directly.
    """
    if surface.agent != "pi":
        return None
    if surface.module_ids == _PI_FULL_MODULE_IDS:
        return "full-18"
    if surface.module_ids == _PI_SOURCE_MODULE_IDS:
        return "source-12"
    return None
