"""Proposal parsing, mechanism taxonomy classification, and diff statistics."""

from __future__ import annotations

import re

from .types import Proposal

_MECHANISM_KEYWORDS: dict[str, tuple[str, ...]] = {
    "planner": ("plan", "orchestrat", "decompos", "subgoal", "step-by-step"),
    "tools": ("tool", "wrapper", "command", "shell", "run("),
    "skills": ("skill", "template", "snippet", "recipe", "few-shot", "example"),
    "memory": ("memory", "notes", "retriev", "recall", "history"),
    "observation": ("observ", "context", "summar", "truncat", "state", "log"),
    "verifier": ("verif", "test", "check", "assert", "review", "retry"),
    "update_policy": ("rollback", "revert", "accept", "update_policy", "threshold"),
}

_FILE_HINTS: dict[str, str] = {
    "planner": "planner",
    "tool": "tools",
    "skill": "skills",
    "memory": "memory",
    "observ": "observation",
    "verif": "verifier",
    "polic": "update_policy",
}


def parse_proposal(
    raw: str, round_no: int, index: int, truncated: bool = False
) -> Proposal:
    """Parse a structured proposal reply into file blocks."""
    summary = ""
    m = re.search(r"^SUMMARY:\s*(.+)$", raw, re.MULTILINE)
    if m:
        summary = m.group(1).strip()[:300]

    files: dict[str, str] = {}
    current: str | None = None
    buf: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("=== file:") and stripped.endswith("==="):
            if current is not None:
                files[current] = "\n".join(buf) + "\n"
            current = stripped[len("=== file:") : -len("===")].strip()
            buf = []
        elif stripped == "=== end ===":
            if current is not None:
                files[current] = "\n".join(buf) + "\n"
            current = None
            buf = []
        elif current is not None:
            if stripped.startswith("```"):
                continue
            buf.append(line)
    if current is not None:
        files[current] = "\n".join(buf) + "\n"

    parse_error = None
    if not files:
        parse_error = (
            f"reply truncated at the {len(raw)}-char token cap before any "
            "file block was emitted"
            if truncated
            else "no '=== file: ... ===' blocks found in reply"
        )
    elif truncated:
        parse_error = "reply truncated at the token cap mid-proposal"

    proposal = Proposal(
        round=round_no,
        index=index,
        raw_text=raw,
        files=files,
        summary=summary or (next(iter(files), "") and f"edit {', '.join(sorted(files))}"),
        parse_error=parse_error,
    )
    proposal.mechanisms = classify_mechanisms(proposal)
    return proposal


def classify_mechanisms(proposal: Proposal) -> list[str]:
    """Tag a proposal with the harness components it touches."""
    tags: set[str] = set()
    for path in proposal.files:
        lowered = path.lower()
        for hint, mech in _FILE_HINTS.items():
            if hint in lowered:
                tags.add(mech)
    corpus = (proposal.summary + "\n" + "\n".join(proposal.files.values())).lower()
    for mech, keywords in _MECHANISM_KEYWORDS.items():
        if any(k in corpus for k in keywords):
            tags.add(mech)
    return sorted(tags)


def diff_stat(current: dict[str, str], proposed: dict[str, str]) -> str:
    changed = [p for p in proposed if p in current and proposed[p] != current[p]]
    added = [p for p in proposed if p not in current]
    delta = sum(len(proposed[p]) for p in proposed) - sum(
        len(current[p]) for p in proposed if p in current
    )
    return f"{len(changed)} changed, {len(added)} added, {delta:+d} chars"
