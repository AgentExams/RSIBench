"""Post-hoc case-study audit for naturally observed Pi mechanisms.

This module is intentionally separate from transition acceptance: it reads
already-written task artifacts after a run and never influences proposal
selection, scoring, or run invalidity.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .artifacts import ArtifactStore

_MECHANISMS = ("skill", "mcp", "compaction")


@dataclass(frozen=True)
class MechanismEmergenceAudit:
    """Artifact-only account of the first observed evidence per mechanism."""

    status: str
    observed: dict[str, bool]
    first_evidence: dict[str, dict[str, Any] | None]
    publishable_case_study: bool

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _proposal_context(run_dir: Path, evidence_path: Path) -> dict[str, Any]:
    proposal_dir = next(
        (parent for parent in evidence_path.parents if parent.name.startswith("proposal_")),
        None,
    )
    if proposal_dir is None or not proposal_dir.is_relative_to(run_dir):
        return {"artifact": evidence_path.relative_to(run_dir).as_posix()}
    proposal = _read_json(proposal_dir / "proposal.json")
    decision = _read_json(proposal_dir.parent / "decision.json")
    proposal_index = proposal.get("index")
    outcome = next(
        (
            row
            for row in decision.get("outcomes", [])
            if isinstance(row, dict) and row.get("index") == proposal_index
        ),
        {},
    )
    return {
        "artifact": evidence_path.relative_to(run_dir).as_posix(),
        "proposal": proposal_dir.relative_to(run_dir).as_posix(),
        "proposal_round": proposal.get("round"),
        "proposal_summary": proposal.get("summary", ""),
        "accepted": outcome.get("accepted") is True,
    }


def _observed_mechanisms(evidence: dict[str, Any]) -> set[str]:
    observed: set[str] = set()
    if isinstance(evidence.get("skills_loaded"), list) and evidence["skills_loaded"]:
        observed.add("skill")
    calls = evidence.get("successful_tool_calls", [])
    mcp_call = isinstance(calls, list) and any(
        isinstance(call, dict)
        and str(call.get("tool_name", "")).startswith(("mcp__", "mcp_"))
        for call in calls
    )
    if evidence.get("mcp_calls", 0) > 0 or mcp_call:
        observed.add("mcp")
    if evidence.get("compaction_policy_verified") is True:
        observed.add("compaction")
    return observed


def audit_pi_mechanism_emergence(run_dir: Path | str) -> MechanismEmergenceAudit:
    """Summarize Pi mechanism evidence without changing experimental outcomes."""
    root = Path(run_dir)
    first_evidence: dict[str, dict[str, Any] | None] = {
        mechanism: None for mechanism in _MECHANISMS
    }
    if root.is_dir():
        for evidence_path in sorted(root.rglob("pi-mechanism-evidence.json")):
            evidence = _read_json(evidence_path)
            context = _proposal_context(root, evidence_path)
            # Candidate-training evidence from a rejected proposal proves only
            # that a temporary candidate executed.  It cannot support a claim
            # about the accepted/final Pi harness.
            if context.get("proposal") and context.get("accepted") is not True:
                continue
            for mechanism in _observed_mechanisms(evidence):
                if first_evidence[mechanism] is None:
                    first_evidence[mechanism] = context

    observed = {mechanism: first_evidence[mechanism] is not None for mechanism in _MECHANISMS}
    publishable = all(observed.values())
    return MechanismEmergenceAudit(
        status="observed" if publishable else "incomplete",
        observed=observed,
        first_evidence=first_evidence,
        publishable_case_study=publishable,
    )


def write_pi_mechanism_audit(
    run_dir: Path | str,
) -> tuple[Path, MechanismEmergenceAudit]:
    """Persist the observational audit beside a completed run's result files."""
    root = Path(run_dir)
    report = audit_pi_mechanism_emergence(root)
    path = root / "case-study-audit.json"
    ArtifactStore(root).write_json(path, report.to_json())
    return path, report
