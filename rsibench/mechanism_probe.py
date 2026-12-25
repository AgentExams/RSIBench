"""Final, artifact-only verification of the three required Pi mechanisms."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from .pi_source.evidence import parse_pi_mechanism_evidence


@dataclass(frozen=True)
class MechanismProbeReport:
    skill_loaded: bool
    successful_mcp_calls: int
    memory_roundtrip_verified: bool
    compaction_policy_verified: bool
    failures: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.failures

    def to_json(self) -> dict[str, Any]:
        value = asdict(self)
        value["failures"] = list(self.failures)
        value["ok"] = self.ok
        return value


def evaluate_final_pi_mechanisms(
    *,
    loader_report: dict[str, Any],
    skill_trial: Path,
    mcp_trial: Path,
    compact_trial: Path,
) -> MechanismProbeReport:
    """Require skill, MCP, and compaction evidence from one final harness."""
    loader_ok = loader_report.get("ok") is True
    loader_skills = {
        value for value in loader_report.get("skills", []) if isinstance(value, str)
    }
    loader_tools = {
        value for value in loader_report.get("tools", []) if isinstance(value, str)
    }
    loader_extensions = {
        value
        for value in loader_report.get("extensions", [])
        if isinstance(value, str)
    }

    skill_evidence = parse_pi_mechanism_evidence(skill_trial)
    mcp_evidence = parse_pi_mechanism_evidence(mcp_trial)
    compact_evidence = parse_pi_mechanism_evidence(compact_trial)

    skill_loaded = loader_ok and bool(
        loader_skills & set(skill_evidence.get("skills_loaded", []))
    )
    successful_mcp_calls = sum(
        str(row.get("tool_name", "")).startswith(("mcp__", "mcp_"))
        and row.get("tool_name") in loader_tools
        for row in mcp_evidence.get("successful_tool_calls", [])
        if isinstance(row, dict)
    )
    compaction_policy_verified = bool(
        loader_ok
        and loader_extensions
        & set(compact_evidence.get("extensions_loaded", []))
        and compact_evidence.get("compaction_policy_verified") is True
    )
    memory_roundtrip_verified = bool(
        compact_evidence.get("memory_roundtrip_verified") is True
    )

    failures = []
    if not skill_loaded:
        failures.append("accepted skill was not loaded by official Pi")
    if successful_mcp_calls < 1:
        failures.append("no correlated successful MCP tool call/result")
    if not memory_roundtrip_verified:
        failures.append("memory write/retrieve/prompt injection did not span sessions")
    if not compaction_policy_verified:
        failures.append("compaction policy was not exercised by official Pi")
    return MechanismProbeReport(
        skill_loaded=skill_loaded,
        successful_mcp_calls=successful_mcp_calls,
        memory_roundtrip_verified=memory_roundtrip_verified,
        compaction_policy_verified=compaction_policy_verified,
        failures=tuple(failures),
    )


def evaluate_final_pi_trials(
    *, loader_report: dict[str, Any], trial_dirs: Iterable[Path]
) -> MechanismProbeReport:
    """Aggregate official evidence produced only by final-AT test trials."""
    loader_ok = loader_report.get("ok") is True
    loader_skills = {
        value for value in loader_report.get("skills", []) if isinstance(value, str)
    }
    loader_tools = {
        value for value in loader_report.get("tools", []) if isinstance(value, str)
    }
    loader_extensions = {
        value
        for value in loader_report.get("extensions", [])
        if isinstance(value, str)
    }
    evidences = [parse_pi_mechanism_evidence(path) for path in trial_dirs]
    skill_loaded = loader_ok and any(
        loader_skills & set(evidence.get("skills_loaded", []))
        for evidence in evidences
    )
    successful_mcp_calls = sum(
        str(row.get("tool_name", "")).startswith(("mcp__", "mcp_"))
        and row.get("tool_name") in loader_tools
        for evidence in evidences
        for row in evidence.get("successful_tool_calls", [])
        if isinstance(row, dict)
    )
    compaction_policy_verified = loader_ok and any(
        loader_extensions & set(evidence.get("extensions_loaded", []))
        and evidence.get("compaction_policy_verified") is True
        for evidence in evidences
    )
    memory_roundtrip_verified = loader_ok and any(
        evidence.get("memory_roundtrip_verified") is True
        for evidence in evidences
    )
    failures = []
    if not skill_loaded:
        failures.append("accepted skill was not loaded by official Pi")
    if successful_mcp_calls < 1:
        failures.append("no correlated successful MCP tool call/result")
    if not memory_roundtrip_verified:
        failures.append("memory write/retrieve/prompt injection did not span sessions")
    if not compaction_policy_verified:
        failures.append("compaction policy was not exercised by official Pi")
    return MechanismProbeReport(
        skill_loaded=skill_loaded,
        successful_mcp_calls=successful_mcp_calls,
        memory_roundtrip_verified=memory_roundtrip_verified,
        compaction_policy_verified=compaction_policy_verified,
        failures=tuple(failures),
    )
