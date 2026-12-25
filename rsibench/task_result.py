from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TrialArtifacts:
    trial_id: str
    trial_dir: str
    trajectory_path: str | None = None
    raw_paths: list[str] = field(default_factory=list)


@dataclass
class ProviderResult:
    task_id: str
    reward: float
    passed: int
    total: int
    error: str | None = None
    agent_error: str | None = None
    guard_violations: list[str] = field(default_factory=list)
    tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    # Cache components are subsets of ``input_tokens`` (Anthropic/Pi convention),
    # never additive.  Carrying them separately is what lets the task-agent be
    # priced at real cache rates instead of a blended input/output mean.
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    actual_usd: float | None = None
    actual_usd_status: str = "missing_price"
    actual_usd_source: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    stdout_excerpt: str = ""
    diff: str = ""
    artifacts: TrialArtifacts | None = None
    mechanism_evidence: dict[str, Any] = field(default_factory=dict)
