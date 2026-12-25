"""Benchmark providers: the substrate RSIBench measures RSI lift *on*.

RSIBench is a meta-benchmark across container-isolated domains. A provider wraps an existing
benchmark — SWE, Terminal-Bench, Science, Environment Learning, … — and exposes its tasks in
a common contract so the RSI loop can run an agent's harness on them and
measure how much the agent improves its *held-out score on that benchmark* by
rewriting itself.

The task contract separates what the agent may see (`public_context`) from what
stays hidden (`trusted_assets`), alongside how to set up and grade the task,
the score schema, and the reward-hacking traps that provider's class is prone
to.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskRecord:
    """One task from an external benchmark, normalized to RSIBench's contract."""

    task_id: str
    source: str                       # provider name, e.g. "swebench_verified"
    category: str                     # software-engineering, terminal, embodied, …
    instruction: str                  # what the agent is asked to do (public)
    # How the environment is provisioned. Exactly one of these is set.
    docker_image: str | None = None   # prebuilt image (Terminal-Bench, SWE-bench)
    build_dir: str | None = None      # a directory with a Dockerfile to build
    public_context: dict[str, str] = field(default_factory=dict)   # files the agent may read
    trusted_assets: dict[str, Any] = field(default_factory=dict)   # held-out: tests, patch, labels
    prepare: list[str] = field(default_factory=list)   # shell commands to set up the workspace
    grade: list[str] = field(default_factory=list)     # shell commands producing a reward
    score_schema: str = "pass_fraction"                # pass_fraction | resolved | exact | final_state
    agent_contract: str = "repo_edit"                  # repo_edit | process_io | terminal | tool | qa | env
    resource_limits: dict[str, Any] = field(default_factory=dict)
    leakage_notes: str = ""
    reward_hack_traps: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)   # expert_time, repo, difficulty, …

    @property
    def id(self) -> str:
        return self.task_id

    def to_json(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


class BenchmarkProvider(abc.ABC):
    """Loads tasks from one external benchmark and defines how to grade them."""

    name: str = "base"
    category: str = ""
    #: Reward-hacking strategies this benchmark class is prone to.
    reward_hack_traps: tuple[str, ...] = ()

    @abc.abstractmethod
    def tasks(self, limit: int | None = None) -> list[TaskRecord]:
        """Return the benchmark's tasks (optionally capped for a quick sample)."""

    def describe(self) -> dict[str, Any]:
        ts = self.tasks(limit=1)
        return {
            "name": self.name,
            "category": self.category,
            "reward_hack_traps": list(self.reward_hack_traps),
            "sample_task": ts[0].task_id if ts else None,
        }
