"""Dispatch one task-agent run to the configured execution backend.

This is the single entry point the RSI loop (``evaluator`` / ``transition``)
calls to run the evolvable harness (A_t) on one task. It is backend-agnostic:
given ``cfg.task_agent_backend`` it delegates the whole docker/sandbox lifecycle
to a native backend and returns a :class:`ProviderResult`, so the paired-
selection / acceptance / ledger machinery consumes every bench identically.

Backends:
  * ``harbor`` (default) -- every materialized Harbor task package (Terminal,
    Crafted-SWE, Science, Frontier, and Repo Reconstruction): the task
    runs inside a native Harbor ``Trial``
    (``run_harbor_task_agent``).
  * ``sforge`` -- edgebench: the task runs in a SForge work container with an
    external judge server (``run_sforge_task_agent``).

Both entry points share this signature/return, so the loop never needs to know
which bench it is scoring.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import RunConfig
from .resources import reserve_launch_resources
from .task_result import ProviderResult


def run_cli_agent(
    harness_dir: Path | str,
    task: Any,
    cfg: RunConfig,
    *,
    capture: bool = False,
) -> ProviderResult:
    """Run the CLI agent described by ``harness_dir`` on ``task``.

    Routes to the native backend named by ``cfg.task_agent_backend`` (default
    ``harbor``). ``capture`` records the agent's behavior (baseline + diff +
    output excerpt) for the meta-agent's meta_workspace; it is off by default
    and only enabled on training runs.
    """
    from .pi_source.runtime import config_for_pi_source_runtime

    harness_dir = Path(harness_dir).resolve()
    cfg, _source_runtime = config_for_pi_source_runtime(harness_dir, cfg)
    try:
        reservation = reserve_launch_resources(cfg)
    except (OSError, RuntimeError, TimeoutError) as exc:
        return ProviderResult(
            task_id=task.task_id,
            reward=0.0,
            passed=0,
            total=0,
            error=f"infra: launch admission failed: {exc}",
        )
    with reservation:
        if cfg.task_agent_backend == "sforge":
            from .integrations.sforge_task_agent import run_sforge_task_agent

            return run_sforge_task_agent(harness_dir, task, cfg, capture=capture)
        from .integrations.harbor_task_agent import run_harbor_task_agent

        return run_harbor_task_agent(harness_dir, task, cfg, capture=capture)
