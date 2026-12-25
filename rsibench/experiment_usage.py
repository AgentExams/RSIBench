"""Whole-controller token and cost accounting for one RSIBench cell."""

from __future__ import annotations

from typing import Any


def _component(
    tokens: int,
    reported_cost_usd: float,
    *,
    fallback_usd_per_million: float,
) -> dict[str, Any]:
    tokens = max(0, int(tokens or 0))
    reported = max(0.0, float(reported_cost_usd or 0.0))
    if reported > 0.0 or tokens == 0:
        return {
            "tokens": tokens,
            "reported_cost_usd": reported,
            "cost_usd": reported,
            "cost_status": "runtime_reported_or_client_estimated",
        }
    if fallback_usd_per_million > 0.0:
        return {
            "tokens": tokens,
            "reported_cost_usd": 0.0,
            "cost_usd": tokens * fallback_usd_per_million / 1_000_000,
            "cost_status": "public_list_blended_fallback",
        }
    return {
        "tokens": tokens,
        "reported_cost_usd": 0.0,
        "cost_usd": None,
        "cost_status": "missing_price",
    }


def whole_experiment_usage(
    *,
    meta_agent_tokens: int,
    meta_agent_cost_usd: float,
    round_task_agent_tokens: int,
    round_task_agent_cost_usd: float,
    state_curve_task_agent_tokens: int = 0,
    state_curve_task_agent_cost_usd: float = 0.0,
    shared_ablation_tokens: int = 0,
    shared_ablation_cost_usd: float = 0.0,
    pi_source_ablation_tokens: int = 0,
    pi_source_ablation_cost_usd: float = 0.0,
    task_blended_usd_per_million: float = 0.0,
    meta_blended_usd_per_million: float = 0.0,
    complete: bool,
) -> dict[str, Any]:
    """Return the non-overlapping spend of the complete controller run.

    ``round_task_agent_*`` covers TRAIN and candidate validation.  The state
    curve covers every held-out generation that was actually evaluated,
    including A0/A_last (so A0/A_last are never added separately on top of the
    state curve).  Retry spend is already folded into the originating Meta or
    task-agent phase.
    """

    components = {
        "search_meta_agent": _component(
            meta_agent_tokens,
            meta_agent_cost_usd,
            fallback_usd_per_million=meta_blended_usd_per_million,
        ),
        "search_task_agent": _component(
            round_task_agent_tokens,
            round_task_agent_cost_usd,
            fallback_usd_per_million=task_blended_usd_per_million,
        ),
        "held_out_state_curve": _component(
            state_curve_task_agent_tokens,
            state_curve_task_agent_cost_usd,
            fallback_usd_per_million=task_blended_usd_per_million,
        ),
        "shared_module_ablation": _component(
            shared_ablation_tokens,
            shared_ablation_cost_usd,
            fallback_usd_per_million=task_blended_usd_per_million,
        ),
        "pi_source_module_ablation": _component(
            pi_source_ablation_tokens,
            pi_source_ablation_cost_usd,
            fallback_usd_per_million=task_blended_usd_per_million,
        ),
    }
    total_tokens = sum(int(item["tokens"]) for item in components.values())
    reported_cost = sum(
        float(item["reported_cost_usd"]) for item in components.values()
    )
    component_costs = [item["cost_usd"] for item in components.values()]
    cost = (
        sum(float(value) for value in component_costs)
        if all(value is not None for value in component_costs)
        else None
    )
    statuses = {str(item["cost_status"]) for item in components.values()}
    return {
        "schema_version": 1,
        "scope": "entire_experiment_controller_run",
        "non_overlapping": True,
        "status": "complete" if complete else "partial",
        "includes": [
            "TRAIN task-agent rollouts",
            "Meta-agent attempts and repairs",
            "candidate validation and review",
            "held-out A0/A_last and optional evaluated generations",
            "optional module ablations",
            "physical/provider retries with reported usage",
        ],
        "components": components,
        "total_tokens": total_tokens,
        "reported_cost_usd": reported_cost,
        "cost_usd": cost,
        "cost_status": (
            statuses.pop() if len(statuses) == 1 else "mixed_component_estimates"
        ),
        "cost_note": (
            "Runtime-reported/client-estimated cost is preferred per phase. "
            "When a runtime reports tokens but no dollars, the fallback uses "
            "the mean public input/output list price and is explicitly labeled."
        ),
    }
