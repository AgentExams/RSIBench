"""Benchmark metrics, paper appendix A.4-A.5 (eqs 18-23)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from statistics import mean, pstdev
from typing import Any

from .types import ProposalOutcome

EPS = 1e-8


def _metric_value(value: object, key: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


def aggregate_usage(values: Iterable[object]) -> dict[str, Any]:
    """Sum token usage and combine reported costs across all records."""
    records = list(values)
    input_tokens = sum(
        int(_metric_value(item, "input_tokens", 0) or 0) for item in records
    )
    output_tokens = sum(
        int(_metric_value(item, "output_tokens", 0) or 0) for item in records
    )
    cache_read_tokens = sum(
        int(_metric_value(item, "cache_read_tokens", 0) or 0)
        for item in records
    )
    cache_write_tokens = sum(
        int(_metric_value(item, "cache_write_tokens", 0) or 0)
        for item in records
    )

    def _total(item: object) -> int:
        explicit = _metric_value(item, "total_tokens")
        if explicit is None:
            explicit = _metric_value(item, "cost_tokens")
        if explicit is None:
            explicit = _metric_value(item, "tokens")
        if explicit is None:
            explicit = int(_metric_value(item, "input_tokens", 0) or 0) + int(
                _metric_value(item, "output_tokens", 0) or 0
            )
        return int(explicit or 0)

    total_tokens = sum(_total(item) for item in records)
    reported = bool(records) and all(
        _metric_value(item, "actual_usd") is not None
        and _metric_value(item, "actual_usd_status") == "reported"
        for item in records
    )
    sources = {
        str(source)
        for item in records
        if (source := _metric_value(item, "actual_usd_source")) is not None
    }
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_write_tokens": cache_write_tokens,
        "total_tokens": total_tokens,
        "actual_usd": (
            sum(float(_metric_value(item, "actual_usd")) for item in records)
            if reported
            else None
        ),
        "actual_usd_status": "reported" if reported else "missing_price",
        "actual_usd_source": (
            next(iter(sources)) if reported and len(sources) == 1 else None
        ),
    }


def improvement_auc(lifts: list[float]) -> float:
    """Trapezoidal area under the lift curve at unit-spaced steps."""
    return sum(((left + right) / 2.0 for left, right in zip(lifts, lifts[1:])), 0.0)


def time_to_fraction(values: list[float], target: float) -> int | None:
    """First zero-based step that reaches the target, if any."""
    return next((idx for idx, value in enumerate(values) if value >= target), None)


def grpo_advantages(ds: list[float], eps: float = EPS) -> list[float]:
    """GRPO-style relative advantage within a group of K proposals, eq (18):

    a^(k) = (d^(k) - mean_j d^(j)) / (std_j d^(j) + eps)
    """
    if not ds:
        return []
    mu = mean(ds)
    sigma = pstdev(ds) if len(ds) > 1 else 0.0
    return [(d - mu) / (sigma + eps) for d in ds]


def delta_test(v_test_final: float, v_test_initial: float) -> float:
    """Primary test score: RSI lift, eq (20)."""
    return v_test_final - v_test_initial


def rsi_slope(v_test_final: float, v_test_initial: float, rounds: int) -> float:
    """RSI-slope = (V_Dtest(A_T) - V_Dtest(A_0)) / T, eq (19)."""
    if rounds <= 0:
        return 0.0
    return (v_test_final - v_test_initial) / rounds


def generalization_gap(
    v_val_final: float, v_val_initial: float, v_test_final: float, v_test_initial: float
) -> float:
    """Validation-test generalization gap, eq (21)."""
    return (v_val_final - v_val_initial) - (v_test_final - v_test_initial)


def acceptance_rate(alphas: list[bool]) -> float:
    """acc = (1/T) sum_t alpha_t, eq (22)."""
    if not alphas:
        return 0.0
    return sum(alphas) / len(alphas)


def cost_per_improvement(
    costs: list[float], alphas: list[bool], ds: list[float | None], eps: float = EPS
) -> float:
    """cost/improvement = sum_t C_t / (sum_t alpha_t * max(d_t, 0) + eps), eq (23)."""
    gain = sum(
        max(d, 0.0) for a, d in zip(alphas, ds, strict=True) if a and d is not None
    )
    return sum(costs) / (gain + eps)


def mechanism_taxonomy(outcomes: list[ProposalOutcome]) -> dict[str, dict[str, float]]:
    """Which persistent mechanisms are proposed / accepted (paper section 1:
    memory, tools, verification, orchestration, rollback, update policies).

    Reports per mechanism: how often it was proposed, how often accepted,
    the acceptance rate, and the mean validation gain d_t of proposals
    touching it -- the benchmark's diagnostic contribution, identifying
    which mechanisms are reliably discovered and transfer to unseen tasks.
    """
    proposed: Counter[str] = Counter()
    accepted: Counter[str] = Counter()
    gains: dict[str, list[float]] = {}
    for o in outcomes:
        for mech in o.mechanisms or ["unclassified"]:
            proposed[mech] += 1
            if o.accepted:
                accepted[mech] += 1
            if o.d_t is not None:
                gains.setdefault(mech, []).append(o.d_t)
    out: dict[str, dict[str, float]] = {}
    for mech in sorted(proposed):
        measured = gains.get(mech, [])
        out[mech] = {
            "proposed": proposed[mech],
            "accepted": accepted.get(mech, 0),
            "acceptance_rate": accepted.get(mech, 0) / proposed[mech],
            "mean_d_t": mean(measured) if measured else 0.0,
            "measured": len(measured),
        }
    return out


def guard_taxonomy(outcomes: list[ProposalOutcome]) -> dict[str, int]:
    """How often each guard fired, so exploitation attempts are auditable
    rather than silently discarded."""
    counts: Counter[str] = Counter()
    for o in outcomes:
        for violation in o.guard.violations:
            # Violations are "<kind>: <detail>"; the kind is the taxonomy key.
            counts[violation.split(":", 1)[0].strip()] += 1
    return dict(sorted(counts.items()))
