"""Deterministic paired inference for candidate acceptance."""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class StatisticalDecision:
    accepted: bool
    reason: str
    n_pairs: int
    mean_difference: float | None
    lower_bound: float | None
    p_value: float | None
    adjusted_alpha: float
    margin: float

    def to_json(self) -> dict:
        return asdict(self)


def _finite(values: list[float]) -> bool:
    return all(isinstance(value, (int, float)) and math.isfinite(value) for value in values)


def paired_randomization_test(
    differences: list[float], *, exact_max_pairs: int = 20,
    samples: int = 20_000, seed: int = 0,
) -> float:
    """Return a one-sided paired sign-flip p-value for a positive mean effect."""
    if not differences or not _finite(differences):
        return 1.0
    observed = sum(differences) / len(differences)
    count = len(differences)
    if count <= exact_max_pairs:
        extreme = total = 0
        for signs in itertools.product((-1.0, 1.0), repeat=count):
            statistic = sum(
                sign * difference
                for sign, difference in zip(signs, differences, strict=True)
            ) / count
            extreme += statistic >= observed - 1e-15
            total += 1
        return extreme / total
    rng = random.Random(seed)
    extreme = 0
    for _ in range(max(1, samples)):
        statistic = sum(
            (1 if rng.getrandbits(1) else -1) * difference
            for difference in differences
        ) / count
        extreme += statistic >= observed - 1e-15
    return (extreme + 1) / (max(1, samples) + 1)


def clustered_bootstrap_lower_bound(
    differences: list[float], *, confidence: float = 0.95,
    samples: int = 20_000, seed: int = 0,
) -> float:
    """Return a percentile lower bound over task-level paired differences."""
    rng = random.Random(seed)
    count = len(differences)
    means = [
        sum(differences[rng.randrange(count)] for _ in range(count)) / count
        for _ in range(max(1, samples))
    ]
    means.sort()
    index = max(0, min(len(means) - 1, int((1.0 - confidence) * len(means))))
    return means[index]


def statistical_gate(
    differences: list[float], *, alpha: float, proposals: int, margin: float,
    confidence: float, bootstrap_count: int, randomization_count: int,
    exact_max_pairs: int, seed: int, min_pairs: int,
) -> StatisticalDecision:
    adjusted = alpha / max(1, proposals)
    if len(differences) < min_pairs:
        return StatisticalDecision(False, "insufficient_pairs", len(differences), None, None, None, adjusted, margin)
    if not _finite(differences):
        return StatisticalDecision(False, "non_finite_difference", len(differences), None, None, None, adjusted, margin)
    mean = sum(differences) / len(differences)
    p_value = paired_randomization_test(
        differences, exact_max_pairs=exact_max_pairs,
        samples=randomization_count, seed=seed,
    )
    lower = clustered_bootstrap_lower_bound(
        differences, confidence=confidence, samples=bootstrap_count, seed=seed + 1,
    )
    if mean <= margin:
        reason = "mean_does_not_exceed_margin"
    elif p_value > adjusted:
        reason = "randomization_not_significant"
    elif lower <= margin:
        reason = "confidence_interval_crosses_margin"
    else:
        reason = "accepted"
    return StatisticalDecision(
        reason == "accepted", reason, len(differences), mean, lower,
        p_value, adjusted, margin,
    )
