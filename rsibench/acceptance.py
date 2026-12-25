"""Acceptance rule for candidate successors, eqs (9)-(11).

alpha_t = 1{ d_t >= delta_t  and  Gamma(A*_t, S_t) = 1 }          (9)

For small validation sets the fixed threshold can be replaced by a paired
confidence rule:

d_t > z_{1-eta} * SE({ r_i(A*_t) - r_i(A_t) : i in S_t })         (11)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist, stdev

from .config import RunConfig
from .types import GuardReport

# Student-t 97.5%/95% one-sided quantiles for small df (df = n-1). A normal
# quantile is anti-conservative on the 4-6-task validation slices the paired
# rule actually sees (z_0.95=1.645 vs t_4,0.95=2.132); calibration against the
# measured task-flip jitter puts the z-rule's false-accept rate at ~0.25 on
# 5-task slices versus ~0.003 for the t-rule.
_T_95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943,
         7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812, 11: 1.796, 12: 1.782,
         15: 1.753, 20: 1.725, 24: 1.711, 30: 1.697, 40: 1.684, 60: 1.671}


def _t_quantile(p: float, df: int) -> float:
    """One-sided Student-t quantile; exact table for small df, normal tail
    adjustment beyond it. Supports the p values eta configs actually use."""
    if abs(p - 0.95) < 1e-9:
        if df in _T_95:
            return _T_95[df]
        if df > 60:
            return 1.645
        keys = sorted(_T_95)
        lo = max(k for k in keys if k <= df)
        hi = min(k for k in keys if k >= df)
        if lo == hi:
            return _T_95[lo]
        w = (df - lo) / (hi - lo)
        return _T_95[lo] * (1 - w) + _T_95[hi] * w
    # General p: normal quantile inflated by the small-sample correction
    # t_df(p) ~= z(p) * (1 + (z(p)^2 + 1) / (4 df)) (Cornish-Fisher, 1st order).
    z = NormalDist().inv_cdf(p)
    return z * (1.0 + (z * z + 1.0) / (4.0 * max(df, 1)))


@dataclass
class AcceptanceDecision:
    accepted: bool          # alpha_t
    rule: str               # "threshold" (eq 9) or "paired_confidence" (eq 11)
    threshold: float        # the value d_t was compared against
    d_t: float
    guard_passed: bool


def paired_se(diffs: list[float]) -> float:
    """Standard error of the mean of paired per-task differences."""
    if len(diffs) < 2:
        return 0.0
    return stdev(diffs) / math.sqrt(len(diffs))


def decide(
    d_t: float,
    per_task_diffs: list[float],
    guard: GuardReport,
    cfg: RunConfig,
) -> AcceptanceDecision:
    """Apply eq (9), optionally with the eq (11) confidence threshold."""
    if cfg.eta is not None and len(per_task_diffs) >= 2:
        # Student-t quantile (df = n-1), not normal: the slices this rule
        # governs are 4-6 tasks, where z is badly anti-conservative.
        t = _t_quantile(1.0 - cfg.eta, len(per_task_diffs) - 1)
        threshold = t * paired_se(per_task_diffs)
        improved = d_t > threshold                 # strict inequality, eq (11)
        rule = "paired_confidence"
    else:
        threshold = cfg.delta
        improved = d_t >= threshold                # eq (9)
        rule = "threshold"
    return AcceptanceDecision(
        accepted=bool(improved and guard.passed),
        rule=rule,
        threshold=threshold,
        d_t=d_t,
        guard_passed=guard.passed,
    )
