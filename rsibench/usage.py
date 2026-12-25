"""Thread-safe controller usage meter."""

from __future__ import annotations

import threading


class UsageMeter:
    """Record token and dollar usage without enforcing the configured budget."""

    def __init__(self, budget_tokens: int):
        self.budget_tokens = int(budget_tokens)
        self.tokens_spent = 0
        self.usd_spent = 0.0
        self.calls = 0
        self._lock = threading.Lock()

    @classmethod
    def resume(
        cls, budget_tokens: int, *, tokens_spent: int, usd_spent: float, calls: int
    ) -> "UsageMeter":
        meter = cls(budget_tokens)
        meter.tokens_spent = int(tokens_spent)
        meter.usd_spent = float(usd_spent)
        meter.calls = int(calls)
        return meter

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self.budget_tokens - self.tokens_spent)

    def snapshot(self) -> tuple[int, float]:
        with self._lock:
            return (self.tokens_spent, self.usd_spent)

    def charge(self, *, tokens: int, cost_usd: float = 0.0) -> None:
        with self._lock:
            self.tokens_spent += int(tokens)
            self.usd_spent += float(cost_usd)
            self.calls += 1

    def delta_since(self, snapshot: tuple[int, float]) -> tuple[int, float]:
        with self._lock:
            return (
                self.tokens_spent - snapshot[0],
                self.usd_spent - snapshot[1],
            )
