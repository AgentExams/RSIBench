"""Proposal ledger L_t under the three feedback conditions, eqs (12)-(14).

- no_update (eq 12):      A_{t+1} = A_t for all t; the agent-visible ledger
                          stays empty (there is nothing to inherit).
- accepted_only (eq 13):  L_{t+1} = L_t u {(Delta_t, d_t, +1) : alpha_t = 1};
                          the agent sees successful modifications only.
- accepted_ledger (eq 14): L_{t+1} = L_t u {(Delta_t, d_t, alpha_t)};
                          rejected proposals become negative feedback.

A full log of every outcome is always kept for analysis; the condition only
controls what the *agent* sees in its context c_t.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .types import FeedbackCondition, ProposalOutcome, RoundRecord


class Ledger:
    def __init__(
        self,
        condition: FeedbackCondition | str,
        visible_path: Path | str | None = None,
        *,
        audit_path: Path | str | None = None,
    ):
        self.condition = FeedbackCondition(condition)
        self.entries: list[ProposalOutcome] = []      # agent-visible L_t
        self.full_log: list[ProposalOutcome] = []     # experimenter-visible, all outcomes
        self.round_log: list[RoundRecord] = []        # immutable, one row per round
        self.visible_round_log: list[dict] = []
        self.visible_path = Path(visible_path) if visible_path is not None else None
        self.audit_path = Path(audit_path) if audit_path is not None else None
        for path in (self.visible_path, self.audit_path):
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch(exist_ok=False)

    @classmethod
    def resume(
        cls,
        condition: FeedbackCondition | str,
        rounds: list[RoundRecord],
        visible_path: Path | str,
        *,
        audit_path: Path | str,
    ) -> "Ledger":
        """Restore in-memory feedback while appending to existing JSONL files."""
        ledger = cls.__new__(cls)
        ledger.condition = FeedbackCondition(condition)
        ledger.entries = []
        ledger.full_log = []
        ledger.round_log = []
        ledger.visible_round_log = []
        ledger.visible_path = Path(visible_path)
        ledger.audit_path = Path(audit_path)
        for path in (ledger.visible_path, ledger.audit_path):
            if not path.is_file():
                raise FileNotFoundError(f"missing resumable ledger: {path}")
        for record in rounds:
            ledger.round_log.append(record)
            for outcome in record.outcomes:
                ledger._record_outcome(outcome)
            visible = ledger._visible_round(record)
            if visible is not None:
                ledger.visible_round_log.append(visible)
        return ledger

    def _record_outcome(self, outcome: ProposalOutcome) -> None:
        self.full_log.append(outcome)
        if self.condition is FeedbackCondition.NO_UPDATE:
            return
        if self.condition is FeedbackCondition.ACCEPTED_ONLY and not outcome.accepted:
            return
        self.entries.append(outcome)

    @staticmethod
    def _append(path: Path | None, payload: dict) -> None:
        if path is None:
            return
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _outcome_is_visible(self, outcome: ProposalOutcome) -> bool:
        if self.condition is FeedbackCondition.NO_UPDATE:
            return False
        if self.condition is FeedbackCondition.ACCEPTED_ONLY:
            return outcome.accepted
        return True

    def _visible_round(self, record: RoundRecord) -> dict | None:
        if self.condition is FeedbackCondition.NO_UPDATE:
            return None
        payload = record.to_ledger_json()
        if self.condition is FeedbackCondition.ACCEPTED_ONLY:
            visible = [
                outcome.to_json() for outcome in record.outcomes if outcome.accepted
            ]
            if not visible:
                return None
            payload["outcomes"] = visible
            # Free-form notes may describe rejected candidates and therefore are
            # part of the experimenter audit, not accepted-only feedback.
            payload["note"] = ""
        return payload

    def record(self, outcome: ProposalOutcome) -> None:
        """Record a legacy standalone outcome.

        New transition code uses :meth:`record_round`; this method remains for
        callers that construct proposal ledgers directly.
        """
        self._record_outcome(outcome)
        payload = outcome.to_json()
        self._append(self.audit_path, payload)
        if self._outcome_is_visible(outcome):
            self._append(self.visible_path, payload)

    def record_round(self, record: RoundRecord) -> None:
        """Append one complete, immutable audit row after a round decision."""
        self.round_log.append(record)
        for outcome in record.outcomes:
            self._record_outcome(outcome)
        self._append(self.audit_path, record.to_ledger_json())
        visible = self._visible_round(record)
        if visible is not None:
            self.visible_round_log.append(visible)
            self._append(self.visible_path, visible)

    def render(self, max_entries: int = 20) -> str:
        """Human/model-readable ledger for the proposal context c_t, eq (5)."""
        if not self.entries:
            return "(ledger is empty)"
        lines = []
        for e in self.entries[-max_entries:]:
            sign = "+1 ACCEPTED" if e.accepted else "-1 REJECTED"
            d = f"{e.d_t:+.4f}" if e.d_t is not None else "n/a (guard)"
            reasons = f" | guard: {'; '.join(e.guard.violations)}" if e.guard.violations else ""
            lines.append(
                f"[round {e.round} proposal {e.index}] {sign} | d_t={d} | "
                f"mechanisms={','.join(e.mechanisms) or 'unclassified'} | "
                f"{e.diff_stat} | {e.summary}{reasons}"
            )
        return "\n".join(lines)

    def to_json(self) -> list[dict]:
        if self.round_log:
            return list(self.visible_round_log)
        return [e.to_json() for e in self.full_log]
