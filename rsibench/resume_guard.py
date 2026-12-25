"""Bound the SForge auto-resume loop when every attempt fails identically.

``sforge.harness.run_agent`` resumes an agent up to ``MAX_RESUMES`` (100) times
whenever a segment exits after at least one second, with no error
classification and no backoff.  A provider that answers every request with a
throttle or a hard rejection therefore produces 100 near-instant segments: the
trial burns wall-clock and provider budget, the sandbox lifetime is consumed,
and the cell ends with no authoritative score.

That loop lives in the vendored runtime covered by ``toolchain_lock_sha256``,
so the bound is applied from the repo-owned backend instead.  The backend
reports each agent segment here; the guard decides whether the segment was
*futile* (it ended in a provider-owned terminal error without doing work) and
either paces the next resume or aborts the run so the outer attempt ladder can
retry it as an infrastructure failure.

Only the structured terminal error is classified, never the raw transcript: an
agent's own tool output routinely contains strings such as ``HTTP 503``, and
scanning the whole tail would invent provider failures out of task content.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from .failure_policy import FailureDisposition, classify_failure

__all__ = [
    "AgentResumeFutilityError",
    "ResumeFutilityGuard",
]

# Resuming cannot repair a rejected request: a bad key, a missing model, or a
# malformed body fails identically forever, so one observation is enough.
_FATAL_DISPOSITIONS = frozenset({FailureDisposition.INFRA_FATAL})
# Throttles and severed streams may clear on their own, so these are paced
# first and only abort once the provider has proved it is not recovering.
_THROTTLE_DISPOSITIONS = frozenset(
    {
        FailureDisposition.PROVIDER_API_429,
        FailureDisposition.PROVIDER_TPM_LIMIT,
        FailureDisposition.PROVIDER_STREAM_ERROR,
    }
)

_DEFAULT_MAX_FUTILE_RESUMES = 3
_DEFAULT_PRODUCTIVE_SECONDS = 120.0
_DEFAULT_BACKOFF_BASE_SECONDS = 15.0
_DEFAULT_BACKOFF_CAP_SECONDS = 300.0


class AgentResumeFutilityError(RuntimeError):
    """Raised when resuming an agent cannot plausibly make progress.

    The message embeds the provider's own terminal error so
    ``rsibench.failure_policy.classify_failure`` keeps the original
    disposition; the failure must stay infrastructure-owned and must never be
    recorded as a model score.
    """

    def __init__(
        self,
        *,
        disposition: FailureDisposition,
        futile_segments: int,
        detail: str,
    ) -> None:
        self.disposition = disposition
        self.futile_segments = futile_segments
        self.detail = detail
        super().__init__(
            f"SForge agent resume futility: {futile_segments} consecutive "
            f"resume attempt(s) ended in {disposition.value} without "
            f"progressing; original={detail}"
        )


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


@dataclass
class ResumeFutilityGuard:
    """Track consecutive futile agent segments for one trial.

    ``observe`` is called once per agent segment.  It returns the number of
    seconds the caller should sleep before letting SForge resume, and raises
    :class:`AgentResumeFutilityError` once resuming is pointless.
    """

    max_futile_resumes: int = field(
        default_factory=lambda: _env_int(
            "RSIBENCH_AGENT_RESUME_FUTILITY_MAX", _DEFAULT_MAX_FUTILE_RESUMES
        )
    )
    productive_seconds: float = field(
        default_factory=lambda: _env_float(
            "RSIBENCH_AGENT_RESUME_PRODUCTIVE_SECONDS",
            _DEFAULT_PRODUCTIVE_SECONDS,
        )
    )
    backoff_base_seconds: float = field(
        default_factory=lambda: _env_float(
            "RSIBENCH_AGENT_RESUME_BACKOFF_BASE_SECONDS",
            _DEFAULT_BACKOFF_BASE_SECONDS,
        )
    )
    backoff_cap_seconds: float = field(
        default_factory=lambda: _env_float(
            "RSIBENCH_AGENT_RESUME_BACKOFF_CAP_SECONDS",
            _DEFAULT_BACKOFF_CAP_SECONDS,
        )
    )
    futile_segments: int = 0
    paced_seconds: float = 0.0
    events: list[dict[str, object]] = field(default_factory=list)

    def observe(
        self,
        *,
        terminal_detail: str | None,
        elapsed_seconds: float,
        timed_out: bool,
    ) -> float:
        """Classify one agent segment and return the pacing delay in seconds.

        A segment is futile only when the provider emitted a terminal error of
        its own and the segment was too short to have done useful work.  A
        timeout is the expected budget-exhaustion path and never counts, and any
        productive segment clears the streak so a transient blip mid-run does
        not accumulate toward the abort.
        """
        if timed_out:
            self.futile_segments = 0
            return 0.0
        disposition = (
            classify_failure(terminal_detail) if terminal_detail else None
        )
        futile = disposition in _FATAL_DISPOSITIONS or (
            disposition in _THROTTLE_DISPOSITIONS
            and elapsed_seconds < self.productive_seconds
        )
        if not futile:
            self.futile_segments = 0
            return 0.0

        assert disposition is not None
        detail = (terminal_detail or "").strip()
        self.futile_segments += 1
        # A rejected request is deterministic; pacing it only delays the
        # inevitable, so surface it on the first observation.
        limit = 1 if disposition in _FATAL_DISPOSITIONS else self.max_futile_resumes
        if self.futile_segments >= limit:
            raise AgentResumeFutilityError(
                disposition=disposition,
                futile_segments=self.futile_segments,
                detail=detail[-2_000:],
            )

        delay = min(
            self.backoff_cap_seconds,
            self.backoff_base_seconds * (2 ** (self.futile_segments - 1)),
        )
        self.paced_seconds += delay
        self.events.append(
            {
                "kind": "agent_resume_paced",
                "source": "rsibench-resume-guard",
                "category": disposition.value,
                "futile_segments": self.futile_segments,
                "delay_seconds": delay,
                "segment_seconds": round(float(elapsed_seconds), 3),
            }
        )
        return delay

    def pace(self, delay_seconds: float) -> None:
        """Sleep for the delay returned by :meth:`observe`."""
        if delay_seconds > 0:
            time.sleep(delay_seconds)
