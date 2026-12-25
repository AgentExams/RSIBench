"""Bounded retry policy for infrastructure failures between fresh sandboxes."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timedelta, timezone
from typing import Any, TypeVar

from .failure_policy import FailureDisposition, classify_failure

T = TypeVar("T")

# Account-level usage-quota exhaustion stays blocked until the provider's quota
# window rolls over, so it gets its own backoff keyed to the stated reset
# instant when available (or a bounded fallback window otherwise).
_ACCOUNT_QUOTA_RE = re.compile(
    r"accountquotaexceeded"
    r"|exceeded the (?:\d+-hour|hourly|daily|weekly|monthly) usage quota"
    r"|daily_limit_exceeded"
    r"|provider daily subscription quota exhausted",
    re.I,
)
# Trailing zone abbreviations (e.g. "UTC") are redundant with numeric offsets and
# not parseable by fromisoformat, so match and discard them.
_QUOTA_RESET_RE = re.compile(
    r"reset at\s+(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})"
    r"(?:\s*([+-]\d{2}):?(\d{2}))?",
    re.I,
)
_QUOTA_RESET_FLOOR_SECONDS = 30.0
_QUOTA_RESET_CEILING_SECONDS = 6.0 * 3600.0
_QUOTA_FALLBACK_SECONDS = 30.0 * 60.0

# Shared sandbox control plane: outages are correlated across concurrent trials,
# so control-plane 5xx/transport errors use a longer backoff ladder than
# per-sandbox faults.
_CONTROL_PLANE_MARKERS = (
    "sandboxmanagererror",
    "manager returned",
    "sandbox manager",
    "harborcontrollertimeouterror",
)
_CONTROL_PLANE_STATUS_MARKERS = (
    "500",
    "502",
    "503",
    "504",
    "upstream connect error",
    "disconnect/reset before headers",
    "connection refused",
)
_CONTROL_PLANE_FLOOR_SECONDS = 30.0
_CONTROL_PLANE_CEILING_SECONDS = 240.0


def is_account_quota_exhausted(error: str | None) -> bool:
    """Return true for an account-level usage-quota exhaustion."""
    return bool(error) and bool(_ACCOUNT_QUOTA_RE.search(str(error)))


def quota_reset_delay_seconds(
    error: str | None, *, now: float | None = None
) -> float | None:
    """Seconds to wait for the reset instant named in a quota error message."""
    if not error:
        return None
    match = _QUOTA_RESET_RE.search(str(error))
    if not match:
        return None
    date_text, time_text, offset_hours, offset_minutes = match.groups()
    try:
        moment = datetime.fromisoformat(f"{date_text}T{time_text}")
    except ValueError:
        return None
    if offset_hours is not None:
        sign = -1 if offset_hours.startswith("-") else 1
        moment = moment.replace(
            tzinfo=timezone(
                sign * timedelta(hours=abs(int(offset_hours)), minutes=int(offset_minutes or 0))
            )
        )
    else:
        moment = moment.replace(tzinfo=timezone.utc)
    reference = time.time() if now is None else now
    delay = moment.timestamp() - reference
    return min(max(delay, _QUOTA_RESET_FLOOR_SECONDS), _QUOTA_RESET_CEILING_SECONDS)


def internal_provider_retry_attempts(
    events: Iterable[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Expand runtime-internal API retries into physical attempts.

    Each individual attempt detail is re-classified rather than blindly stamped
    as ``infra_retryable``, falling back to ``infra_retryable`` only when the
    detail itself classifies as ``UNKNOWN``.
    """
    attempts: list[dict[str, str]] = []
    for event in events:
        if event.get("kind") != "agent_api_retry":
            continue
        try:
            count = max(0, int(event.get("count", 1)))
        except (TypeError, ValueError):
            count = 1
        source = str(event.get("source") or "agent runtime")
        detail = str(
            event.get("detail")
            or f"internal provider API retry observed in {source}"
        )
        raw_attempt_details = event.get("attempt_details")
        attempt_details = (
            [str(item) for item in raw_attempt_details]
            if isinstance(raw_attempt_details, list)
            else []
        )
        if len(attempt_details) != count:
            attempt_details = [detail] * count
        for attempt_detail in attempt_details:
            disposition = classify_failure(attempt_detail)
            if disposition is FailureDisposition.UNKNOWN:
                disposition = FailureDisposition.INFRA_RETRYABLE
            attempts.append(
                {
                    "error": attempt_detail,
                    "category": disposition.value,
                    "source": source,
                }
            )
    return attempts


def unrecovered_infrastructure_attempt_count(
    summary: Mapping[str, Any],
) -> int:
    """Return attempts that did not end in a valid scored observation."""
    physical = max(0, int(summary.get("physical_infra_attempt_count", 0) or 0))
    recovered = max(0, int(summary.get("recovered_infra_attempt_count", 0) or 0))
    return max(0, physical - recovered)


def is_retryable_infrastructure_error(error: str | None) -> bool:
    """Retry only failures explicitly owned by transient infrastructure."""
    return classify_failure(error) in {
        FailureDisposition.INFRA_RETRYABLE,
        FailureDisposition.PROVIDER_API_429,
        FailureDisposition.PROVIDER_TPM_LIMIT,
        FailureDisposition.PROVIDER_STREAM_ERROR,
    }


def is_429_resume_eligible(error: str | None) -> bool:
    """Return true only for a provider rate-limit failure."""
    if not error or classify_failure(error) not in {
        FailureDisposition.PROVIDER_API_429,
        FailureDisposition.PROVIDER_TPM_LIMIT,
    }:
        return False
    lowered = " ".join(str(error).lower().split())
    has_429 = "429" in lowered or "too many requests" in lowered
    other_status = any(
        token in lowered
        for token in (" 408", " 500", " 502", " 503", " 504", "timeout", "unavailable")
    )
    return has_429 and not other_status


def is_control_plane_outage(error: str | None) -> bool:
    """Whether the shared sandbox control plane refused or timed out."""
    if not error:
        return False
    lowered = " ".join(str(error).lower().split())
    if not any(marker in lowered for marker in _CONTROL_PLANE_MARKERS):
        return False
    return any(status in lowered for status in _CONTROL_PLANE_STATUS_MARKERS)


def retry_delay_seconds(error: str | None, attempt_index: int) -> float:
    """Select retry delay according to failure class and attempt index."""
    if is_account_quota_exhausted(error):
        reset_delay = quota_reset_delay_seconds(error)
        return reset_delay if reset_delay is not None else _QUOTA_FALLBACK_SECONDS
    if is_429_resume_eligible(error):
        return 30.0 * 60.0
    if is_control_plane_outage(error):
        return min(
            _CONTROL_PLANE_CEILING_SECONDS,
            _CONTROL_PLANE_FLOOR_SECONDS * 2.0 ** attempt_index,
        )
    return min(5.0, 2.0 ** attempt_index)


def run_with_infra_retries(
    call: Callable[[], T],
    *,
    max_retries: int,
    error_of: Callable[[T], str | None],
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[T, list[T]]:
    """Run until clean or the bounded fresh-sandbox policy is exhausted."""
    if max_retries < 0:
        raise ValueError("max_retries must be nonnegative")
    failures: list[T] = []
    for attempt_index in range(max_retries + 1):
        result = call()
        error = error_of(result)
        if not error:
            return result, failures
        failures.append(result)
        if (
            attempt_index >= max_retries
            or not is_retryable_infrastructure_error(error)
        ):
            return result, failures
        sleep(retry_delay_seconds(error, attempt_index))
    raise AssertionError("unreachable")
