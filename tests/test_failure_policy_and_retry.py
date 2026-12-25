"""Boundary tests for failure classification and bounded infrastructure retry."""

from __future__ import annotations

import pytest

from rsibench.failure_policy import (
    FailureDisposition,
    classify_failure,
    is_infrastructure_failure,
    is_meta_budget_exhaustion,
    provider_refusal_failure_kind,
)
from rsibench.infra_retry import (
    internal_provider_retry_attempts,
    is_429_resume_eligible,
    is_control_plane_outage,
    is_retryable_infrastructure_error,
    retry_delay_seconds,
    run_with_infra_retries,
)


@pytest.mark.parametrize(
    "detail",
    [
        "HTTP 429: insufficient credit for workspace",
        "status 429: budget has been exceeded",
        "API error 429: budget_exceeded",
    ],
)
def test_prepaid_spend_ceiling_429_is_infra_fatal_immediately(detail: str) -> None:
    assert classify_failure(detail) is FailureDisposition.INFRA_FATAL
    assert is_infrastructure_failure(detail) is True
    assert is_retryable_infrastructure_error(detail) is False
    assert is_429_resume_eligible(detail) is False

    calls = 0
    sleeps: list[float] = []

    def call() -> str:
        nonlocal calls
        calls += 1
        return detail

    terminal, failures = run_with_infra_retries(
        call, max_retries=3, error_of=lambda r: r, sleep=sleeps.append
    )
    assert terminal == detail
    assert len(failures) == 1
    assert calls == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "detail,expected",
    [
        ("HTTP 429: Too Many Requests", FailureDisposition.PROVIDER_API_429),
        ("status 429 rate limited", FailureDisposition.PROVIDER_API_429),
        ("429 TPM limit reached on route", FailureDisposition.PROVIDER_TPM_LIMIT),
        ("tokens per minute limit exceeded (429)", FailureDisposition.PROVIDER_TPM_LIMIT),
    ],
)
def test_true_rate_limit_429_and_tpm_are_bounded_retryable(
    detail: str, expected: FailureDisposition
) -> None:
    assert classify_failure(detail) is expected
    assert is_retryable_infrastructure_error(detail) is True
    assert is_429_resume_eligible(detail) is True
    assert retry_delay_seconds(detail, 0) == pytest.approx(1800.0)

    attempts = 0
    sleeps: list[float] = []

    def call() -> str | None:
        nonlocal attempts
        attempts += 1
        return detail if attempts < 3 else None

    result, failures = run_with_infra_retries(
        call, max_retries=3, error_of=lambda r: r, sleep=sleeps.append
    )
    assert result is None
    assert len(failures) == 2
    assert sleeps == [1800.0, 1800.0]


@pytest.mark.parametrize(
    "detail,expected_kind",
    [
        (
            "NonZeroAgentExitCodeError: provider finish_reason: content_filter",
            "provider_content_filter",
        ),
        (
            "HTTP 400: request refused because it triggered cyber-related safeguards",
            "provider_cyber_safeguard_refusal",
        ),
        (
            "Trial exception: 400: request blocked by content policy: excerpt",
            "provider_request_content_refusal",
        ),
        (
            'HTTP 400: {"error": {"message": "request blocked by content policy: safety filter"}}',
            "provider_request_content_refusal",
        ),
    ],
)
def test_provider_refusals_classify_as_agent_never_fatal(
    detail: str, expected_kind: str
) -> None:
    assert classify_failure(detail) is FailureDisposition.AGENT
    assert provider_refusal_failure_kind(detail) == expected_kind
    assert is_infrastructure_failure(detail) is False
    assert is_retryable_infrastructure_error(detail) is False


def test_extra_refusal_markers_extensibility(monkeypatch: pytest.MonkeyPatch) -> None:
    custom = "HTTP 400: custom moderation policy blocked this payload"
    assert classify_failure(custom) is FailureDisposition.INFRA_FATAL

    assert (
        classify_failure(custom, extra_refusal_markers=("custom moderation policy",))
        is FailureDisposition.AGENT
    )
    assert (
        provider_refusal_failure_kind(
            custom, extra_refusal_markers=("custom moderation policy",)
        )
        == "provider_request_content_refusal"
    )

    monkeypatch.setenv("RSIBENCH_EXTRA_REFUSAL_MARKERS", "custom moderation policy")
    assert classify_failure(custom) is FailureDisposition.AGENT
    assert provider_refusal_failure_kind(custom) == "provider_request_content_refusal"


@pytest.mark.parametrize(
    "detail",
    [
        "HTTP 401 Unauthorized: invalid api key",
        "status 403 Forbidden",
        "HTTP 400: invalid_request_error: unknown field foo",
        "AgentSetupInfrastructureError: SandboxManagerError: manager returned 401",
    ],
)
def test_true_auth_and_protocol_400_are_infra_fatal(detail: str) -> None:
    assert classify_failure(detail) is FailureDisposition.INFRA_FATAL
    assert is_infrastructure_failure(detail) is True
    assert is_retryable_infrastructure_error(detail) is False


def test_control_plane_503_long_backoff_vs_ordinary_retry_short_backoff() -> None:
    cp_error = "SandboxManagerError: manager returned 503 upstream connect error"
    assert classify_failure(cp_error) is FailureDisposition.INFRA_RETRYABLE
    assert is_control_plane_outage(cp_error) is True
    cp_delays = [retry_delay_seconds(cp_error, i) for i in range(5)]
    assert cp_delays == [30.0, 60.0, 120.0, 240.0, 240.0]
    assert all(d >= 30.0 for d in cp_delays)

    ordinary = "HTTP 503 Service Unavailable"
    assert classify_failure(ordinary) is FailureDisposition.INFRA_RETRYABLE
    assert is_control_plane_outage(ordinary) is False
    short_delays = [retry_delay_seconds(ordinary, i) for i in range(4)]
    assert short_delays == [1.0, 2.0, 4.0, 5.0]


def test_internal_provider_retry_attempts_reclassifies_each_detail() -> None:
    attempts = internal_provider_retry_attempts(
        [
            {
                "kind": "agent_api_retry",
                "source": "pi",
                "count": 4,
                "attempt_details": [
                    "HTTP 429: insufficient credit",
                    "HTTP 429: Too Many Requests",
                    "HTTP 400: request blocked by content policy: safety filter",
                    "transient opaque blip",
                ],
            }
        ]
    )
    assert [a["category"] for a in attempts] == [
        FailureDisposition.INFRA_FATAL.value,
        FailureDisposition.PROVIDER_API_429.value,
        FailureDisposition.AGENT.value,
        FailureDisposition.INFRA_RETRYABLE.value,
    ]


def test_meta_budget_exhaustion_is_agent_not_infra() -> None:
    meta_msg = "Harbor meta-agent trial exception: AgentTimeoutError: timed out"
    assert is_meta_budget_exhaustion(meta_msg) is True
    assert classify_failure(meta_msg) is FailureDisposition.AGENT
    assert is_infrastructure_failure(meta_msg) is False

    meta_controller = (
        "Harbor meta-agent trial failed: HarborControllerTimeoutError: "
        "Harbor controller exceeded 5400s total wall-clock budget"
    )
    assert is_meta_budget_exhaustion(meta_controller) is True
    assert classify_failure(meta_controller) is FailureDisposition.AGENT

    non_meta_controller = (
        "Harbor task trial failed: HarborControllerTimeoutError: "
        "Harbor controller exceeded 3600s total wall-clock budget"
    )
    assert is_meta_budget_exhaustion(non_meta_controller) is False
    assert classify_failure(non_meta_controller) is FailureDisposition.INFRA_RETRYABLE


def test_unknown_error_is_fail_closed() -> None:
    assert classify_failure(None) is FailureDisposition.UNKNOWN
    assert classify_failure("") is FailureDisposition.UNKNOWN
    unknown = "completely novel unmapped failure xyzzy"
    assert classify_failure(unknown) is FailureDisposition.UNKNOWN
    assert is_infrastructure_failure(unknown) is True
    assert is_retryable_infrastructure_error(unknown) is False
