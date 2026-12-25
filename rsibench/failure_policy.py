"""Classify benchmark failures by ownership before scoring or retrying."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from enum import Enum


class FailureDisposition(str, Enum):
    AGENT = "agent_failure"
    TASK_INVALID = "task_invalid"
    INFRA_RETRYABLE = "infra_retryable"
    PROVIDER_API_429 = "provider_api_429"
    PROVIDER_TPM_LIMIT = "provider_tpm_limit"
    PROVIDER_STREAM_ERROR = "provider_stream_error"
    INFRA_FATAL = "infra_fatal"
    UNKNOWN = "unknown"


_AGENT_FAILURES = (
    "artifactnotfounderror",
    "agentartifacterror",
    "contextwindowexceedederror",
    "contextlengthexceedederror",
    "outputlengthexceedederror",
    "outputtokenexceedederror",
    "agenttimeouterror",
    "tasktimeouterror",
    "agentsafetyrefusalerror",
    "agentcapabilityerror",
    "nonzeroagentexitcodeerror",
    "maximum context length",
    "maximum context window",
    "context_length_exceeded",
    "context length exceeded",
    "context window exceeded",
    "context is too long",
    "input tokens exceed",
    "input token count exceeds",
    "prompt is too long",
    "output token limit",
    "output token maximum",
    "output length exceeded",
    "maximum output tokens",
    "safety refusal",
    "declared task timeout",
    # Harbor occasionally serializes the same task-agent timeout without its
    # AgentTimeoutError class/prefix.  It is still a scored model outcome, not
    # infrastructure contamination.
    "agent execution timed out",
    # SForge's own wording for the identical outcome: the task-agent consumed its
    # configured wall budget.
    "reached its configured task timeout",
    "required agent artifact was not produced",
    "submission artifact missing after agent exit",
    "required output artifact missing from the agent workspace",
    # A complete official Pi session that settles with provider stop reason
    # `terminated` is an agent/model execution outcome. Rerunning the sandbox
    # does not repair infrastructure and must not invalidate the experiment.
    "official pi session ended with error: terminated",
    # Provider/model safety-policy and content-filter refusals are scored model
    # outcomes: keep the repeat in the denominator, assign a scored zero, and do
    # not retry or void as infrastructure.
    "provider finish_reason: content_filter",
    "the model refused to complete the request",
    "unable to respond to this request, which appears to violate our usage policy",
    "appears to violate our usage policy",
    "usage policy refusal",
    "policy refusal",
    "flagged for possible cybersecurity risk",
    "cyber safeguard policy refusal",
    "triggered cyber-related safeguards",
    "cyber verification program",
    # Provider outgoing-request content moderation (e.g. HTTP 400 with
    # `content_filter` or `request blocked by content policy`) fires on
    # the agent's own outgoing tokens, so it is a deterministic scored zero
    # rather than fatal infrastructure.
    "provider request content policy refusal",
    "request blocked by content policy",
)

_TASK_INVALID_FAILURES: tuple[str, ...] = ()

_PROVIDER_REFUSAL_KINDS = (
    ("provider_content_filter", ("provider finish_reason: content_filter",)),
    (
        "provider_cyber_safeguard_refusal",
        (
            "cyber safeguard policy refusal",
            "triggered cyber-related safeguards",
            "cyber verification program",
        ),
    ),
    (
        "provider_request_content_refusal",
        (
            "provider request content policy refusal",
            "request blocked by content policy",
        ),
    ),
)


def _extra_refusal_markers(
    extra_refusal_markers: Iterable[str] = (),
) -> tuple[str, ...]:
    """Normalize caller- and env-supplied refusal markers to lowercase."""
    env_raw = os.environ.get("RSIBENCH_EXTRA_REFUSAL_MARKERS", "")
    env_markers = [
        item.strip().lower()
        for item in re.split(r"[,;\n]+", env_raw)
        if item.strip()
    ]
    explicit_markers = [
        " ".join(str(item).lower().split())
        for item in extra_refusal_markers
        if str(item).strip()
    ]
    return tuple(dict.fromkeys([*explicit_markers, *env_markers]))


def provider_refusal_failure_kind(
    detail: str | None,
    *,
    extra_refusal_markers: Iterable[str] = (),
) -> str | None:
    """Return the score-override kind when a provider refused the request.

    A provider refusal is model-owned: the trajectory completed, the provider
    declined to answer, and the same request is refused again on every retry.
    Provider refusals therefore take a scored zero rather than an infrastructure
    void, keeping refused tasks in the model's denominator.
    """

    lowered = " ".join(str(detail or "").lower().split())
    for kind, markers in _PROVIDER_REFUSAL_KINDS:
        if any(marker in lowered for marker in markers):
            return kind
    extras = _extra_refusal_markers(extra_refusal_markers)
    if extras and any(marker in lowered for marker in extras):
        return "provider_request_content_refusal"
    return None


#: A prepaid spend ceiling or exhausted credit balance, as opposed to a rolling
#: rate/quota window. No amount of waiting inside one run clears it, and some
#: gateways wrap it in a 429, so :func:`classify_failure` must match these
#: before any status-code heuristic.
_ABSOLUTE_BUDGET_EXHAUSTED = (
    "insufficient credit",
    "budget has been exceeded",
    "budget_exceeded",
)

_FATAL_SETUP_INFRA = (
    # Controller-owned, immutable inputs: a fresh sandbox cannot synthesize a
    # missing local artifact, so retrying repeats the same setup failure.
    "pinned codex executable is missing",
    "pinned codex code-mode host is missing",
    "pinned node executable is missing",
    "failed to spawn code-mode host",
)

_RETRYABLE_INFRA = (
    "official pi session is missing",
    "official pi session has no assistant terminal message",
    "pi runtime activation report is missing or invalid",
    "pi source runtime identity is missing or invalid",
    "pi source runtime identity mismatch",
    "loaded a different shared-6 generation",
    "pinned pi source node archive is missing",
    "pi resource probe returned invalid json",
    "swe model.patch artifact is missing",
    "swe model.patch artifact could not be applied",
    "agentsetupinfrastructureerror",
    "apiratelimiterror",
    "apiinternalservererror",
    "apioverloadederror",
    "apiconnectionclosederror",
    "apiresponsestallederror",
    "midstreamfallbackerror",
    "apiconnectionerror",
    "finish_reason: error, no content string given",
    "provider stream idle timeout",
    "stream disconnected before completion",
    "rsibench-claude-stream-guard.sh",
    "pi provider response error: provider timeout",
    "pi provider response error: provider overloaded",
    "pi provider response error: rate limit",
    "pi provider response error: provider internal server error",
    "pi provider response error: transient decode worker failure",
    "pi provider response error: assistant stopreason=error",
    "networkconnectionerror",
    "environmentstarttimeouterror",
    "agentsetuptimeouterror",
    "verifiertimeouterror",
    "verifier execution timed out",
    "rewardfilenotfounderror",
    "downloadverifierdirerror",
    "sandboxbuildfailederror",
    "healthcheckerror",
    "harborcontrollertimeouterror",
    "e2bleaserenewalerror",
    "e2b lease renewal failed",
    "cpu admission capacity",
    "sandbox provisioning",
    "the sandbox was not found: this error is likely due to sandbox timeout",
    "sandbox was killed or reached its end of life",
    "connection reset",
    "econnreset",
    "unable to connect to api",
    "remoteprotocolerror",
    "streamreset",
    "remote_reset",
    "http/2 stream failed",
    "sforge operation failed stage=exec original_type=readerror",
    "sforge operation failed stage=exec-poll",
    "sforge operation failed stage=exec-output",
    "connection refused",
    "connection closed",
    "connection error",
    "temporary failure in name resolution",
    "name or service not known",
    "request timed out",
    "request timeout",
    "operation timed out",
    "response stalled",
    "stream ended without finish_reason",
    "stream ended before message_stop",
    "error building chunks for logging/streaming usage calculation",
    "temporarily overloaded",
    "temporarily unavailable",
    "concurrency limit exceeded",
    "too many requests",
    "http 429",
    "status 429",
    "http 500",
    "http 502",
    "http 503",
    "http 504",
    "502 bad gateway",
    "503 service unavailable",
    "503 upstream connect error",
    "disconnect/reset before headers",
    "status 500",
    "status 502",
    "status 503",
    "status 504",
    "pi provider api retry:",
    "verifier produced no",
    "verifier timeout",
    "verifierinfrastructureerror",
    "verifier infrastructure error",
    "apt-get update",
    "launch admission failed",
    "remained full for",
)

_FATAL_INFRA = (
    *_FATAL_SETUP_INFRA,
    "pi source sforge runtime install failed",
    "controller-built pi source runtime install failed",
    "resolved pi production runtime has no cli",
    "invalid frozen meta workbench",
    "frozen meta workbench hash changed",
    "e2bcontinuousruntimelimiterror",
    "e2b continuous runtime limit",
    "apiusagelimiterror",
    "agentauthenticationerror",
    "modelnotfounderror",
    "apiproviderresourcenotfounderror",
    "http 400",
    "http 401",
    "http 403",
    "http 404",
    "status 400",
    "status 401",
    "status 403",
    "status 404",
    "unauthorized",
    "forbidden",
    "authentication",
    "invalid api key",
    "invalid_api_key",
    "no configured api credential",
    "missing required",
    "meta workspace evidence",
    "meta workspace upload verification failed",
    "requires e2b_api_key",
    "e2b_api_key is missing",
    "placeholder",
    "model not found",
    "unknown model",
    "unsupported model",
    "invalid config",
    "reward key mismatch",
    "not qualified",
    "memory can't be higher",
    "failed to connect to the docker api at unix:///var/run/docker.sock",
    "all predefined address pools have been fully subnetted",
    "usage limit",
    "account quota",
    *_ABSOLUTE_BUDGET_EXHAUSTED,
    "daily_limit_exceeded",
    "pi provider response error: provider daily subscription quota exhausted",
    "provider key not entitled to model",
)


#: Raised by the patched agent loop when a rollout's transcript passes its
#: configured size ceiling.
TRANSCRIPT_OVERFLOW_MARKER = "rsibench agent transcript overflow"


#: Raised when a Pi source candidate diff never reached the host even though the
#: in-sandbox self-check attested a passing build of a changed candidate tree.
SOURCE_PATCH_LOST_MARKER = "pi source candidate diff was lost in transit"


_HTTP_STATUS_RE = re.compile(
    r"(?:\bhttp(?:\s+error)?|\bstatus(?:[\s_]+code)?|\bapi\s+error|"
    r"\bunknownapierror|\berror\s+code|\bserver\s+error|"
    r"\bmanager\s+returned)"
    r"\s*[:=]?\s*['\"]?(?P<status>[1-5][0-9]{2})\b",
    re.IGNORECASE,
)


def _http_statuses(detail: str) -> tuple[int, ...]:
    """Extract provider HTTP statuses from common CLI/Harbor error formats."""
    return tuple(
        int(match.group("status")) for match in _HTTP_STATUS_RE.finditer(detail)
    )


def is_meta_budget_exhaustion(detail: str | None) -> bool:
    """Recognize the Meta edit deadline, never a generic controller timeout."""
    lowered = " ".join(str(detail or "").lower().split())
    if "meta" not in lowered:
        return False
    return (
        "meta_budget_exhausted_no_valid_modification" in lowered
        or "pi source meta-agent exhausted its wall-clock budget" in lowered
        or "pi source meta-agent wall-clock budget exhausted" in lowered
        or (
            "harborcontrollertimeouterror: harbor controller exceeded" in lowered
            and "total wall-clock budget" in lowered
            and any(context in lowered for context in (
                "harbor pi source meta trial failed:",
                "harbor meta-agent trial failed:",
            ))
        )
        or (
            "agenttimeouterror" in lowered
            and any(context in lowered for context in (
                "harbor pi source meta trial exception:",
                "harbor meta-agent trial exception:",
            ))
        )
    )


def classify_failure(
    detail: str | None,
    *,
    extra_refusal_markers: Iterable[str] = (),
) -> FailureDisposition:
    if not detail:
        return FailureDisposition.UNKNOWN
    lowered = " ".join(str(detail).lower().split())
    if any(pattern in lowered for pattern in _TASK_INVALID_FAILURES):
        return FailureDisposition.TASK_INVALID
    if TRANSCRIPT_OVERFLOW_MARKER in lowered:
        return FailureDisposition.INFRA_FATAL
    if SOURCE_PATCH_LOST_MARKER in lowered:
        return FailureDisposition.INFRA_FATAL
    if any(pattern in lowered for pattern in _FATAL_SETUP_INFRA):
        return FailureDisposition.INFRA_FATAL
    if "sandboxmanagererror" in lowered and any(
        f"manager returned {status}" in lowered for status in ("401", "403")
    ):
        return FailureDisposition.INFRA_FATAL
    if "agentsetupinfrastructureerror" in lowered:
        return FailureDisposition.INFRA_RETRYABLE
    if "apiresponsestallederror" in lowered:
        return FailureDisposition.INFRA_RETRYABLE
    if "stream disconnected before completion" in lowered:
        return FailureDisposition.PROVIDER_STREAM_ERROR
    if "rsibench-claude-stream-guard.sh" in lowered:
        return FailureDisposition.PROVIDER_STREAM_ERROR
    if is_meta_budget_exhaustion(detail):
        return FailureDisposition.AGENT
    if any(pattern in lowered for pattern in _AGENT_FAILURES):
        return FailureDisposition.AGENT
    extras = _extra_refusal_markers(extra_refusal_markers)
    if extras and any(marker in lowered for marker in extras):
        return FailureDisposition.AGENT
    if (
        "sandbox provisioning retryable" in lowered
        or (
            "sandboxmanagererror" in lowered
            and "sandbox not found" in lowered
        )
    ):
        return FailureDisposition.INFRA_RETRYABLE
    # Conversation-state 400 validation errors (empty thinking block or opaque
    # request-format ValidationException) recover in a fresh sandbox session.
    if "must contain non-whitespace thinking" in lowered:
        return FailureDisposition.INFRA_RETRYABLE
    if (
        "validationexception" in lowered
        or "there was an issue with the format or content of your request" in lowered
    ):
        return FailureDisposition.INFRA_RETRYABLE
    # Project-level upstream policy gates flap independently of task content.
    if (
        "terms of use and policies" in lowered
        and "entity type: project" in lowered
    ):
        return FailureDisposition.INFRA_RETRYABLE
    # Prepaid spend ceiling or exhausted credit balance must resolve before 429.
    if any(marker in lowered for marker in _ABSOLUTE_BUDGET_EXHAUSTED):
        return FailureDisposition.INFRA_FATAL
    if any(marker in lowered for marker in (
        "tokens per minute", "token per minute",
        "requests per minute", "request per minute",
        "tpm limit", "rate limit per minute",
    )):
        return FailureDisposition.PROVIDER_TPM_LIMIT
    if re.search(r"(?:^|[\s:=\"'])429(?:\b|[\s,}])", lowered):
        return FailureDisposition.PROVIDER_API_429
    statuses = _http_statuses(lowered)
    if any(status in {400, 401, 403, 404} for status in statuses):
        return FailureDisposition.INFRA_FATAL
    if 429 in statuses:
        return FailureDisposition.PROVIDER_API_429
    if any(status == 408 or 500 <= status <= 599 for status in statuses):
        return FailureDisposition.INFRA_RETRYABLE
    if any(pattern in lowered for pattern in _FATAL_INFRA):
        return FailureDisposition.INFRA_FATAL
    if any(pattern in lowered for pattern in _RETRYABLE_INFRA):
        return FailureDisposition.INFRA_RETRYABLE
    return FailureDisposition.UNKNOWN


def is_task_invalid_failure(detail: str | None) -> bool:
    """Whether a task must be excluded from score denominators."""
    return classify_failure(detail) is FailureDisposition.TASK_INVALID


def is_infrastructure_failure(detail: str | None) -> bool:
    """Whether a terminal error contaminates infrastructure validity.

    Unknown failures remain infrastructure-owned fail-closed. Agent failures are
    scored outcomes, while explicit task-invalid failures are excluded.
    """
    return bool(detail) and classify_failure(detail) in {
        FailureDisposition.INFRA_RETRYABLE,
        FailureDisposition.PROVIDER_API_429,
        FailureDisposition.PROVIDER_TPM_LIMIT,
        FailureDisposition.PROVIDER_STREAM_ERROR,
        FailureDisposition.INFRA_FATAL,
        FailureDisposition.UNKNOWN,
    }
