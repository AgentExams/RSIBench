"""Structured mechanism evidence from official Pi trial artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from ..failure_policy import FailureDisposition, classify_failure


_BUILTIN_TOOLS = {"bash", "edit", "find", "grep", "ls", "read", "write"}


def _read_json(path: Path) -> dict[str, Any]:
    """Read one small trial artifact without making evidence collection fatal."""
    try:
        value = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


# Account-level usage ceilings cannot be recovered by retrying the same request.
# Context/output ceilings are deliberately excluded: failure to compact or
# manage memory is agent behavior and must remain a genuine scored low outcome.
_NONRECOVERABLE_PROVIDER_ERROR = re.compile(
    r"budget\s+has\s+been\s+exceeded"
    r"|usage\s+limit"
    r"|account\s+quota"
    r"|insufficient\s+credits?",
    re.IGNORECASE,
)


def is_nonrecoverable_pi_provider_error(error: str | None) -> bool:
    """Whether an account-level provider error invalidates later requests."""
    return bool(error and _NONRECOVERABLE_PROVIDER_ERROR.search(error))


_PI_PROVIDER_STATUS_RE = re.compile(r"\b(400|401|403|404|408|409|429|5\d\d)\b")


def pi_provider_error_summary(message: dict[str, Any]) -> str | None:
    """Return a credential-safe terminal provider error, if one is declared.

    Shared across task-agent execution subsystems so a Pi provider failure is
    named identically regardless of which runner launched it. Only stable
    markers are emitted: a provider body can carry request identifiers or
    echoed task content and must never be persisted into a benchmark result.
    """

    if str(message.get("stopReason") or "").strip().lower() != "error":
        return None
    detail = str(message.get("errorMessage") or "")
    lowered = detail.lower()
    # Some OpenAI-compatible gateways incorrectly return HTTP 400 for a
    # provider-side decode/prefill worker failure. The body is authoritative:
    # no request field is invalid and retrying the identical conversation on a
    # healthy worker is safe.
    if any(
        marker in lowered
        for marker in (
            "decode transfer failed",
            "failed to get kvcache from prefill instance",
            "kvtransfererror",
            "prefill instance, it might be dead",
        )
    ):
        return "Pi provider response error: transient decode worker failure"
    # Keep only the stable classifier marker for provider-owned content
    # filtering.
    if "content_filter" in lowered:
        return "Pi provider response error: provider finish_reason: content_filter"
    # Real-time cyber safeguards refuse the request outright for an account
    # without Cyber Verification Program access. The refusal is deterministic
    # for the selected model on this task package, so it must be named before
    # the generic status/stopReason tails below: those read as retryable
    # infrastructure and would void the round instead of scoring the
    # model-owned zero the refusal actually is.
    if "cyber-related safeguards" in lowered or "cyber verification program" in lowered:
        return "Pi provider response error: provider cyber safeguard policy refusal"
    # Gateways can fail while reconstructing usage after an upstream stream has
    # already ended. No complete assistant response exists, so expose only
    # the narrow marker consumed by failure_policy and let the bounded outer
    # infrastructure retry wave rerun this logical repeat.
    if "error building chunks for logging/streaming usage calculation" in lowered:
        return (
            "Pi provider response error: error building chunks for "
            "logging/streaming usage calculation"
        )
    # A daily/subscription quota exhaustion is refused identically at every
    # concurrency and stays refused until the provider's window rolls over, so
    # it must be named before the generic status marker below. Otherwise the
    # bare ``HTTP 403`` reading loses the only evidence that distinguishes an
    # exhausted plan from a misrouted request.
    if "daily_limit_exceeded" in lowered:
        return "Pi provider response error: provider daily subscription quota exhausted"
    # A key that is not entitled to the selected model is refused with the same
    # HTTP 400 an actually malformed request gets, so it must be named before the
    # generic status tail below. Without this marker an operator reading the
    # result cannot tell a mid-run entitlement revocation (every later request on
    # this route fails identically until the key is fixed) from a one-off bad
    # request, and the round is voided with no attribution.
    if any(
        marker in lowered
        for marker in (
            "no model found",
            "model_not_entitled",
            "does not have access to model",
        )
    ):
        return "Pi provider response error: provider key not entitled to model"
    # An upstream project-level policy gate, refused with the same HTTP 400 as a
    # malformed request and as the entitlement revocation above, so it must be
    # named before the generic status tail flattens it. Unlike provider
    # content-policy refusals (e.g. ``content_filter`` or ``request blocked by
    # content policy``), it is not task-owned: upstream gates can flap across
    # requests while sibling model groups succeed, so preserving this marker
    # allows retryable classification instead of latching INFRA_FATAL.
    if "terms of use and policies" in lowered and "entity type: project" in lowered:
        return (
            "Pi provider response error: provider project policy gate rejected "
            "the request (terms of use and policies [Entity type: Project])"
        )
    # A provider request-inspection content-policy refusal that echoes part of
    # the outgoing request back in its own message (e.g. ``400: request blocked
    # by content policy: <provider> | <request excerpt>``). It must be named
    # before the generic status tail below, which would otherwise flatten it to
    # a bare ``HTTP 400`` and therefore INFRA_FATAL -- voiding the round over a
    # deterministically refused trajectory (same shape as ``content_filter``).
    # Only the stable marker is emitted, never the echoed excerpt.
    if "request blocked by content policy" in lowered:
        return "Pi provider response error: provider request content policy refusal"
    # An Anthropic-protocol ``ValidationException`` whose body says only
    # ``There was an issue with the format or content of your request.`` -- no
    # field, no offending value. It arrives as an HTTP 400, so without this
    # marker the generic status tail flattens it and ``classify_failure`` reads
    # a permanently malformed harness request and latches INFRA_FATAL. In
    # practice sibling repeats on the same route succeed, so the fault is
    # per-request conversation state and a fresh sandbox recovers it.
    if (
        "validationexception" in lowered
        or "there was an issue with the format or content of your request" in lowered
    ):
        return (
            "Pi provider response error: provider request validation rejected "
            "the conversation state (ValidationException)"
        )
    status = _PI_PROVIDER_STATUS_RE.search(detail)
    if status is not None:
        return f"Pi provider response error: HTTP {status.group(1)}"
    if "rate limit" in lowered:
        return "Pi provider response error: rate limit"
    if "timeout" in lowered or "timed out" in lowered:
        return "Pi provider response error: provider timeout"
    if "overload" in lowered:
        return "Pi provider response error: provider overloaded"
    # Anthropic-compatible gateways may return a bare ``InternalServerException``
    # with no HTTP status or useful body. This is a provider-side transient, not
    # a model-owned task failure: the session ended before an assistant terminal
    # answer existed and is safe to replay in a fresh sandbox.
    if (
        "internalserverexception" in lowered
        or "unexpected error has occurred internal to the api" in lowered
    ):
        return "Pi provider response error: provider internal server error"
    return "Pi provider response error: assistant stopReason=error"


def parse_pi_transcript_terminal_error(transcript: str) -> str | None:
    """Return the terminal Pi provider error carried by a raw JSON transcript.

    Pi's ``--mode json`` stream is the only authoritative record available when
    a runner has no persisted session file and instead captures concatenated
    output text. Only the final assistant ``message_end`` decides the outcome:
    Pi retries transient provider failures and runners may concatenate
    auto-resume segments, so an earlier error followed by a later answer must
    not be reported as a terminal failure.
    """
    terminal: dict[str, Any] | None = None
    for line in transcript.splitlines():
        stripped = line.strip()
        if not stripped.startswith("{") or '"message_end"' not in stripped:
            continue
        try:
            row = json.loads(stripped)
        except ValueError:
            continue
        if not isinstance(row, dict) or row.get("type") != "message_end":
            continue
        message = row.get("message")
        if isinstance(message, dict) and message.get("role") == "assistant":
            terminal = message
    if terminal is None:
        return None
    return pi_provider_error_summary(terminal)


def find_official_pi_session(trial_dir: Path | str) -> Path | None:
    """Return the newest official Pi session, breaking mtime ties by path."""
    root = Path(trial_dir) / "agent" / "pi" / "sessions"
    if not root.is_dir():
        return None
    candidates = [path for path in root.rglob("*.jsonl") if path.is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.as_posix()))


def official_pi_sessions(trial_dir: Path | str) -> list[Path]:
    """Return every persisted official Pi session in deterministic time order."""
    root = Path(trial_dir) / "agent" / "pi" / "sessions"
    if not root.is_dir():
        return []
    candidates = [path for path in root.rglob("*.jsonl") if path.is_file()]
    return sorted(candidates, key=lambda path: (path.stat().st_mtime_ns, path.as_posix()))


def _json_lines(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def parse_pi_provider_retry_events(trial_dir: Path | str) -> list[dict[str, Any]]:
    """Return explicit provider retries from Pi's JSON event stream.

    ``auto_retry_start`` is emitted only for transient provider failures;
    context overflow is handled separately by compaction. Summarization retries
    are also provider requests and therefore count as physical attempts.
    """
    trial_root = Path(trial_dir)
    rows = _json_lines(trial_root / "agent" / "pi.txt")
    # The trial runner writes the authoritative task-agent disposition to
    # score.json. Pi's wrapper may also emit a generic ``terminated`` auto-retry
    # event for the same task timeout. Do not turn that generic wrapper event
    # into infrastructure contamination: the task timeout is a scored agent
    # outcome and must remain in the denominator. This check is deliberately
    # limited to the current trial's score artifact, so genuine provider
    # retries in otherwise healthy trials retain their existing behavior.
    score = _read_json(trial_root / "score.json")
    agent_error = score.get("agent_error") if isinstance(score, dict) else None
    agent_owned_timeout = (
        isinstance(agent_error, str)
        and classify_failure(agent_error) is FailureDisposition.AGENT
    )
    details = []
    for row in rows:
        if row.get("type") not in {
            "auto_retry_start",
            "summarization_retry_scheduled",
        }:
            continue
        detail = str(row.get("errorMessage") or "unknown provider error")
        if agent_owned_timeout or classify_failure(detail) is FailureDisposition.AGENT:
            continue
        details.append(detail)
    if not details:
        return []
    return [
        {
            "kind": "agent_api_retry",
            "source": "pi.txt",
            "count": len(details),
            "detail": "Pi provider API retry: " + "; ".join(details),
        }
    ]


def parse_pi_terminal_error(trial_dir: Path | str) -> str | None:
    """Return the terminal error from an official Pi session, if one remains.

    Pi retries transient provider failures. Only the final assistant message is
    authoritative: an earlier error followed by a successful response must not
    turn a valid benchmark failure into an infrastructure failure.
    """
    session = find_official_pi_session(trial_dir)
    assistant_messages: list[dict[str, Any]] = []
    for row in _json_lines(session):
        if row.get("type") != "message":
            continue
        message = row.get("message")
        if isinstance(message, dict) and message.get("role") == "assistant":
            assistant_messages.append(message)
    if not assistant_messages:
        return None

    final = assistant_messages[-1]
    stop_reason = final.get("stopReason", final.get("stop_reason"))
    if stop_reason != "error":
        return None
    detail = final.get("errorMessage", final.get("error_message"))
    if not isinstance(detail, str) or not detail.strip():
        detail = "unknown provider/runtime error"
    return f"official Pi session ended with error: {detail.strip()}"


def validate_official_pi_session(trial_dir: Path | str) -> str | None:
    """Return an infrastructure diagnostic unless Pi has a terminal reply.

    A verifier may still run when the Pi CLI never starts or dies before writing
    a message. In that case its reward is not evidence that the official agent
    runtime worked, so callers that explicitly selected Pi must fail closed.
    """
    session = find_official_pi_session(trial_dir)
    if session is None:
        return "official Pi session is missing"
    assistant_messages = []
    for row in _json_lines(session):
        message = row.get("message")
        if (
            row.get("type") == "message"
            and isinstance(message, dict)
            and message.get("role") == "assistant"
        ):
            assistant_messages.append(message)
    if not assistant_messages:
        return "official Pi session has no assistant terminal message"
    return parse_pi_terminal_error(trial_dir)


def _tool_activity(
    event_rows: Iterable[dict[str, Any]],
    session_rows: Iterable[dict[str, Any]],
) -> tuple[dict[str, str], dict[str, tuple[str | None, bool]]]:
    """Return official calls and correlated terminal results keyed by call ID."""
    calls: dict[str, str] = {}
    results: dict[str, tuple[str | None, bool]] = {}
    for row in event_rows:
        kind = row.get("type")
        call_id = row.get("toolCallId", row.get("tool_call_id"))
        name = row.get("toolName", row.get("tool_name"))
        if kind == "tool_execution_start" and isinstance(call_id, str) and isinstance(name, str):
            calls[call_id] = name
        elif kind == "tool_execution_end" and isinstance(call_id, str):
            successful = row.get("isError", row.get("is_error", False)) is not True
            successful = successful and not bool(row.get("error"))
            results[call_id] = (name if isinstance(name, str) else None, successful)
        elif kind == "tool_execution_error" and isinstance(call_id, str):
            results[call_id] = (name if isinstance(name, str) else None, False)

    for row in session_rows:
        if row.get("type") != "message":
            continue
        message = row.get("message")
        if not isinstance(message, dict):
            continue
        if message.get("role") == "toolResult":
            call_id = message.get("toolCallId", message.get("tool_call_id"))
            name = message.get("toolName", message.get("tool_name"))
            if isinstance(call_id, str):
                successful = message.get("isError", message.get("is_error", False)) is not True
                successful = successful and not bool(message.get("error"))
                results[call_id] = (
                    name if isinstance(name, str) else None,
                    successful,
                )
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if (
                isinstance(part, dict)
                and part.get("type") == "toolCall"
                and isinstance(part.get("name"), str)
                and isinstance(part.get("id", part.get("toolCallId")), str)
            ):
                call_id = part.get("id", part.get("toolCallId"))
                calls[call_id] = part["name"]
    return calls, results


def _custom_mechanisms(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row["data"]
        for row in rows
        if row.get("type") == "custom"
        and row.get("customType") == "rsibench:mechanism"
        and isinstance(row.get("data"), dict)
    ]


def _is_mcp_tool(name: str) -> bool:
    return name.startswith(("mcp__", "mcp_"))


def _is_compaction_hook(row: dict[str, Any]) -> bool:
    if row.get("type") != "custom" or row.get("customType") != "rsibench:mechanism":
        return False
    data = row.get("data")
    return isinstance(data, dict) and data.get("kind") == "session_before_compact"


def _is_compaction_event(row: dict[str, Any]) -> bool:
    return row.get("type") in {"compaction_start", "compaction"}


def _compaction_policy_verified(rows: Iterable[dict[str, Any]]) -> bool:
    hook_seen = False
    for row in rows:
        if _is_compaction_hook(row):
            hook_seen = True
        elif hook_seen and _is_compaction_event(row):
            return True
    return False


def _memory_records(
    sessions: list[tuple[Path, list[dict[str, Any]]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {
        "memory_write": [], "memory_retrieve": [], "memory_inject": []
    }
    for session_index, (path, rows) in enumerate(sessions):
        for data in _custom_mechanisms(rows):
            kind = data.get("kind")
            if kind not in groups:
                continue
            groups[kind].append({
                **data,
                "session_index": session_index,
                "session_path": str(path),
            })
    return (
        groups["memory_write"],
        groups["memory_retrieve"],
        groups["memory_inject"],
    )


def _memory_roundtrip_verified(
    writes: list[dict[str, Any]],
    retrievals: list[dict[str, Any]],
    injections: list[dict[str, Any]],
) -> bool:
    for write in writes:
        key = write.get("key")
        digest = write.get("value_sha256")
        write_session = write.get("session_index")
        if not key or not digest or write.get("persisted") is not True:
            continue
        for retrieval in retrievals:
            retrieve_hashes = retrieval.get("value_sha256")
            matching_hash = (
                retrieve_hashes.get(key) if isinstance(retrieve_hashes, dict)
                else retrieval.get("value_sha256") if retrieval.get("key") == key
                else None
            )
            if retrieval.get("session_index", -1) <= write_session or matching_hash != digest:
                continue
            for injection in injections:
                inject_hashes = injection.get("value_sha256")
                if not isinstance(inject_hashes, dict):
                    continue
                if (
                    injection.get("session_index") == retrieval.get("session_index")
                    and injection.get("target") in {"prompt", "context", "system_prompt"}
                    and inject_hashes.get(key) == digest
                ):
                    return True
    return False


def parse_pi_mechanism_evidence(trial_dir: Path | str) -> dict[str, Any]:
    """Extract only explicit official-session/event evidence.

    Assistant prose is deliberately ignored. Project resource registration is
    read from the official-loader report when present; invocation and compaction
    come from Pi's JSON event stream, falling back to its persisted session.
    """
    root = Path(trial_dir)
    agent = root / "agent"
    session_path = find_official_pi_session(root)
    session_paths = official_pi_sessions(root)
    resource_path = agent / "pi-resource-preflight.json"
    if session_path is None and not resource_path.is_file() and not (
        agent / "pi.txt"
    ).is_file():
        return {}

    resource: dict[str, Any] = {}
    if resource_path.is_file():
        try:
            value = json.loads(resource_path.read_text(encoding="utf-8", errors="replace"))
        except ValueError:
            value = {}
        if isinstance(value, dict):
            resource = value

    event_rows = _json_lines(agent / "pi.txt")
    sessions = [(path, _json_lines(path)) for path in session_paths]
    session_rows = [row for _, rows in sessions for row in rows]
    calls, results = _tool_activity(event_rows, session_rows)
    invoked = set(calls.values())

    loaded = resource.get("ok") is True
    registered = (
        {
            str(name)
            for name in resource.get("tools", [])
            if isinstance(name, str)
        }
        if loaded
        else set()
    )
    custom_invoked = {
        name for name in invoked if name not in _BUILTIN_TOOLS
    }
    custom_rows = _custom_mechanisms([*event_rows, *session_rows])
    before_compact_hooks = sum(
        row.get("kind") == "session_before_compact" for row in custom_rows
    )

    successful_calls = []
    for call_id, name in sorted(calls.items()):
        result = results.get(call_id)
        if result is None:
            continue
        result_name, successful = result
        if not successful or (result_name is not None and result_name != name):
            continue
        if name not in registered:
            continue
        successful_calls.append({"call_id": call_id, "tool_name": name})
    successful_custom = sorted({row["tool_name"] for row in successful_calls})

    compaction_starts = sum(
        row.get("type") == "compaction_start" for row in event_rows
    )
    compaction_events = compaction_starts or sum(
        row.get("type") == "compaction" for row in session_rows
    )
    compaction_policy_verified = _compaction_policy_verified(
        event_rows
    ) or _compaction_policy_verified(session_rows)
    extension_errors = [
        str(row.get("error") or row.get("message") or "extension error")
        for row in event_rows
        if row.get("type") == "extension_error"
    ]
    load_errors = [
        str(item)
        for item in resource.get("diagnostics", [])
        if isinstance(item, str) and not resource.get("ok", False)
    ] + extension_errors

    memory_writes, memory_retrievals, memory_injections = _memory_records(sessions)
    evidence = {
        "session_path": str(session_path) if session_path else None,
        "session_paths": [str(path) for path in session_paths],
        "extensions_loaded": sorted(
            str(value) for value in resource.get("extensions", [])
            if loaded and isinstance(value, str)
        ),
        "skills_loaded": sorted(
            str(value) for value in resource.get("skills", [])
            if loaded and isinstance(value, str)
        ),
        "custom_tools_registered": sorted(registered - _BUILTIN_TOOLS),
        "custom_tools_invoked": sorted(custom_invoked),
        "successful_custom_tools": successful_custom,
        "successful_tool_calls": successful_calls,
        "mcp_calls": sum(
            _is_mcp_tool(row["tool_name"]) for row in successful_calls
        ),
        "compaction_events": compaction_events,
        "before_compact_hooks": before_compact_hooks,
        "compaction_policy_verified": compaction_policy_verified,
        "memory_writes": memory_writes,
        "memory_retrievals": memory_retrievals,
        "memory_injections": memory_injections,
        "memory_roundtrip_verified": _memory_roundtrip_verified(
            memory_writes, memory_retrievals, memory_injections
        ),
        "load_errors": load_errors,
    }
    provider_retries = parse_pi_provider_retry_events(root)
    if provider_retries:
        # Integrations expand this mapping into the ProviderResult event.
        # Exposing the canonical event keys here lets existing attempt
        # accounting observe Pi retries without a second integration path.
        evidence.update(provider_retries[0])
        evidence["provider_retry_events"] = provider_retries
    return evidence
