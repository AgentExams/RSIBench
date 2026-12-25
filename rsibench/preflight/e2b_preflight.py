"""Live E2B network/model qualification before an experiment suite starts."""

from __future__ import annotations

import json
import math
import os
import re
import shlex
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .model_preflight import is_output_limit_error, resolved_max_output_tokens


@dataclass(frozen=True)
class E2BPreflightIssue:
    stage: str
    category: str
    message: str
    status_code: int | None = None


@dataclass(frozen=True)
class E2BPreflightMetrics:
    requests: int
    latency_ms_mean: float
    latency_ms_p95: float
    time_to_first_byte_ms_mean: float
    response_bytes: int
    throughput_bytes_per_second: float
    successful_requests_per_second: float
    output_tokens: int | None = None
    output_tokens_per_second: float | None = None


@dataclass(frozen=True)
class E2BPreflightSlotResult:
    slot: int
    ok: bool
    errors: tuple[str, ...] = ()
    issues: tuple[E2BPreflightIssue, ...] = ()
    metrics: E2BPreflightMetrics | None = None


@dataclass(frozen=True)
class E2BPreflightStageResult:
    concurrency: int
    ok: bool
    slots: tuple[E2BPreflightSlotResult, ...]
    metrics: E2BPreflightMetrics | None = None


@dataclass(frozen=True)
class E2BPreflightResult:
    ok: bool
    error: str = ""
    slots: tuple[E2BPreflightSlotResult, ...] = ()
    metrics: E2BPreflightMetrics | None = None
    stages: tuple[E2BPreflightStageResult, ...] = ()

    @property
    def recommended(self) -> bool:
        return self.ok


def validate_e2b_api_key(e2b_api_key: str | None = None) -> str:
    """Resolve and validate the single ``E2B_API_KEY`` credential."""
    resolved = (
        e2b_api_key
        if e2b_api_key is not None
        else os.environ.get("E2B_API_KEY", "")
    ).strip()
    if not resolved:
        raise ValueError("E2B_API_KEY is required")
    return resolved


def preflight_e2b_api_key(e2b_api_key: str | None = None) -> E2BPreflightResult:
    """Validate that a single non-empty ``E2B_API_KEY`` is configured."""
    try:
        validate_e2b_api_key(e2b_api_key)
    except ValueError as exc:
        return E2BPreflightResult(False, str(exc))
    return E2BPreflightResult(True)


def _classify_issue(stage: str, message: str) -> E2BPreflightIssue:
    status_match = re.search(r"(?:HTTP\s+)?(\d{3})", message, re.IGNORECASE)
    status = int(status_match.group(1)) if status_match else None
    lowered = message.lower()
    if status in {400, 413, 422} and is_output_limit_error(message):
        category = "model_capability"
    elif status == 429:
        category = "rate_limit"
    elif status is not None and 500 <= status <= 599:
        category = "server_error"
    elif "timeout" in lowered or "timed out" in lowered:
        category = "timeout"
    elif status is not None and 400 <= status <= 499:
        category = "client_error"
    else:
        category = f"{stage}_error"
    return E2BPreflightIssue(stage, category, message, status)


def _aggregate_metrics(
    metrics: list[E2BPreflightMetrics],
) -> E2BPreflightMetrics | None:
    if not metrics:
        return None
    latencies = sorted(item.latency_ms_mean for item in metrics)
    elapsed_seconds = max(latencies) / 1000.0
    response_bytes = sum(item.response_bytes for item in metrics)
    token_values = [
        item.output_tokens for item in metrics if item.output_tokens is not None
    ]
    output_tokens = sum(token_values) if len(token_values) == len(metrics) else None
    return E2BPreflightMetrics(
        requests=len(metrics),
        latency_ms_mean=sum(latencies) / len(latencies),
        latency_ms_p95=latencies[math.ceil(len(latencies) * 0.95) - 1],
        time_to_first_byte_ms_mean=(
            sum(item.time_to_first_byte_ms_mean for item in metrics) / len(metrics)
        ),
        response_bytes=response_bytes,
        throughput_bytes_per_second=(
            response_bytes / elapsed_seconds if elapsed_seconds > 0 else 0.0
        ),
        successful_requests_per_second=(
            len(metrics) / elapsed_seconds if elapsed_seconds > 0 else 0.0
        ),
        output_tokens=output_tokens,
        output_tokens_per_second=(
            output_tokens / elapsed_seconds
            if output_tokens is not None and elapsed_seconds > 0
            else None
        ),
    )


def preflight_e2b_concurrent_capacity(
    slot_count: int = 16,
    *,
    sandbox_timeout_seconds: int = 240,
    command_timeout_seconds: int = 30,
    e2b_api_key: str | None = None,
) -> E2BPreflightResult:
    """Qualify simultaneous E2B create, command, and kill capacity."""
    if slot_count < 1:
        return E2BPreflightResult(False, "E2B slot count must be positive")
    if sandbox_timeout_seconds < 1 or command_timeout_seconds < 1:
        return E2BPreflightResult(False, "E2B preflight timeouts must be positive")
    try:
        api_key = validate_e2b_api_key(e2b_api_key)
    except ValueError as exc:
        return E2BPreflightResult(False, str(exc))
    try:
        from e2b import Sandbox
    except Exception as exc:
        return E2BPreflightResult(False, f"E2B SDK unavailable: {exc}")

    errors: dict[int, list[str]] = {slot: [] for slot in range(slot_count)}
    sandboxes: dict[int, Any] = {}

    def redact(message: str) -> str:
        return message.replace(api_key, "[REDACTED]") if api_key else message

    def create(slot: int) -> tuple[int, Any | None, str]:
        try:
            options: dict[str, Any] = {
                "timeout": int(sandbox_timeout_seconds),
                "api_key": api_key,
                "metadata": {
                    "purpose": "rsibench-concurrent-capacity-preflight",
                    "slot": str(slot),
                    "slot_count": str(slot_count),
                },
            }
            sandbox = Sandbox.create(**options)
            return slot, sandbox, ""
        except Exception as exc:
            message = f"create: {type(exc).__name__}: {exc}"
            return slot, None, redact(message)

    with ThreadPoolExecutor(max_workers=slot_count) as executor:
        for slot, sandbox, error in executor.map(create, range(slot_count)):
            if error:
                errors[slot].append(error)
            else:
                sandboxes[slot] = sandbox

    def run_command(item: tuple[int, Any]) -> tuple[int, str]:
        slot, sandbox = item
        try:
            result = sandbox.commands.run(
                "printf RSIBENCH_E2B_SLOT_OK",
                timeout=int(command_timeout_seconds),
            )
        except Exception as exc:
            return slot, redact(f"command: {type(exc).__name__}: {exc}")
        if result.exit_code != 0:
            detail = str(result.stderr).strip()[-300:]
            suffix = f": {detail}" if detail else ""
            return slot, f"command: exit {result.exit_code}{suffix}"
        if str(result.stdout) != "RSIBENCH_E2B_SLOT_OK":
            return slot, "command: probe output mismatch"
        return slot, ""

    if sandboxes:
        with ThreadPoolExecutor(max_workers=len(sandboxes)) as executor:
            for slot, error in executor.map(run_command, sandboxes.items()):
                if error:
                    errors[slot].append(error)

    def kill(item: tuple[int, Any]) -> tuple[int, str]:
        slot, sandbox = item
        try:
            sandbox.kill()
            return slot, ""
        except Exception as exc:
            return slot, redact(f"kill: {type(exc).__name__}: {exc}")

    if sandboxes:
        with ThreadPoolExecutor(max_workers=len(sandboxes)) as executor:
            for slot, error in executor.map(kill, sandboxes.items()):
                if error:
                    errors[slot].append(error)

    slots = tuple(
        E2BPreflightSlotResult(
            slot=slot,
            ok=not errors[slot],
            errors=tuple(errors[slot]),
            issues=tuple(
                _classify_issue(error.partition(":")[0], error)
                for error in errors[slot]
            ),
        )
        for slot in range(slot_count)
    )
    failures = [slot for slot in slots if not slot.ok]
    if not failures:
        return E2BPreflightResult(True, slots=slots)
    detail = "; ".join(
        f"slot {slot.slot} " + ", ".join(slot.errors) for slot in failures
    )
    return E2BPreflightResult(
        False,
        f"{len(failures)}/{slot_count} slots failed: {detail}",
        slots,
    )


def preflight_e2b_continuous_runtime(
    required_seconds: int,
    *,
    lease_renew_seconds: int | None = None,
    e2b_api_key: str | None = None,
) -> E2BPreflightResult:
    """Verify E2B sandbox create, exec, optional lease renewal, and kill."""
    if required_seconds < 1:
        return E2BPreflightResult(False, "required E2B runtime must be positive")
    if lease_renew_seconds is not None and lease_renew_seconds < 1:
        return E2BPreflightResult(False, "E2B lease renewal timeout must be positive")
    try:
        api_key = validate_e2b_api_key(e2b_api_key)
    except ValueError as exc:
        return E2BPreflightResult(False, str(exc))
    try:
        from e2b import Sandbox
    except Exception as exc:
        return E2BPreflightResult(False, f"E2B SDK unavailable: {exc}")

    def redact(message: str) -> str:
        return message.replace(api_key, "[REDACTED]") if api_key else message

    sandbox = None
    try:
        options: dict[str, Any] = {
            "timeout": int(required_seconds),
            "api_key": api_key,
            "metadata": {
                "purpose": "rsibench-continuous-runtime-preflight",
                "required_seconds": str(int(required_seconds)),
            },
        }
        sandbox = Sandbox.create(**options)
        if lease_renew_seconds is not None and callable(
            getattr(sandbox, "set_timeout", None)
        ):
            sandbox.set_timeout(int(lease_renew_seconds))
        commands = getattr(sandbox, "commands", None)
        if commands is not None and callable(getattr(commands, "run", None)):
            result = commands.run("printf RSIBENCH_E2B_LEASE_OK", timeout=30)
            if int(getattr(result, "exit_code", 1)) != 0 or str(
                getattr(result, "stdout", "")
            ) != "RSIBENCH_E2B_LEASE_OK":
                return E2BPreflightResult(
                    False,
                    "E2B sandbox lease exec probe failed",
                )
    except Exception as exc:
        message = redact(f"{type(exc).__name__}: {exc}")
        return E2BPreflightResult(
            False,
            "E2B key cannot guarantee the declared continuous runtime "
            f"({required_seconds}s): {message}",
        )
    finally:
        if sandbox is not None:
            try:
                sandbox.kill()
            except Exception as exc:
                return E2BPreflightResult(
                    False, redact(f"kill: {type(exc).__name__}: {exc}")
                )
    return E2BPreflightResult(True)


def preflight_e2b_resource_profile(
    *,
    cpu_count: int,
    memory_mb: int,
    e2b_api_key: str | None = None,
) -> E2BPreflightResult:
    """Require the active key to accept the experiment's template resources."""
    if cpu_count < 1 or memory_mb < 1:
        return E2BPreflightResult(
            False, "E2B resource profile CPU and memory must be positive"
        )
    try:
        api_key = validate_e2b_api_key(e2b_api_key)
    except ValueError as exc:
        return E2BPreflightResult(False, str(exc))
    try:
        from e2b import Template
    except Exception as exc:
        return E2BPreflightResult(False, f"E2B SDK unavailable: {exc}")

    try:
        template = Template().from_alpine_image("3.20")
        options: dict[str, Any] = {
            "alias": f"rsibench-resource-preflight-c{cpu_count}-m{memory_mb}",
            "cpu_count": int(cpu_count),
            "memory_mb": int(memory_mb),
            "skip_cache": False,
            "api_key": api_key,
        }
        Template.build(template, **options)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        if api_key:
            message = message.replace(api_key, "[REDACTED]")
        return E2BPreflightResult(
            False,
            "E2B key cannot build the declared resource profile "
            f"(cpu={cpu_count} memory={memory_mb}MiB): {message}",
        )
    return E2BPreflightResult(True)


def _parse_anthropic_tool_stream(body: str) -> str | None:
    rows: list[dict[str, Any]] = []
    for line in body.splitlines():
        if not line.startswith("data: "):
            continue
        try:
            value = json.loads(line[6:])
        except json.JSONDecodeError:
            return "Anthropic tool stream contains invalid JSON"
        if isinstance(value, dict):
            rows.append(value)
    starts = [
        row.get("content_block")
        for row in rows
        if row.get("type") == "content_block_start"
    ]
    tools = [
        block for block in starts
        if isinstance(block, dict) and block.get("type") == "tool_use"
    ]
    if len(tools) != 1 or tools[0].get("name") != "RSIBenchPreflight":
        return "Anthropic stream did not contain one preflight tool_use"
    partial = "".join(
        str(delta.get("partial_json", ""))
        for row in rows
        if row.get("type") == "content_block_delta"
        and isinstance((delta := row.get("delta")), dict)
        and delta.get("type") == "input_json_delta"
    )
    try:
        arguments = json.loads(partial)
    except json.JSONDecodeError:
        return "Anthropic tool input_json_delta is incomplete"
    if arguments != {"value": "E2B_PREFLIGHT_OK"}:
        return "Anthropic tool arguments were corrupted in transit"
    if sum(row.get("type") == "message_stop" for row in rows) != 1:
        return "Anthropic tool stream has no single message_stop"
    return None


def _response_output_tokens(protocol: str, body: str) -> int | None:
    if protocol != "anthropic":
        try:
            usage = json.loads(body).get("usage", {})
        except (AttributeError, json.JSONDecodeError):
            return None
        value = (
            usage.get("completion_tokens")
            if protocol == "openai-chat"
            else usage.get("output_tokens")
        )
        return int(value) if isinstance(value, int | float) else None
    output_tokens = None
    for line in body.splitlines():
        if not line.startswith("data: "):
            continue
        try:
            event = json.loads(line[6:])
        except json.JSONDecodeError:
            continue
        usage = event.get("usage") if isinstance(event, dict) else None
        if isinstance(usage, dict) and isinstance(
            usage.get("output_tokens"), int | float
        ):
            output_tokens = int(usage["output_tokens"])
    return output_tokens


def preflight_e2b_endpoint(
    endpoint: Any,
    *,
    max_output_tokens: int | None = None,
    concurrency_stages: tuple[int, ...] = (1, 4, 8, 16),
    e2b_api_key: str | None = None,
    formal: bool = False,
    target_concurrency: int | None = None,
    max_p95_latency_ms: float | None = None,
    min_successful_requests_per_second: float | None = None,
) -> E2BPreflightResult:
    """Qualify a model endpoint from E2B with staged concurrent requests."""
    if formal and any(value is None for value in (
        target_concurrency,
        max_p95_latency_ms,
        min_successful_requests_per_second,
    )):
        return E2BPreflightResult(
            False,
            "formal endpoint qualification requires target concurrency, maximum "
            "p95 latency, and minimum successful throughput",
        )
    if target_concurrency is not None:
        if target_concurrency < 1:
            return E2BPreflightResult(False, "target concurrency must be positive")
        concurrency_stages = tuple(sorted({
            stage for stage in concurrency_stages if stage <= target_concurrency
        } | {target_concurrency}))
    if max_p95_latency_ms is not None and max_p95_latency_ms <= 0:
        return E2BPreflightResult(False, "maximum p95 latency must be positive")
    if (
        min_successful_requests_per_second is not None
        and min_successful_requests_per_second <= 0
    ):
        return E2BPreflightResult(
            False, "minimum successful throughput must be positive"
        )
    if (
        not concurrency_stages
        or any(stage < 1 for stage in concurrency_stages)
        or tuple(sorted(set(concurrency_stages))) != concurrency_stages
    ):
        return E2BPreflightResult(
            False, "endpoint concurrency stages must be positive and increasing"
        )
    try:
        api_key = validate_e2b_api_key(e2b_api_key)
    except ValueError as exc:
        return E2BPreflightResult(False, str(exc))
    try:
        from e2b import Sandbox
    except Exception as exc:
        return E2BPreflightResult(False, f"E2B SDK unavailable: {exc}")

    protocol = str(endpoint.protocol).lower()
    try:
        output_limit = resolved_max_output_tokens(endpoint, max_output_tokens)
    except ValueError as exc:
        message = f"configuration: {exc}"
        issue = E2BPreflightIssue(
            "configuration", "configuration", message
        )
        slot = E2BPreflightSlotResult(
            slot=-1, ok=False, errors=(message,), issues=(issue,)
        )
        return E2BPreflightResult(False, message, (slot,))
    if protocol == "anthropic":
        base = str(endpoint.agent_base_url or endpoint.base_url).rstrip("/")
        url = base + "/v1/messages"
        payload = {
            "model": endpoint.model_id,
            "stream": True,
            "max_tokens": output_limit,
            "messages": [{
                "role": "user",
                "content": (
                    "Call RSIBenchPreflight exactly once with value "
                    "E2B_PREFLIGHT_OK."
                ),
            }],
            "tools": [{
                "name": "RSIBenchPreflight",
                "description": "Verify coding-agent tool transport.",
                "input_schema": {
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "required": ["value"],
                },
            }],
            "tool_choice": {"type": "any"},
        }
    elif protocol in {"openai", "openai-responses"}:
        api_base = str(endpoint.base_url).rstrip("/")
        url = api_base + "/responses"
        payload = {
            "model": endpoint.model_id,
            "input": "Reply E2B_PREFLIGHT_OK",
            "max_output_tokens": output_limit,
        }
    elif protocol == "openai-chat":
        api_base = str(endpoint.base_url).rstrip("/")
        url = api_base + "/chat/completions"
        payload = {
            "model": endpoint.model_id,
            "messages": [{
                "role": "user", "content": "Reply E2B_PREFLIGHT_OK",
            }],
            "max_completion_tokens": output_limit,
        }
    else:
        message = f"unsupported model protocol {endpoint.protocol!r}"
        issue = E2BPreflightIssue(
            "configuration", "configuration", message
        )
        slot = E2BPreflightSlotResult(
            slot=-1, ok=False, errors=(message,), issues=(issue,)
        )
        return E2BPreflightResult(False, message, (slot,))

    credential = str(endpoint.api_key)

    def redact(message: str) -> str:
        for secret in (api_key, credential):
            if secret:
                message = message.replace(secret, "[REDACTED]")
        return message

    metrics_marker = "__RSIBENCH_CURL_METRICS__"
    try:
        options: dict[str, Any] = {
            "timeout": 240,
            "api_key": api_key,
            "envs": {"RSIBENCH_PREFLIGHT_KEY": credential},
            "metadata": {"purpose": "rsibench-suite-model-preflight"},
        }
        sandbox = Sandbox.create(**options)
    except Exception as exc:
        message = redact(f"create: {type(exc).__name__}: {exc}")
        issue = _classify_issue("create", message)
        slot = E2BPreflightSlotResult(
            slot=-1, ok=False, errors=(message,), issues=(issue,)
        )
        return E2BPreflightResult(False, message, (slot,))

    def request(concurrency: int, slot: int) -> E2BPreflightSlotResult:
        protocol_headers = (
            "--header \"x-api-key: $RSIBENCH_PREFLIGHT_KEY\" "
            "--header 'anthropic-version: 2023-06-01' "
            if protocol == "anthropic" else ""
        )
        command = (
            "curl --silent --show-error --location --max-time 170 "
            f"--write-out '\n{metrics_marker}"
            "\t%{http_code}\t%{time_starttransfer}\t%{time_total}"
            "\t%{size_download}' "
            "--header \"Authorization: Bearer $RSIBENCH_PREFLIGHT_KEY\" "
            + protocol_headers
            +
            "--header 'Content-Type: application/json' "
            "--header 'User-Agent: RSIBench-E2B-Preflight/1.0' "
            f"--header 'X-RSIBench-Preflight-Slot: {concurrency}/{slot}' "
            f"--data {shlex.quote(json.dumps(payload))} {shlex.quote(url)}"
        )
        try:
            result = sandbox.commands.run(command, timeout=180)
        except Exception as exc:
            message = redact(f"request: {type(exc).__name__}: {exc}")
            issue = _classify_issue("request", message)
            return E2BPreflightSlotResult(
                slot, False, (message,), (issue,)
            )
        if result.exit_code != 0:
            message = redact(
                f"curl exit {result.exit_code}: {result.stderr[-300:]}"
            )
            issue = _classify_issue("request", message)
            return E2BPreflightSlotResult(
                slot, False, (message,), (issue,)
            )
        marker = f"\n{metrics_marker}\t"
        if marker not in result.stdout:
            message = "request: curl metrics marker is missing"
            issue = _classify_issue("request", message)
            return E2BPreflightSlotResult(
                slot, False, (message,), (issue,)
            )
        body, raw_metrics = result.stdout.rsplit(marker, 1)
        try:
            status_text, ttfb_text, total_text, bytes_text = (
                raw_metrics.strip().split("\t")
            )
            status = int(status_text)
            ttfb_seconds = float(ttfb_text)
            total_seconds = float(total_text)
            response_bytes = int(float(bytes_text))
        except (TypeError, ValueError) as exc:
            message = f"request: invalid curl metrics: {exc}"
            issue = _classify_issue("request", message)
            return E2BPreflightSlotResult(
                slot, False, (message,), (issue,)
            )
        if status != 200:
            message = redact(f"HTTP {status}: {body[:500]}")
            issue = _classify_issue("request", message)
            return E2BPreflightSlotResult(
                slot, False, (message,), (issue,)
            )
        if protocol == "anthropic":
            stream_error = _parse_anthropic_tool_stream(body)
            if stream_error:
                issue = _classify_issue("response", stream_error)
                return E2BPreflightSlotResult(
                    slot, False, (stream_error,), (issue,)
                )
        else:
            try:
                parsed = json.loads(body)
            except json.JSONDecodeError as exc:
                message = f"invalid JSON response: {exc}"
                issue = _classify_issue("response", message)
                return E2BPreflightSlotResult(
                    slot, False, (message,), (issue,)
                )
            if not parsed.get("id"):
                message = "OpenAI response has no id"
                issue = _classify_issue("response", message)
                return E2BPreflightSlotResult(
                    slot, False, (message,), (issue,)
                )
        output_tokens = _response_output_tokens(protocol, body)
        metrics = E2BPreflightMetrics(
            requests=1,
            latency_ms_mean=total_seconds * 1000.0,
            latency_ms_p95=total_seconds * 1000.0,
            time_to_first_byte_ms_mean=ttfb_seconds * 1000.0,
            response_bytes=response_bytes,
            throughput_bytes_per_second=(
                response_bytes / total_seconds if total_seconds > 0 else 0.0
            ),
            successful_requests_per_second=(
                1.0 / total_seconds if total_seconds > 0 else 0.0
            ),
            output_tokens=output_tokens,
            output_tokens_per_second=(
                output_tokens / total_seconds
                if output_tokens is not None and total_seconds > 0
                else None
            ),
        )
        return E2BPreflightSlotResult(slot, True, metrics=metrics)

    stages: list[E2BPreflightStageResult] = []
    try:
        for concurrency in concurrency_stages:
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                slots = tuple(executor.map(
                    lambda slot: request(concurrency, slot),
                    range(concurrency),
                ))
            successful_metrics = [
                slot.metrics for slot in slots if slot.metrics is not None
            ]
            stage = E2BPreflightStageResult(
                concurrency=concurrency,
                ok=all(slot.ok for slot in slots),
                slots=slots,
                metrics=_aggregate_metrics(successful_metrics),
            )
            stages.append(stage)
            if not stage.ok:
                break
    finally:
        try:
            sandbox.kill()
        except Exception as exc:
            message = redact(f"kill: {type(exc).__name__}: {exc}")
            issue = _classify_issue("kill", message)
            cleanup = E2BPreflightSlotResult(
                slot=-1, ok=False, errors=(message,), issues=(issue,)
            )
            stages.append(E2BPreflightStageResult(-1, False, (cleanup,)))

    failures = [
        slot
        for stage in stages
        for slot in stage.slots
        if not slot.ok
    ]
    final_slots = stages[-1].slots if stages else ()
    final_metrics = stages[-1].metrics if stages else None
    if failures:
        error = "; ".join(
            f"slot {slot.slot} " + ", ".join(slot.errors)
            for slot in failures
        )
        return E2BPreflightResult(
            False, error, final_slots, final_metrics, tuple(stages)
        )
    target = target_concurrency or concurrency_stages[-1]
    target_stage = next(
        (stage for stage in stages if stage.concurrency == target), None
    )
    qualification_errors: list[str] = []
    if target_stage is None or not target_stage.ok:
        qualification_errors.append(
            f"target concurrency {target} was not successfully measured"
        )
    elif target_stage.metrics is None:
        qualification_errors.append(
            f"target concurrency {target} has no latency/throughput report"
        )
    else:
        final_slots = target_stage.slots
        final_metrics = target_stage.metrics
        if (
            max_p95_latency_ms is not None
            and final_metrics.latency_ms_p95 > max_p95_latency_ms
        ):
            qualification_errors.append(
                f"p95 latency {final_metrics.latency_ms_p95:.3f}ms exceeds "
                f"{max_p95_latency_ms:.3f}ms"
            )
        if (
            min_successful_requests_per_second is not None
            and final_metrics.successful_requests_per_second
            < min_successful_requests_per_second
        ):
            qualification_errors.append(
                "successful throughput "
                f"{final_metrics.successful_requests_per_second:.3f}rps is below "
                f"{min_successful_requests_per_second:.3f}rps"
            )
    if qualification_errors:
        return E2BPreflightResult(
            False,
            "; ".join(qualification_errors),
            final_slots,
            final_metrics,
            tuple(stages),
        )
    return E2BPreflightResult(
        True,
        slots=final_slots,
        metrics=final_metrics,
        stages=tuple(stages),
    )
