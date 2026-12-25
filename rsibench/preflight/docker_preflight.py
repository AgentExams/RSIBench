"""Live Docker capacity and model endpoint qualification for formal runs."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from ..catalog import ConfigCatalog, EndpointConfig
from ..failure_policy import FailureDisposition, classify_failure
from ..infra_retry import run_with_infra_retries
from .e2b_preflight import (
    E2BPreflightMetrics,
    E2BPreflightSlotResult,
    E2BPreflightStageResult,
    _aggregate_metrics,
    _classify_issue,
    _parse_anthropic_tool_stream,
    _response_output_tokens,
)
from .model_preflight import resolved_max_output_tokens


Runner = Callable[..., subprocess.CompletedProcess[str]]
_MARKER = "__RSIBENCH_DOCKER_CURL_METRICS__"


@dataclass(frozen=True)
class DockerCapacityResult:
    host: str
    requested_slots: int
    successful_slots: int
    ok: bool
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class DockerEndpointResult:
    model: str
    host: str
    ok: bool
    error: str = ""
    stages: tuple[E2BPreflightStageResult, ...] = ()


@dataclass(frozen=True)
class DockerVerifierResult:
    host: str
    ok: bool
    reward: float | None = None
    error: str = ""


def preflight_retry_policy(max_retries: int) -> dict[str, Any]:
    """Exercise bounded retry and failure ownership without provider retries."""
    calls = 0

    def eventually_clean() -> dict[str, str | None]:
        nonlocal calls
        calls += 1
        return {
            "error": "HTTP 503 provider overloaded" if calls <= max_retries else None
        }

    final, failures = run_with_infra_retries(
        eventually_clean,
        max_retries=max_retries,
        error_of=lambda result: result["error"],
        sleep=lambda _seconds: None,
    )
    exhausted_calls = 0

    def always_fails() -> dict[str, str]:
        nonlocal exhausted_calls
        exhausted_calls += 1
        return {"error": "HTTP 503 provider overloaded"}

    exhausted, exhausted_failures = run_with_infra_retries(
        always_fails,
        max_retries=max_retries,
        error_of=lambda result: result["error"],
        sleep=lambda _seconds: None,
    )
    classifications = {
        "http_503": classify_failure("HTTP 503 provider overloaded").value,
        "http_401": classify_failure("HTTP 401 invalid API key").value,
        "agent_timeout": classify_failure("AgentTimeoutError").value,
    }
    ok = (
        final["error"] is None
        and len(failures) == max_retries
        and exhausted["error"] is not None
        and len(exhausted_failures) == max_retries + 1
        and exhausted_calls == max_retries + 1
        and classifications == {
            "http_503": FailureDisposition.INFRA_RETRYABLE.value,
            "http_401": FailureDisposition.INFRA_FATAL.value,
            "agent_timeout": FailureDisposition.AGENT.value,
        }
    )
    return {
        "ok": ok,
        "max_retries": max_retries,
        "attempts_before_recovery": calls,
        "attempts_when_exhausted": exhausted_calls,
        "classifications": classifications,
    }


def _docker_environment(
    host: str | None, extra: dict[str, str] | None = None
) -> dict[str, str]:
    env = os.environ.copy()
    if host is not None:
        if host:
            env["DOCKER_HOST"] = host
        else:
            env.pop("DOCKER_HOST", None)
    if extra:
        env.update(extra)
    return env


def _host_label(host: str | None) -> str:
    effective = os.environ.get("DOCKER_HOST", "").strip() if host is None else host
    return effective or "local"


def _redact(message: str, secrets: Iterable[str]) -> str:
    for secret in secrets:
        if secret:
            message = message.replace(secret, "[REDACTED]")
    return message


def preflight_docker_capacity(
    host: str | None = None,
    *,
    slot_count: int = 1,
    image: str = "curlimages/curl:8.12.1",
    runner: Runner = subprocess.run,
) -> DockerCapacityResult:
    """Require a Docker daemon to create, exec, and clean up all requested slots."""
    label = _host_label(host)
    if slot_count < 1:
        return DockerCapacityResult(label, slot_count, 0, False, (
            "slot count must be positive",
        ))

    def probe(slot: int) -> tuple[int, str]:
        network = f"rsibench-preflight-{os.getpid()}-{time.time_ns()}-{slot}"
        env = _docker_environment(host)
        create = [
            "docker", "network", "create", "--label", "rsibench.preflight=1",
            network,
        ]
        try:
            created = runner(
                create,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=45,
                env=env,
            )
        except Exception as exc:  # noqa: BLE001
            return slot, f"network allocation: {type(exc).__name__}: {exc}"
        if created.returncode != 0:
            detail = (created.stderr or created.stdout).strip()[-300:]
            return slot, f"network allocation exit {created.returncode}: {detail}"
        command = [
            "docker", "run", "--rm", "--label", "rsibench.preflight=1",
            "--network", network, "--entrypoint", "sh", image, "-c",
            "sleep 1; printf RSIBENCH_DOCKER_SLOT_OK",
        ]
        error = ""
        try:
            completed = runner(
                command,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=45,
                env=env,
            )
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout).strip()[-300:]
                error = f"container launch exit {completed.returncode}: {detail}"
            elif completed.stdout != "RSIBENCH_DOCKER_SLOT_OK":
                error = "container launch output mismatch"
        except Exception as exc:  # noqa: BLE001
            error = f"container launch: {type(exc).__name__}: {exc}"
        finally:
            try:
                removed = runner(
                    ["docker", "network", "rm", network],
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    capture_output=True,
                    timeout=45,
                    env=env,
                )
            except Exception as exc:  # noqa: BLE001
                cleanup_error = f"network cleanup: {type(exc).__name__}: {exc}"
            else:
                cleanup_error = "" if removed.returncode == 0 else (
                    f"network cleanup exit {removed.returncode}: "
                    f"{(removed.stderr or removed.stdout).strip()[-300:]}"
                )
            if cleanup_error:
                error = f"{error}; {cleanup_error}" if error else cleanup_error
        return slot, error

    with ThreadPoolExecutor(max_workers=slot_count) as executor:
        results = tuple(executor.map(probe, range(slot_count)))
    failures = tuple(
        f"slot {slot}: {error}" for slot, error in results if error
    )
    successful = slot_count - len(failures)
    return DockerCapacityResult(
        host=label,
        requested_slots=slot_count,
        successful_slots=successful,
        ok=not failures,
        errors=failures,
    )


def preflight_docker_verifier(
    host: str | None = None,
    *,
    image: str = "curlimages/curl:8.12.1",
    runner: Runner = subprocess.run,
) -> DockerVerifierResult:
    """Positive-control check: container create, exec, verifier reward write/read, cleanup."""
    label = _host_label(host)
    env = _docker_environment(host)
    cid = ""
    try:
        started = runner(
            [
                "docker", "run", "-d", "--rm",
                "--label", "rsibench.preflight=1",
                "--entrypoint", "sh", image, "-c", "sleep 120",
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=60,
            env=env,
        )
        if started.returncode != 0:
            detail = (started.stderr or started.stdout).strip()[-300:]
            return DockerVerifierResult(
                label, False, error=f"container create exit {started.returncode}: {detail}"
            )
        cid = started.stdout.strip().splitlines()[-1] if started.stdout.strip() else ""
        if not cid:
            return DockerVerifierResult(label, False, error="container create returned empty id")

        verifier_cmd = (
            "mkdir -p /tests /logs/verifier && "
            "printf '%s\\n' '#!/bin/sh' 'printf \"{\\\"reward\\\": 1.0}\\n\" > /logs/verifier/reward.json' "
            "'printf \"1\\n\" > /logs/verifier/reward.txt' > /tests/test.sh && "
            "chmod +x /tests/test.sh && "
            "sh /tests/test.sh && "
            "cat /logs/verifier/reward.json"
        )
        verified = runner(
            ["docker", "exec", cid, "sh", "-c", verifier_cmd],
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=60,
            env=env,
        )
        if verified.returncode != 0:
            detail = (verified.stderr or verified.stdout).strip()[-300:]
            return DockerVerifierResult(
                label, False, error=f"verifier exec exit {verified.returncode}: {detail}"
            )
        payload = json.loads(verified.stdout.strip().splitlines()[-1])
        reward = float(payload["reward"])
        if reward != 1.0:
            return DockerVerifierResult(
                label, False, reward=reward, error=f"unexpected verifier reward {reward!r}"
            )
        return DockerVerifierResult(label, True, reward=reward)
    except Exception as exc:  # noqa: BLE001
        return DockerVerifierResult(label, False, error=f"{type(exc).__name__}: {exc}")
    finally:
        if cid:
            try:
                runner(
                    ["docker", "rm", "-f", cid],
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    capture_output=True,
                    timeout=30,
                    env=env,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                logging.getLogger(__name__).warning("Could not remove verifier container %s: %s", cid, exc)


def _endpoint_request(
    endpoint: EndpointConfig,
    *,
    max_output_tokens: int | None = None,
) -> tuple[str, str, dict[str, Any]]:
    protocol = endpoint.protocol.lower()
    output_limit = resolved_max_output_tokens(endpoint, max_output_tokens)
    if protocol == "anthropic":
        base = str(endpoint.agent_base_url or endpoint.base_url).rstrip("/")
        return base + "/v1/messages", protocol, {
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
    base = str(endpoint.base_url).rstrip("/")
    if protocol in {"openai", "openai-responses"}:
        return base + "/responses", protocol, {
            "model": endpoint.model_id,
            "input": "Reply RSIBENCH_PREFLIGHT_OK",
            "max_output_tokens": output_limit,
        }
    if protocol == "openai-chat":
        return base + "/chat/completions", protocol, {
            "model": endpoint.model_id,
            "messages": [{
                "role": "user", "content": "Reply RSIBENCH_PREFLIGHT_OK",
            }],
            "max_completion_tokens": output_limit,
        }
    raise ValueError(f"unsupported model protocol {endpoint.protocol!r}")


def _parse_curl_result(
    completed: subprocess.CompletedProcess[str],
    *,
    protocol: str,
    slot: int,
    api_key: str,
) -> E2BPreflightSlotResult:
    if completed.returncode != 0:
        message = _redact(
            f"curl exit {completed.returncode}: {completed.stderr[-300:]}",
            (api_key,),
        )
        return E2BPreflightSlotResult(
            slot, False, (message,), (_classify_issue("request", message),)
        )
    marker = f"\n{_MARKER}\t"
    if marker not in completed.stdout:
        message = "request: curl metrics marker is missing"
        return E2BPreflightSlotResult(
            slot, False, (message,), (_classify_issue("request", message),)
        )
    body, raw_metrics = completed.stdout.rsplit(marker, 1)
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
        return E2BPreflightSlotResult(
            slot, False, (message,), (_classify_issue("request", message),)
        )
    if status != 200:
        message = _redact(f"HTTP {status}: {body[:500]}", (api_key,))
        return E2BPreflightSlotResult(
            slot, False, (message,), (_classify_issue("request", message),)
        )
    if protocol == "anthropic":
        response_error = _parse_anthropic_tool_stream(body)
    else:
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            response_error = f"invalid JSON response: {exc}"
        else:
            response_error = None if parsed.get("id") else "OpenAI response has no id"
    if response_error:
        return E2BPreflightSlotResult(
            slot,
            False,
            (response_error,),
            (_classify_issue("response", response_error),),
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


def preflight_docker_endpoint(
    model: str,
    endpoint: EndpointConfig,
    host: str | None = None,
    *,
    max_output_tokens: int | None = None,
    target_concurrency: int,
    max_p95_latency_ms: float,
    min_successful_requests_per_second: float,
    image: str = "curlimages/curl:8.12.1",
    runner: Runner = subprocess.run,
) -> DockerEndpointResult:
    """Measure one endpoint from Docker at staged coding-agent concurrency."""
    label = _host_label(host)
    if target_concurrency < 1:
        return DockerEndpointResult(model, label, False, "target concurrency must be positive")
    stages_to_run = tuple(sorted({
        value for value in (1, 4, 8, 16, target_concurrency)
        if value <= target_concurrency
    }))
    try:
        url, protocol, payload = _endpoint_request(
            endpoint, max_output_tokens=max_output_tokens
        )
    except ValueError as exc:
        return DockerEndpointResult(model, label, False, str(exc))
    payload_text = json.dumps(payload, separators=(",", ":"))
    credential = endpoint.api_key

    def request(slot: int) -> E2BPreflightSlotResult:
        protocol_headers = (
            "--header \"x-api-key: $RSIBENCH_PREFLIGHT_KEY\" "
            "--header 'anthropic-version: 2023-06-01' "
            if protocol == "anthropic" else ""
        )
        script = (
            "curl --silent --show-error --location --max-time 170 "
            f"--write-out '\\n{_MARKER}\\t%{{http_code}}\\t"
            "%{time_starttransfer}\\t%{time_total}\\t%{size_download}' "
            "--header \"Authorization: Bearer $RSIBENCH_PREFLIGHT_KEY\" "
            + protocol_headers
            +
            "--header 'Content-Type: application/json' "
            "--header 'User-Agent: RSIBench-Docker-Preflight/1.0' "
            "--data \"$RSIBENCH_PREFLIGHT_PAYLOAD\" "
            "\"$RSIBENCH_PREFLIGHT_URL\""
        )
        command = [
            "docker", "run", "--rm", "--label", "rsibench.preflight=1",
            "--env", "RSIBENCH_PREFLIGHT_KEY",
            "--env", "RSIBENCH_PREFLIGHT_PAYLOAD",
            "--env", "RSIBENCH_PREFLIGHT_URL",
            "--entrypoint", "sh", image, "-c", script,
        ]
        try:
            completed = runner(
                command,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=200,
                env=_docker_environment(host, {
                    "RSIBENCH_PREFLIGHT_KEY": credential,
                    "RSIBENCH_PREFLIGHT_PAYLOAD": payload_text,
                    "RSIBENCH_PREFLIGHT_URL": url,
                }),
            )
        except Exception as exc:  # noqa: BLE001
            message = _redact(
                f"request: {type(exc).__name__}: {exc}", (credential,)
            )
            return E2BPreflightSlotResult(
                slot, False, (message,), (_classify_issue("request", message),)
            )
        return _parse_curl_result(
            completed, protocol=protocol, slot=slot, api_key=credential
        )

    stage_results: list[E2BPreflightStageResult] = []
    for concurrency in stages_to_run:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            slots = tuple(executor.map(request, range(concurrency)))
        metrics = _aggregate_metrics([
            slot.metrics for slot in slots if slot.metrics is not None
        ])
        stage = E2BPreflightStageResult(
            concurrency, all(slot.ok for slot in slots), slots, metrics
        )
        stage_results.append(stage)
        if not stage.ok:
            failures = [slot for slot in slots if not slot.ok]
            error = "; ".join(
                f"slot {slot.slot} " + ", ".join(slot.errors)
                for slot in failures
            )
            return DockerEndpointResult(
                model, label, False, error, tuple(stage_results)
            )

    target = stage_results[-1]
    errors: list[str] = []
    if target.metrics is None:
        errors.append("target concurrency has no latency/throughput report")
    else:
        if target.metrics.latency_ms_p95 > max_p95_latency_ms:
            errors.append(
                f"p95 latency {target.metrics.latency_ms_p95:.3f}ms exceeds "
                f"{max_p95_latency_ms:.3f}ms"
            )
        if (
            target.metrics.successful_requests_per_second
            < min_successful_requests_per_second
        ):
            errors.append(
                "successful throughput "
                f"{target.metrics.successful_requests_per_second:.3f}rps is below "
                f"{min_successful_requests_per_second:.3f}rps"
            )
    return DockerEndpointResult(
        model=model,
        host=label,
        ok=not errors,
        error="; ".join(errors),
        stages=tuple(stage_results),
    )


def _positive_number(name: str, *, integer: bool) -> int | float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        raise ValueError(f"{name} is required for formal Docker preflight")
    try:
        value: int | float = int(raw) if integer else float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive number") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive number")
    return value


def _catalog_root(root: Path) -> Path:
    return root / "configs"


def run_formal_docker_preflight(
    *,
    root: Path,
    prefixes: Iterable[str],
    hosts: Iterable[str],
    evidence_path: Path,
) -> int:
    """Run the blocking Docker/API gate and persist secret-free evidence."""
    try:
        docker_slots = int(_positive_number(
            "RSIBENCH_DOCKER_PREFLIGHT_SLOTS", integer=True
        ))
        target = int(_positive_number(
            "RSIBENCH_MODEL_PREFLIGHT_TARGET_CONCURRENCY", integer=True
        ))
        max_p95 = float(_positive_number(
            "RSIBENCH_MODEL_PREFLIGHT_MAX_P95_LATENCY_MS", integer=False
        ))
        min_rps = float(_positive_number(
            "RSIBENCH_MODEL_PREFLIGHT_MIN_SUCCESS_RPS", integer=False
        ))
    except ValueError as exc:
        print(f"Docker formal preflight configuration failed: {exc}")
        return 2

    catalog = ConfigCatalog.load(_catalog_root(root))
    requested_prefixes = set(prefixes)
    selected = sorted(
        (
            (
                model.name,
                model.resolve_endpoint(),
                resolved_max_output_tokens(model),
            )
            for model in catalog.models.values()
            if model.endpoint.env_prefix in requested_prefixes
        ),
        key=lambda item: item[0],
    )
    found_prefixes = {endpoint.env_prefix for _, endpoint, _ in selected}
    missing = sorted(requested_prefixes - found_prefixes)
    default_host = os.environ.get("DOCKER_HOST", "").strip()
    host_list = tuple(dict.fromkeys(hosts)) or (default_host,)
    issues = [f"unknown model env prefix: {value}" for value in missing]
    retry_result = preflight_retry_policy(catalog.backends["docker"].infra_retries)
    if not retry_result["ok"]:
        issues.append("bounded infrastructure retry policy self-check failed")
    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ok": False,
        "thresholds": {
            "docker_slots_per_host": docker_slots,
            "model_target_concurrency": target,
            "model_max_p95_latency_ms": max_p95,
            "model_min_success_rps": min_rps,
        },
        "hosts": [],
        "verifiers": [],
        "models": [],
        "retry_policy": retry_result,
        "issues": issues,
    }
    print(
        f"Retry policy {'PASS' if retry_result['ok'] else 'FAIL'}: "
        f"infra_retries={retry_result['max_retries']} "
        f"attempts_when_exhausted={retry_result['attempts_when_exhausted']}",
        flush=True,
    )

    for host in host_list:
        result = preflight_docker_capacity(host, slot_count=docker_slots)
        report["hosts"].append(asdict(result))
        print(
            f"Docker capacity {'PASS' if result.ok else 'FAIL'}: "
            f"host={result.host} measured={result.successful_slots} "
            f"required={result.requested_slots}",
            flush=True,
        )
        if not result.ok:
            issues.append(
                f"Docker host {result.host} capacity "
                f"{result.successful_slots}/{result.requested_slots}: "
                + "; ".join(result.errors)
            )
        verifier_result = preflight_docker_verifier(host)
        report["verifiers"].append(asdict(verifier_result))
        print(
            f"Docker verifier {'PASS' if verifier_result.ok else 'FAIL'}: "
            f"host={verifier_result.host} reward={verifier_result.reward}",
            flush=True,
        )
        if not verifier_result.ok:
            issues.append(
                f"Docker host {verifier_result.host} verifier control: "
                f"{verifier_result.error}"
            )

    for model_name, endpoint, max_output_tokens in selected:
        for index, host in enumerate(host_list):
            concurrency = target if index == 0 else 1
            result = preflight_docker_endpoint(
                model_name,
                endpoint,
                host,
                max_output_tokens=max_output_tokens,
                target_concurrency=concurrency,
                max_p95_latency_ms=max_p95,
                min_successful_requests_per_second=(
                    min_rps if index == 0 else min(min_rps, 0.001)
                ),
            )
            report["models"].append({
                "model": model_name,
                "host": result.host,
                "max_output_tokens": max_output_tokens,
                "ok": result.ok,
                "error": result.error,
                "stages": [asdict(stage) for stage in result.stages],
            })
            final = result.stages[-1].metrics if result.stages else None
            metrics = (
                f" p95_ms={final.latency_ms_p95:.1f} "
                f"success_rps={final.successful_requests_per_second:.3f}"
                if final else ""
            )
            print(
                f"Model API {'PASS' if result.ok else 'FAIL'}: "
                f"model={model_name} host={result.host} "
                f"concurrency={concurrency}{metrics}",
                flush=True,
            )
            if not result.ok:
                issues.append(
                    f"model {model_name} from {result.host}: {result.error}"
                )

    report["ok"] = not issues
    report["issues"] = issues
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = evidence_path.with_suffix(evidence_path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(evidence_path)
    print(f"Docker formal preflight evidence: {evidence_path}", flush=True)
    return 0 if not issues else 2


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--prefix", action="append", default=[])
    parser.add_argument("--docker-host", action="append", default=[])
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    return run_formal_docker_preflight(
        root=args.repo_root.resolve(),
        prefixes=args.prefix,
        hosts=args.docker_host,
        evidence_path=args.evidence,
    )


if __name__ == "__main__":
    raise SystemExit(main())
