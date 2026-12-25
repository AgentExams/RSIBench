"""Model endpoint validation before suite launch."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Iterable

from ..catalog import EndpointConfig, ModelConfig
from ..resources import reserve_provider_grid_slot


DEFAULT_MAX_OUTPUT_TOKENS = 65_536
DEFAULT_HTTP_TIMEOUT_SECONDS = 120.0
DEFAULT_REQUEST_ATTEMPTS = 3
DEFAULT_RATE_LIMIT_ATTEMPTS = 6
DEFAULT_RETRY_DELAY_SECONDS = 2.0
DEFAULT_RETRY_MAX_DELAY_SECONDS = 60.0
_RETRYABLE_CATEGORIES = frozenset(
    {"timeout", "rate_limit", "provider_error", "request_error"}
)


class ModelPreflightRequestError(RuntimeError):
    """A model probe failure with a stable, user-facing category."""

    def __init__(
        self,
        message: str,
        *,
        category: str,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


@dataclass(frozen=True)
class PreflightResult:
    model: str
    ok: bool
    error: str = ""
    category: str = ""


def is_output_limit_error(message: str) -> bool:
    lowered = message.lower()
    return any(term in lowered for term in (
        "max_output_tokens",
        "max_completion_tokens",
        "max_tokens",
        "maximum output",
        "max output",
        "output token limit",
        "output tokens must",
    ))


def classify_preflight_error(
    message: str,
    *,
    status_code: int | None = None,
) -> str:
    """Classify endpoint failures without treating capability as infrastructure."""
    lowered = message.lower()
    if status_code is None:
        match = re.search(r"(?:http\s+)?(\d{3})", message, re.IGNORECASE)
        status_code = int(match.group(1)) if match else None
    if status_code in {400, 413, 422} and is_output_limit_error(message):
        return "model_capability"
    if status_code in {401, 403}:
        return "authentication"
    if status_code == 429:
        return "rate_limit"
    if status_code is not None and 500 <= status_code <= 599:
        return "provider_error"
    if "timeout" in lowered or "timed out" in lowered:
        return "timeout"
    if status_code is not None and 400 <= status_code <= 499:
        return "client_error"
    if "unsupported model protocol" in lowered:
        return "configuration"
    return "request_error"


def resolved_max_output_tokens(
    value: EndpointConfig | ModelConfig, explicit: int | None = None
) -> int:
    """Resolve and validate the frozen per-request output capability."""
    candidate = explicit
    if candidate is None and isinstance(value, ModelConfig):
        candidate = value.max_output_tokens
    if candidate is None:
        candidate = DEFAULT_MAX_OUTPUT_TOKENS
    if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate <= 0:
        raise ValueError("max_output_tokens must be a positive integer")
    return candidate


def _parse_retry_after(value: str | None) -> float | None:
    """Parse an HTTP Retry-After delta or date into seconds."""
    if not value:
        return None
    try:
        return max(0.0, float(value.strip()))
    except ValueError:
        pass
    try:
        target = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if target.tzinfo is None:
        target = target.replace(tzinfo=timezone.utc)
    return max(0.0, (target - datetime.now(timezone.utc)).total_seconds())


def _retry_delay(
    *,
    category: str,
    attempt: int,
    base_delay: float,
    max_delay: float,
    retry_after_seconds: float | None,
) -> float:
    """Choose a bounded delay, with exponential cooldown for provider 429s."""
    delay = base_delay * attempt
    if category == "rate_limit":
        delay = base_delay
        for _ in range(attempt - 1):
            delay = min(max_delay, delay * 2)
            if delay >= max_delay:
                break
        if retry_after_seconds is not None:
            delay = max(delay, retry_after_seconds)
    return min(max_delay, delay)


def _request(url: str, *, api_key: str, protocol: str, payload=None) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        # urllib's default Python-urllib/* identifier is rejected by some
        # otherwise OpenAI-compatible gateways. Use a stable client identity.
        "User-Agent": "RSIBench/1.0",
    }
    if protocol == "anthropic":
        headers["anthropic-version"] = "2023-06-01"
        if os.environ.get("RSIBENCH_ANTHROPIC_AUTH_BEARER", "").strip() != "1":
            headers["x-api-key"] = api_key
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers=headers, method="POST" if data else "GET"
    )
    timeout = float(
        os.environ.get(
            "RSIBENCH_MODEL_PREFLIGHT_HTTP_TIMEOUT_SECONDS",
            str(DEFAULT_HTTP_TIMEOUT_SECONDS),
        )
    )
    if timeout <= 0:
        raise ValueError("RSIBENCH_MODEL_PREFLIGHT_HTTP_TIMEOUT_SECONDS must be positive")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            value = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        retry_after_seconds = _parse_retry_after(
            exc.headers.get("Retry-After") if exc.headers is not None else None
        )
        detail = ""
        try:
            body = json.loads(raw)
            error = body.get("error", body) if isinstance(body, dict) else body
            if isinstance(error, dict):
                detail = str(error.get("message") or error.get("type") or "")
            elif error:
                detail = str(error)
        except (ValueError, UnicodeDecodeError):
            pass
        suffix = f": {detail[:240]}" if detail else ""
        message = f"HTTP {exc.code}{suffix}"
        raise ModelPreflightRequestError(
            message,
            category=classify_preflight_error(message, status_code=exc.code),
            status_code=exc.code,
            retry_after_seconds=retry_after_seconds,
        ) from None
    if not isinstance(value, dict) or value.get("error"):
        raise ModelPreflightRequestError(
            "endpoint returned an error",
            category="invalid_response",
        )
    return value


def _claude_code_cli_request(
    *, base_url: str, api_key: str, model_id: str
) -> dict[str, Any]:
    """Qualify a Claude Code route through the official CLI wire path."""
    binary = (
        os.environ.get("RSIBENCH_CLAUDE_CODE_ARTIFACT", "").strip()
        or os.environ.get("RSIBENCH_TOOLCHAIN_CLAUDE_CODE_EXECUTABLE", "").strip()
        or shutil.which("claude")
        or ""
    )
    if not binary or not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        raise ModelPreflightRequestError(
            "pinned official Claude Code executable is unavailable",
            category="configuration",
        )
    if not base_url.strip() or not api_key.strip() or not model_id.strip():
        raise ModelPreflightRequestError(
            "Claude Code route requires base URL, auth token, and model id",
            category="configuration",
        )

    timeout = float(
        os.environ.get(
            "RSIBENCH_MODEL_PREFLIGHT_HTTP_TIMEOUT_SECONDS",
            str(DEFAULT_HTTP_TIMEOUT_SECONDS),
        )
    )
    if timeout <= 0:
        raise ValueError("RSIBENCH_MODEL_PREFLIGHT_HTTP_TIMEOUT_SECONDS must be positive")

    with tempfile.TemporaryDirectory(prefix="rsibench-claude-preflight-") as config_dir:
        env = os.environ.copy()
        for key in (
            "ANTHROPIC_API_KEY",
            "CLAUDE_CODE_USE_BEDROCK",
            "CLAUDE_CODE_SKIP_BEDROCK_AUTH",
            "CLAUDE_CODE_EXTRA_BODY",
            "CLAUDE_CODE_EFFORT_LEVEL",
        ):
            env.pop(key, None)
        env.update(
            {
                "ANTHROPIC_BASE_URL": base_url.rstrip("/"),
                "ANTHROPIC_AUTH_TOKEN": api_key,
                "ANTHROPIC_MODEL": model_id,
                "ANTHROPIC_DEFAULT_OPUS_MODEL": model_id,
                "ANTHROPIC_DEFAULT_SONNET_MODEL": model_id,
                "ANTHROPIC_DEFAULT_HAIKU_MODEL": model_id,
                "CLAUDE_CODE_SUBAGENT_MODEL": model_id,
                "CLAUDE_CONFIG_DIR": config_dir,
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                "DISABLE_TELEMETRY": "1",
                "DISABLE_AUTOUPDATER": "1",
                "CLAUDE_CODE_MAX_RETRIES": "0",
                "API_TIMEOUT_MS": str(int(timeout * 1000)),
            }
        )
        try:
            completed = subprocess.run(
                [
                    binary,
                    "--print",
                    "--output-format",
                    "json",
                    "--model",
                    model_id,
                ],
                input="Reply exactly OK.",
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=timeout,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ModelPreflightRequestError(
                f"official Claude Code preflight timed out after {timeout:g}s",
                category="timeout",
            ) from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        detail = detail.replace(api_key, "[REDACTED]")[:400]
        category = classify_preflight_error(detail)
        raise ModelPreflightRequestError(
            f"official Claude Code CLI exited {completed.returncode}"
            + (f": {detail}" if detail else ""),
            category=category,
        )
    try:
        value = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise ModelPreflightRequestError(
            "official Claude Code CLI returned non-JSON output",
            category="invalid_response",
        ) from exc
    if not isinstance(value, dict) or value.get("is_error") or value.get("error"):
        raise ModelPreflightRequestError(
            "official Claude Code CLI returned an error result",
            category="invalid_response",
        )
    return value


def _build_probe_request(
    endpoint: Any, max_output_tokens: int, prompt: str
) -> tuple[str, dict[str, Any]]:
    base = endpoint.base_url.rstrip("/")
    protocol = endpoint.protocol.lower()
    if protocol == "anthropic":
        return f"{base}/messages", {
            "model": endpoint.model_id,
            "max_tokens": max_output_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
    if protocol in {"openai", "openai-responses"}:
        return f"{base}/responses", {
            "model": endpoint.model_id,
            "input": prompt,
            "max_output_tokens": max_output_tokens,
        }
    if protocol == "openai-chat":
        return f"{base}/chat/completions", {
            "model": endpoint.model_id,
            "max_completion_tokens": max_output_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
    raise RuntimeError(f"unsupported model protocol {endpoint.protocol!r}")


def _probe_single_model(
    model: ModelConfig,
    *,
    prompt: str = "Reply OK.",
    request: Callable[..., dict[str, Any]] = _request,
    claude_code_models: Iterable[str] = (),
    claude_cli_request: Callable[..., dict[str, Any]] = _claude_code_cli_request,
) -> PreflightResult:
    claude_code_names = frozenset(claude_code_models)
    endpoint = model.resolve_endpoint()
    if endpoint.placeholder:
        return PreflightResult(
            model.name, False, "endpoint contains placeholder values"
        )
    try:
        max_output_tokens = resolved_max_output_tokens(model)
        protocol = endpoint.protocol.lower()
        if model.name in claude_code_names:
            if protocol != "anthropic":
                raise RuntimeError(
                    "official Claude Code preflight requires Anthropic protocol"
                )
            with reserve_provider_grid_slot():
                claude_cli_request(
                    base_url=endpoint.agent_base_url.rstrip("/"),
                    api_key=endpoint.api_key,
                    model_id=endpoint.model_id,
                )
            return PreflightResult(model.name, True)

        url, payload = _build_probe_request(endpoint, max_output_tokens, prompt)
        attempts = int(
            os.environ.get(
                "RSIBENCH_MODEL_PREFLIGHT_REQUEST_ATTEMPTS",
                str(DEFAULT_REQUEST_ATTEMPTS),
            )
        )
        if attempts <= 0:
            raise ValueError(
                "RSIBENCH_MODEL_PREFLIGHT_REQUEST_ATTEMPTS must be positive"
            )
        rate_limit_attempts = int(
            os.environ.get(
                "RSIBENCH_MODEL_PREFLIGHT_RATE_LIMIT_ATTEMPTS",
                str(DEFAULT_RATE_LIMIT_ATTEMPTS),
            )
        )
        if rate_limit_attempts <= 0:
            raise ValueError(
                "RSIBENCH_MODEL_PREFLIGHT_RATE_LIMIT_ATTEMPTS must be positive"
            )
        retry_delay = float(
            os.environ.get(
                "RSIBENCH_MODEL_PREFLIGHT_RETRY_DELAY_SECONDS",
                str(DEFAULT_RETRY_DELAY_SECONDS),
            )
        )
        if retry_delay < 0:
            raise ValueError(
                "RSIBENCH_MODEL_PREFLIGHT_RETRY_DELAY_SECONDS cannot be negative"
            )
        retry_max_delay = float(
            os.environ.get(
                "RSIBENCH_MODEL_PREFLIGHT_RETRY_MAX_DELAY_SECONDS",
                str(DEFAULT_RETRY_MAX_DELAY_SECONDS),
            )
        )
        if retry_max_delay < 0:
            raise ValueError(
                "RSIBENCH_MODEL_PREFLIGHT_RETRY_MAX_DELAY_SECONDS cannot be negative"
            )
        for attempt in range(1, max(attempts, rate_limit_attempts) + 1):
            reservation = reserve_provider_grid_slot()
            try:
                with reservation:
                    request(
                        url,
                        api_key=endpoint.api_key,
                        protocol=endpoint.protocol,
                        payload=payload,
                    )
                break
            except Exception as exc:  # noqa: BLE001
                category = getattr(exc, "category", "") or classify_preflight_error(
                    str(exc), status_code=getattr(exc, "status_code", None)
                )
                category_attempts = (
                    rate_limit_attempts if category == "rate_limit" else attempts
                )
                if (
                    attempt >= category_attempts
                    or category not in _RETRYABLE_CATEGORIES
                ):
                    raise
                delay = _retry_delay(
                    category=category,
                    attempt=attempt,
                    base_delay=retry_delay,
                    max_delay=retry_max_delay,
                    retry_after_seconds=getattr(
                        exc, "retry_after_seconds", None
                    ),
                )
                if delay:
                    time.sleep(delay)
    except Exception as exc:  # noqa: BLE001
        category = getattr(exc, "category", "") or classify_preflight_error(
            str(exc), status_code=getattr(exc, "status_code", None)
        )
        return PreflightResult(
            model.name,
            False,
            f"[{category}] {type(exc).__name__}: {exc}",
            category,
        )
    return PreflightResult(model.name, True)


def preflight_models(
    models: Iterable[ModelConfig],
    *,
    request: Callable[..., dict[str, Any]] = _request,
    claude_code_models: Iterable[str] = (),
    claude_cli_request: Callable[..., dict[str, Any]] = _claude_code_cli_request,
) -> dict[str, PreflightResult]:
    configured = list(models)
    if not configured:
        return {}
    results: dict[str, PreflightResult] = {}
    with ThreadPoolExecutor(max_workers=len(configured)) as pool:
        futures = {
            pool.submit(
                _probe_single_model,
                model,
                request=request,
                claude_code_models=claude_code_models,
                claude_cli_request=claude_cli_request,
            ): model.name
            for model in configured
        }
        for future in as_completed(futures):
            result = future.result()
            results[result.model] = result
    return dict(sorted(results.items()))


def preflight_model_long_context(
    model: ModelConfig,
    *,
    context_chars: int = 32_000,
    request: Callable[..., dict[str, Any]] = _request,
) -> PreflightResult:
    """Verify an endpoint accepts a long-context prompt payload."""
    if context_chars < 1:
        return PreflightResult(
            model.name, False, "context_chars must be positive", "configuration"
        )
    filler = ("rsibench context check line\n" * ((context_chars // 28) + 1))[:context_chars]
    prompt = f"{filler}\nReply OK."
    return _probe_single_model(model, prompt=prompt, request=request)


def preflight_model_concurrency(
    model: ModelConfig,
    *,
    concurrency: int = 4,
    request: Callable[..., dict[str, Any]] = _request,
    claude_code_models: Iterable[str] = (),
    claude_cli_request: Callable[..., dict[str, Any]] = _claude_code_cli_request,
) -> PreflightResult:
    """Verify an endpoint handles ``concurrency`` simultaneous probe requests."""
    if concurrency < 1:
        return PreflightResult(
            model.name, False, "concurrency must be positive", "configuration"
        )
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(
            pool.map(
                lambda _slot: _probe_single_model(
                    model,
                    request=request,
                    claude_code_models=claude_code_models,
                    claude_cli_request=claude_cli_request,
                ),
                range(concurrency),
            )
        )
    failures = [res for res in results if not res.ok]
    if failures:
        first = failures[0]
        return PreflightResult(
            model.name,
            False,
            f"{len(failures)}/{concurrency} concurrent probes failed: {first.error}",
            first.category,
        )
    return PreflightResult(model.name, True)


def should_continue(
    *, has_failures: bool, assume_yes: bool = False, input_fn=input,
) -> bool:
    if not has_failures:
        return True
    if assume_yes:
        return True
    while True:
        answer = input_fn("Skip failed models and continue? [y/n] ").strip().lower()
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
