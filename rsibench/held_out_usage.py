"""Endpoint-only held-out TEST token and public-list-price reporting."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .types import Evaluation


PUBLIC_LIST_PRICES: dict[str, dict[str, Any]] = {
    "claude-opus-4-1": {
        "model": "claude-opus-4-1",
        "input_usd_per_million": 15.0,
        "cached_input_usd_per_million": 1.5,
        "cache_write_usd_per_million": 18.75,
        "output_usd_per_million": 75.0,
        "long_context_input_threshold": 10**18,
        "long_context_input_multiplier": 1.0,
        "long_context_output_multiplier": 1.0,
        "source": "https://www.anthropic.com/pricing",
    },
    "claude-sonnet-4-5": {
        "model": "claude-sonnet-4-5",
        "input_usd_per_million": 3.0,
        "cached_input_usd_per_million": 0.3,
        "cache_write_usd_per_million": 3.75,
        "output_usd_per_million": 15.0,
        "long_context_input_threshold": 10**18,
        "long_context_input_multiplier": 1.0,
        "long_context_output_multiplier": 1.0,
        "source": "https://www.anthropic.com/pricing",
    },
    "gpt-5": {
        "model": "gpt-5",
        "input_usd_per_million": 1.25,
        "cached_input_usd_per_million": 0.125,
        "cache_write_usd_per_million": 1.25,
        "output_usd_per_million": 10.0,
        "long_context_input_threshold": 10**18,
        "long_context_input_multiplier": 1.0,
        "long_context_output_multiplier": 1.0,
        "source": "https://openai.com/api/pricing/",
    },
    "gpt-5-mini": {
        "model": "gpt-5-mini",
        "input_usd_per_million": 0.25,
        "cached_input_usd_per_million": 0.025,
        "cache_write_usd_per_million": 0.25,
        "output_usd_per_million": 2.0,
        "long_context_input_threshold": 10**18,
        "long_context_input_multiplier": 1.0,
        "long_context_output_multiplier": 1.0,
        "source": "https://openai.com/api/pricing/",
    },
    "deepseek-chat": {
        "model": "deepseek-chat",
        "input_usd_per_million": 0.27,
        "cached_input_usd_per_million": 0.07,
        "cache_write_usd_per_million": 0.27,
        "output_usd_per_million": 1.10,
        "long_context_input_threshold": 10**18,
        "long_context_input_multiplier": 1.0,
        "long_context_output_multiplier": 1.0,
        "source": "https://api-docs.deepseek.com/quick_start/pricing/",
    },
    "deepseek-reasoner": {
        "model": "deepseek-reasoner",
        "input_usd_per_million": 0.55,
        "cached_input_usd_per_million": 0.14,
        "cache_write_usd_per_million": 0.55,
        "output_usd_per_million": 2.19,
        "long_context_input_threshold": 10**18,
        "long_context_input_multiplier": 1.0,
        "long_context_output_multiplier": 1.0,
        "source": "https://api-docs.deepseek.com/quick_start/pricing/",
    },
    "mock": {
        "model": "mock",
        "input_usd_per_million": 0.0,
        "cached_input_usd_per_million": 0.0,
        "cache_write_usd_per_million": 0.0,
        "output_usd_per_million": 0.0,
        "long_context_input_threshold": 10**18,
        "long_context_input_multiplier": 1.0,
        "long_context_output_multiplier": 1.0,
        "source": "local://mock",
    },
}

_DISALLOWED_NON_TEST_PHASES = {"train", "meta", "validation", "val", "review", "ablation"}


def _normalize_price_entry(model: str, entry: Any) -> dict[str, Any] | None:
    if entry is None:
        return None
    if isinstance(entry, (tuple, list)):
        if len(entry) < 2:
            raise ValueError(f"invalid price tuple for {model!r}: {entry!r}")
        input_rate = float(entry[0])
        output_rate = float(entry[1])
        return {
            "model": model,
            "input_usd_per_million": input_rate,
            "cached_input_usd_per_million": input_rate,
            "cache_write_usd_per_million": input_rate,
            "output_usd_per_million": output_rate,
            "long_context_input_threshold": 10**18,
            "long_context_input_multiplier": 1.0,
            "long_context_output_multiplier": 1.0,
        }
    if not isinstance(entry, Mapping):
        raise ValueError(f"price entry for {model!r} must be a mapping or tuple")
    input_rate = float(entry["input_usd_per_million"])
    output_rate = float(entry["output_usd_per_million"])
    normalized = dict(entry)
    normalized.setdefault("model", model)
    normalized["input_usd_per_million"] = input_rate
    normalized["output_usd_per_million"] = output_rate
    normalized.setdefault("cached_input_usd_per_million", input_rate)
    normalized.setdefault("cache_write_usd_per_million", input_rate)
    normalized.setdefault("long_context_input_threshold", 10**18)
    normalized.setdefault("long_context_input_multiplier", 1.0)
    normalized.setdefault("long_context_output_multiplier", 1.0)
    return normalized


def _resolve_price(
    model: str, price_table: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    if price_table is not None and model in price_table:
        return _normalize_price_entry(model, price_table[model])
    entry = PUBLIC_LIST_PRICES.get(model)
    return _normalize_price_entry(model, entry) if entry is not None else None


def _message_usage(path: Path) -> list[dict[str, int]]:
    sessions = path / "agent" / "pi" / "sessions"
    calls: list[dict[str, int]] = []
    if not sessions.is_dir():
        return calls
    for session in sorted(sessions.glob("*.jsonl")):
        for line in session.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            message = event.get("message") if event.get("type") == "message" else None
            usage = message.get("usage") if isinstance(message, dict) else None
            if (
                not isinstance(message, dict)
                or message.get("role") != "assistant"
                or not isinstance(usage, dict)
            ):
                continue
            calls.append(
                {
                    key: int(usage.get(key, 0) or 0)
                    for key in (
                        "input",
                        "output",
                        "cacheRead",
                        "cacheWrite",
                        "totalTokens",
                    )
                }
            )
    return calls


def _call_cost(call: dict[str, int], price: dict[str, Any]) -> float:
    prompt = call["input"] + call["cacheRead"] + call["cacheWrite"]
    threshold = int(price.get("long_context_input_threshold", 10**18))
    long_context = prompt > threshold
    input_multiplier = (
        float(price.get("long_context_input_multiplier", 1.0)) if long_context else 1.0
    )
    output_multiplier = (
        float(price.get("long_context_output_multiplier", 1.0)) if long_context else 1.0
    )
    input_rate = float(price["input_usd_per_million"])
    cached_rate = float(price.get("cached_input_usd_per_million", input_rate))
    cache_write_rate = float(price.get("cache_write_usd_per_million", input_rate))
    output_rate = float(price["output_usd_per_million"])
    return (
        call["input"] * input_rate * input_multiplier
        + call["cacheRead"] * cached_rate * input_multiplier
        + call["cacheWrite"] * cache_write_rate * input_multiplier
        + call["output"] * output_rate * output_multiplier
    ) / 1_000_000


def _validate_test_endpoint(evaluation: Evaluation, label: str) -> None:
    # Callers can label an endpoint with extra metadata outside the Evaluation schema.
    for attr, raw in (
        ("phase", evaluation.phase if hasattr(evaluation, "phase") else None),
        ("scope", evaluation.scope if hasattr(evaluation, "scope") else None),
        ("split", evaluation.split if hasattr(evaluation, "split") else None),
    ):
        if isinstance(raw, str) and raw.strip().lower() in _DISALLOWED_NON_TEST_PHASES:
            raise ValueError(
                f"held_out_test_usage only accepts standalone test endpoints, "
                f"got {label}.{attr}={raw!r}"
            )


def _endpoint(evaluation: Evaluation, price: dict[str, Any] | None) -> dict[str, Any]:
    task_count = len(evaluation.scores)
    total_tokens = evaluation.total_tokens
    input_tokens = evaluation.input_tokens
    output_tokens = evaluation.output_tokens
    result: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "input_tokens_per_task": input_tokens / task_count if task_count else None,
        "output_tokens_per_task": output_tokens / task_count if task_count else None,
        "tokens_per_task": total_tokens / task_count if task_count else None,
        "cost_usd": None,
        "cost_usd_per_task": None,
        "cost_status": "missing_public_price",
    }
    if price is None:
        return result

    # Cache components are subsets of ``input_tokens``, never additive.
    eval_cache_read = evaluation.cache_read_tokens
    eval_cache_write = evaluation.cache_write_tokens
    cost = 0.0
    detailed_input = 0
    detailed_output = 0
    detailed_cache_read = 0
    detailed_cache_write = 0
    detailed_total = 0
    long_context_calls = 0
    threshold = int(price.get("long_context_input_threshold", 10**18))
    for cell in evaluation.cells:
        artifact = cell.artifact_ref
        calls = _message_usage(Path(artifact)) if artifact else []
        for call in calls:
            cost += _call_cost(call, price)
            prompt = call["input"] + call["cacheRead"] + call["cacheWrite"]
            if prompt > threshold:
                long_context_calls += 1
            detailed_input += call["input"]
            detailed_output += call["output"]
            detailed_cache_read += call["cacheRead"]
            detailed_cache_write += call["cacheWrite"]
            detailed_total += call["totalTokens"]

    detailed_cache = detailed_cache_read + detailed_cache_write
    residual_input = max(0, input_tokens - detailed_input - detailed_cache)
    residual_output = max(0, output_tokens - detailed_output)
    residual_cache_read = min(
        residual_input, max(0, eval_cache_read - detailed_cache_read)
    )
    residual_cache_write = min(
        max(0, residual_input - residual_cache_read),
        max(0, eval_cache_write - detailed_cache_write),
    )
    residual_uncached = max(
        0, residual_input - residual_cache_read - residual_cache_write
    )
    input_rate = float(price["input_usd_per_million"])
    cached_rate = float(price.get("cached_input_usd_per_million", input_rate))
    cache_write_rate = float(price.get("cache_write_usd_per_million", input_rate))
    output_rate = float(price["output_usd_per_million"])
    cost += (
        residual_uncached * input_rate
        + residual_cache_read * cached_rate
        + residual_cache_write * cache_write_rate
        + residual_output * output_rate
    ) / 1_000_000
    result["cost_usd"] = cost
    result["cost_usd_per_task"] = cost / task_count if task_count else None
    result["cost_status"] = (
        "public_list_price_estimate"
        if detailed_total == total_tokens
        else "public_list_price_estimate_with_aggregate_fallback"
    )
    cache_read_total = detailed_cache_read + residual_cache_read
    cache_write_total = detailed_cache_write + residual_cache_write
    result["uncached_input_tokens"] = detailed_input + residual_uncached
    result["cached_input_tokens"] = cache_read_total + cache_write_total
    result["cache_read_input_tokens"] = cache_read_total
    result["cache_write_input_tokens"] = cache_write_total
    result["unclassified_input_tokens"] = residual_uncached
    result["long_context_calls"] = long_context_calls
    return result


def held_out_test_endpoint_usage(
    evaluation: Evaluation,
    *,
    model: str,
    price_table: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Report usage for one executed held-out TEST endpoint."""
    _validate_test_endpoint(evaluation, "loaded")
    return _endpoint(evaluation, _resolve_price(model, price_table))


def held_out_test_usage(
    baseline: Evaluation,
    final: Evaluation,
    *,
    model: str,
    rollouts_per_task: int = 1,
    price_table: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Report only the separately executed held-out TEST A0/A_last endpoints."""
    _validate_test_endpoint(baseline, "baseline")
    _validate_test_endpoint(final, "final")
    price = _resolve_price(model, price_table)
    a0 = _endpoint(baseline, price)
    a_last = _endpoint(final, price)

    def delta(field: str) -> float | None:
        left, right = a0.get(field), a_last.get(field)
        if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
            return None
        return float(right) - float(left)

    return {
        "schema_version": 1,
        "scope": "held_out_test_A0_and_A_last_only",
        "unit": "per_test_task_mean",
        "task_count": len(final.scores),
        "rollouts_per_task": int(rollouts_per_task),
        "a0": a0,
        "a_last": a_last,
        "delta": {
            "tokens_per_task": delta("tokens_per_task"),
            "cost_usd_per_task": delta("cost_usd_per_task"),
        },
        "pricing": dict(price) if price is not None else None,
    }
