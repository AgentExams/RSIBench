"""Canonical JSON submission extraction shared across host and sandbox."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any


def extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Return every top-level JSON object found in ``text``, in order.

    Handles bare JSON, fenced ````json`` / ````` blocks, analysis preambles,
    trailing prose, unfenced trailing JSON, and multi-object outputs via
    ``json.JSONDecoder().raw_decode``.
    """
    if not isinstance(text, str):
        return []
    stripped = text.strip()
    if not stripped:
        return []
    try:
        whole = json.loads(stripped)
    except (TypeError, ValueError):
        pass
    else:
        return [dict(whole)] if isinstance(whole, Mapping) else []

    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    idx = 0
    length = len(stripped)
    while idx < length:
        pos = stripped.find("{", idx)
        if pos < 0:
            break
        try:
            obj, end = decoder.raw_decode(stripped, pos)
        except ValueError:
            idx = pos + 1
            continue
        if isinstance(obj, Mapping):
            found.append(dict(obj))
        idx = max(end, pos + 1)
    return found


def extract_final_submission_json(
    text: str, *, required_keys: Iterable[str] = ()
) -> dict[str, Any]:
    """Return the final top-level JSON object in ``text`` matching ``required_keys``."""
    req = frozenset(str(key) for key in required_keys)
    candidates = extract_json_objects(text)
    if not candidates:
        raise ValueError("no JSON object found in submission text")
    for obj in reversed(candidates):
        if req <= set(obj):
            return obj
    raise ValueError(
        "no JSON object found with required keys: " + ", ".join(sorted(req))
    )


def parse_jsonl_events(raw: str) -> list[dict[str, Any]]:
    """Parse JSONL event output into a list of event dicts, ignoring bad lines."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    events: list[dict[str, Any]] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            value = json.loads(stripped)
        except (TypeError, ValueError):
            continue
        if isinstance(value, Mapping):
            events.append(dict(value))
    if not events:
        try:
            whole = json.loads(raw.strip())
        except (TypeError, ValueError):
            return []
        if isinstance(whole, Mapping):
            return [dict(whole)]
        if isinstance(whole, list):
            return [dict(item) for item in whole if isinstance(item, Mapping)]
    return events


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    if any(
        isinstance(part, Mapping)
        and part.get("type") in {"toolCall", "tool_call", "tool_use"}
        for part in content
    ):
        return ""
    return "".join(
        str(part.get("text") or "")
        for part in content
        if isinstance(part, Mapping) and part.get("type") in {"text", "output_text"}
    ).strip()


def _assistant_text_from_event(event: Mapping[str, Any]) -> str:
    kind = event.get("type")
    if kind in {"message_end", "assistant"} or (
        "message" in event and isinstance(event.get("message"), Mapping)
    ):
        message = event.get("message")
        if isinstance(message, Mapping) and message.get("role") == "assistant":
            return _extract_content_text(message.get("content"))
    if kind == "result" and isinstance(event.get("result"), str) and not event.get("is_error"):
        return event["result"].strip()
    if kind == "item.completed" and isinstance(event.get("item"), Mapping):
        item = event["item"]
        if item.get("type") in {"agent_message", "assistant_message", "message"}:
            if isinstance(item.get("text"), str):
                return item["text"].strip()
            return _extract_content_text(item.get("content"))
    if event.get("role") == "assistant":
        return _extract_content_text(event.get("content"))
    return ""


def extract_submission_from_events(
    events: list[dict[str, Any]], *, required_keys: Iterable[str] = ()
) -> dict[str, Any]:
    """Extract the final submission JSON object from parsed assistant events."""
    req = frozenset(str(key) for key in required_keys)
    texts: list[str] = []
    for event in events:
        if not isinstance(event, Mapping):
            continue
        text = _assistant_text_from_event(event)
        if text:
            texts.append(text)
    if not texts:
        raise ValueError("event stream contains no assistant text")
    saw_object = False
    for text in reversed(texts):
        objects = extract_json_objects(text)
        if objects:
            saw_object = True
        for obj in reversed(objects):
            if req <= set(obj):
                return obj
    if not saw_object:
        raise ValueError("no JSON object found in assistant events")
    raise ValueError(
        "no JSON object found in assistant events with required keys: "
        + ", ".join(sorted(req))
    )
