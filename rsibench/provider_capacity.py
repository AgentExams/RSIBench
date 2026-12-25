"""Harness-aware provider capacity qualification and grid-slot evidence."""

from __future__ import annotations

import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from .campaign_capacity import endpoint_fingerprint
from .catalog import ModelConfig
from .preflight.model_preflight import PreflightResult, preflight_models


CAPACITY_SCHEMA_VERSION = 1
SUPPORTED_HARNESSES = frozenset({"pi", "claude-code", "codex"})
PROVIDER_POOL_HARNESS = "provider"


class ProviderCapacityError(ValueError):
    """Capacity evidence is absent, stale, or bound to another route."""


@dataclass(frozen=True)
class CapacityStage:
    concurrency: int
    attempts: int
    successful: int
    elapsed_seconds: float
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.successful == self.attempts and not self.errors


@dataclass(frozen=True)
class ProviderCapacityEvidence:
    schema_version: int
    endpoint_fingerprint: str
    model: str
    harness: str
    qualified_capacity: int
    requested_maximum: int
    repetitions: int
    generated_at: str
    generated_at_epoch: float
    stages: tuple[CapacityStage, ...]

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["stages"] = [
            {**asdict(stage), "ok": stage.ok} for stage in self.stages
        ]
        return value

    def for_provider_pool(self) -> "ProviderCapacityEvidence":
        """Project a harness probe into endpoint-wide pool evidence.

        The endpoint pool keeps the highest clean capacity observed by any
        harness.  A separate harness pool still enforces a lower CLI/runtime
        limit for Pi, Claude Code, or Codex.  This prevents differently sized
        harness launches from independently overselling the same API.
        """
        return replace(self, harness=PROVIDER_POOL_HARNESS)


def capacity_stages(maximum: int) -> tuple[int, ...]:
    if isinstance(maximum, bool) or maximum < 1:
        raise ProviderCapacityError("capacity maximum must be positive")
    values = [1]
    while values[-1] < maximum:
        values.append(min(maximum, values[-1] * 2))
    return tuple(values)


def model_endpoint_fingerprint(model: ModelConfig) -> str:
    endpoint = model.resolve_endpoint()
    return endpoint_fingerprint(
        protocol=endpoint.protocol,
        base_url=endpoint.base_url,
        model_id=endpoint.model_id,
        api_key=endpoint.api_key,
    )


def default_probe(model: ModelConfig, harness: str) -> PreflightResult:
    results = preflight_models(
        [model],
        claude_code_models=(model.name,) if harness == "claude-code" else (),
    )
    return results[model.name]


def qualify_provider_capacity(
    model: ModelConfig,
    *,
    harness: str,
    maximum: int,
    repetitions: int = 2,
    probe: Callable[[ModelConfig, str], PreflightResult] = default_probe,
) -> ProviderCapacityEvidence:
    """Find the largest fully clean staged concurrency for one harness.

    Every stage is exercised ``repetitions`` times.  The first stage with any
    failed request ends qualification; formal launches use the preceding clean
    stage.  This deliberately favors sustained capacity over burst success.
    """
    if harness not in SUPPORTED_HARNESSES:
        raise ProviderCapacityError(f"unsupported harness: {harness!r}")
    if isinstance(repetitions, bool) or repetitions < 1:
        raise ProviderCapacityError("capacity repetitions must be positive")

    stages: list[CapacityStage] = []
    qualified = 0
    for concurrency in capacity_stages(maximum):
        started = time.monotonic()
        attempt_count = concurrency * repetitions
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = tuple(
                pool.map(
                    lambda _slot: probe(model, harness),
                    range(attempt_count),
                )
            )
        errors = tuple(
            sorted(
                {
                    f"{result.category or 'request_error'}: {result.error}"
                    for result in results
                    if not result.ok
                }
            )
        )
        stage = CapacityStage(
            concurrency=concurrency,
            attempts=attempt_count,
            successful=sum(result.ok for result in results),
            elapsed_seconds=round(time.monotonic() - started, 6),
            errors=errors,
        )
        stages.append(stage)
        if not stage.ok:
            break
        qualified = concurrency

    if qualified < 1:
        detail = "; ".join(stages[-1].errors) if stages else "no stages ran"
        raise ProviderCapacityError(
            f"provider failed at concurrency 1 for {model.name}/{harness}: {detail}"
        )
    now = datetime.now(timezone.utc)
    return ProviderCapacityEvidence(
        schema_version=CAPACITY_SCHEMA_VERSION,
        endpoint_fingerprint=model_endpoint_fingerprint(model),
        model=model.name,
        harness=harness,
        qualified_capacity=qualified,
        requested_maximum=maximum,
        repetitions=repetitions,
        generated_at=now.isoformat(timespec="seconds"),
        generated_at_epoch=now.timestamp(),
        stages=tuple(stages),
    )


def write_capacity_evidence(
    path: Path, evidence: ProviderCapacityEvidence
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(evidence.to_dict(), indent=2) + "\n"
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_capacity_evidence(
    path: Path,
    *,
    model: ModelConfig,
    harness: str,
    max_age_seconds: float,
    now: float | None = None,
) -> ProviderCapacityEvidence:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProviderCapacityError(f"invalid capacity evidence: {path}") from exc
    if not isinstance(raw, dict) or raw.get("schema_version") != CAPACITY_SCHEMA_VERSION:
        raise ProviderCapacityError(f"unsupported capacity evidence: {path}")
    expected = model_endpoint_fingerprint(model)
    if raw.get("endpoint_fingerprint") != expected:
        raise ProviderCapacityError("capacity evidence endpoint fingerprint drift")
    if raw.get("model") != model.name or raw.get("harness") != harness:
        raise ProviderCapacityError("capacity evidence model/harness mismatch")
    generated = raw.get("generated_at_epoch")
    if not isinstance(generated, (int, float)):
        raise ProviderCapacityError("capacity evidence has no valid timestamp")
    current = time.time() if now is None else now
    if max_age_seconds <= 0 or current - float(generated) > max_age_seconds:
        raise ProviderCapacityError("capacity evidence is stale")
    stages = tuple(
        CapacityStage(
            concurrency=int(item["concurrency"]),
            attempts=int(item["attempts"]),
            successful=int(item["successful"]),
            elapsed_seconds=float(item["elapsed_seconds"]),
            errors=tuple(str(value) for value in item.get("errors", [])),
        )
        for item in raw.get("stages", [])
    )
    evidence = ProviderCapacityEvidence(
        schema_version=CAPACITY_SCHEMA_VERSION,
        endpoint_fingerprint=expected,
        model=model.name,
        harness=harness,
        qualified_capacity=int(raw["qualified_capacity"]),
        requested_maximum=int(raw["requested_maximum"]),
        repetitions=int(raw["repetitions"]),
        generated_at=str(raw["generated_at"]),
        generated_at_epoch=float(generated),
        stages=stages,
    )
    if evidence.qualified_capacity < 1 or not any(
        stage.ok and stage.concurrency == evidence.qualified_capacity
        for stage in stages
    ):
        raise ProviderCapacityError("capacity evidence has no clean qualified stage")
    return evidence


def grid_environment(
    evidence: ProviderCapacityEvidence,
    *,
    provider_capacity: int | None = None,
    slot_root: Path | None = None,
) -> dict[str, str]:
    """Return secret-free process variables for cross-cell slot sharing."""
    root = (
        slot_root
        if slot_root is not None
        else Path(tempfile.gettempdir()) / "rsibench-provider-grid"
    )
    endpoint = evidence.endpoint_fingerprint
    harness = evidence.harness
    harness_capacity = str(evidence.qualified_capacity)
    shared_capacity = str(provider_capacity or evidence.qualified_capacity)
    return {
        "RSIBENCH_PROVIDER_SLOT_DIR": str(root / endpoint / "provider"),
        "RSIBENCH_PROVIDER_MAX_ACTIVE": shared_capacity,
        "RSIBENCH_HARNESS_SLOT_DIR": str(
            root / endpoint / "harness" / harness
        ),
        "RSIBENCH_HARNESS_MAX_ACTIVE": harness_capacity,
        "RSIBENCH_CAPACITY_EVIDENCE_FINGERPRINT": endpoint,
    }


def stage_summary(stages: Iterable[CapacityStage]) -> list[dict[str, object]]:
    return [
        {
            "concurrency": stage.concurrency,
            "attempts": stage.attempts,
            "successful": stage.successful,
            "ok": stage.ok,
            "elapsed_seconds": stage.elapsed_seconds,
        }
        for stage in stages
    ]
