"""Secret-safe, deterministic capacity planning for formal campaigns."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit


DEFAULT_MODEL_EXPECTED_CONCURRENCY = 16
SERIAL_PREFLIGHT_POLICY = "serial_full_preflight"


class CampaignCapacityError(ValueError):
    """A formal campaign capacity contract is invalid or cannot be placed."""


def _positive_integer(value: object, *, location: str) -> int:
    if isinstance(value, bool):
        raise CampaignCapacityError(f"{location} must be a positive integer")
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise CampaignCapacityError(
            f"{location} must be a positive integer"
        ) from exc
    if parsed <= 0 or str(value).strip() != str(parsed):
        raise CampaignCapacityError(f"{location} must be a positive integer")
    return parsed


def _sha256_json(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalized_base_url(value: str) -> str:
    raw = value.strip()
    parsed = urlsplit(raw)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/")
    return urlunsplit((scheme, netloc, path, parsed.query, parsed.fragment))


def endpoint_fingerprint(
    *, protocol: str, base_url: str, model_id: str, api_key: str
) -> str:
    """Return a stable endpoint identity without retaining the API key."""
    payload = {
        "protocol": protocol.strip().lower(),
        "base_url": _normalized_base_url(base_url),
        "model_id": model_id.strip(),
        "api_key_sha256": hashlib.sha256(api_key.encode("utf-8")).hexdigest(),
    }
    return f"endpoint-{_sha256_json(payload)[:20]}"


def expected_model_concurrency(
    env_prefix: str,
    environ: Mapping[str, str],
    *,
    default: int = DEFAULT_MODEL_EXPECTED_CONCURRENCY,
) -> int:
    """Resolve ``<env-prefix>_EXPECTED_CONCURRENCY`` with a strict default."""
    default_value = _positive_integer(default, location="default model concurrency")
    variable = f"{env_prefix}_EXPECTED_CONCURRENCY"
    if variable not in environ:
        return default_value
    return _positive_integer(environ[variable], location=variable)


@dataclass(frozen=True)
class JobCapacityRequest:
    job_id: str
    model_name: str
    endpoint_fingerprint: str
    model_expected_concurrency: int
    sandbox_demand: int

    def to_dict(self) -> dict[str, object]:
        return {
            "job_id": self.job_id,
            "model": self.model_name,
            "endpoint_fingerprint": self.endpoint_fingerprint,
            "model_expected_concurrency": self.model_expected_concurrency,
            "sandbox_demand": self.sandbox_demand,
        }


@dataclass(frozen=True)
class CampaignCapacityPlan:
    policy: str
    requested_job_parallel: int
    effective_job_parallel: int
    total_e2b_capacity: int
    jobs: tuple[JobCapacityRequest, ...]
    waves: tuple[tuple[str, ...], ...]
    fingerprint: str

    def to_dict(self) -> dict[str, object]:
        return {
            "policy": self.policy,
            "requested_job_parallel": self.requested_job_parallel,
            "effective_job_parallel": self.effective_job_parallel,
            "total_e2b_capacity": self.total_e2b_capacity,
            "jobs": [job.to_dict() for job in self.jobs],
            "waves": [list(wave) for wave in self.waves],
            "fingerprint": self.fingerprint,
        }


def schedule_campaign_jobs(
    requests: Sequence[JobCapacityRequest],
    *,
    e2b_capacity: int,
    requested_job_parallel: int,
) -> CampaignCapacityPlan:
    """Plan formal jobs against a single backend capacity and endpoint limits.

    Suite task execution uses a separate cross-process slot lock. Each job is
    serialized into its own preflight wave so endpoint and sandbox probes do
    not contend before execution begins.
    """
    thread_limit = _positive_integer(
        requested_job_parallel, location="requested job parallelism"
    )
    total_capacity = _positive_integer(e2b_capacity, location="E2B capacity")
    jobs = tuple(requests)
    job_ids = [job.job_id for job in jobs]
    if any(not value for value in job_ids) or len(set(job_ids)) != len(job_ids):
        raise CampaignCapacityError("campaign job IDs must be non-empty and unique")

    endpoint_capacities: dict[str, int] = {}
    for job in jobs:
        demand = _positive_integer(
            job.sandbox_demand,
            location=f"sandbox demand for job {job.job_id!r}",
        )
        model_capacity = _positive_integer(
            job.model_expected_concurrency,
            location=f"model capacity for job {job.job_id!r}",
        )
        if demand > total_capacity:
            raise CampaignCapacityError(
                f"job {job.job_id!r} sandbox demand {demand} exceeds "
                f"E2B capacity {total_capacity}"
            )
        if demand > model_capacity:
            raise CampaignCapacityError(
                f"job {job.job_id!r} sandbox demand {demand} exceeds "
                f"model capacity {model_capacity}"
            )
        prior = endpoint_capacities.setdefault(
            job.endpoint_fingerprint, model_capacity
        )
        if prior != model_capacity:
            raise CampaignCapacityError(
                "one endpoint fingerprint has conflicting model capacities"
            )

    waves = tuple((job.job_id,) for job in jobs)
    payload = {
        "policy": SERIAL_PREFLIGHT_POLICY,
        "requested_job_parallel": thread_limit,
        "effective_job_parallel": 1 if jobs else 0,
        "total_e2b_capacity": total_capacity,
        "jobs": [job.to_dict() for job in jobs],
        "waves": [list(wave) for wave in waves],
    }
    return CampaignCapacityPlan(
        policy=SERIAL_PREFLIGHT_POLICY,
        requested_job_parallel=thread_limit,
        effective_job_parallel=1 if jobs else 0,
        total_e2b_capacity=total_capacity,
        jobs=jobs,
        waves=waves,
        fingerprint=f"campaign-capacity-{_sha256_json(payload)}",
    )
