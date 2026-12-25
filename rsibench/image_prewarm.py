"""Provider-neutral image prewarming for Docker and E2B sandboxes.

The controller delegates image caching/building and canary qualification to a
small backend adapter:

``prepare``
    Pull/import/build an immutable image or provider template and wait until it
    is usable.
``qualify``
    Create one disposable container/sandbox from that image, run a fixed canary
    command, and destroy it.

The resulting manifest is audit evidence. It never replaces the live formal
preflight performed immediately before an experiment.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable


SCHEMA_VERSION = 1
READY = "ready"
QUALIFIED = "qualified"
FAILED = "failed"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]*$")
_SECRET_WORDS = ("api_key", "apikey", "token", "secret", "password", "credential")


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _bounded_error(exc: BaseException) -> str:
    value = f"{type(exc).__name__}: {exc}"
    for key, secret in os.environ.items():
        if secret and any(word in key.lower() for word in _SECRET_WORDS):
            value = value.replace(secret, "[REDACTED]")
    return value[:2_000]


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _contains_secret_key(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            any(word in str(key).lower() for word in _SECRET_WORDS)
            or _contains_secret_key(child)
            for key, child in value.items()
        )
    if isinstance(value, list):
        return any(_contains_secret_key(child) for child in value)
    return False


@dataclass(frozen=True)
class ImageRequest:
    image_id: str
    source_image: str
    cpu_count: int = 2
    memory_mb: int = 4096
    disk_size_mb: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def identity(self) -> str:
        return _sha256_json(asdict(self))

    @property
    def alias(self) -> str:
        slug = re.sub(r"[^a-z0-9-]+", "-", self.image_id.lower()).strip("-")
        slug = slug[:70] or "image"
        return f"rsibench-{slug}-{self.identity[:16]}"

    def validate(self) -> None:
        if not self.image_id or not _SAFE_ID.fullmatch(self.image_id):
            raise ValueError(f"invalid image_id: {self.image_id!r}")
        if not self.source_image or not _SAFE_ID.fullmatch(self.source_image):
            raise ValueError(f"invalid source_image: {self.source_image!r}")
        if self.cpu_count < 1 or self.memory_mb < 128:
            raise ValueError("image resources require cpu_count>=1 and memory_mb>=128")
        if self.disk_size_mb is not None and self.disk_size_mb < 1:
            raise ValueError("disk_size_mb must be positive when present")
        if _contains_secret_key(self.metadata):
            raise ValueError("image metadata must not contain credentials or secrets")


@dataclass(frozen=True)
class PreparedImage:
    provider: str
    provider_ref: str
    status: str = READY
    details: dict[str, Any] = field(default_factory=dict)


class ImagePrewarmAdapter(ABC):
    """Small public extension point implemented by each sandbox provider."""

    name: str

    @abstractmethod
    def prepare(self, request: ImageRequest) -> PreparedImage:
        """Build/import one image and return only after it is ready."""

    @abstractmethod
    def qualify(self, prepared: PreparedImage, *, timeout: int) -> dict[str, Any]:
        """Create, execute a canary, and destroy one disposable sandbox."""


class DockerImageAdapter(ImagePrewarmAdapter):
    """Generic Docker CLI adapter supporting local and remote ``DOCKER_HOST``."""

    def __init__(
        self,
        *,
        provider_name: str = "docker",
        docker_host: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ):
        self.name = provider_name
        self.docker_host = docker_host
        self._runner = runner

    def _run(
        self, args: list[str], *, timeout: int
    ) -> subprocess.CompletedProcess[str]:
        if self._runner is None and shutil.which("docker") is None:
            raise RuntimeError("docker CLI is unavailable")
        runner = self._runner or subprocess.run
        env = os.environ.copy()
        if self.docker_host is not None:
            if self.docker_host:
                env["DOCKER_HOST"] = self.docker_host
            else:
                env.pop("DOCKER_HOST", None)
        return runner(
            ["docker", *args],
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout,
            env=env,
            check=False,
        )

    def prepare(self, request: ImageRequest) -> PreparedImage:
        inspected = self._run(
            ["image", "inspect", request.source_image], timeout=60
        )
        if inspected.returncode == 0:
            return PreparedImage(
                self.name,
                request.source_image,
                details={"reused": True},
            )
        pulled = self._run(["pull", request.source_image], timeout=1_800)
        if pulled.returncode != 0:
            detail = (pulled.stderr or pulled.stdout or "").strip()
            raise RuntimeError(
                f"docker pull failed for {request.source_image}: {detail[-1_000:]}"
            )
        return PreparedImage(
            self.name,
            request.source_image,
            details={"reused": False},
        )

    def qualify(self, prepared: PreparedImage, *, timeout: int) -> dict[str, Any]:
        started = time.monotonic()
        completed = self._run(
            [
                "run",
                "--rm",
                "--entrypoint",
                "sh",
                prepared.provider_ref,
                "-c",
                "printf RSIBENCH_IMAGE_READY",
            ],
            timeout=timeout,
        )
        stdout = str(getattr(completed, "stdout", ""))
        if completed.returncode != 0 or stdout != "RSIBENCH_IMAGE_READY":
            detail = str(getattr(completed, "stderr", "") or stdout).strip()
            raise RuntimeError(
                f"docker canary failed: exit_code={completed.returncode} "
                f"detail={detail[:200]!r}"
            )
        return {
            "ready": True,
            "create_and_canary_seconds": round(time.monotonic() - started, 3),
        }


class E2BTemplateAdapter(ImagePrewarmAdapter):
    """Generic E2B template prewarming adapter."""

    def __init__(self, *, provider_name: str = "e2b", sdk: Any | None = None):
        self.name = provider_name
        self._sdk = sdk

    def _module(self) -> Any:
        if self._sdk is not None:
            return self._sdk
        try:
            import e2b  # type: ignore[import-not-found]
        except Exception as exc:  # pragma: no cover - depends on optional runtime
            raise RuntimeError("the pinned e2b SDK is required") from exc
        return e2b

    @staticmethod
    def _build_keyword(build: Any) -> str:
        parameters = inspect.signature(build).parameters
        if "alias" in parameters:
            return "alias"
        if "name" in parameters:
            return "name"
        raise RuntimeError("unsupported E2B SDK: Template.build has no alias/name")

    def prepare(self, request: ImageRequest) -> PreparedImage:
        if not os.environ.get("E2B_API_KEY", "").strip():
            raise RuntimeError("E2B_API_KEY is required")
        sdk = self._module()
        template_cls = sdk.Template
        alias = request.alias
        alias_exists = getattr(template_cls, "alias_exists", None)
        if callable(alias_exists) and alias_exists(alias):
            return PreparedImage(self.name, alias, details={"reused": True})
        definition = template_cls().from_image(request.source_image)
        kwargs: dict[str, Any] = {
            self._build_keyword(template_cls.build): alias,
            "cpu_count": request.cpu_count,
            "memory_mb": request.memory_mb,
        }
        if request.disk_size_mb is not None:
            parameters = inspect.signature(template_cls.build).parameters
            if "disk_size_mb" in parameters:
                kwargs["disk_size_mb"] = request.disk_size_mb
        build = template_cls.build(definition, **kwargs)
        provider_ref = str(
            getattr(build, "template_id", "")
            or getattr(build, "templateID", "")
            or alias
        )
        return PreparedImage(
            self.name,
            provider_ref,
            details={
                "alias": alias,
                "build_id": str(getattr(build, "build_id", "") or ""),
                "reused": False,
            },
        )

    def qualify(self, prepared: PreparedImage, *, timeout: int) -> dict[str, Any]:
        sdk = self._module()
        sandbox = None
        started = time.monotonic()
        try:
            sandbox = sdk.Sandbox.create(template=prepared.provider_ref, timeout=timeout)
            result = sandbox.commands.run("printf RSIBENCH_IMAGE_READY", timeout=30)
            stdout = str(getattr(result, "stdout", ""))
            exit_code = int(getattr(result, "exit_code", 1))
            if exit_code != 0 or stdout != "RSIBENCH_IMAGE_READY":
                raise RuntimeError(
                    f"sandbox canary failed: exit_code={exit_code} stdout={stdout[:200]!r}"
                )
            return {
                "ready": True,
                "create_and_canary_seconds": round(time.monotonic() - started, 3),
            }
        finally:
            if sandbox is not None:
                sandbox.kill()


def load_manifest(path: Path) -> list[ImageRequest]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported image prewarm manifest schema")
    raw_images = payload.get("images")
    if not isinstance(raw_images, list) or not raw_images:
        raise ValueError("image prewarm manifest requires a non-empty images list")
    requests: list[ImageRequest] = []
    for raw in raw_images:
        if not isinstance(raw, dict):
            raise ValueError("each image prewarm entry must be an object")
        request = ImageRequest(
            image_id=str(raw.get("image_id") or ""),
            source_image=str(raw.get("source_image") or ""),
            cpu_count=int(raw.get("cpu_count", 2)),
            memory_mb=int(raw.get("memory_mb", 4096)),
            disk_size_mb=(
                int(raw["disk_size_mb"])
                if raw.get("disk_size_mb") is not None
                else None
            ),
            metadata=dict(raw.get("metadata") or {}),
        )
        request.validate()
        requests.append(request)
    if len({request.image_id for request in requests}) != len(requests):
        raise ValueError("image_id values must be unique")
    return requests


def _summary(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    values = list(rows)
    return {
        "total": len(values),
        "qualified": sum(row.get("status") == QUALIFIED for row in values),
        "ready_only": sum(row.get("status") == READY for row in values),
        "failed": sum(row.get("status") == FAILED for row in values),
        "planned": sum(row.get("status") == "planned" for row in values),
    }


def run_prewarm(
    *,
    adapter: ImagePrewarmAdapter,
    requests: list[ImageRequest],
    state_path: Path,
    readiness_path: Path,
    submit: bool,
    qualify: bool,
    retry_failed: bool,
    sandbox_timeout: int,
) -> dict[str, Any]:
    previous = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.is_file()
        else {}
    )
    prior_rows = {
        str(row.get("image_id")): row for row in previous.get("rows", [])
    }
    rows: list[dict[str, Any]] = []
    manifest_identity = _sha256_json([asdict(request) for request in requests])

    def persist() -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "provider": adapter.name,
            "manifest_sha256": manifest_identity,
            "updated_at_unix": time.time(),
            "summary": _summary(rows),
            "rows": sorted(rows, key=lambda row: row["image_id"]),
        }
        _atomic_json(state_path, payload)
        readiness = {
            **payload,
            "kind": "image_prewarm_readiness",
            "warning": "audit evidence only; live formal preflight is still required",
        }
        _atomic_json(readiness_path, readiness)

    for request in requests:
        prior = prior_rows.get(request.image_id)
        prior_matches = bool(
            prior
            and prior.get("request_sha256") == request.identity
            and prior.get("provider") == adapter.name
        )
        if prior_matches and prior.get("status") == QUALIFIED:
            rows.append(prior)
            continue
        if prior_matches and prior.get("status") == FAILED and not retry_failed:
            rows.append(prior)
            continue
        row: dict[str, Any] = {
            "image_id": request.image_id,
            "source_image": request.source_image,
            "request_sha256": request.identity,
            "provider": adapter.name,
            "alias": request.alias,
            "status": "planned",
            "provider_ref": None,
            "qualified": False,
            "error": None,
        }
        rows.append(row)
        persist()
        if not submit:
            continue
        started = time.monotonic()
        try:
            if prior_matches and prior.get("status") == READY:
                provider_ref = str(prior.get("provider_ref") or "").strip()
                if not provider_ref:
                    raise RuntimeError("ready state is missing provider_ref")
                prepared = PreparedImage(
                    adapter.name,
                    provider_ref,
                    details=dict(prior.get("provider_details") or {}),
                )
                prepare_seconds = float(prior.get("prepare_seconds") or 0)
            else:
                prepared = adapter.prepare(request)
                prepare_seconds = round(time.monotonic() - started, 3)
            row.update(
                {
                    "status": READY,
                    "provider_ref": prepared.provider_ref,
                    "prepare_seconds": prepare_seconds,
                    "provider_details": prepared.details,
                }
            )
            persist()
            if qualify:
                evidence = adapter.qualify(prepared, timeout=sandbox_timeout)
                row.update(
                    {
                        "status": QUALIFIED,
                        "qualified": True,
                        "qualification": evidence,
                    }
                )
        except Exception as exc:  # noqa: BLE001 - preserve resumable per-image state
            row.update({"status": FAILED, "error": _bounded_error(exc)})
        persist()
    persist()
    return json.loads(readiness_path.read_text(encoding="utf-8"))
