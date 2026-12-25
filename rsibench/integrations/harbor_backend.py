"""Shared native-Harbor trial plumbing (Harbor 0.4.0+, in-process).

RSIBench delegates the *entire* task container lifecycle to native Harbor: the
Docker or E2B environment, resource/timeout enforcement, verifier, reward, ATIF,
and token accounting are all Harbor's. This module is the thin seam that:

  1. imports Harbor lazily and asserts a supported version (fail-closed);
  2. runs one ``Trial`` synchronously (the RSI evaluator is synchronous and may
     run tasks in worker threads, so we submit the async Harbor API to one
     process-wide event loop);
  3. normalizes Harbor's ``TrialResult`` into RSIBench's ``ProviderResult``,
     keeping the design's hard split between an *infrastructure error* (Harbor
     raised, verifier failed, or the configured reward key is missing) and a
     *genuine* verifier reward of ``0.0`` (a valid benchmark result, never an
     error).

Only Docker (local and ``DOCKER_HOST`` remote Docker) and official E2B
environments are supported.
"""

from __future__ import annotations

import asyncio
try:
    import fcntl
except ImportError:  # pragma: no cover - Windows controller import safety
    fcntl = None  # type: ignore[assignment]
import hashlib
import json
import math
import os
import re
import threading
import tomllib
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config import RunConfig
from ..failure_policy import (
    FailureDisposition,
    classify_failure,
    provider_refusal_failure_kind,
)
from ..pi_source.evidence import (
    find_official_pi_session,
    parse_pi_mechanism_evidence,
    parse_pi_terminal_error,
    validate_official_pi_session,
)
from ..providers.base import TaskRecord
from ..task_result import ProviderResult, TrialArtifacts
from ..tasks import Task

#: Minimum Harbor version RSIBench's trial contract was verified against.
DEFAULT_HARBOR_MIN_VERSION = "0.4.0"

SUPPORTED_HARBOR_ENVIRONMENTS = frozenset({"docker", "e2b"})
_E2B_TEMPLATE_NOT_READY = "tag 'default' does not exist for template"
_CLAUDE_ERROR_CAP = 1_024
_E2B_RENEW_MAX_ATTEMPTS = 3
_E2B_RENEW_RETRY_DELAY_SECONDS = 30.0
_E2B_PROVIDER_EVENTS_FILE = "rsibench-e2b-provider-events.jsonl"
_E2B_PROVIDER_EVENTS_LOCK = threading.Lock()
_CLAUDE_SESSION_RETRY_FILE = "rsibench-session-retries.jsonl"
_CONTROLLER_CLEANUP_BUFFER_SECONDS = 900.0
_E2B_BASE_CONTINUOUS_SECONDS = 3_600.0
_E2B_BOUNDARY_TOLERANCE_SECONDS = 15.0
_VERIFIER_FAILURE_LIMIT = 8
_VERIFIER_TRACE_LIMIT = 1_500
_VERIFIER_STDOUT_LIMIT = 6_000
_HARBOR_LOOP_INIT_LOCK = threading.Lock()
_HARBOR_LOOP: asyncio.AbstractEventLoop | None = None
_HARBOR_LOOP_THREAD: threading.Thread | None = None
_HARBOR_LOOP_PID: int | None = None


def _bounded_text(value: Any, limit: int) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def _read_ctrf_verifier(
    trial_dir: Path | None,
    *,
    include_details: bool,
) -> tuple[int, int, dict[str, Any]]:
    """Read Harbor's CTRF counts and bounded held-in verifier diagnostics.

    ``include_details`` is enabled only for captured training rollouts. Validation
    and test runs expose aggregate counts to the evaluator but never materialize
    their verifier messages in the meta-agent workspace.
    """
    if trial_dir is None:
        return 0, 0, {}
    ctrf_path = Path(trial_dir) / "verifier" / "ctrf.json"
    if not ctrf_path.is_file():
        return 0, 0, {}
    try:
        payload = json.loads(ctrf_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0, 0, {}

    results = payload.get("results") if isinstance(payload, dict) else None
    results = results if isinstance(results, dict) else {}
    summary = results.get("summary")
    summary = summary if isinstance(summary, dict) else {}
    try:
        passed = int(summary.get("passed", 0) or 0)
        total = int(summary.get("tests", 0) or 0)
    except (TypeError, ValueError):
        passed, total = 0, 0

    if not include_details:
        return passed, total, {}

    evidence: dict[str, Any] = {
        "summary": {
            key: summary.get(key)
            for key in ("tests", "passed", "failed", "skipped", "pending", "other")
        }
    }
    failures: list[dict[str, Any]] = []
    tests = results.get("tests")
    if isinstance(tests, list):
        for test in tests:
            if not isinstance(test, dict) or test.get("status") == "passed":
                continue
            failures.append(
                {
                    "name": test.get("name"),
                    "status": test.get("status"),
                    "message": _bounded_text(test.get("message"), 500),
                    "trace": _bounded_text(test.get("trace"), _VERIFIER_TRACE_LIMIT),
                }
            )
            if len(failures) >= _VERIFIER_FAILURE_LIMIT:
                break
    evidence["failures"] = failures

    stdout_path = Path(trial_dir) / "verifier" / "test-stdout.txt"
    if stdout_path.is_file():
        try:
            evidence["stdout"] = _bounded_text(
                stdout_path.read_text(encoding="utf-8", errors="replace"),
                _VERIFIER_STDOUT_LIMIT,
            )
        except OSError:
            pass
    return passed, total, evidence


def _e2b_template_not_ready(exc: BaseException) -> bool:
    """Recognize E2B's eventual-consistency response during first publish."""
    return _E2B_TEMPLATE_NOT_READY in str(exc).lower()


def _e2b_create_retryable(exc: BaseException) -> bool:
    """Retry only explicit E2B lifecycle/transport transients."""
    for value in (
        getattr(exc, "status_code", None),
        getattr(exc, "status", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    ):
        try:
            status = int(value) if value is not None else None
        except (TypeError, ValueError):
            continue
        if status in {400, 401, 403, 404}:
            return False
        if status in {408, 409, 425, 429} or (
            status is not None and 500 <= status <= 599
        ):
            return True
    if classify_failure(f"{type(exc).__name__}: {exc}") is FailureDisposition.INFRA_FATAL:
        return False
    if type(exc).__name__.lower() in {
        "ratelimitexception",
        "timeoutexception",
        "connecterror",
        "remoteprotocolerror",
    }:
        return True
    return (
        classify_failure(f"{type(exc).__name__}: {exc}")
        is FailureDisposition.INFRA_RETRYABLE
    )


def _e2b_definition_digest(environment: Any) -> str:
    """Hash the actual image/Dockerfile input Harbor omitted from its alias."""
    image = str(getattr(environment.task_env_config, "docker_image", "") or "")
    if image:
        material = ("image\0" + image).encode()
    else:
        path = Path(environment._environment_definition_path)
        material = b"dockerfile\0" + path.read_bytes()
    return hashlib.sha256(material).hexdigest()[:12]


def _bounded_e2b_template_name(base: str, definition_digest: str) -> str:
    """Add definition identity while respecting E2B's 128-char name limit."""
    suffix = f"__name{hashlib.sha256(base.encode()).hexdigest()[:10]}__def{definition_digest}"
    if len(base) + len(f"__def{definition_digest}") <= 128:
        return f"{base}__def{definition_digest}"
    return f"{base[:128 - len(suffix)]}{suffix}"


def _e2b_buildable_dockerfile(source: str) -> str:
    """Remove comment instructions rejected by E2B's Dockerfile builder.

    Harbor forwards comments as ``COMMENT`` instructions, while E2B's template
    API rejects that otherwise valid no-op instruction.  Removing standalone
    comments preserves image semantics and keeps benchmark canaries in the
    checked-in source/task package.
    """
    lines: list[str] = []
    continuation = False
    heredocs: list[tuple[str, bool]] = []
    for line in source.splitlines():
        if heredocs:
            lines.append(line)
            delimiter, strip_tabs = heredocs[0]
            candidate = line.lstrip("\t") if strip_tabs else line
            if candidate == delimiter:
                heredocs.pop(0)
            continue

        stripped = line.lstrip()
        if not continuation and stripped.startswith("#"):
            continue

        lines.append(line)
        for match in re.finditer(
            r"<<(?P<tabs>-?)(?:\\?['\"])?(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?:['\"])?",
            line,
        ):
            heredocs.append((match.group("name"), match.group("tabs") == "-"))
        continuation = not heredocs and line.rstrip().endswith("\\")

    result = "\n".join(lines)
    return result + ("\n" if source.endswith("\n") else "")


def configured_environment_name(cfg: RunConfig) -> str:
    """Return the fail-closed Harbor environment selected by run config."""
    name = str(cfg.harbor_environment_type or "").strip().lower()
    if name not in SUPPORTED_HARBOR_ENVIRONMENTS:
        choices = ", ".join(sorted(SUPPORTED_HARBOR_ENVIRONMENTS))
        raise HarborUnavailable(
            f"unsupported Harbor environment {name!r}; expected one of {choices}"
        )
    return name


def resolve_environment_type(hb: "HarborModules", cfg: RunConfig) -> Any:
    """Resolve Docker/E2B without leaking provider credentials into TrialConfig.

    Harbor's E2B implementation reads ``E2B_API_KEY`` from the controller
    process.  Keeping the key out of ``EnvironmentConfig.env`` prevents it from
    being serialized into trial artifacts or copied into the agent sandbox.
    """
    name = configured_environment_name(cfg)
    if name == "e2b":
        if not os.environ.get("E2B_API_KEY", "").strip():
            raise HarborUnavailable(
                "Harbor E2B requires E2B_API_KEY in the controller environment"
            )
        value = getattr(hb.EnvironmentType, "E2B", None)
        if value is None:
            raise HarborUnavailable(
                "installed Harbor does not expose EnvironmentType.E2B; "
                "install Harbor with its e2b extra at the pinned revision"
            )
        if hb.version:
            configure_e2b_runtime(cfg)
        return value
    return hb.EnvironmentType.DOCKER


def environment_config_fields(hb: "HarborModules", cfg: RunConfig) -> dict[str, Any]:
    """Return Harbor EnvironmentConfig provider fields without credentials."""
    return {"type": resolve_environment_type(hb, cfg)}


def uses_e2b(cfg: RunConfig) -> bool:
    return configured_environment_name(cfg) == "e2b"


def uses_unmounted_sandbox(cfg: RunConfig) -> bool:
    return configured_environment_name(cfg) == "e2b"


def _record_e2b_provider_retry(
    environment: Any,
    *,
    source: str,
    exc: BaseException,
) -> None:
    """Persist one failed E2B operation that will be retried internally."""
    trial_paths = getattr(environment, "trial_paths", None)
    trial_dir = getattr(trial_paths, "trial_dir", None)
    if trial_dir is None:
        return
    event = {
        "kind": "agent_api_retry",
        "source": source,
        "count": 1,
        "detail": f"{type(exc).__name__}: {exc}"[:_CLAUDE_ERROR_CAP],
    }
    path = Path(trial_dir) / _E2B_PROVIDER_EVENTS_FILE
    with _E2B_PROVIDER_EVENTS_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")


def _read_e2b_provider_retry_events(trial_dir: Path | None) -> list[dict[str, Any]]:
    if trial_dir is None:
        return []
    path = Path(trial_dir) / _E2B_PROVIDER_EVENTS_FILE
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(event, dict)
            and event.get("kind") == "agent_api_retry"
            and str(event.get("source", "")).startswith("harbor-e2b-")
        ):
            events.append(event)
    return events


def _read_codex_provider_retry_events(
    trial_dir: Path | None, *, completed: bool,
) -> list[dict[str, Any]]:
    """Extract recovered Codex transport retries from its JSONL stream."""
    if trial_dir is None or not completed:
        return []
    path = Path(trial_dir) / "agent" / "codex.txt"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    if not any(row.get("type") == "turn.completed" for row in rows):
        return []
    markers = (
        "retry", "reconnect", "connection", "stream disconnected",
        "rate limit", "429", "500", "502", "503", "504",
    )
    details = [
        str(row.get("message") or "unknown provider error")
        for row in rows
        if row.get("type") == "error"
        and any(
            marker in str(row.get("message") or "").lower()
            for marker in markers
        )
    ]
    if not details:
        return []
    return [{
        "kind": "agent_api_retry",
        "source": "codex.txt",
        "count": len(details),
        "detail": "Codex provider API retry: " + "; ".join(details),
    }]


def _read_claude_session_retry_events(
    trial_dir: Path | None, *, completed: bool,
) -> list[dict[str, Any]]:
    """Read Claude retries that recovered the same explicit CLI session."""

    if trial_dir is None or not completed:
        return []
    path = Path(trial_dir) / "agent" / _CLAUDE_SESSION_RETRY_FILE
    if not path.is_file():
        return []
    details: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict) or row.get("category") != "infra_retryable":
            continue
        details.append(
            "Claude Code session transport retry "
            f"attempt={row.get('attempt', 'unknown')} "
            f"max_retries={row.get('max_retries', 'unknown')} "
            f"error_type={row.get('error_type') or 'unknown'} "
            f"error={row.get('error') or 'unknown'}"
        )
    if not details:
        return []
    return [
        {
            "kind": "agent_api_retry",
            "source": _CLAUDE_SESSION_RETRY_FILE,
            "count": len(details),
            "detail": "; ".join(details),
            "attempt_details": details,
            "recovered_same_session": True,
        }
    ]


class E2BLeaseRenewalError(RuntimeError):
    """The controller could not renew a live E2B sandbox lease."""


async def _renew_e2b_lease(
    environment: Any,
    *,
    sleep: Any = asyncio.sleep,
    max_attempts: int = _E2B_RENEW_MAX_ATTEMPTS,
) -> None:
    """Keep a sandbox alive and fail observably after bounded renewal retries."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    while True:
        await sleep(float(environment._rsibench_lease_interval))
        sandbox = environment._sandbox
        if sandbox is None:
            return
        for attempt in range(1, max_attempts + 1):
            try:
                await sandbox.set_timeout(int(environment._rsibench_lease_timeout))
                if attempt > 1:
                    environment.logger.info(
                        "E2B lease renewal recovered on "
                        f"attempt {attempt}/{max_attempts}"
                    )
                break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                environment.logger.error(
                    "E2B lease renewal failed on "
                    f"attempt {attempt}/{max_attempts}: {type(exc).__name__}: {exc}"
                )
                if attempt == max_attempts:
                    raise E2BLeaseRenewalError(
                        "E2B lease renewal failed after "
                        f"{max_attempts} attempts: {type(exc).__name__}: {exc}"
                    ) from exc
                _record_e2b_provider_retry(
                    environment, source="harbor-e2b-lease", exc=exc
                )
                await sleep(_E2B_RENEW_RETRY_DELAY_SECONDS)


def _renew_e2b_lease_thread(
    environment: Any,
    stop_event: threading.Event,
    *,
    connect: Any | None = None,
    max_attempts: int = _E2B_RENEW_MAX_ATTEMPTS,
) -> None:
    """Renew a lease independently from the agent's HTTP/2 event loop."""
    if max_attempts < 1:
        environment._rsibench_lease_error = ValueError(
            "max_attempts must be positive"
        )
        return
    if connect is None:
        from e2b import Sandbox

        connect = Sandbox.connect
    interval = float(environment._rsibench_lease_interval)
    timeout = int(environment._rsibench_lease_timeout)
    while not stop_event.wait(interval):
        sandbox = environment._sandbox
        if sandbox is None:
            return
        sandbox_id = str(getattr(sandbox, "sandbox_id", "") or "").strip()
        if not sandbox_id:
            environment._rsibench_lease_error = E2BLeaseRenewalError(
                "E2B lease renewal cannot determine sandbox_id"
            )
            return
        for attempt in range(1, max_attempts + 1):
            try:
                connect(sandbox_id).set_timeout(timeout)
                if attempt > 1:
                    environment.logger.info(
                        "E2B lease renewal recovered on "
                        f"attempt {attempt}/{max_attempts}"
                    )
                break
            except Exception as exc:
                environment.logger.error(
                    "E2B lease renewal failed on "
                    f"attempt {attempt}/{max_attempts}: {type(exc).__name__}: {exc}"
                )
                if attempt == max_attempts:
                    environment._rsibench_lease_error = E2BLeaseRenewalError(
                        "E2B lease renewal failed after "
                        f"{max_attempts} attempts: {type(exc).__name__}: {exc}"
                    )
                    return
                _record_e2b_provider_retry(
                    environment, source="harbor-e2b-lease", exc=exc
                )
                if stop_event.wait(_E2B_RENEW_RETRY_DELAY_SECONDS):
                    return


async def _create_e2b_sandbox(
    environment: Any,
    harbor_e2b: Any,
    *,
    sleep: Any = asyncio.sleep,
) -> None:
    """Create one E2B sandbox and expose any recovered internal retry."""
    metadata = {
        "environment_name": environment.environment_name,
        "session_id": environment.session_id,
    }
    loop = asyncio.get_running_loop()
    template_deadline = loop.time() + int(
        environment._rsibench_template_wait_timeout
    )
    transient_attempt = 0
    while True:
        try:
            environment._sandbox = await harbor_e2b.AsyncSandbox.create(
                template=environment._template_name,
                metadata=metadata,
                envs=environment._startup_env(),
                timeout=int(environment._rsibench_lease_timeout),
                allow_internet_access=(
                    environment.network_policy.network_mode
                    != harbor_e2b.NetworkMode.NO_NETWORK
                ),
                network=environment._sandbox_create_network_options(),
            )
            environment._rsibench_lease_error = None
            environment._rsibench_lease_stop = threading.Event()
            environment._rsibench_lease_thread = threading.Thread(
                target=_renew_e2b_lease_thread,
                args=(environment, environment._rsibench_lease_stop),
                name=f"rsibench-e2b-lease-{environment._sandbox.sandbox_id}",
                daemon=True,
            )
            environment._rsibench_lease_thread.start()
            return
        except Exception as exc:
            # Harbor workers can all observe the template alias before E2B has
            # published its default tag. Record every failed create call that
            # the readiness barrier retries.
            if _e2b_template_not_ready(exc) and loop.time() < template_deadline:
                _record_e2b_provider_retry(
                    environment, source="harbor-e2b-create", exc=exc
                )
                await sleep(5)
                continue
            if transient_attempt == 0 and _e2b_create_retryable(exc):
                transient_attempt += 1
                _record_e2b_provider_retry(
                    environment, source="harbor-e2b-create", exc=exc
                )
                await sleep(1)
                continue
            raise


def configure_e2b_runtime(cfg: RunConfig) -> None:
    """Cap and periodically renew Harbor E2B leases.

    Harbor 0.20.0 hard-codes an 86,400 second create timeout. The qualified
    account rejects any single lease above 3,600 seconds. A shorter create
    lease is renewed while the trial runs; ``Sandbox.list().end_at`` is not a
    reliable indication of the renewed expiry.
    """
    timeout = int(cfg.e2b_sandbox_timeout)
    interval = int(cfg.e2b_lease_renew_interval)
    if timeout <= 0 or not 0 < interval < timeout:
        raise HarborUnavailable(
            "invalid E2B lease settings: require 0 < renew interval < timeout"
        )
    try:
        from harbor.environments import e2b as harbor_e2b
    except Exception as exc:
        raise HarborUnavailable(f"Harbor E2B runtime is unavailable: {exc}") from exc

    cls = harbor_e2b.E2BEnvironment
    cls._rsibench_lease_timeout = timeout
    cls._rsibench_lease_interval = interval
    # Some Terminal-Bench task images compile GCC/libstdc++ and legitimately
    # take longer than the ordinary CLI setup budget.  Peers waiting for the
    # one process that publishes a cold template must share the sandbox lease
    # bound, otherwise healthy repeats fail after 15 minutes while the builder
    # is still working.
    cls._rsibench_template_wait_timeout = min(
        timeout,
        max(30, int(cfg.cli_setup_timeout), timeout - 60),
    )
    if getattr(cls, "_rsibench_lease_patch", False):
        return

    original_init = cls.__init__
    original_create_template = cls._create_template
    original_stop = cls.stop

    def init_with_definition_identity(environment: Any, *args: Any, **kwargs: Any) -> None:
        original_init(environment, *args, **kwargs)
        environment._template_name = _bounded_e2b_template_name(
            environment._template_name,
            _e2b_definition_digest(environment),
        )

    async def create_sandbox(environment: Any) -> None:
        await _create_e2b_sandbox(environment, harbor_e2b)

    async def create_template(environment: Any) -> None:
        if getattr(environment.task_env_config, "docker_image", None):
            await original_create_template(environment)
            return

        original_path = Path(environment._environment_definition_path)
        source = original_path.read_text(encoding="utf-8")
        buildable = _e2b_buildable_dockerfile(source)
        if buildable == source:
            await original_create_template(environment)
            return

        original_bytes = original_path.read_bytes()
        original_path.write_text(buildable, encoding="utf-8")
        try:
            await original_create_template(environment)
        finally:
            original_path.write_bytes(original_bytes)

    async def start(environment: Any, force_build: bool) -> None:
        # E2B publishes an alias before its default tag is usable. Serialize
        # check-then-build across controller processes on POSIX hosts.
        lock_digest = hashlib.sha256(environment._template_name.encode()).hexdigest()
        lock_path = Path("/tmp") / f"rsibench-e2b-template-{lock_digest}.lock"
        lock_handle = None
        if fcntl is not None:
            lock_handle = lock_path.open("a+", encoding="utf-8")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + int(environment._rsibench_template_wait_timeout)
        try:
            if lock_handle is not None and fcntl is not None:
                while True:
                    try:
                        fcntl.flock(
                            lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB
                        )
                        break
                    except BlockingIOError:
                        if loop.time() >= deadline:
                            raise TimeoutError(
                                f"timed out waiting to publish E2B template "
                                f"{environment._template_name}"
                            )
                        await asyncio.sleep(1)

            if force_build or not await environment._does_template_exist():
                environment.logger.debug(
                    f"Creating template {environment._template_name}"
                )
                await environment._create_template()
        finally:
            if lock_handle is not None:
                try:
                    if fcntl is not None:
                        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
                finally:
                    lock_handle.close()

        await environment._create_sandbox()
        if not environment._sandbox:
            raise RuntimeError(
                "Sandbox not found but was just created. This should never happen."
            )
        await environment.ensure_dirs(environment._mount_targets(writable_only=True))
        await environment._upload_environment_dir_after_start()

    async def stop(environment: Any, delete: bool) -> None:
        lease_stop = getattr(environment, "_rsibench_lease_stop", None)
        lease_thread = getattr(environment, "_rsibench_lease_thread", None)
        if lease_stop is not None:
            lease_stop.set()
        if lease_thread is not None:
            await asyncio.to_thread(lease_thread.join, 10)
            if lease_thread.is_alive() and getattr(
                environment, "_rsibench_lease_error", None
            ) is None:
                environment._rsibench_lease_error = E2BLeaseRenewalError(
                    "E2B lease renewal thread did not stop"
                )
        lease_error = getattr(environment, "_rsibench_lease_error", None)
        environment._rsibench_lease_stop = None
        environment._rsibench_lease_thread = None
        await original_stop(environment, delete)
        if lease_error is not None:
            raise lease_error

    cls.__init__ = init_with_definition_identity
    cls.start = start
    cls._create_template = create_template
    cls._create_sandbox = create_sandbox
    cls.stop = stop
    cls._rsibench_lease_patch = True


def apply_offline_claude_env(env: dict[str, str], cfg: RunConfig) -> dict[str, str]:
    """Inject offline-Claude-Code envs only when ``cfg.claude_offline_dir`` is set.

    Mutates and returns ``env`` for convenience.
    """
    offline_dir = str(cfg.claude_offline_dir or "").strip()
    if offline_dir:
        env.setdefault("CLAUDE_CODE_OFFLINE_DIR", offline_dir)
    if cfg.claude_require_offline:
        env.setdefault("CLAUDE_CODE_REQUIRE_OFFLINE", "1")
        env.setdefault("HARBOR_REQUIRE_OFFLINE_AGENT", "1")
        env.setdefault("DISABLE_AUTOUPDATER", "1")
    return env


def offline_claude_mounts(cfg: RunConfig) -> list[dict[str, Any]]:
    """Bind-mounts to expose an explicitly configured offline Claude directory.

    Returns ``[]`` unless ``cfg.claude_offline_dir`` is explicitly set and
    non-empty.
    """
    offline_dir = str(cfg.claude_offline_dir or "").strip()
    if not offline_dir:
        return []
    return [
        {
            "type": "bind",
            "source": offline_dir,
            "target": offline_dir,
            "read_only": True,
        }
    ]


class HarborUnavailable(RuntimeError):
    """Harbor is not importable, or is below the supported version.

    Raised at the backend boundary so the caller can fail closed (a benchmark
    run without native Harbor is an infrastructure failure, not a zero score).
    """


@dataclass
class HarborModules:
    """The Harbor symbols the backend needs, resolved once per process."""

    Trial: Any
    TrialConfig: Any
    TaskConfig: Any
    AgentConfig: Any
    EnvironmentConfig: Any
    VerifierConfig: Any
    EnvironmentType: Any
    version: str


def _parse_version(v: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in v.split(".")[:3]:
        num = ""
        for ch in chunk:
            if ch.isdigit():
                num += ch
            else:
                break
        parts.append(int(num) if num else 0)
    return tuple(parts)


def require_harbor(min_version: str = DEFAULT_HARBOR_MIN_VERSION) -> HarborModules:
    """Import Harbor and assert ``>= min_version``; raise ``HarborUnavailable``.

    Kept as a function (not import-time) so the rest of RSIBench imports cleanly
    without Harbor installed, and unit tests can monkeypatch it.
    """
    try:
        import harbor
        from harbor.models.environment_type import EnvironmentType
        from harbor.models.trial.config import (
            AgentConfig,
            EnvironmentConfig,
            TaskConfig,
            TrialConfig,
            VerifierConfig,
        )
        from harbor.trial.trial import Trial
    except Exception as exc:  # pragma: no cover - depends on host
        raise HarborUnavailable(
            f"native Harbor is not importable ({type(exc).__name__}: {exc}); "
            "task-agent trials require Harbor installed on the physical host"
        ) from exc

    ver = getattr(harbor, "__version__", "") or "0"
    if _parse_version(ver) < _parse_version(min_version):
        raise HarborUnavailable(
            f"Harbor {ver} is below the supported minimum {min_version}"
        )

    if os.environ.get("DOCKER_HOST", "").strip().lower().startswith("tcp://"):
        from .harbor_remote_docker import configure_harbor_remote_docker

        configure_harbor_remote_docker()

    return HarborModules(
        Trial=Trial,
        TrialConfig=TrialConfig,
        TaskConfig=TaskConfig,
        AgentConfig=AgentConfig,
        EnvironmentConfig=EnvironmentConfig,
        VerifierConfig=VerifierConfig,
        EnvironmentType=EnvironmentType,
        version=ver,
    )


class HarborControllerTimeoutError(TimeoutError):
    """The controller outlived all declared Harbor phase budgets."""


def _positive_timeout(value: Any, fallback: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    return parsed if parsed > 0 else fallback


def _declared_task_timeout(
    config: Any, section: str, key: str, fallback: float
) -> float:
    task_path = getattr(getattr(config, "task", None), "path", None)
    if task_path is None:
        return fallback
    path = Path(task_path)
    task_toml = path / "task.toml" if path.is_dir() else path
    try:
        with task_toml.open("rb") as handle:
            raw = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return fallback
    return _positive_timeout((raw.get(section) or {}).get(key), fallback)


def _controller_watchdog_timeout(config: Any) -> float:
    """Return a deadline strictly outside agent and verifier time budgets.

    Harbor owns declared AgentTimeout/TaskTimeout outcomes. This watchdog only
    catches controller/environment deadlocks after setup, agent, verifier, and
    cleanup have collectively exceeded their configured budgets.
    """
    agent = getattr(config, "agent", None)
    verifier = getattr(config, "verifier", None)
    setup_seconds = _positive_timeout(
        getattr(agent, "override_setup_timeout_sec", None), 900.0
    )
    build_seconds = _declared_task_timeout(
        config, "environment", "build_timeout_sec", 900.0
    )
    agent_seconds = _positive_timeout(
        getattr(agent, "override_timeout_sec", None),
        _declared_task_timeout(config, "agent", "timeout_sec", 86_400.0),
    )
    declared_verifier = _declared_task_timeout(
        config, "verifier", "timeout_sec", 3_600.0
    )
    verifier_seconds = max(
        _positive_timeout(
            getattr(verifier, "override_timeout_sec", None), declared_verifier
        ),
        _positive_timeout(
            getattr(verifier, "max_timeout_sec", None), declared_verifier
        ),
    )
    cleanup_buffer = _CONTROLLER_CLEANUP_BUFFER_SECONDS
    return (
        build_seconds
        + setup_seconds
        + agent_seconds
        + verifier_seconds
        + cleanup_buffer
    )


def _shared_harbor_loop() -> asyncio.AbstractEventLoop:
    """Return the process-wide loop used by every concurrent Harbor trial."""
    global _HARBOR_LOOP, _HARBOR_LOOP_THREAD, _HARBOR_LOOP_PID

    process_id = os.getpid()
    with _HARBOR_LOOP_INIT_LOCK:
        if (
            _HARBOR_LOOP_PID == process_id
            and _HARBOR_LOOP is not None
            and _HARBOR_LOOP.is_running()
            and _HARBOR_LOOP_THREAD is not None
            and _HARBOR_LOOP_THREAD.is_alive()
        ):
            return _HARBOR_LOOP

        ready = threading.Event()
        loop = asyncio.new_event_loop()

        def _serve() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(
            target=_serve,
            name="rsibench-harbor-event-loop",
            daemon=True,
        )
        thread.start()
        ready.wait()
        _HARBOR_LOOP = loop
        _HARBOR_LOOP_THREAD = thread
        _HARBOR_LOOP_PID = process_id
        return loop


def run_trial_sync(
    hb: HarborModules,
    config: Any,
    *,
    controller_timeout_sec: float | None = None,
) -> Any:
    """Run one Harbor ``Trial`` to completion, synchronously."""

    trial_ref: dict[str, Any] = {}

    async def _arun() -> Any:
        trial = await hb.Trial.create(config)
        trial_ref["result_path"] = Path(trial.paths.result_path)
        return await trial.run()

    async def _arun_bounded() -> Any:
        timeout = (
            float(controller_timeout_sec)
            if controller_timeout_sec is not None
            else float(
                os.environ.get(
                    "RSIBENCH_HARBOR_CONTROLLER_TIMEOUT_SECONDS",
                    _controller_watchdog_timeout(config),
                )
            )
        )
        if timeout <= 0:
            raise ValueError("Harbor controller timeout must be positive")
        task = asyncio.create_task(_arun())

        def _completed_result() -> Any | None:
            result_path = trial_ref.get("result_path")
            if result_path is None:
                return None
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
                if not payload.get("finished_at") or (
                    payload.get("verifier_result") is None
                    and payload.get("exception_info") is None
                ):
                    return None
                from harbor.models.trial.result import TrialResult

                return TrialResult.model_validate(payload)
            except (OSError, ValueError, TypeError, ImportError):
                return None

        async def _watch_result() -> Any:
            while True:
                completed = _completed_result()
                if completed is not None:
                    return completed
                await asyncio.sleep(1)

        result_watch = asyncio.create_task(_watch_result())
        done, _ = await asyncio.wait(
            {task, result_watch}, timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if result_watch in done:
            task.cancel()
            task.add_done_callback(_consume_background_task_result)
            return result_watch.result()
        result_watch.cancel()
        result_watch.add_done_callback(_consume_background_task_result)
        if task in done:
            return task.result()
        task.cancel()
        task.add_done_callback(_consume_background_task_result)
        completed = _completed_result()
        if completed is not None:
            return completed
        raise HarborControllerTimeoutError(
            f"Harbor controller exceeded {timeout:g}s total wall-clock budget"
        )

    future = asyncio.run_coroutine_threadsafe(
        _arun_bounded(), _shared_harbor_loop()
    )
    return future.result()


def _consume_background_task_result(task: asyncio.Task[Any]) -> None:
    """Retrieve a cancelled background trial's terminal exception, if any."""

    with suppress(asyncio.CancelledError, Exception):
        task.result()


def _result_timestamp(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def _e2b_continuous_runtime_error(
    result: Any, trial_dir: Path | None = None
) -> tuple[str, float] | None:
    """Identify a deterministic E2B lease boundary before generic CLI errors."""
    exc = getattr(result, "exception_info", None)
    if exc is None or getattr(result, "verifier_result", None) is not None:
        return None
    exception_head = (
        f"{getattr(exc, 'exception_type', '')}: "
        f"{getattr(exc, 'exception_message', '')}"
    )
    if classify_failure(exception_head) is FailureDisposition.AGENT:
        return None
    evidence_parts = [
        exception_head,
        str(getattr(exc, "exception_traceback", "") or ""),
    ]
    if trial_dir is not None:
        trial_log = Path(trial_dir) / "trial.log"
        if trial_log.is_file():
            try:
                with trial_log.open("rb") as handle:
                    handle.seek(0, os.SEEK_END)
                    size = handle.tell()
                    handle.seek(max(0, size - 256 * 1024))
                    evidence_parts.append(handle.read().decode(errors="replace"))
            except OSError:
                pass
    evidence = "\n".join(evidence_parts).lower()
    if "harbor/environments/e2b.py" not in evidence:
        return None
    if not any(
        marker in evidence
        for marker in ("remoteprotocolerror", "streamreset", "remote_reset")
    ):
        return None

    started = _result_timestamp(getattr(result, "started_at", None))
    finished = _result_timestamp(getattr(result, "finished_at", None))
    if started is None or finished is None:
        return None
    elapsed = (finished - started).total_seconds()
    if abs(elapsed - _E2B_BASE_CONTINUOUS_SECONDS) > _E2B_BOUNDARY_TOLERANCE_SECONDS:
        return None
    detail = (
        "E2BContinuousRuntimeLimitError: sandbox ended after "
        f"{elapsed:.1f}s at the 3600s continuous-runtime boundary before "
        "the verifier completed; use an E2B plan/key whose continuous runtime "
        "covers agent plus verifier"
    )
    return detail, elapsed


def normalize_result(
    task: Task | TaskRecord,
    result: Any,
    *,
    reward_key: str,
    trial_dir: Path | None = None,
    capture: bool = False,
    require_pi_session: bool = False,
    require_model_patch: bool = False,
    verification_disabled: bool = False,
) -> "ProviderResult":
    """Map a Harbor ``TrialResult`` to a ``ProviderResult``.

    Failure policy (fail closed):
      * agent-owned exception               -> genuine scored failure;
      * infrastructure/unknown exception    -> infrastructure error;
      * missing reward / ``RewardFileNotFoundError`` / verifier error
                                            -> infrastructure error (NEVER 0.0);
      * ``reward_key`` missing from rewards -> infrastructure error;
      * otherwise the scalar ``rewards[reward_key]`` is authoritative. A value
        of ``0.0`` is a valid benchmark result and is NOT an error.
    """
    task_id = task.task_id

    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    cache_write_tokens = 0
    cost_usd: float | None = None
    agent_result = getattr(result, "agent_result", None)
    if agent_result is not None:
        input_tokens = int(getattr(agent_result, "n_input_tokens", 0) or 0)
        output_tokens = int(getattr(agent_result, "n_output_tokens", 0) or 0)
        cache_read_tokens = int(getattr(agent_result, "n_cache_tokens", 0) or 0)
        cache_write_tokens = int(
            getattr(agent_result, "n_cache_write_tokens", 0) or 0
        )
        cost_usd = getattr(agent_result, "cost_usd", None)
    cache_read_tokens = min(cache_read_tokens, input_tokens)
    cache_write_tokens = min(
        cache_write_tokens, max(0, input_tokens - cache_read_tokens)
    )
    tokens = input_tokens + output_tokens
    usage = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_write_tokens": cache_write_tokens,
        "actual_usd": float(cost_usd) if cost_usd is not None else None,
        "actual_usd_status": (
            "client_estimated" if cost_usd is not None else "missing_price"
        ),
        "actual_usd_source": (
            "harbor_agent_runtime_estimate" if cost_usd is not None else None
        ),
    }

    events: list[dict[str, Any]] = [
        {
            "kind": "harbor_trial",
            "trial_name": getattr(result, "trial_name", None),
            "cost_usd": cost_usd,
            "tokens": tokens,
        }
    ]
    events.extend(_read_e2b_provider_retry_events(trial_dir))
    events.extend(
        _read_codex_provider_retry_events(
            trial_dir,
            completed=getattr(result, "exception_info", None) is None,
        )
    )
    artifacts = _trial_artifacts(result, trial_dir)
    mechanism_evidence = (
        parse_pi_mechanism_evidence(trial_dir) if trial_dir is not None else {}
    )
    verifier_passed, verifier_total, verifier_evidence = _read_ctrf_verifier(
        trial_dir,
        include_details=capture,
    )
    if verifier_evidence:
        mechanism_evidence = {
            **mechanism_evidence,
            "training_verifier": verifier_evidence,
        }
    if mechanism_evidence:
        events.append({"kind": "pi_mechanism", **mechanism_evidence})

    if require_model_patch:
        verifier_text = json.dumps(verifier_evidence, ensure_ascii=False).lower()
        patch_error = None
        if "no model.patch submitted" in verifier_text:
            patch_error = (
                "SWE model.patch artifact is missing; verifier graded the pristine "
                "base tree instead of the agent workspace"
            )
        elif "submitted model.patch failed to apply" in verifier_text:
            patch_error = "SWE model.patch artifact could not be applied by the verifier"
        if patch_error is not None:
            events.append({
                "kind": "infrastructure_error",
                "category": FailureDisposition.INFRA_RETRYABLE.value,
                "detail": patch_error,
                "source": "harbor-model-patch-contract",
            })
            return ProviderResult(
                task_id=task_id,
                reward=0.0,
                passed=0,
                total=0,
                error=patch_error,
                tokens=tokens,
                **usage,
                events=events,
                artifacts=artifacts,
                mechanism_evidence=mechanism_evidence,
            )

    e2b_boundary_error = _e2b_continuous_runtime_error(result, trial_dir)
    if e2b_boundary_error is not None:
        detail, elapsed = e2b_boundary_error
        events.append(
            {
                "kind": "infrastructure_error",
                "category": FailureDisposition.INFRA_FATAL.value,
                "detail": detail,
                "source": "harbor-e2b-boundary",
                "elapsed_seconds": elapsed,
            }
        )
        return ProviderResult(
            task_id=task_id,
            reward=0.0,
            passed=0,
            total=0,
            error=detail,
            tokens=tokens,
            **usage,
            events=events,
            artifacts=artifacts,
            mechanism_evidence=mechanism_evidence,
        )

    agent_error: str | None = None
    claude_terminal_error, claude_retry_details = _parse_claude_terminal_error(
        trial_dir
    )
    events.extend(
        _read_claude_session_retry_events(
            trial_dir,
            completed=(
                claude_terminal_error is None
                and getattr(result, "exception_info", None) is None
            ),
        )
    )
    if claude_retry_details:
        events.append(
            {
                "kind": "agent_api_retry",
                "source": "claude-code.txt",
                "count": len(claude_retry_details),
                "detail": "; ".join(claude_retry_details),
                "attempt_details": claude_retry_details,
            }
        )
    if claude_terminal_error is not None:
        disposition = classify_failure(claude_terminal_error)
        if disposition is FailureDisposition.AGENT:
            agent_error = claude_terminal_error
            events.append(
                {
                    "kind": "agent_failure",
                    "category": disposition.value,
                    "detail": claude_terminal_error,
                    "source": "claude-code.txt",
                }
            )
        else:
            events.append(
                {
                    "kind": "infrastructure_error",
                    "category": disposition.value,
                    "detail": claude_terminal_error,
                    "source": "claude-code.txt",
                }
            )
            return ProviderResult(
                task_id=task_id,
                reward=0.0,
                passed=0,
                total=0,
                error=claude_terminal_error,
                tokens=tokens,
                **usage,
                events=events,
                artifacts=artifacts,
                mechanism_evidence=mechanism_evidence,
            )

    exc = getattr(result, "exception_info", None)
    if exc is not None:
        detail = f"{getattr(exc, 'exception_type', 'Error')}: {getattr(exc, 'exception_message', '')}"
        exception_traceback = str(
            getattr(exc, "exception_traceback", "") or ""
        )
        setup_failure = any(
            marker in exception_traceback
            for marker in (
                "._setup_agent(",
                "._setup_agent\n",
                " in _setup_agent",
            )
        )
        if setup_failure:
            setup_detail = f"AgentSetupInfrastructureError: {detail}".strip()
            events.append({
                "kind": "infrastructure_error",
                "category": FailureDisposition.INFRA_RETRYABLE.value,
                "detail": setup_detail,
                "source": "harbor-agent-setup",
            })
            return ProviderResult(
                task_id=task_id, reward=0.0, passed=0, total=0,
                error=setup_detail,
                tokens=tokens, events=events,
                **usage,
                artifacts=artifacts,
                mechanism_evidence=mechanism_evidence,
            )
        if (
            getattr(exc, "exception_type", "") == "AgentTimeoutError"
            and _claude_timed_out_before_first_response(
                trial_dir,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        ):
            stalled_detail = (
                "APIResponseStalledError: Claude Code timed out before its "
                "first model response; only initialization/provider-retry "
                "events were observed"
            )
            events.append({
                "kind": "infrastructure_error",
                "category": FailureDisposition.INFRA_RETRYABLE.value,
                "detail": stalled_detail,
                "source": "claude-code-stream",
            })
            return ProviderResult(
                task_id=task_id,
                reward=0.0,
                passed=0,
                total=0,
                error=stalled_detail,
                tokens=tokens,
                events=events,
                **usage,
                artifacts=artifacts,
                mechanism_evidence=mechanism_evidence,
            )
        disposition = classify_failure(detail)
        if disposition is FailureDisposition.AGENT:
            agent_error = f"harbor agent failure: {detail}".strip()
            events.append({
                "kind": "agent_failure",
                "category": disposition.value,
                "detail": agent_error,
            })
        else:
            infra_error = f"harbor trial exception: {detail}".strip()
            infra_category = (
                FailureDisposition.INFRA_FATAL.value
                if disposition is FailureDisposition.INFRA_FATAL
                else FailureDisposition.INFRA_RETRYABLE.value
                if disposition is FailureDisposition.UNKNOWN
                else disposition.value
            )
            events.append({
                "kind": "infrastructure_error",
                "category": infra_category,
                "detail": infra_error,
                "source": "harbor-trial-exception",
            })
            return ProviderResult(
                task_id=task_id, reward=0.0, passed=0, total=0,
                error=infra_error,
                tokens=tokens, events=events,
                **usage,
                artifacts=artifacts,
                mechanism_evidence=mechanism_evidence,
            )

    pi_terminal_error = None
    if require_pi_session:
        pi_terminal_error = (
            validate_official_pi_session(trial_dir)
            if trial_dir is not None
            else "official Pi session is missing"
        )
    elif trial_dir is not None:
        pi_terminal_error = parse_pi_terminal_error(trial_dir)
    if pi_terminal_error is not None:
        pi_agent_failure_kind = (
            provider_refusal_failure_kind(pi_terminal_error)
            or "context_or_agent_runtime"
        )
        missing_terminal_session = pi_terminal_error in {
            "official Pi session is missing",
            "official Pi session has no assistant terminal message",
        }
        if agent_error is not None and missing_terminal_session:
            events.append({
                "kind": "agent_failure",
                "category": FailureDisposition.AGENT.value,
                "detail": agent_error,
                "session_diagnostic": pi_terminal_error,
            })
        elif (disposition := classify_failure(pi_terminal_error)) is FailureDisposition.AGENT:
            agent_error = pi_terminal_error
            events.append({
                "kind": "agent_failure",
                "category": disposition.value,
                "failure_kind": pi_agent_failure_kind,
                "detail": pi_terminal_error,
            })
        else:
            events.append({
                "kind": "infrastructure_error",
                "category": disposition.value,
                "detail": pi_terminal_error,
            })
            return ProviderResult(
                task_id=task_id, reward=0.0, passed=0, total=0,
                error=pi_terminal_error,
                tokens=tokens, events=events,
                **usage,
                artifacts=artifacts,
                mechanism_evidence=mechanism_evidence,
            )

    if verification_disabled:
        events.append({
            "kind": "harbor_result",
            "reward": None,
            "verification_disabled": True,
        })
        stdout_excerpt = ""
        diff = ""
        if capture and trial_dir is not None:
            stdout_excerpt, diff = _read_capture(Path(trial_dir))
        return ProviderResult(
            task_id=task_id,
            reward=0.0,
            passed=0,
            total=0,
            error=None,
            agent_error=agent_error,
            tokens=tokens,
            events=events,
            **usage,
            stdout_excerpt=stdout_excerpt,
            diff=diff,
            artifacts=artifacts,
            mechanism_evidence=mechanism_evidence,
        )

    vr = getattr(result, "verifier_result", None)
    rewards = getattr(vr, "rewards", None) if vr is not None else None
    provider_refusal_kind = provider_refusal_failure_kind(agent_error)
    if provider_refusal_kind is not None:
        original_reward = (
            float(rewards[reward_key])
            if rewards and reward_key in rewards
            else None
        )
        rewards = {reward_key: 0.0}
        verifier_passed = 0
        events.append({
            "kind": "score_override",
            "failure_kind": provider_refusal_kind,
            "original_verifier_reward": original_reward,
            "reward": 0.0,
            "retryable": False,
        })
    if not rewards:
        if agent_error is not None and vr is None:
            rewards = {reward_key: 0.0}
            events.append({
                "kind": "harbor_result",
                "reward_key": reward_key,
                "reward": 0.0,
                "synthetic": True,
                "reason": "agent_failure_without_verifier_reward",
            })
        else:
            have = sorted(rewards.keys()) if rewards else []
            verifier_error = (
                f"harbor verifier produced no '{reward_key}' reward "
                f"(keys={have}); treated as infrastructure error"
            )
            events.append({
                "kind": "infrastructure_error",
                "category": FailureDisposition.INFRA_RETRYABLE.value,
                "detail": verifier_error,
                "source": "harbor-verifier",
            })
            return ProviderResult(
                task_id=task_id, reward=0.0, passed=0, total=0,
                error=verifier_error,
                tokens=tokens, events=events,
                **usage,
                artifacts=artifacts,
                mechanism_evidence=mechanism_evidence,
            )
    elif reward_key not in rewards:
        have = sorted(rewards.keys())
        mismatch_error = (
            f"harbor verifier reward key mismatch: configured "
            f"'{reward_key}', keys={have}"
        )
        events.append({
            "kind": "infrastructure_error",
            "category": FailureDisposition.INFRA_FATAL.value,
            "detail": mismatch_error,
            "source": "harbor-verifier",
        })
        return ProviderResult(
            task_id=task_id, reward=0.0, passed=0, total=0,
            error=mismatch_error,
            tokens=tokens, events=events,
            **usage,
            artifacts=artifacts,
            mechanism_evidence=mechanism_evidence,
        )

    try:
        reward = float(rewards[reward_key])
    except (TypeError, ValueError):
        reward = math.nan
    if math.isnan(reward) or math.isinf(reward):
        invalid_reward_error = (
            f"harbor verifier produced non-numeric '{reward_key}' reward "
            f"{rewards[reward_key]!r}; treated as infrastructure error"
        )
        events.append({
            "kind": "infrastructure_error",
            "category": FailureDisposition.INFRA_RETRYABLE.value,
            "detail": invalid_reward_error,
            "source": "harbor-verifier",
        })
        return ProviderResult(
            task_id=task_id, reward=0.0, passed=0, total=0,
            error=invalid_reward_error,
            tokens=tokens, events=events,
            **usage,
            artifacts=artifacts,
            mechanism_evidence=mechanism_evidence,
        )

    if not any(event.get("kind") == "harbor_result" for event in events):
        events.append(
            {"kind": "harbor_result", "reward_key": reward_key, "reward": reward}
        )

    stdout_excerpt = ""
    diff = ""
    if capture and trial_dir is not None:
        stdout_excerpt, diff = _read_capture(Path(trial_dir))

    if agent_error:
        agent_failure_kind = (
            provider_refusal_failure_kind(agent_error) or "context_or_agent_runtime"
        )
        mechanism_evidence = {
            **mechanism_evidence,
            "agent_failure": {
                "category": agent_failure_kind,
                "detail": agent_error,
            },
        }

    return ProviderResult(
        task_id=task_id, reward=reward, passed=verifier_passed,
        total=verifier_total, error=None,
        agent_error=agent_error,
        tokens=tokens, events=events,
        **usage,
        stdout_excerpt=stdout_excerpt, diff=diff,
        artifacts=artifacts,
        mechanism_evidence=mechanism_evidence,
    )


def _parse_claude_terminal_error(
    trial_dir: Path | None,
) -> tuple[str | None, list[str]]:
    """Read Claude Code's final JSON result before Harbor truncates stdout."""
    if trial_dir is None:
        return None, []
    log = Path(trial_dir) / "agent" / "claude-code.txt"
    if not log.is_file():
        return None, []

    terminal_event: dict[str, Any] | None = None
    retry_details: list[str] = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "system" and event.get("subtype") == "api_retry":
            retry_details.append(
                "Claude Code API retry "
                f"attempt={event.get('attempt', 'unknown')} "
                f"max_retries={event.get('max_retries', 'unknown')} "
                f"delay_ms={event.get('retry_delay_ms', 'unknown')} "
                f"error_status={event.get('error_status') or 'unknown'} "
                f"error={event.get('error') or 'unknown'}"
            )
        if event.get("type") == "result":
            terminal_event = event

    if terminal_event is None or terminal_event.get("is_error") is not True:
        return None, retry_details
    detail = terminal_event.get("result") or terminal_event.get("error")
    if not detail:
        return None, retry_details
    return _summarize_claude_terminal_error(str(detail)), retry_details


def _claude_timed_out_before_first_response(
    trial_dir: Path | None,
    *,
    input_tokens: int,
    output_tokens: int,
) -> bool:
    """Detect a provider stall that Harbor reported as an agent timeout."""
    if trial_dir is None or input_tokens or output_tokens:
        return False
    agent_dir = Path(trial_dir) / "agent"
    logs = sorted(agent_dir.glob("claude-code.attempt-*.txt"))
    canonical = agent_dir / "claude-code.txt"
    if canonical.is_file():
        logs.append(canonical)
    if not logs:
        return False

    saw_init = False
    for log in logs:
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                event = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(event, dict):
                continue
            event_type = event.get("type")
            subtype = event.get("subtype")
            if event_type == "system" and subtype == "init":
                saw_init = True
                continue
            if event_type == "system" and subtype == "api_retry":
                continue
            return False
    return saw_init


_CLAUDE_EVIDENCE_WINDOW = 320
_CLAUDE_EVIDENCE_STRIDE = 160


def _claude_error_evidence(collapsed: str, disposition: FailureDisposition) -> str | None:
    """Return the narrowest body window that still classifies as ``disposition``."""
    for start in range(0, max(len(collapsed) - 1, 1), _CLAUDE_EVIDENCE_STRIDE):
        window = collapsed[start : start + _CLAUDE_EVIDENCE_WINDOW]
        if not window:
            break
        if classify_failure(window) is disposition:
            return window
    return None


def _summarize_claude_terminal_error(detail: str) -> str:
    """Keep ownership/status evidence without copying an HTML error page."""
    collapsed = " ".join(detail.split())
    disposition = classify_failure(collapsed)
    if disposition is FailureDisposition.AGENT:
        return collapsed[:_CLAUDE_ERROR_CAP]

    status = re.search(
        r"(?:api\s+error|http(?:\s+error)?|status(?:\s+code)?)\s*[:=]?\s*([1-5][0-9]{2})\b",
        collapsed,
        re.IGNORECASE,
    )
    if status is None:
        return collapsed[:_CLAUDE_ERROR_CAP]

    parts = [f"API Error: {status.group(1)}"]
    provider_error = re.search(
        r"\b(?:litellm\.)?([A-Za-z][A-Za-z0-9_]*(?:Error|Exception))\b",
        collapsed,
    )
    if provider_error:
        parts.append(f"provider={provider_error.group(0)}")
    upstream = re.search(
        r"utm_campaign=([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)"
        r"(?=[&\"'<>\\\s]|$)",
        collapsed,
        re.IGNORECASE,
    )
    if upstream:
        parts.append(f"upstream={upstream.group(1)}")
    summary = "; ".join(parts)

    if classify_failure(summary) is disposition:
        return summary
    evidence = _claude_error_evidence(collapsed, disposition)
    if evidence is None:
        return collapsed[:_CLAUDE_ERROR_CAP]
    return f"{summary}; evidence={evidence}"[:_CLAUDE_ERROR_CAP]


_STDOUT_CAP = 32_768


def _trial_artifacts(result: Any, trial_dir: Path | None) -> "TrialArtifacts | None":
    if trial_dir is None:
        return None
    root = Path(trial_dir)
    raw = [str(p) for p in sorted(root.rglob("*")) if p.is_file()]
    trajectory = None
    pi_session = find_official_pi_session(root)
    if pi_session is not None:
        trajectory = str(pi_session)
    for name in ("trajectory.json", "trajectory.jsonl", "pi_trajectory.jsonl"):
        if trajectory is not None:
            break
        candidate = root / "agent" / name
        if candidate.is_file():
            trajectory = str(candidate)
            break
    return TrialArtifacts(
        trial_id=str(getattr(result, "trial_name", root.name)),
        trial_dir=str(root), trajectory_path=trajectory, raw_paths=raw,
    )


def _read_capture(trial_dir: Path) -> tuple[str, str]:
    """Best-effort read of Harbor's downloaded agent logs for training runs."""
    agent = trial_dir / "agent"
    stdout_excerpt = ""
    if not stdout_excerpt:
        for name in ("pi.txt", "claude-code.txt"):
            log = agent / name
            if log.is_file():
                text = log.read_text(encoding="utf-8", errors="replace")
                if text.strip():
                    stdout_excerpt = text[-_STDOUT_CAP:]
                    break
    diff = ""
    patch = agent / "rsibench-diff.patch"
    if patch.is_file():
        diff = patch.read_text(encoding="utf-8", errors="replace")[-_STDOUT_CAP:]
    return stdout_excerpt, diff
