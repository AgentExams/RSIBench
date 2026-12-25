"""SForge container backend implemented with native E2B sandboxes."""

from __future__ import annotations

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows controller import safety
    fcntl = None  # type: ignore[assignment]
import hashlib
import importlib
import io
import logging
import os
import shlex
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, TypeVar
from urllib.parse import urlparse

from ..resume_guard import ResumeFutilityGuard
from .sforge_claude_runtime import CLAUDE_RUNTIME_ID, template_install_command

try:
    from sforge.harness.backend.base import (
        ContainerBackend,
        ContainerHandle,
        ExecResult,
        NetworkIsolationStrategy,
        StreamingExecResult,
    )
except ModuleNotFoundError:  # pragma: no cover - optional sforge extra

    class ContainerHandle:  # type: ignore[no-redef]
        @property
        def id(self) -> str:
            raise NotImplementedError

        @property
        def name(self) -> str:
            raise NotImplementedError

        @property
        def ip_address(self) -> str | None:
            return None

    class ContainerBackend:  # type: ignore[no-redef]
        pass

    class NetworkIsolationStrategy:  # type: ignore[no-redef]
        def apply(self) -> None:
            return None

        def cleanup(self) -> None:
            return None

    @dataclass
    class ExecResult:  # type: ignore[no-redef]
        output: str = ""
        exit_code: int = 0

    @dataclass
    class StreamingExecResult:  # type: ignore[no-redef]
        output: str = ""
        exit_code: int = 0
        timed_out: bool = False
        elapsed_seconds: float = 0.0


def _sforge_backend_types() -> tuple[type[Any], type[Any]]:
    """Resolve ExecResult/StreamingExecResult lazily if sforge was registered late."""
    try:
        mod = importlib.import_module("sforge.harness.backend.base")
    except ModuleNotFoundError:
        return ExecResult, StreamingExecResult
    return getattr(mod, "ExecResult", ExecResult), getattr(
        mod, "StreamingExecResult", StreamingExecResult
    )


T = TypeVar("T")
_OPERATION_MAX_RETRIES = 2
_RETRYABLE_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
_RESULT_OUTPUT_TAIL_BYTES = 256 * 1024


class _BoundedOutputTail:
    """Keep only the diagnostic tail while the full stream is logged to disk.

    An agent segment can emit tens of GB in one run. Accumulating the complete
    stream in a ``list[str]`` and then joining it holds two full copies resident
    per worker, which can drive a cgroup to its memory ceiling.
    """

    def __init__(self, limit: int = _RESULT_OUTPUT_TAIL_BYTES) -> None:
        self.limit = max(0, limit)
        self._payload = bytearray()
        self.total_bytes = 0

    def append(self, value: str | bytes) -> None:
        payload = value.encode(errors="replace") if isinstance(value, str) else value
        self.total_bytes += len(payload)
        if self.limit <= 0:
            return
        if len(payload) >= self.limit:
            self._payload[:] = payload[-self.limit :]
            return
        self._payload.extend(payload)
        overflow = len(self._payload) - self.limit
        if overflow > 0:
            del self._payload[:overflow]

    def text(self) -> str:
        text = self._payload.decode(errors="replace")
        if self.total_bytes <= len(self._payload):
            return text
        omitted = self.total_bytes - len(self._payload)
        return f"[rsibench: omitted {omitted} earlier output bytes]\n{text}"


class SForgeE2BOperationError(RuntimeError):
    """A bounded E2B operation failure with machine-readable provenance."""

    def __init__(
        self,
        *,
        stage: str,
        original: BaseException,
        status_code: int | None,
        retryable: bool,
        category: str,
        attempts: int,
    ) -> None:
        self.stage = stage
        self.original = original
        self.status_code = status_code
        self.retryable = retryable
        self.category = category
        self.attempts = attempts
        # "sandbox provisioning" is an existing explicit retry-policy marker.
        # Keep 404 as status_code=404 so a stale sandbox is not confused with
        # the global fatal model/API "HTTP 404" marker.
        if retryable:
            disposition = "sandbox provisioning retryable"
        elif status_code is not None:
            disposition = f"fatal HTTP {status_code}"
        else:
            disposition = "fatal invalid config"
        status = "unknown" if status_code is None else str(status_code)
        super().__init__(
            "SForge E2B operation failed "
            f"stage={stage} category={category} status_code={status} "
            f"attempts={attempts} disposition={disposition} "
            f"original_type={type(original).__name__} "
            f"original_message={original}"
        )


def _status_code(exc: BaseException) -> int | None:
    for value in (
        getattr(exc, "status_code", None),
        getattr(exc, "status", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    ):
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _operation_disposition(stage: str, exc: BaseException) -> tuple[bool, str, int | None]:
    """Classify only E2B transport/lifecycle failures, never model failures."""
    status = _status_code(exc)
    name = type(exc).__name__.lower()
    detail = str(exc).lower()

    # FileNotFoundException means the requested artifact is absent. It is not
    # proof that the sandbox itself disappeared and retrying cannot repair it.
    if name == "filenotfoundexception":
        return False, "artifact_not_found", status or 404
    if name == "sandboxnotfoundexception" or (
        status == 404
        and (stage == "connect" or "sandbox" in detail)
        and "not found" in detail
    ):
        return True, "sandbox_lifecycle", status or 404
    if status in _RETRYABLE_STATUS_CODES:
        return True, "e2b_transient", status
    if "tag 'default' does not exist for template" in detail:
        return True, "template_propagation", status
    if name in {"ratelimitexception", "timeoutexception"}:
        return True, "e2b_transient", status
    if any(
        token in detail
        for token in (
            "connection reset",
            "connection refused",
            "connection closed",
            "request timed out",
            "request timeout",
            "temporarily unavailable",
        )
    ):
        return True, "e2b_transient", status
    if status == 404:
        return False, "resource_not_found", status
    return False, "e2b_fatal", status


def _run_operation(
    stage: str,
    call: Callable[[], T],
    *,
    max_retries: int = _OPERATION_MAX_RETRIES,
    sleep: Callable[[float], None] = time.sleep,
    on_recovered_retry: Callable[[dict[str, object]], None] | None = None,
) -> T:
    """Run one idempotent E2B operation with a strict finite retry bound."""
    if max_retries < 0:
        raise ValueError("max_retries must be nonnegative")
    recovered: list[tuple[int, BaseException, str, int | None]] = []
    for attempt in range(1, max_retries + 2):
        try:
            result = call()
        except Exception as exc:
            retryable, category, status = _operation_disposition(stage, exc)
            if not retryable or attempt > max_retries:
                raise SForgeE2BOperationError(
                    stage=stage,
                    original=exc,
                    status_code=status,
                    retryable=retryable,
                    category=category,
                    attempts=attempt,
                ) from exc
            recovered.append((attempt, exc, category, status))
            sleep(min(2.0, 0.25 * (2 ** (attempt - 1))))
            continue
        if on_recovered_retry is not None:
            for failed_attempt, exc, category, status in recovered:
                on_recovered_retry(
                    {
                        "kind": "agent_api_retry",
                        "provider": "e2b",
                        "source": "sforge-e2b",
                        "stage": stage,
                        "count": 1,
                        "attempt": failed_attempt,
                        "category": category,
                        "status_code": status,
                        "detail": str(exc),
                        "exception_type": type(exc).__name__,
                    }
                )
        return result
    raise AssertionError("unreachable")


class E2BContainerHandle(ContainerHandle):
    def __init__(
        self,
        sandbox: Any,
        container_name: str,
        default_user: str | None = None,
    ) -> None:
        self.sandbox = sandbox
        self.container_name = container_name
        self.default_user = default_user
        self.owner_thread = threading.get_ident()

    @property
    def id(self) -> str:
        return str(self.sandbox.sandbox_id)

    @property
    def name(self) -> str:
        return self.container_name

    @property
    def ip_address(self) -> str | None:
        return None


class _ProviderNetworkIsolation(NetworkIsolationStrategy):
    """E2B applies its allowlist when the sandbox is created."""

    def apply(self) -> None:
        return None

    def cleanup(self) -> None:
        return None


class E2BBackend(ContainerBackend):
    """Run official SForge work/judge images without a Docker daemon."""

    _IMAGE_TMP_ARCHIVE = "/tmp/rsibench-image-tmp.tar.gz"

    def __init__(
        self,
        *,
        registry: str | None = None,
        timeout: int = 3600,
        cpu_count: int = 4,
        memory_mb: int = 8192,
    ) -> None:
        if not os.environ.get("E2B_API_KEY", "").strip():
            raise RuntimeError("SForge E2B backend requires E2B_API_KEY")
        self.registry = (
            registry or os.environ.get("RSIBENCH_SFORGE_REGISTRY") or "seededge"
        ).strip().rstrip("/")
        self.timeout = timeout
        self.cpu_count = cpu_count
        self.memory_mb = memory_mb
        self._handles: dict[str, E2BContainerHandle] = {}
        self._lock = threading.Lock()
        self._thread_connections = threading.local()
        self._provider_events: list[dict[str, object]] = []
        # The vendored SForge auto-resume loop is unbounded in practice (100
        # resumes, no classification, no backoff). Only the agent segment is
        # guarded; verifier and control-plane commands must stay unbounded.
        self._resume_guard = ResumeFutilityGuard()

    @property
    def backend_name(self) -> str:
        return "e2b"

    def _record_provider_event(self, event: dict[str, object]) -> None:
        with self._lock:
            self._provider_events.append(event)

    def drain_provider_events(self) -> list[dict[str, object]]:
        """Return and clear recovered E2B retries for the owning provider."""
        with self._lock:
            events = list(self._provider_events)
            self._provider_events.clear()
        return events

    def _run_provider_operation(self, stage: str, call: Callable[[], T]) -> T:
        return _run_operation(
            stage,
            call,
            on_recovered_retry=self._record_provider_event,
        )

    def _remote_image(self, image: str) -> str:
        if "/" in image:
            return image
        return f"{self.registry}/{image}"

    def _template_alias(self, image: str) -> str:
        identity = self._remote_image(image)
        if self._is_work_image(image):
            identity = f"{identity}\0{CLAUDE_RUNTIME_ID}"
        digest = hashlib.sha256(identity.encode()).hexdigest()[:24]
        return f"rsibench-sforge-{digest}"

    @staticmethod
    def _is_work_image(image: str) -> bool:
        return image.rsplit("/", 1)[-1].startswith("edgebench.work.")

    def _image_tmp_bundle(self, image: str) -> Path | None:
        root = os.environ.get("RSIBENCH_SFORGE_IMAGE_TMP_DIR", "").strip()
        if not root:
            return None
        digest = hashlib.sha256(self._remote_image(image).encode()).hexdigest()[:24]
        candidate = Path(root) / f"{digest}.tar.gz"
        return candidate if candidate.is_file() else None

    def _ensure_template(self, image: str) -> str:
        from e2b import Template

        alias = self._template_alias(image)
        lock_path = Path(tempfile.gettempdir()) / f"{alias}.lock"
        with lock_path.open("a+") as lock:
            if fcntl is not None:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if not Template.alias_exists(alias):
                template = Template().from_image(self._remote_image(image))
                if self._is_work_image(image):
                    template = template.run_cmd(
                        template_install_command(), user="root"
                    )
                try:
                    Template.build(
                        template,
                        alias=alias,
                        cpu_count=self.cpu_count,
                        memory_mb=self.memory_mb,
                    )
                except Exception:
                    # A controller on another host may have won the alias race.
                    if not Template.alias_exists(alias):
                        raise
        return alias

    @staticmethod
    def _network_options(environment: dict[str, str] | None) -> tuple[bool, dict | None]:
        # The Claude runtime is part of the immutable work template. Task
        # sandboxes only need their configured model and judge endpoints.
        allowed: set[str] = set()
        for key, value in (environment or {}).items():
            if key.endswith("BASE_URL") or key.endswith("JUDGE_URL"):
                host = urlparse(value).hostname
                if host:
                    allowed.add(host)
        if not allowed:
            return False, None
        return True, {
            "allow_out": sorted(allowed),
            "deny_out": ["0.0.0.0/0"],
            "allow_public_traffic": False,
        }

    def create_container(
        self,
        image: str,
        name: str,
        *,
        command: str = "tail -f /dev/null",
        environment: dict[str, str] | None = None,
        extra_hosts: dict[str, str] | None = None,
        cap_drop: list[str] | None = None,
        cpu_limit: int | None = None,
        mem_limit: str | None = None,
        user: str | None = None,
        annotations: dict[str, str] | None = None,
    ) -> E2BContainerHandle:
        del command, extra_hosts, cap_drop, cpu_limit, mem_limit, annotations
        from e2b import Sandbox

        alias = self._run_provider_operation(
            "create", lambda: self._ensure_template(image)
        )
        allow_internet, network = self._network_options(environment)
        sandbox = self._run_provider_operation(
            "create",
            lambda: Sandbox.create(
                template=alias,
                timeout=self.timeout,
                envs=environment or {},
                allow_internet_access=allow_internet,
                network=network,
                metadata={"sforge_name": name},
            ),
        )
        try:
            bundle = self._image_tmp_bundle(image)
            if bundle is not None:
                payload = bundle.read_bytes()
                self._run_provider_operation(
                    "upload",
                    lambda: sandbox.files.write(self._IMAGE_TMP_ARCHIVE, payload),
                )
                self._run_provider_operation(
                    "upload",
                    lambda: sandbox.commands.run(
                        f"tar xzf {self._IMAGE_TMP_ARCHIVE} -C /tmp && "
                        "chmod 1777 /tmp && "
                        f"rm -f {self._IMAGE_TMP_ARCHIVE}",
                        user="root",
                        timeout=60,
                    ),
                )
        except Exception:
            try:
                sandbox.kill()
            except Exception:
                logging.getLogger(__name__).warning(
                    "Failed to clean up E2B sandbox %s after setup failure", name, exc_info=True
                )
            raise
        handle = E2BContainerHandle(sandbox, name, default_user=user)
        with self._lock:
            self._handles[name] = handle
        return handle

    def start_container(self, handle: ContainerHandle) -> None:
        self._raw(handle)

    def cleanup_container(
        self,
        handle: ContainerHandle | None,
        logger: logging.Logger | None = None,
    ) -> None:
        if handle is None:
            return
        try:
            raw = self._raw(handle)
            raw.sandbox.kill()
        except Exception as exc:
            (logger or logging.getLogger(__name__)).warning("E2B sandbox cleanup failed: %s", exc)
        finally:
            with self._lock:
                self._handles.pop(handle.name, None)

    def container_exists(self, name: str) -> bool:
        with self._lock:
            return name in self._handles

    def remove_container_by_name(self, name: str) -> None:
        with self._lock:
            handle = self._handles.get(name)
        if handle is not None:
            self.cleanup_container(handle)

    def image_exists(self, image_key: str) -> bool:
        self._run_provider_operation(
            "create", lambda: self._ensure_template(image_key)
        )
        return True

    def copy_to_container(
        self,
        handle: ContainerHandle,
        src: Path,
        dst: PurePosixPath,
    ) -> None:
        raw = self._raw(handle)
        sandbox = self._sandbox(raw)
        payload = src.read_bytes()

        def upload() -> None:
            sandbox.files.make_dir(str(dst.parent))
            sandbox.files.write(str(dst), payload)

        self._run_provider_operation("upload", upload)

    def copy_from_container(
        self,
        handle: ContainerHandle,
        src: PurePosixPath,
    ) -> bytes:
        sandbox = self._sandbox(self._raw(handle))
        data = self._run_provider_operation(
            "download", lambda: sandbox.files.read(str(src), format="bytes")
        )
        payload = bytes(data)
        # ContainerBackend follows Docker SDK's get_archive contract: callers
        # receive a tar stream containing the requested path, not raw contents.
        # SForge unwraps this outer tar before forwarding final.tar.gz.
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            info = tarfile.TarInfo(name=src.name)
            info.size = len(payload)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(payload))
        return buffer.getvalue()

    def write_to_container(
        self,
        handle: ContainerHandle,
        data: str,
        dst: PurePosixPath,
    ) -> None:
        raw = self._raw(handle)
        sandbox = self._sandbox(raw)

        def upload() -> None:
            sandbox.files.make_dir(str(dst.parent))
            sandbox.files.write(str(dst), data)

        self._run_provider_operation("upload", upload)

    @staticmethod
    def _command(cmd: str | list[str]) -> str:
        return cmd if isinstance(cmd, str) else shlex.join(cmd)

    def exec_run(
        self,
        handle: ContainerHandle,
        cmd: str | list[str],
        *,
        user: str | None = None,
        workdir: str | None = None,
        environment: dict[str, str] | None = None,
        detach: bool = False,
    ) -> ExecResult:
        exec_result_cls, _ = _sforge_backend_types()
        result = self._run_command(
            handle,
            cmd,
            timeout=None,
            user=user,
            workdir=workdir,
            environment=environment,
            detach=detach,
        )
        return exec_result_cls(output=result.output, exit_code=result.exit_code)

    def _run_command(
        self,
        handle: ContainerHandle,
        cmd: str | list[str],
        *,
        timeout: int | None,
        user: str | None,
        workdir: str | None,
        environment: dict[str, str] | None,
        detach: bool = False,
        on_chunk=None,
    ) -> StreamingExecResult:
        from e2b.exceptions import TimeoutException
        from e2b.sandbox.commands.command_handle import CommandExitException

        _, streaming_cls = _sforge_backend_types()
        started = time.monotonic()
        chunks = _BoundedOutputTail()

        def collect(value: str) -> None:
            chunks.append(value)
            if on_chunk:
                on_chunk(value.encode(errors="replace"))

        try:
            raw_handle = self._raw(handle)
            result = self._sandbox(raw_handle).commands.run(
                self._command(cmd),
                background=detach,
                envs=environment,
                user=user if user is not None else raw_handle.default_user,
                cwd=workdir,
                on_stdout=collect if not detach else None,
                on_stderr=collect if not detach else None,
                timeout=timeout,
            )
            if detach:
                return streaming_cls(elapsed_seconds=time.monotonic() - started)
            output = chunks.text() or f"{result.stdout}{result.stderr}"
            return streaming_cls(
                output=output,
                exit_code=result.exit_code,
                elapsed_seconds=time.monotonic() - started,
            )
        except CommandExitException as exc:
            output = chunks.text() or f"{exc.stdout}{exc.stderr}"
            return streaming_cls(
                output=output,
                exit_code=exc.exit_code,
                elapsed_seconds=time.monotonic() - started,
            )
        except TimeoutException:
            return streaming_cls(
                output=chunks.text(),
                exit_code=124,
                timed_out=True,
                elapsed_seconds=time.monotonic() - started,
            )

    def exec_run_with_timeout(
        self,
        handle: ContainerHandle,
        cmd: str | list[str],
        timeout: int | None = 60,
        *,
        log_file: Path | None = None,
        user: str | None = None,
        workdir: str | None = None,
        environment: dict[str, str] | None = None,
        stream_to_stdout: bool = False,
        shutdown_event: threading.Event | None = None,
        log_append: bool = False,
        on_chunk=None,
    ) -> StreamingExecResult:
        del shutdown_event

        def emit(chunk: bytes) -> None:
            if stream_to_stdout:
                print(chunk.decode(errors="replace"), end="", flush=True)
            if on_chunk:
                on_chunk(chunk)

        result = self._run_command(
            handle,
            cmd,
            timeout=timeout,
            user=user,
            workdir=workdir,
            environment=environment,
            on_chunk=emit,
        )
        if log_file:
            mode = "ab" if log_append else "wb"
            with log_file.open(mode) as stream:
                stream.write(result.output.encode(errors="replace"))
            # ``log_file`` is supplied only by the resumable agent segment.
            # Verifier and control-plane reads pass none, so neither is
            # paced or aborted here.
            self._guard_agent_segment(result)
        return result

    def _guard_agent_segment(self, result: StreamingExecResult) -> None:
        """Bound the vendored auto-resume loop for one agent segment.

        SForge decides whether to resume immediately after this call returns, so
        pacing here delays the next resume without touching the locked runtime.
        Raising aborts the trial and lets the outer RSIBench attempt ladder
        record an infrastructure failure instead of an empty score.
        """
        # Imported lazily: ``sforge_task_agent`` selects this backend at run
        # time, so a module-level import would close an import cycle.
        from .sforge_task_agent import _terminal_agent_error

        delay = self._resume_guard.observe(
            terminal_detail=_terminal_agent_error(result.output),
            elapsed_seconds=float(result.elapsed_seconds),
            timed_out=bool(result.timed_out),
        )
        for event in self._resume_guard.events:
            self._record_provider_event(event)
        self._resume_guard.events.clear()
        self._resume_guard.pace(delay)

    def exec_run_with_exit_code(
        self,
        handle: ContainerHandle,
        cmd: str | list[str],
        timeout: int | None = 60,
        *,
        user: str | None = None,
        workdir: str | None = None,
        environment: dict[str, str] | None = None,
    ) -> StreamingExecResult:
        return self._run_command(
            handle,
            cmd,
            timeout=timeout,
            user=user,
            workdir=workdir,
            environment=environment,
        )

    def get_container_ip(self, handle: ContainerHandle) -> str:
        self._raw(handle)
        return ""

    def get_container_gateway_ip(self, handle: ContainerHandle) -> str | None:
        self._raw(handle)
        return None

    def create_network_isolation(
        self,
        handle: ContainerHandle,
        allowed_endpoints: list,
        logger: logging.Logger,
    ) -> NetworkIsolationStrategy:
        del allowed_endpoints, logger
        self._raw(handle)
        return _ProviderNetworkIsolation()

    @staticmethod
    def _raw(handle: ContainerHandle) -> E2BContainerHandle:
        if not isinstance(handle, E2BContainerHandle):
            raise TypeError(
                f"expected E2BContainerHandle, got {type(handle).__name__}"
            )
        return handle

    def _sandbox(self, handle: E2BContainerHandle) -> Any:
        if threading.get_ident() == handle.owner_thread:
            return handle.sandbox
        connections = vars(self._thread_connections).setdefault("sandboxes", {})
        if handle.id not in connections:
            from e2b import Sandbox

            connections[handle.id] = self._run_provider_operation(
                "connect", lambda: Sandbox.connect(handle.id)
            )
        return connections[handle.id]
