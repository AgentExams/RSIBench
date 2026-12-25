"""Cross-process model slot admission pool (POSIX flock & Windows msvcrt)."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .config import RunConfig

if os.name == "nt":
    import msvcrt
else:
    import fcntl


DEFAULT_SLOT_DIR_NAME = "rsibench-model-active-slots"
_CONTROLLER_INIT_LOCK = threading.Lock()


def slot_root_dir(explicit: Path | str | None = None) -> Path:
    """Resolve the cross-process model active-slot root directory."""
    if explicit is not None:
        return Path(explicit)
    base = os.environ.get("RSIBENCH_MODEL_SLOT_ROOT") or tempfile.gettempdir()
    return Path(base) / DEFAULT_SLOT_DIR_NAME


def model_pool_key(
    base_url: str | None,
    model_id: str | None,
    harness: str | None,
) -> str:
    """Return a credential-free hash key for ``(base_url, model_id, harness)``."""
    raw_url = str(base_url or "").strip()
    parts = urlsplit(raw_url)
    hostname = (parts.hostname or "").lower()
    if hostname:
        host_part = f"[{hostname}]" if ":" in hostname else hostname
        netloc = f"{host_part}:{parts.port}" if parts.port else host_part
    else:
        netloc = parts.netloc.lower()
    normalized_url = urlunsplit(
        (parts.scheme.lower(), netloc, parts.path.rstrip("/"), "", "")
    )
    identity = "\n".join(
        (
            normalized_url,
            str(model_id or ""),
            str(harness or ""),
        )
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]


def _try_lock_fd(fd: int) -> bool:
    if os.name == "nt":
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except (BlockingIOError, PermissionError):
            return False
        except OSError as exc:
            if exc.errno in {
                errno.EACCES,
                errno.EAGAIN,
                errno.EDEADLK,
                errno.EWOULDBLOCK,
            }:
                return False
            raise
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    except OSError as exc:
        if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK}:
            return False
        raise


def _unlock_and_close_fd(fd: int) -> None:
    try:
        if os.name == "nt":
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        else:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        os.close(fd)


@dataclass
class ModelSlotReservation:
    controller: "ModelAdmissionController"
    _fd: int | None
    slot_index: int
    waited_seconds: float
    _released: bool = False

    def __enter__(self) -> "ModelSlotReservation":
        return self

    def __exit__(self, _type: Any, _value: Any, _traceback: Any) -> None:
        self.release()

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self.controller._release(self._fd, slot_index=self.slot_index)
        self._fd = None


class ModelAdmissionController:
    """Cross-process slot pool keyed by ``(base_url, model_id, harness)``.

    OS kernel file locks ensure held slots are automatically released if the
    owning process exits or is killed.
    """

    def __init__(
        self,
        *,
        slot_dir: Path | str,
        capacity: int,
        poll_interval: float = 0.05,
        timeout: float | None = None,
        event_path: Path | str | None = None,
        pool_key: str | None = None,
        sleeper: Callable[[float], None] | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        if int(capacity) < 1:
            raise ValueError("model concurrency capacity must be positive")
        self.slot_dir = Path(slot_dir)
        self.capacity = int(capacity)
        self.poll_interval = max(0.005, float(poll_interval))
        self.timeout = float(timeout) if timeout is not None else None
        self.event_path = Path(event_path) if event_path is not None else None
        self.pool_key = pool_key or self.slot_dir.name
        self._sleep = sleeper or time.sleep
        self._monotonic = monotonic or time.monotonic
        self._emit_lock = threading.Lock()

    def _emit(self, event: str, **fields: Any) -> None:
        if self.event_path is None:
            return
        row = {
            "timestamp": time.time(),
            "event": event,
            "pool_key": self.pool_key,
            **fields,
        }
        line = json.dumps(row, separators=(",", ":")) + "\n"
        with self._emit_lock:
            self.event_path.parent.mkdir(parents=True, exist_ok=True)
            with self.event_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()

    def _try_acquire(self) -> tuple[int, int] | None:
        self.slot_dir.mkdir(parents=True, exist_ok=True)
        for index in range(self.capacity):
            path = self.slot_dir / f"slot-{index:03d}.lock"
            fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                if _try_lock_fd(fd):
                    return fd, index
                os.close(fd)
            except BaseException:
                os.close(fd)
                raise
        return None

    def reserve(self, *, timeout: float | None = None) -> ModelSlotReservation:
        effective_timeout = self.timeout if timeout is None else float(timeout)
        started = self._monotonic()
        queued = False
        while True:
            acquired = self._try_acquire()
            if acquired is not None:
                fd, index = acquired
                waited = max(0.0, self._monotonic() - started)
                self._emit(
                    "acquired",
                    slot=index,
                    capacity=self.capacity,
                    waited_seconds=round(waited, 6),
                    pid=os.getpid(),
                )
                return ModelSlotReservation(self, fd, index, waited)
            if not queued:
                queued = True
                self._emit("queued", capacity=self.capacity, pid=os.getpid())
            elapsed = self._monotonic() - started
            if effective_timeout is not None and elapsed >= effective_timeout:
                raise TimeoutError(
                    f"timed out after {effective_timeout:.3f}s waiting for model slot "
                    f"(pool={self.pool_key}, capacity={self.capacity})"
                )
            sleep_for = self.poll_interval
            if effective_timeout is not None:
                sleep_for = min(sleep_for, max(0.001, effective_timeout - elapsed))
            self._sleep(sleep_for)

    def _release(self, fd: int | None, *, slot_index: int = -1) -> None:
        if fd is None:
            return
        try:
            _unlock_and_close_fd(fd)
        finally:
            self._emit(
                "released",
                slot=slot_index,
                capacity=self.capacity,
                pid=os.getpid(),
            )


@contextlib.contextmanager
def acquire_model_slot(
    base_url: str | None,
    model_id: str | None,
    harness: str | None,
    capacity: int,
    run_dir: Path | str | None = None,
    timeout: float | None = None,
    *,
    poll_interval: float = 0.05,
    slot_root: Path | str | None = None,
) -> Iterator[ModelSlotReservation | None]:
    """Context manager reserving one cross-process slot for ``(base_url, model_id, harness)``.

    ``capacity <= 0`` acts as an unlimited no-op. When ``run_dir`` is provided
    (and ``capacity > 0``), queue/acquire/release audit events are appended to
    ``<run_dir>/model_admission.jsonl``.
    """
    cap = int(capacity or 0)
    if cap <= 0:
        yield None
        return
    key = model_pool_key(base_url, model_id, harness)
    root = slot_root_dir(slot_root)
    event_path = Path(run_dir) / "model_admission.jsonl" if run_dir is not None else None
    controller = ModelAdmissionController(
        slot_dir=root / key,
        capacity=cap,
        poll_interval=poll_interval,
        timeout=timeout,
        event_path=event_path,
        pool_key=key,
    )
    reservation = controller.reserve(timeout=timeout)
    try:
        yield reservation
    finally:
        reservation.release()


def build_model_admission_controller(
    cfg: RunConfig,
    event_path: Path | str | None = None,
) -> ModelAdmissionController | None:
    capacity = int(cfg.model_concurrency_capacity)
    if capacity <= 0:
        return None
    key = model_pool_key(
        cfg.base_url,
        cfg.model_id or cfg.model,
        cfg.harness_name,
    )
    return ModelAdmissionController(
        slot_dir=slot_root_dir() / key,
        capacity=capacity,
        event_path=event_path,
        pool_key=key,
    )


def model_controller_for(cfg: RunConfig) -> ModelAdmissionController | None:
    controller = cfg._model_admission_controller
    if controller is not None:
        return controller
    if int(cfg.model_concurrency_capacity) <= 0:
        return None
    with _CONTROLLER_INIT_LOCK:
        controller = cfg._model_admission_controller
        if controller is None:
            controller = build_model_admission_controller(cfg)
            cfg._model_admission_controller = controller
    return controller
