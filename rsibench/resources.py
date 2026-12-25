"""CPU and model-slot launch policy for benchmark hosts."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .config import RunConfig
from .concurrency import (
    ModelAdmissionController,
    ModelSlotReservation,
    _try_lock_fd,
    _unlock_and_close_fd,
    build_model_admission_controller,
    model_controller_for,
    model_pool_key,
)


def _model_pool_key(cfg: RunConfig) -> str:
    """Return a credential-free identity for one model/harness API bucket."""
    return model_pool_key(
        cfg.base_url,
        cfg.model_id or cfg.model,
        cfg.harness_name,
    )


@dataclass
class LaunchReservation:
    """One model slot plus one backend/CPU slot, released in reverse order."""

    model: ModelSlotReservation | None
    workload: Any
    _released: bool = False

    def __enter__(self) -> "LaunchReservation":
        return self

    def __exit__(self, _type: Any, _value: Any, _traceback: Any) -> None:
        self.release()

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        try:
            release = getattr(self.workload, "release", None)
            if callable(release):
                release()
            else:
                # Third-party/test admission controllers may return only the
                # public context-manager contract instead of RSIBench's
                # concrete CpuLaunchReservation.
                self.workload.__exit__(None, None, None)
        finally:
            if self.model is not None:
                self.model.release()


def reserve_launch_resources(cfg: RunConfig) -> LaunchReservation:
    """Reserve the shared model bucket before admitting a benchmark rollout."""
    model_controller = model_controller_for(cfg)
    model = model_controller.reserve() if model_controller is not None else None
    try:
        workload = cpu_controller_for(cfg).reserve_launch()
    except BaseException:
        if model is not None:
            model.release()
        raise
    return LaunchReservation(model=model, workload=workload)


def _cpu_counters(path: Path = Path("/proc/stat")) -> tuple[int, int]:
    fields = path.read_text(encoding="utf-8").splitlines()[0].split()
    if not fields or fields[0] != "cpu":
        raise RuntimeError(f"invalid CPU statistics: {path}")
    values = [int(value) for value in fields[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return sum(values), idle


def _windows_cpu_counters() -> tuple[int, int]:
    import ctypes
    from ctypes import wintypes

    class _FileTime(ctypes.Structure):
        _fields_ = [
            ("dwLowDateTime", wintypes.DWORD),
            ("dwHighDateTime", wintypes.DWORD),
        ]

    idle_ft, kernel_ft, user_ft = _FileTime(), _FileTime(), _FileTime()
    ok = ctypes.windll.kernel32.GetSystemTimes(
        ctypes.byref(idle_ft), ctypes.byref(kernel_ft), ctypes.byref(user_ft)
    )
    if not ok:
        raise RuntimeError("Windows GetSystemTimes failed")

    def to_int(ft: _FileTime) -> int:
        return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)

    idle = to_int(idle_ft)
    total = to_int(kernel_ft) + to_int(user_ft)
    return total, idle


def sample_cpu_utilization(
    interval: float = 1.0, path: Path = Path("/proc/stat")
) -> float:
    """Sample host CPU utilization percentage safely on POSIX and Windows."""
    if path != Path("/proc/stat") or path.is_file():
        total1, idle1 = _cpu_counters(path)
        time.sleep(max(0.0, interval))
        total2, idle2 = _cpu_counters(path)
        delta = total2 - total1
        if delta <= 0:
            raise RuntimeError("CPU counters did not advance")
        return max(0.0, min(100.0, 100.0 * (1.0 - (idle2 - idle1) / delta)))

    if os.name == "nt":
        total1, idle1 = _windows_cpu_counters()
        time.sleep(max(0.0, interval))
        total2, idle2 = _windows_cpu_counters()
        delta = total2 - total1
        if delta <= 0:
            time.sleep(0.02)
            total2, idle2 = _windows_cpu_counters()
            delta = total2 - total1
        if delta <= 0:
            return 0.0
        return max(0.0, min(100.0, 100.0 * (1.0 - (idle2 - idle1) / delta)))

    if hasattr(os, "getloadavg"):
        time.sleep(max(0.0, interval))
        load1 = os.getloadavg()[0]
        cpus = max(1, os.cpu_count() or 1)
        return max(0.0, min(100.0, 100.0 * load1 / cpus))

    raise RuntimeError(f"CPU statistics unavailable: {path}")


def cpu_launch_allowed(utilization: float, threshold: float = 60.0) -> bool:
    return utilization < threshold


def host_cpu_gate_enabled(cfg: RunConfig) -> bool:
    """Gate only workloads that consume CPU on the controller host."""
    environment_type = cfg.harbor_environment_type.lower()
    if environment_type in {"e2b", "sandbox"}:
        return False
    docker_host = os.environ.get("DOCKER_HOST", "").strip().lower()
    if environment_type == "docker" and docker_host.startswith("tcp://"):
        return False
    return True


def remote_docker_slot_dir(
    environ: Mapping[str, str] | None = None,
) -> Path | None:
    """Return a controller-local slot pool unique to one remote Docker daemon."""
    env = os.environ if environ is None else environ
    docker_host = env.get("DOCKER_HOST", "").strip().lower()
    if not docker_host.startswith("tcp://"):
        return None
    explicit = env.get("RSIBENCH_DOCKER_SLOT_DIR", "").strip()
    if explicit:
        return Path(explicit)
    host_key = hashlib.sha256(docker_host.encode("utf-8")).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / "rsibench-docker-active-slots" / host_key


def choose_concurrency(
    requested: int,
    prior_16: dict | None,
    *,
    cap: int = 90,
    threshold: float = 60.0,
) -> int:
    requested = max(1, min(int(requested), int(cap)))
    if requested <= 16:
        return requested
    qualified = (
        bool(prior_16 and prior_16.get("passed") is True)
        and isinstance(prior_16.get("max_cpu"), (int, float))
        and float(prior_16["max_cpu"]) < threshold
    )
    return requested if qualified else 16


def resolve_eval_workers(
    requested: int,
    prior_16: dict | None = None,
    *,
    cap: int = 90,
    threshold: float = 60.0,
    staged_admission: bool = True,
) -> int:
    """Resolve launch-time worker demand and optional staged host admission."""
    if not staged_admission:
        return max(1, min(int(requested), int(cap)))
    return choose_concurrency(requested, prior_16, cap=cap, threshold=threshold)


def append_cpu_sample(path: Path | str, utilization: float, *, threshold: float = 60.0) -> dict:
    row = {
        "timestamp": time.time(),
        "utilization": utilization,
        "threshold": threshold,
        "launch_allowed": cpu_launch_allowed(utilization, threshold),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


@dataclass
class CpuLaunchReservation:
    """One active host-workload slot held until the caller completes."""

    controller: "CpuAdmissionController"
    _global_slot_fd: int | None = None
    _provider_slot_fd: int | None = None
    _harness_slot_fd: int | None = None
    _released: bool = False

    def __enter__(self) -> "CpuLaunchReservation":
        return self

    def __exit__(self, _type: Any, _value: Any, _traceback: Any) -> None:
        self.release()

    def release(self) -> None:
        if not self._released:
            self._released = True
            self.controller._release_launch(
                self._global_slot_fd,
                self._provider_slot_fd,
                self._harness_slot_fd,
            )


class CpuAdmissionController:
    """Serialize CPU launch checks without holding the lock while waiting."""

    def __init__(
        self,
        *,
        sample_path: Path | str | None,
        threshold: float = 60.0,
        sample_interval: float = 2.0,
        poll_interval: float = 10.0,
        max_wait: float = 1800.0,
        max_active: int = 1,
        host_cpu_gate: bool = True,
        global_slot_dir: Path | str | None = None,
        global_slot_capacity: int | None = None,
        provider_slot_dir: Path | str | None = None,
        provider_slot_capacity: int | None = None,
        harness_slot_dir: Path | str | None = None,
        harness_slot_capacity: int | None = None,
        provider_max_wait: float | None = None,
        sampler: Callable[[float], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self.sample_path = Path(sample_path) if sample_path is not None else None
        self.threshold = float(threshold)
        self.sample_interval = float(sample_interval)
        self.poll_interval = float(poll_interval)
        self.max_wait = float(max_wait)
        self.max_active = max(1, int(max_active))
        self.host_cpu_gate = bool(host_cpu_gate)
        self.global_slot_dir = (
            Path(global_slot_dir) if global_slot_dir is not None else None
        )
        self.global_slot_capacity = max(
            1,
            int(global_slot_capacity)
            if global_slot_capacity is not None
            else self.max_active,
        )
        self.provider_slot_dir = (
            Path(provider_slot_dir) if provider_slot_dir is not None else None
        )
        self.provider_slot_capacity = max(
            1,
            int(provider_slot_capacity)
            if provider_slot_capacity is not None
            else self.max_active,
        )
        self.harness_slot_dir = (
            Path(harness_slot_dir) if harness_slot_dir is not None else None
        )
        self.harness_slot_capacity = max(
            1,
            int(harness_slot_capacity)
            if harness_slot_capacity is not None
            else self.provider_slot_capacity,
        )
        self.provider_max_wait = (
            float(provider_max_wait)
            if provider_max_wait is not None
            else self.max_wait
        )
        if self.provider_max_wait <= 0 and self.max_wait > 0:
            raise ValueError("provider_max_wait must be positive")
        self._sampler = sampler or sample_cpu_utilization
        self._sleep = sleeper or time.sleep
        self._monotonic = monotonic or time.monotonic
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._active_launches = 0

    @staticmethod
    def _try_acquire_slot(directory: Path | None, capacity: int) -> int | None:
        if directory is None:
            return None
        directory.mkdir(parents=True, exist_ok=True)
        for index in range(capacity):
            path = directory / f"slot-{index:03d}.lock"
            fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                if _try_lock_fd(fd):
                    return fd
                os.close(fd)
            except BaseException:
                os.close(fd)
                raise
        return None

    def _try_acquire_global_slot(self) -> int | None:
        return self._try_acquire_slot(
            self.global_slot_dir, self.global_slot_capacity
        )

    @staticmethod
    def _release_global_slot(fd: int | None) -> None:
        if fd is None:
            return
        _unlock_and_close_fd(fd)

    @property
    def active_launches(self) -> int:
        with self._lock:
            return self._active_launches

    def record_sample(self, utilization: float) -> dict[str, Any]:
        row = {
            "timestamp": time.time(),
            "utilization": float(utilization),
            "threshold": self.threshold,
            "host_cpu_gate": self.host_cpu_gate,
            "launch_allowed": (
                not self.host_cpu_gate
                or cpu_launch_allowed(utilization, self.threshold)
            ),
        }
        if self.sample_path is not None:
            self.sample_path.parent.mkdir(parents=True, exist_ok=True)
            with self.sample_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        return row

    def wait_for_launch(self) -> float:
        started = self._monotonic()
        while True:
            with self._lock:
                utilization = float(self._sampler(self.sample_interval))
                row = self.record_sample(utilization)
            if row["launch_allowed"]:
                return utilization
            elapsed = self._monotonic() - started
            if elapsed >= self.max_wait:
                raise TimeoutError(
                    f"CPU remained at or above {self.threshold:g}% for "
                    f"{elapsed:.1f}s"
                )
            # Other launchers may sample while this caller backs off.
            self._sleep(min(self.poll_interval, self.max_wait - elapsed))

    def reserve_launch(self) -> CpuLaunchReservation:
        """Atomically pass the CPU gate and reserve an active workload slot."""
        started = self._monotonic()
        while True:
            with self._condition:
                while self._active_launches >= self.max_active:
                    elapsed = self._monotonic() - started
                    if elapsed >= self.provider_max_wait:
                        raise TimeoutError(
                            f"CPU admission capacity ({self.max_active}) remained full for "
                            f"{elapsed:.1f}s"
                        )
                    self._condition.wait(
                        timeout=min(
                            self.poll_interval, self.provider_max_wait - elapsed
                        )
                    )

                # All controllers acquire pools in the same order.  A provider
                # slot is shared by every harness using one endpoint; the
                # harness slot applies its separately qualified CLI/runtime cap.
                provider_slot_fd = self._try_acquire_slot(
                    self.provider_slot_dir, self.provider_slot_capacity
                )
                if self.provider_slot_dir is not None and provider_slot_fd is None:
                    elapsed = self._monotonic() - started
                    if elapsed >= self.provider_max_wait:
                        raise TimeoutError(
                            "provider capacity "
                            f"({self.provider_slot_capacity}) remained full for "
                            f"{elapsed:.1f}s"
                        )
                    self._condition.wait(
                        timeout=min(
                            self.poll_interval, self.provider_max_wait - elapsed
                        )
                    )
                    continue

                harness_slot_fd = self._try_acquire_slot(
                    self.harness_slot_dir, self.harness_slot_capacity
                )
                if self.harness_slot_dir is not None and harness_slot_fd is None:
                    self._release_global_slot(provider_slot_fd)
                    elapsed = self._monotonic() - started
                    if elapsed >= self.provider_max_wait:
                        raise TimeoutError(
                            "harness capacity "
                            f"({self.harness_slot_capacity}) remained full for "
                            f"{elapsed:.1f}s"
                        )
                    self._condition.wait(
                        timeout=min(
                            self.poll_interval, self.provider_max_wait - elapsed
                        )
                    )
                    continue

                global_slot_fd = self._try_acquire_global_slot()
                if self.global_slot_dir is not None and global_slot_fd is None:
                    self._release_global_slot(harness_slot_fd)
                    self._release_global_slot(provider_slot_fd)
                    elapsed = self._monotonic() - started
                    if elapsed >= self.provider_max_wait:
                        raise TimeoutError(
                            f"global sandbox capacity ({self.global_slot_capacity}) remained "
                            f"full for {elapsed:.1f}s"
                        )
                    self._condition.wait(
                        timeout=min(
                            self.poll_interval, self.provider_max_wait - elapsed
                        )
                    )
                    continue

                try:
                    utilization = float(self._sampler(self.sample_interval))
                    row = self.record_sample(utilization)
                    if row["launch_allowed"]:
                        self._active_launches += 1
                        return CpuLaunchReservation(
                            self,
                            _global_slot_fd=global_slot_fd,
                            _provider_slot_fd=provider_slot_fd,
                            _harness_slot_fd=harness_slot_fd,
                        )
                except BaseException:
                    self._release_global_slot(global_slot_fd)
                    self._release_global_slot(harness_slot_fd)
                    self._release_global_slot(provider_slot_fd)
                    raise
                self._release_global_slot(global_slot_fd)
                self._release_global_slot(harness_slot_fd)
                self._release_global_slot(provider_slot_fd)

            elapsed = self._monotonic() - started
            if elapsed >= self.max_wait:
                raise TimeoutError(
                    f"CPU remained at or above {self.threshold:g}% for {elapsed:.1f}s"
                )
            self._sleep(min(self.poll_interval, self.max_wait - elapsed))

    def _release_launch(
        self,
        global_slot_fd: int | None = None,
        provider_slot_fd: int | None = None,
        harness_slot_fd: int | None = None,
    ) -> None:
        with self._condition:
            if self._active_launches <= 0:
                raise RuntimeError("CPU launch reservation released more than once")
            self._active_launches -= 1
            self._release_global_slot(global_slot_fd)
            self._release_global_slot(harness_slot_fd)
            self._release_global_slot(provider_slot_fd)
            self._condition.notify()


def reserve_provider_grid_slot() -> AbstractContextManager[Any]:
    """Reserve one launcher-qualified provider/harness slot for a live probe.

    Formal cell launch rechecks the model endpoint after the campaign-wide
    preflight.  That request must share the same cross-process slot pools as
    task and Meta-agent traffic; otherwise a replacement cell can probe a full
    endpoint and turn ordinary queueing into an HTTP 429 preflight failure.
    """

    def configured_pool(
        capacity_name: str, directory_name: str
    ) -> tuple[int | None, Path | None]:
        raw_capacity = os.environ.get(capacity_name, "").strip()
        raw_directory = os.environ.get(directory_name, "").strip()
        if not raw_capacity and not raw_directory:
            return None, None
        if not raw_capacity or not raw_directory:
            raise ValueError(
                f"{capacity_name} and {directory_name} must be configured together"
            )
        try:
            capacity = int(raw_capacity)
        except ValueError as exc:
            raise ValueError(f"{capacity_name} must be an integer") from exc
        if capacity < 1:
            raise ValueError(f"{capacity_name} must be positive")
        return capacity, Path(raw_directory)

    provider_capacity, provider_directory = configured_pool(
        "RSIBENCH_PROVIDER_MAX_ACTIVE", "RSIBENCH_PROVIDER_SLOT_DIR"
    )
    harness_capacity, harness_directory = configured_pool(
        "RSIBENCH_HARNESS_MAX_ACTIVE", "RSIBENCH_HARNESS_SLOT_DIR"
    )
    if provider_capacity is None and harness_capacity is None:
        return nullcontext()

    raw_wait = os.environ.get(
        "RSIBENCH_PROVIDER_SLOT_MAX_WAIT_SECONDS", "72000"
    ).strip()
    try:
        max_wait = float(raw_wait)
    except ValueError as exc:
        raise ValueError(
            "RSIBENCH_PROVIDER_SLOT_MAX_WAIT_SECONDS must be numeric"
        ) from exc
    if max_wait <= 0:
        raise ValueError(
            "RSIBENCH_PROVIDER_SLOT_MAX_WAIT_SECONDS must be positive"
        )

    controller = CpuAdmissionController(
        sample_path=None,
        sample_interval=0.0,
        poll_interval=0.25,
        max_wait=max_wait,
        max_active=1,
        host_cpu_gate=False,
        provider_slot_dir=provider_directory,
        provider_slot_capacity=provider_capacity,
        harness_slot_dir=harness_directory,
        harness_slot_capacity=harness_capacity,
        provider_max_wait=max_wait,
        sampler=lambda _interval: 0.0,
    )
    return controller.reserve_launch()


_CONTROLLER_INIT_LOCK = threading.Lock()


def build_cpu_admission_controller(
    cfg: RunConfig, sample_path: Path | str | None
) -> CpuAdmissionController:
    """Build the run-wide controller from the fully resolved backend config."""
    host_cpu_gate = host_cpu_gate_enabled(cfg)
    global_slot_dir: str | Path | None = None
    global_slot_capacity = cfg.cpu_max_active
    if not host_cpu_gate:
        environment_type = cfg.harbor_environment_type.lower()
        if environment_type in {"e2b", "sandbox"}:
            tmp_root = Path(tempfile.gettempdir())
            variable, fallback = {
                "e2b": (
                    "RSIBENCH_E2B_SLOT_DIR",
                    str(tmp_root / "rsibench-e2b-active-slots"),
                ),
                "sandbox": (
                    "RSIBENCH_SANDBOX_SLOT_DIR",
                    str(tmp_root / "rsibench-sandbox-active-slots"),
                ),
            }[environment_type]
            global_slot_dir = os.environ.get(variable, fallback)
            capacity_variable = {
                "e2b": "RSIBENCH_E2B_MAX_ACTIVE",
                "sandbox": "RSIBENCH_SANDBOX_MAX_ACTIVE",
            }[environment_type]
            raw_capacity = os.environ.get(capacity_variable)
            if raw_capacity is not None:
                try:
                    global_slot_capacity = int(raw_capacity)
                except ValueError as exc:
                    raise ValueError(f"{capacity_variable} must be an integer") from exc
                if global_slot_capacity < 1:
                    raise ValueError(f"{capacity_variable} must be positive")
        elif environment_type == "docker":
            global_slot_dir = remote_docker_slot_dir()

    def optional_capacity(name: str) -> int | None:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return None
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer") from exc
        if value < 1:
            raise ValueError(f"{name} must be positive")
        return value

    provider_capacity = optional_capacity("RSIBENCH_PROVIDER_MAX_ACTIVE")
    harness_capacity = optional_capacity("RSIBENCH_HARNESS_MAX_ACTIVE")
    raw_provider_wait = os.environ.get(
        "RSIBENCH_PROVIDER_SLOT_MAX_WAIT_SECONDS", "72000"
    ).strip()
    try:
        provider_max_wait = float(raw_provider_wait)
    except ValueError as exc:
        raise ValueError(
            "RSIBENCH_PROVIDER_SLOT_MAX_WAIT_SECONDS must be numeric"
        ) from exc
    if provider_max_wait <= 0:
        raise ValueError(
            "RSIBENCH_PROVIDER_SLOT_MAX_WAIT_SECONDS must be positive"
        )
    return CpuAdmissionController(
        sample_path=sample_path,
        threshold=cfg.cpu_threshold,
        sample_interval=cfg.cpu_sample_interval,
        poll_interval=cfg.cpu_poll_interval,
        max_wait=cfg.cpu_max_wait,
        max_active=cfg.cpu_max_active,
        host_cpu_gate=host_cpu_gate,
        global_slot_dir=global_slot_dir,
        global_slot_capacity=global_slot_capacity,
        provider_slot_dir=(
            os.environ.get("RSIBENCH_PROVIDER_SLOT_DIR")
            if provider_capacity is not None
            else None
        ),
        provider_slot_capacity=provider_capacity,
        harness_slot_dir=(
            os.environ.get("RSIBENCH_HARNESS_SLOT_DIR")
            if harness_capacity is not None
            else None
        ),
        harness_slot_capacity=harness_capacity,
        provider_max_wait=provider_max_wait,
    )


def cpu_controller_for(cfg: RunConfig) -> CpuAdmissionController:
    """Return the run's shared controller, creating one for library callers."""
    controller = cfg._cpu_admission_controller
    if controller is not None:
        return controller
    with _CONTROLLER_INIT_LOCK:
        controller = cfg._cpu_admission_controller
        if controller is None:
            controller = build_cpu_admission_controller(cfg, None)
            cfg._cpu_admission_controller = controller
    return controller


__all__ = [
    "CpuAdmissionController",
    "CpuLaunchReservation",
    "LaunchReservation",
    "ModelAdmissionController",
    "ModelSlotReservation",
    "_model_pool_key",
    "append_cpu_sample",
    "build_cpu_admission_controller",
    "build_model_admission_controller",
    "choose_concurrency",
    "cpu_controller_for",
    "cpu_launch_allowed",
    "host_cpu_gate_enabled",
    "model_controller_for",
    "remote_docker_slot_dir",
    "reserve_launch_resources",
    "reserve_provider_grid_slot",
    "resolve_eval_workers",
    "sample_cpu_utilization",
]
