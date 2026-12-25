"""Lifecycle manager for the official local-Docker SForge judge."""

from __future__ import annotations

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows controller import safety
    fcntl = None  # type: ignore[assignment]
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_PORT = 60002


def _is_sforge_openapi(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    info = value.get("info")
    paths = value.get("paths")
    return (
        isinstance(info, dict)
        and info.get("title") == "SForge Judge"
        and isinstance(paths, dict)
        and "/api/v1/submit" in paths
        and "/api/v1/result/{submission_id}" in paths
    )


def _container_judge_host() -> str:
    configured = os.environ.get("RSIBENCH_DOCKER_JUDGE_HOST", "").strip()
    if configured:
        return configured
    if os.environ.get("DOCKER_HOST", "").strip().lower().startswith("tcp://"):
        raise RuntimeError(
            "remote Docker requires RSIBENCH_DOCKER_JUDGE_HOST set to the "
            "controller IP reachable from work containers"
        )
    return "host.docker.internal"


def _ready(port: int) -> bool:
    try:
        with urllib.request.urlopen(  # noqa: S310 - loopback readiness probe
            f"http://127.0.0.1:{port}/openapi.json", timeout=2
        ) as response:
            return response.status == 200 and _is_sforge_openapi(
                json.loads(response.read())
            )
    except (OSError, ValueError, urllib.error.URLError):
        return False


def ensure_local_judge(
    tasks_dir: Path | str,
    *,
    state_dir: Path | str,
    port: int | None = None,
    wait_seconds: int = 60,
) -> str:
    """Start one detached official Docker judge and return its container URL."""
    tasks_dir = Path(tasks_dir).resolve()
    state_dir = Path(state_dir).resolve() / "judge"
    state_dir.mkdir(parents=True, exist_ok=True)
    port = int(port or os.environ.get("RSIBENCH_EDGEBENCH_JUDGE_PORT", DEFAULT_PORT))
    if not (tasks_dir / "BENCHMARK.yaml").is_file():
        raise RuntimeError(f"invalid EdgeBench tasks directory: {tasks_dir}")

    lock_path = state_dir / f"port-{port}.lock"
    with lock_path.open("a+") as lock:
        if fcntl is not None:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not _ready(port):
            root = Path(__file__).resolve().parents[2]
            command = [
                sys.executable,
                str(root / "scripts" / "edgebench_serve_judge.py"),
                "--host", "0.0.0.0",
                "--port", str(port),
                "--tasks-dir", str(tasks_dir),
                "--backend", "docker",
            ]
            log_path = state_dir / f"port-{port}.log"
            with log_path.open("ab", buffering=0) as log:
                process = subprocess.Popen(  # noqa: S603 - fixed local command
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )
            (state_dir / f"port-{port}.pid").write_text(
                f"{process.pid}\n", encoding="utf-8"
            )

        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if _ready(port):
                return f"http://{_container_judge_host()}:{port}"
            time.sleep(1)
    raise RuntimeError(
        f"SForge judge did not become ready on port {port}; "
        f"inspect {state_dir / f'port-{port}.log'}"
    )
