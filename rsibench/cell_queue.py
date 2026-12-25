"""Bounded sliding-window launcher for formal benchmark cells."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path


QUEUE_SCHEMA_VERSION = 1


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_manifest(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_manifest(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != QUEUE_SCHEMA_VERSION:
        raise ValueError(f"invalid cell queue manifest: {path}")
    jobs = value.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError(f"cell queue has no jobs: {path}")
    return value


def run_queue(path: Path, *, poll_seconds: float = 5.0) -> int:
    manifest = load_manifest(path)
    maximum = int(manifest["max_active_cells"])
    if maximum < 1:
        raise ValueError("max_active_cells must be positive")
    jobs = manifest["jobs"]
    assert isinstance(jobs, list)
    stop_on_failure = bool(manifest.get("stop_on_failure", False))
    active: dict[int, subprocess.Popen[bytes]] = {}
    manifest["queue_pid"] = os.getpid()
    manifest["status"] = "running"
    manifest["started_at"] = _now()
    write_manifest(path, manifest)

    while True:
        for index, process in tuple(active.items()):
            returncode = process.poll()
            if returncode is None:
                continue
            job = jobs[index]
            assert isinstance(job, dict)
            job["returncode"] = returncode
            job["ended_at"] = _now()
            job["status"] = "completed" if returncode == 0 else "failed"
            if returncode != 0 and stop_on_failure:
                for pending in jobs:
                    if isinstance(pending, dict) and pending.get("status") == "queued":
                        pending["status"] = "cancelled"
                        pending["ended_at"] = _now()
                        pending["returncode"] = -15
                        pending["stop_reason"] = "fail-fast: preceding cell failed"
            del active[index]
            write_manifest(path, manifest)

        for index, job in enumerate(jobs):
            if len(active) >= maximum:
                break
            if not isinstance(job, dict) or job.get("status") != "queued":
                continue
            command = job.get("command")
            if not isinstance(command, list) or not all(
                isinstance(item, str) for item in command
            ):
                raise ValueError(f"cell queue job {index} has an invalid command")
            log_path = Path(str(job["log"]))
            pid_path = Path(str(job["pid_file"]))
            log_path.parent.mkdir(parents=True, exist_ok=True)
            pid_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("ab", buffering=0) as output:
                process = subprocess.Popen(
                    command,
                    cwd=str(manifest["repo_root"]),
                    env=os.environ.copy(),
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            pid_path.write_text(f"{process.pid}\n", encoding="utf-8")
            job["pid"] = process.pid
            job["status"] = "running"
            job["started_at"] = _now()
            active[index] = process
            write_manifest(path, manifest)

        terminal = {"completed", "failed", "cancelled"}
        if not active and all(
            isinstance(job, dict) and job.get("status") in terminal for job in jobs
        ):
            failed = sum(
                isinstance(job, dict) and job.get("status") in {"failed", "cancelled"}
                for job in jobs
            )
            manifest["status"] = "completed" if failed == 0 else "completed_with_failures"
            manifest["failed_cells"] = failed
            manifest["ended_at"] = _now()
            write_manifest(path, manifest)
            return 0 if failed == 0 else 1
        time.sleep(poll_seconds)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--manifest", type=Path, required=True)
    result.add_argument("--poll-seconds", type=float, default=5.0)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.poll_seconds <= 0:
        raise SystemExit("--poll-seconds must be positive")
    try:
        return run_queue(args.manifest.resolve(), poll_seconds=args.poll_seconds)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"cell queue failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
