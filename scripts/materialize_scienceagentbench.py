#!/usr/bin/env python3
"""Materialize the frozen ScienceAgentBench 12/12 task packages.

The task payload is about 463 MiB uncompressed, so it is intentionally not
stored in Git. Every selected package is downloaded from an immutable Harbor
version and verified against the checked-in logical tree digest before it is
made visible under ``data/scienceagentbench/tasks``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT = ROOT / "data/scienceagentbench/split.json"
DEFAULT_MANIFEST = ROOT / "data/scienceagentbench/packages.json"
DEFAULT_TASKS = ROOT / "data/scienceagentbench/tasks"


@dataclass(frozen=True)
class Package:
    task_id: str
    package: str
    ref: str
    sha256: str


def tree_sha256(root: Path) -> str:
    """Return RSIBench's path-independent logical file-tree digest."""
    if not root.is_dir():
        raise ValueError(f"task package directory is missing: {root}")
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"task package is empty: {root}")
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def load_packages(split_path: Path, manifest_path: Path) -> list[Package]:
    try:
        split = json.loads(split_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid ScienceAgentBench split {split_path}: {exc}") from exc
    if not isinstance(split, dict) or set(split) != {"_meta", "train", "test"}:
        raise ValueError("ScienceAgentBench split must contain _meta/train/test")
    selected = [str(value) for bucket in ("train", "test") for value in split[bucket]]
    if len(selected) != 24 or len(set(selected)) != 24:
        raise ValueError("ScienceAgentBench frozen split must select 24 unique tasks")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"invalid ScienceAgentBench package manifest {manifest_path}: {exc}"
        ) from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "1.0":
        raise ValueError("unsupported ScienceAgentBench package manifest schema")
    template = manifest.get("task_ref_template")
    raw_packages = manifest.get("packages")
    if not isinstance(template, str) or not isinstance(raw_packages, dict):
        raise ValueError("invalid ScienceAgentBench package manifest")
    if set(raw_packages) != set(selected):
        missing = sorted(set(selected) - set(raw_packages))
        extra = sorted(set(raw_packages) - set(selected))
        raise ValueError(f"package manifest/split drift: missing={missing}, extra={extra}")

    packages: list[Package] = []
    for task_id in selected:
        value = raw_packages[task_id]
        package = value.get("package") if isinstance(value, dict) else None
        sha256 = value.get("sha256") if isinstance(value, dict) else None
        if not isinstance(package, str) or not package:
            raise ValueError(f"invalid package name for {task_id}")
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise ValueError(f"invalid package digest for {task_id}")
        packages.append(
            Package(
                task_id=task_id,
                package=package,
                ref=template.format(package=package),
                sha256=sha256,
            )
        )
    return packages


def verify_package(package: Package, path: Path) -> None:
    actual = tree_sha256(path)
    if actual != package.sha256:
        raise ValueError(
            f"digest mismatch for {package.task_id}: expected {package.sha256}, got {actual}"
        )


def _download_one(harbor: str, package: Package, tasks_root: Path) -> str:
    destination = tasks_root / package.package
    if destination.is_dir():
        verify_package(package, destination)
        return "verified"
    if destination.exists():
        raise ValueError(f"package destination is not a directory: {destination}")

    tasks_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{package.package}-", dir=tasks_root.parent
    ) as temporary:
        staging = Path(temporary)
        completed = subprocess.run(
            [
                harbor,
                "download",
                package.ref,
                "--output-dir",
                str(staging),
                "--export",
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if completed.returncode != 0:
            tail = "\n".join(completed.stdout.splitlines()[-12:])
            raise RuntimeError(f"Harbor download failed for {package.ref}:\n{tail}")
        downloaded = staging / package.package
        if not downloaded.is_dir():
            raise RuntimeError(
                f"Harbor download for {package.ref} did not produce {package.package}"
            )
        verify_package(package, downloaded)
        try:
            os.replace(downloaded, destination)
        except OSError:
            if not destination.is_dir():
                raise
            verify_package(package, destination)
    return "downloaded"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--tasks-root", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--harbor", default="harbor")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")

    try:
        packages = load_packages(args.split.resolve(), args.manifest.resolve())
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    tasks_root = args.tasks_root.resolve()
    if args.verify_only:
        try:
            for package in packages:
                verify_package(package, tasks_root / package.package)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(f"verified {len(packages)} ScienceAgentBench packages in {tasks_root}")
        return 0

    harbor = shutil.which(args.harbor)
    if harbor is None:
        raise SystemExit(
            "Harbor CLI is unavailable; install the locked RSIBench dependencies "
            "before materializing ScienceAgentBench"
        )
    counts = {"downloaded": 0, "verified": 0}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(_download_one, harbor, package, tasks_root): package
            for package in packages
        }
        for future in concurrent.futures.as_completed(futures):
            package = futures[future]
            status = future.result()
            counts[status] += 1
            print(f"{status}: {package.task_id}", flush=True)
    print(
        f"ScienceAgentBench ready: 12 train / 12 test "
        f"({counts['downloaded']} downloaded, {counts['verified']} reused)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
