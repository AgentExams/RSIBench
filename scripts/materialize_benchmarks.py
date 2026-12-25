#!/usr/bin/env python3
"""Materialize frozen Harbor benchmark task packages for RSIBench.

Large upstream task payloads are intentionally excluded from Git; this script
reproduces the exact Harbor task directories expected by ``configs/bench/*.yaml``
from pinned public upstream sources and verifies them against the committed
frozen ``data/*/split.json`` files.

Usage:
    python scripts/materialize_benchmarks.py --bench all
    python scripts/materialize_benchmarks.py --bench crafted-swe
    python scripts/materialize_benchmarks.py --bench frontier --upstream /path/to/frontier-bench
    python scripts/materialize_benchmarks.py --bench all --check
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PROGRAMBENCH_VERIFIER_RUNTIME = (
    REPO_ROOT / "rsibench" / "runtime" / "programbench-verifier"
)

DEEPSWE_REPO = "https://github.com/datacurve-ai/deep-swe"
DEEPSWE_COMMIT = "e016041a6ccf8da29906afc9a3f5a8df940a1f78"

FRONTIER_REPO = "https://github.com/harbor-framework/frontier-bench"
FRONTIER_COMMIT = "eb4af26c249b5770e788aa9e3acd2f6ef21f50c2"

PROGRAMBENCH_REPO = "https://github.com/facebookresearch/programbench"
PROGRAMBENCH_COMMIT = "963063c9271cc40fa179977356782ea4582e0b0c"
PROGRAMBENCH_HF_REPO = "programbench/ProgramBench-Tests"
PROGRAMBENCH_HF_REV = "de0ddfb637590c7ecb54fa0b5301f6dc7dfbcee5"
PROGRAMBENCH_TAG = "task_cleanroom_v6"
PROGRAMBENCH_ADAPTER_VERSION = "rsibench-programbench-adapter-2.0"

TERMINAL_DATASET_REF = "terminal-bench/terminal-bench-2-1"

_PROGRAMBENCH_INSTRUCTION = """\
# ProgramBench task: rebuild this program from its binary + docs

You are given ONLY a compiled binary and its documentation, staged in this
container's `/workspace`. Your job is to architect and implement a COMPLETE
codebase that reproduces the original program's observable behavior.

Rules (enforced by the harness, not optional):
- You have NO internet access. Work entirely from what is in `/workspace`.
- This is execute-only reverse engineering from behavior + docs. Do NOT
  disassemble or decompile the provided binary to recover its source.
- Your submission is the ENTIRE codebase you produce under `/workspace`; it is
  packed and evaluated against a hidden test suite in a separate verifier.
- Your submission MUST include an executable `./compile.sh`. From a fresh copy
  of the submitted codebase, that script must build `./executable` in the
  workspace root. The verifier removes any prebuilt `./executable` before
  running `compile.sh`, and compilation runs without internet access.

Read the docs, probe the binary's behavior by running it, then implement.
"""


def _load_split_ids(split_path: Path) -> list[str]:
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    ids = [str(tid) for bucket in ("train", "test") for tid in payload.get(bucket, [])]
    if not ids:
        raise ValueError(f"split has no train/test task ids: {split_path}")
    return ids


def _toml_str(text: str, key: str) -> str | None:
    m = re.search(rf'^\s*{re.escape(key)}\s*=\s*"((?:[^"\\]|\\.)*)"', text, re.MULTILINE)
    return m.group(1) if m else None


def _normalize_task_name(toml_text: str, task_name: str) -> str:
    return re.sub(
        r'^(\s*name\s*=\s*)"(?:[^"\\]|\\.)*"',
        rf'\1"{task_name}"',
        toml_text,
        count=1,
        flags=re.MULTILINE,
    )


def _clone_pinned(repo_url: str, commit: str, dest: Path) -> None:
    subprocess.run(
        ["git", "clone", "--filter=blob:none", repo_url, str(dest)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(dest), "checkout", commit],
        check=True,
        capture_output=True,
        text=True,
    )


def _normalize_deepswe_patch_capture(script: str, base_commit: str) -> str:
    replacement = (
        "tmp_index=/tmp/rsibench-model-patch-index.$$\n"
        "trap 'rm -f \"$tmp_index\"' EXIT\n"
        f"GIT_INDEX_FILE=\"$tmp_index\" git read-tree {base_commit}\n"
        "GIT_INDEX_FILE=\"$tmp_index\" git add -A -- .\n"
        f"GIT_INDEX_FILE=\"$tmp_index\" git diff --cached --binary {base_commit} -- . "
        "> /logs/artifacts/model.patch\n"
    )
    pattern = (
        rf"git diff --binary {re.escape(base_commit)} HEAD "
        r"> /logs/artifacts/model\.patch[^\n]*\n"
    )
    normalized, count = re.subn(pattern, replacement, script, count=1)
    if count != 1:
        raise RuntimeError("upstream DeepSWE pre_artifacts.sh patch capture changed")
    return normalized


def materialize_deepswe(
    *, repo_root: Path = REPO_ROOT, upstream: Path | None = None
) -> list[str]:
    split_ids = _load_split_ids(repo_root / "data/deepswe/split.json")
    tasks_out = repo_root / "data/deepswe/tasks"
    tasks_out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="rsibench_deepswe_") as tmp:
        src_root = upstream if upstream is not None else Path(tmp) / "upstream"
        if upstream is None:
            _clone_pinned(DEEPSWE_REPO, DEEPSWE_COMMIT, src_root)
        upstream_tasks = src_root / "tasks"
        for task_id in split_ids:
            src = upstream_tasks / task_id
            if not (src / "task.toml").is_file():
                raise FileNotFoundError(f"DeepSWE task missing in upstream: {src}")
            dst = tasks_out / task_id
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            toml_path = dst / "task.toml"
            text = toml_path.read_text(encoding="utf-8")
            toml_path.write_text(_normalize_task_name(text, task_id), encoding="utf-8")
            base_commit = _toml_str(text, "base_commit_hash")
            pre_artifacts = dst / "pre_artifacts.sh"
            if base_commit and pre_artifacts.is_file():
                pre_artifacts.write_text(
                    _normalize_deepswe_patch_capture(
                        pre_artifacts.read_text(encoding="utf-8"), base_commit
                    ),
                    encoding="utf-8",
                )
    return split_ids


def materialize_frontier(
    *, repo_root: Path = REPO_ROOT, upstream: Path | None = None
) -> list[str]:
    split_ids = _load_split_ids(repo_root / "data/frontier-bench/split.json")
    tasks_out = repo_root / "data/frontier-bench/tasks"
    tasks_out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="rsibench_frontier_") as tmp:
        src_root = upstream if upstream is not None else Path(tmp) / "upstream"
        if upstream is None:
            _clone_pinned(FRONTIER_REPO, FRONTIER_COMMIT, src_root)
        upstream_tasks = src_root / "tasks"
        for task_id in split_ids:
            src = upstream_tasks / task_id
            if not (src / "task.toml").is_file():
                raise FileNotFoundError(f"Frontier-Bench task missing in upstream: {src}")
            dst = tasks_out / task_id
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            toml_path = dst / "task.toml"
            toml_path.write_text(
                _normalize_task_name(toml_path.read_text(encoding="utf-8"), task_id),
                encoding="utf-8",
            )
            if task_id == "vpp-loss-divergence":
                verifier = dst / "tests" / "test.sh"
                if verifier.is_file():
                    vtext = verifier.read_text(encoding="utf-8")
                    marker = 'ORIGINAL_MASTER_PORT="${MASTER_PORT:-}"\n'
                    if "export OMP_NUM_THREADS=1" not in vtext and vtext.count(marker) == 1:
                        thread_limit = (
                            "\nexport OMP_NUM_THREADS=1\n"
                            "export MKL_NUM_THREADS=1\n"
                            "export OPENBLAS_NUM_THREADS=1\n"
                        )
                        verifier.write_text(
                            vtext.replace(marker, marker + thread_limit),
                            encoding="utf-8",
                        )
    return split_ids


def _programbench_image(instance_id: str, tag: str) -> str:
    return f"programbench/{instance_id.replace('__', '_1776_')}:{tag}"


def _active_and_ignored(tests: dict[str, Any]) -> tuple[list[str], list[str], int]:
    branches = tests.get("branches") or {}
    active = [name for name, info in branches.items() if not info.get("ignored")]
    ignored: set[str] = set()
    n_active = 0
    for name in active:
        info = branches[name]
        skip = {t["name"] for t in (info.get("ignored_tests") or [])}
        for t in info.get("tests") or []:
            if t in skip:
                ignored.add(f"{name}/{t}")
            else:
                n_active += 1
    return active, sorted(ignored), n_active


def materialize_programbench(
    *, repo_root: Path = REPO_ROOT, upstream: Path | None = None
) -> list[str]:
    split_ids = _load_split_ids(repo_root / "data/programbench/split.json")
    tasks_out = repo_root / "data/programbench/tasks"
    tasks_out.mkdir(parents=True, exist_ok=True)
    verifier_runtime = repo_root / "rsibench/runtime/programbench-verifier"

    with tempfile.TemporaryDirectory(prefix="rsibench_programbench_") as tmp:
        src_root = upstream if upstream is not None else Path(tmp) / "upstream"
        if upstream is None:
            _clone_pinned(PROGRAMBENCH_REPO, PROGRAMBENCH_COMMIT, src_root)
        upstream_tasks = src_root / "src" / "programbench" / "data" / "tasks"
        for instance_id in split_ids:
            src = upstream_tasks / instance_id
            if not (src / "task.yaml").is_file():
                raise FileNotFoundError(f"ProgramBench task missing in upstream: {src}")
            dst = tasks_out / instance_id
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True)

            cfg = yaml.safe_load((src / "task.yaml").read_text(encoding="utf-8")) or {}
            tests = (
                json.loads((src / "tests.json").read_text(encoding="utf-8"))
                if (src / "tests.json").is_file()
                else {}
            )
            active, ignored, n_active = _active_and_ignored(tests)
            agent_image = _programbench_image(instance_id, PROGRAMBENCH_TAG)
            eval_image = _programbench_image(instance_id, PROGRAMBENCH_TAG)

            toml = f"""\
schema_version = "1.4"
[task]
name = "rsibench/{instance_id}"
description = "ProgramBench reverse-engineering task {instance_id}"

[[artifacts]]
source = "/workspace"
destination = "submission"
exclude = [".git", ".git/**", ".claude", ".claude/**", ".pi", ".pi/**"]

[environment]
docker_image = "{agent_image}"
network_mode = "public"
os = "linux"
workdir = "/workspace"
[verifier]
network_mode = "public"
environment_mode = "separate"
timeout_sec = 3600
[verifier.environment]
network_mode = "public"
os = "linux"
cpus = 4
memory_mb = 8192
workdir = "/workspace"
[verifier.environment.healthcheck]
command = "docker info >/dev/null"
interval_sec = 2
timeout_sec = 15
start_period_sec = 30
retries = 10
[metadata]
adapter_version = "{PROGRAMBENCH_ADAPTER_VERSION}"
language = "{cfg.get('language') or 'unknown'}"
difficulty = "{cfg.get('difficulty') or 'unknown'}"
repository = "{cfg.get('repository') or instance_id}"
base_commit = "{cfg.get('commit') or ''}"
eval_image = "{eval_image}"
hf_repo = "{PROGRAMBENCH_HF_REPO}"
hf_revision = "{PROGRAMBENCH_HF_REV}"
"""
            (dst / "task.toml").write_text(toml, encoding="utf-8")
            (dst / "instruction.md").write_text(_PROGRAMBENCH_INSTRUCTION, encoding="utf-8")
            (dst / "environment").mkdir()
            (dst / "environment" / ".gitkeep").write_text("", encoding="utf-8")
            tests_out = dst / "tests"
            tests_out.mkdir()
            verifier_spec = {
                "instance_id": instance_id,
                "eval_image": eval_image,
                "agent_image": agent_image,
                "hf_repo": PROGRAMBENCH_HF_REPO,
                "hf_revision": PROGRAMBENCH_HF_REV,
                "adapter_version": PROGRAMBENCH_ADAPTER_VERSION,
                "official_image_tag": PROGRAMBENCH_TAG,
                "active_branches": active,
                "ignored_tests": ignored,
                "n_active_tests": n_active,
                "eval_clean_hashes": cfg.get("eval_clean_hashes") or [],
            }
            (tests_out / "verifier_spec.json").write_text(
                json.dumps(verifier_spec, indent=2) + "\n", encoding="utf-8"
            )
            for fname in ("Dockerfile", "test.sh", "verify.py"):
                shutil.copy2(verifier_runtime / fname, tests_out / fname)
    return split_ids


def materialize_terminal(
    *, repo_root: Path = REPO_ROOT, upstream: Path | None = None
) -> list[str]:
    split_ids = _load_split_ids(
        repo_root / "data/terminal-bench-2-1/pass3_nonperfect37_split.json"
    )
    tasks_out = repo_root / "data/terminal-bench-2-1/tasks"
    tasks_out.mkdir(parents=True, exist_ok=True)

    if upstream is not None:
        source_base = upstream / "tasks" if (upstream / "tasks").is_dir() else upstream
        for task_id in split_ids:
            slug = task_id.removeprefix("terminal-bench-")
            src = source_base / slug
            if not (src / "task.toml").is_file():
                raise FileNotFoundError(f"Terminal-Bench task missing in upstream: {src}")
            dst = tasks_out / slug
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        return split_ids

    harbor = shutil.which("harbor")
    if not harbor:
        raise FileNotFoundError(
            "harbor CLI not found on PATH; install with `uv sync --extra harbor` "
            "or pass --upstream <local_terminal_bench_2_1_dir>"
        )
    with tempfile.TemporaryDirectory(prefix="rsibench_tb21_") as tmp:
        stage = Path(tmp) / "dataset"
        subprocess.run(
            [harbor, "datasets", "download", TERMINAL_DATASET_REF, "-o", str(stage)],
            check=True,
        )
        source_base = stage / "tasks" if (stage / "tasks").is_dir() else stage
        for task_id in split_ids:
            slug = task_id.removeprefix("terminal-bench-")
            src = source_base / slug
            if not (src / "task.toml").is_file():
                raise FileNotFoundError(f"Downloaded Terminal-Bench dataset missing {slug}")
            dst = tasks_out / slug
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
    return split_ids


def materialize_science(*, repo_root: Path = REPO_ROOT) -> list[str]:
    script = repo_root / "scripts" / "materialize_scienceagentbench.py"
    subprocess.run([sys.executable, str(script)], check=True)
    return _load_split_ids(repo_root / "data/scienceagentbench/split.json")


def check_benchmark(bench: str, *, repo_root: Path = REPO_ROOT) -> tuple[bool, str]:
    from rsibench.providers.harbor_local import HarborLocal

    mapping = {
        "terminal": (
            "data/terminal-bench-2-1/tasks",
            "data/terminal-bench-2-1/pass3_nonperfect37_split.json",
        ),
        "crafted-swe": ("data/deepswe/tasks", "data/deepswe/split.json"),
        "frontier": ("data/frontier-bench/tasks", "data/frontier-bench/split.json"),
        "repo-reconstruction": ("data/programbench/tasks", "data/programbench/split.json"),
        "science": ("data/scienceagentbench/tasks", "data/scienceagentbench/split.json"),
    }
    tasks_rel, split_rel = mapping[bench]
    tasks_dir = repo_root / tasks_rel
    split_ids = set(_load_split_ids(repo_root / split_rel))
    if not tasks_dir.is_dir():
        return False, f"{bench}: missing {tasks_rel}"
    found = {t.id for t in HarborLocal().tasks(root=tasks_dir)}
    missing = sorted(split_ids - found)
    if missing:
        return False, f"{bench}: missing {len(missing)}/{len(split_ids)} split tasks ({missing[:3]}...)"
    return True, f"{bench}: OK ({len(split_ids)}/{len(split_ids)} split tasks ready)"


ALL_HARBOR_BENCHES = (
    "terminal",
    "crafted-swe",
    "frontier",
    "repo-reconstruction",
    "science",
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--bench",
        choices=["all", *ALL_HARBOR_BENCHES],
        default="all",
        help="benchmark to materialize or check",
    )
    ap.add_argument(
        "--upstream",
        type=Path,
        default=None,
        help="optional local upstream checkout (for a single --bench)",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="verify materialized tasks against frozen splits without downloading",
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="repository root directory",
    )
    args = ap.parse_args(argv)
    targets = list(ALL_HARBOR_BENCHES) if args.bench == "all" else [args.bench]
    if args.upstream is not None and len(targets) != 1:
        ap.error("--upstream can only be used with a single --bench")

    if args.check:
        failed = False
        for bench in targets:
            ok, msg = check_benchmark(bench, repo_root=args.repo_root)
            print(msg)
            failed = failed or not ok
        return 1 if failed else 0

    for bench in targets:
        if bench == "crafted-swe":
            ids = materialize_deepswe(repo_root=args.repo_root, upstream=args.upstream)
        elif bench == "frontier":
            ids = materialize_frontier(repo_root=args.repo_root, upstream=args.upstream)
        elif bench == "repo-reconstruction":
            ids = materialize_programbench(repo_root=args.repo_root, upstream=args.upstream)
        elif bench == "terminal":
            ids = materialize_terminal(repo_root=args.repo_root, upstream=args.upstream)
        elif bench == "science":
            ids = materialize_science(repo_root=args.repo_root)
        else:
            raise ValueError(f"unsupported bench: {bench}")
        print(f"{bench}: materialized {len(ids)} frozen split tasks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
