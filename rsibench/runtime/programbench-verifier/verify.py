#!/usr/bin/env python3
"""Fail-closed Harbor adapter for the pinned official ProgramBench evaluator."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any


class VerifierInfrastructureError(RuntimeError):
    """The official evaluator could not produce a complete score."""


_EXCLUDED_PARTS = frozenset({".git", ".claude", ".pi"})


def _archive_submission(source: Path, destination: Path) -> None:
    if not source.is_dir():
        raise VerifierInfrastructureError(
            f"Harbor did not transfer the submission artifact: {source}"
        )
    symlinks = [path for path in source.rglob("*") if path.is_symlink()]
    if symlinks:
        raise VerifierInfrastructureError(
            "submission artifact contains symlinks, which are not accepted"
        )
    files = [
        path for path in source.rglob("*")
        if path.is_file() and not (_EXCLUDED_PARTS & set(path.relative_to(source).parts))
    ]
    if not files:
        raise VerifierInfrastructureError("submission artifact contains no files")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination, "w:gz") as archive:
        for path in sorted(files):
            archive.add(path, arcname=path.relative_to(source).as_posix())


def _hf_home(submission: Path, work_dir: Path) -> Path:
    configured = os.environ.get("RSIBENCH_PROGRAMBENCH_HF_HOME", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    for parent in submission.resolve().parents:
        if parent.name == "trials":
            return parent.parent / "_programbench_hf_cache"
    return work_dir.resolve().parent / "_programbench_hf_cache"


def _official_result(eval_json: Path, instance_id: str) -> tuple[float, dict[str, Any]]:
    if not eval_json.is_file():
        raise VerifierInfrastructureError(
            f"official evaluator produced no result file: {eval_json}"
        )
    try:
        from programbench.eval.eval import EvaluationResult
        from programbench.submission import benchmark_instances, score_instance
        from programbench.utils.load_data import get_active_branches, get_ignored_tests
    except ImportError as exc:
        raise VerifierInfrastructureError(
            f"pinned ProgramBench runtime is unavailable: {exc}"
        ) from exc

    instances = benchmark_instances()
    instance = instances.get(instance_id)
    if instance is None:
        raise VerifierInfrastructureError(
            f"instance {instance_id!r} is absent from the pinned ProgramBench release"
        )
    try:
        result = EvaluationResult.model_validate_json(eval_json.read_text())
        filtered = result.for_branches(
            get_active_branches(instance)
        ).without_ignored(get_ignored_tests(instance))
        score = float(score_instance(eval_json, instance))
    except Exception as exc:  # official parser/scorer is the authority
        raise VerifierInfrastructureError(
            f"official ProgramBench result could not be scored: {type(exc).__name__}: {exc}"
        ) from exc
    return score, {
        "error_code": filtered.error_code,
        "error_details": filtered.error_details,
        "test_branch_errors": {
            branch: [error.model_dump() for error in errors]
            for branch, errors in filtered.test_branch_errors.items()
        },
        "warnings": list(filtered.warnings),
        "n_system_errors": filtered.n_system_errors,
        "passed_valid": filtered.n_resolved,
        "total_valid": len(filtered),
    }


def verify(
    *, spec_path: Path, submission: Path, work_dir: Path,
    reward_file: Path, report_file: Path,
) -> dict[str, Any]:
    spec = json.loads(spec_path.read_text())
    instance_id = str(spec["instance_id"])
    expected_total = int(spec["n_active_tests"])
    revision = str(spec["hf_revision"])

    if work_dir.exists():
        shutil.rmtree(work_dir)
    run_dir = work_dir / "run"
    instance_dir = run_dir / instance_id
    archive = instance_dir / "submission.tar.gz"
    _archive_submission(submission, archive)

    env = dict(os.environ)
    env["PROGRAMBENCH_HF_REVISION"] = revision
    hf_home = _hf_home(submission, work_dir)
    hf_home.mkdir(parents=True, exist_ok=True)
    env["HF_HOME"] = str(hf_home)
    env["HF_XET_CACHE"] = str(hf_home / "xet")
    command = [
        "programbench", "eval", str(run_dir), "--workers", "1",
        "--branch-workers", "1", "--docker-cpus", "4",
        "--branch-retries", "1", "--force",
        "--image-tag", str(spec["official_image_tag"]),
    ]
    process = subprocess.run(
        command, env=env, text=True, capture_output=True, timeout=3500,
        check=False,
    )
    eval_json = instance_dir / f"{instance_id}.eval.json"
    score, detail = _official_result(eval_json, instance_id)
    if detail["total_valid"] != expected_total:
        raise VerifierInfrastructureError(
            "official evaluator returned an incomplete denominator: "
            f"expected {expected_total}, got {detail['total_valid']}"
        )
    if not 0.0 <= score <= 1.0:
        raise VerifierInfrastructureError(f"official score is out of range: {score}")

    report = {
        "adapter_version": spec["adapter_version"],
        "instance_id": instance_id,
        "hf_revision": revision,
        "official_image_tag": spec["official_image_tag"],
        "hf_home": str(hf_home),
        "gate_reward": score,
        "official_resolved": score == 1.0,
        "almost_resolved": score >= 0.95,
        "evaluator_returncode": process.returncode,
        "evaluator_stdout_tail": process.stdout[-8000:],
        "evaluator_stderr_tail": process.stderr[-8000:],
        **detail,
    }
    reward_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    reward_file.write_text(f"{score:.12g}\n")
    report_file.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--submission", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--reward-file", required=True, type=Path)
    parser.add_argument("--report-file", required=True, type=Path)
    args = parser.parse_args()
    try:
        verify(
            spec_path=args.spec, submission=args.submission,
            work_dir=args.work_dir, reward_file=args.reward_file,
            report_file=args.report_file,
        )
    except VerifierInfrastructureError as exc:
        print(f"ProgramBench verifier infrastructure failure: {exc}", flush=True)
        return 3
    except subprocess.TimeoutExpired as exc:
        print(f"ProgramBench official evaluator timeout: {exc}", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
