#!/usr/bin/env python3
"""Serve the official EdgeBench judge with Docker, E2B, or Kubernetes sandboxes.

Task sandboxes only receive ``RSIBENCH_EDGEBENCH_JUDGE_URL`` and never hold
cloud credentials. Start this service on a controller or dedicated judge host:

    python scripts/edgebench_serve_judge.py --backend docker --port 8080
    python scripts/edgebench_serve_judge.py --backend e2b --port 8080
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_DEFAULT_TASKS = _REPO / "data" / "edgebench" / "tasks"
_DEFAULT_E2B_SANDBOX_TIMEOUT = 9000
_DEFAULT_JUDGE_TIMEOUT_CAP = 3600


def _require_grading_signal(report):
    """Reject SForge's otherwise-valid empty report after an internal failure."""
    if (
        getattr(report, "score", None) is None
        and int(getattr(report, "total_tests", 0) or 0) == 0
        and not getattr(report, "summary", None)
    ):
        detail = str(getattr(report, "raw_output", "") or "unknown judge failure")
        raise RuntimeError(f"judge produced no grading signal: {detail[:2000]}")
    return report


def _capped_judge_timeout(task_spec, requested: int | None, cap: int) -> int:
    declared = int(requested or task_spec.judge.eval_timeout)
    return min(declared, cap)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument(
        "--tasks-dir",
        default=str(_DEFAULT_TASKS),
        help="vendored EdgeBench tasks dir (holds BENCHMARK.yaml + *.json)",
    )
    ap.add_argument(
        "--backend", choices=["docker", "e2b", "k8s"], default="docker"
    )
    ap.add_argument(
        "--e2b-sandbox-timeout",
        type=int,
        default=int(
            os.environ.get(
                "RSIBENCH_EDGEBENCH_JUDGE_SANDBOX_TIMEOUT",
                _DEFAULT_E2B_SANDBOX_TIMEOUT,
            )
        ),
        help=(
            "E2B judge sandbox lifetime in seconds; must exceed "
            "--judge-timeout-cap"
        ),
    )
    ap.add_argument(
        "--judge-timeout-cap",
        type=int,
        default=int(
            os.environ.get(
                "RSIBENCH_EDGEBENCH_JUDGE_TIMEOUT_CAP",
                _DEFAULT_JUDGE_TIMEOUT_CAP,
            )
        ),
        help="pre-registered per-submission judge cap in seconds",
    )
    ap.add_argument(
        "--strip-prefix",
        default="",
        help="optional ingress path prefix removed before SForge routing",
    )
    args = ap.parse_args(argv)

    tasks_dir = Path(args.tasks_dir).resolve()
    if not (tasks_dir / "BENCHMARK.yaml").is_file():
        print(
            f"REFUSING to start: {tasks_dir} has no BENCHMARK.yaml -- point "
            "--tasks-dir at data/edgebench/tasks.",
            file=sys.stderr,
            flush=True,
        )
        return 2

    os.environ.setdefault("SFORGE_BACKEND", args.backend)
    os.environ["SFORGE_TASKS_DIR"] = str(tasks_dir)

    try:
        import sforge.harness.judge_server as judge_server
        import uvicorn
        from sforge.harness.config import load_config
    except Exception as exc:  # pragma: no cover - import env dependent
        print(
            f"sforge/uvicorn not importable ({type(exc).__name__}: {exc}); "
            "install with `uv sync --extra sforge`.",
            file=sys.stderr,
            flush=True,
        )
        return 3

    config_backend = "docker" if args.backend == "e2b" else args.backend
    config = load_config({"tasks_dir": tasks_dir, "backend": config_backend})
    if args.backend == "e2b":
        from rsibench.integrations.sforge_e2b_backend import E2BBackend

        if args.e2b_sandbox_timeout <= args.judge_timeout_cap:
            print(
                "REFUSING to start: --e2b-sandbox-timeout must exceed the "
                "configured --judge-timeout-cap",
                file=sys.stderr,
                flush=True,
            )
            return 2
        judge_server.create_backend_from_config = lambda _config: E2BBackend(
            timeout=args.e2b_sandbox_timeout
        )

    official_judge_submission = judge_server.judge_submission

    def fail_closed_judge_submission(*submission_args, **submission_kwargs):
        task_spec = submission_kwargs.get("task_spec")
        if task_spec is None and submission_args:
            task_spec = submission_args[0]
        if task_spec is None:
            raise RuntimeError("judge submission is missing task_spec")
        kwargs = dict(submission_kwargs)
        kwargs["timeout"] = _capped_judge_timeout(
            task_spec, kwargs.get("timeout"), args.judge_timeout_cap
        )
        return _require_grading_signal(
            official_judge_submission(*submission_args, **kwargs)
        )

    judge_server.judge_submission = fail_closed_judge_submission
    app = judge_server.create_app(config)

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "backend": args.backend,
            "e2b_sandbox_timeout": (
                args.e2b_sandbox_timeout if args.backend == "e2b" else None
            ),
            "judge_timeout_cap": args.judge_timeout_cap,
        }

    prefix = "/" + args.strip_prefix.strip("/") if args.strip_prefix else ""
    if prefix:
        inner = app

        async def strip_prefix_app(scope, receive, send):
            if scope["type"] == "http" and scope.get("path", "").startswith(prefix):
                scope = dict(scope)
                scope["path"] = scope["path"][len(prefix) :] or "/"
                scope["raw_path"] = scope["path"].encode()
            await inner(scope, receive, send)

        app = strip_prefix_app

    print(
        f"EdgeBench judge listening on {args.host}:{args.port} "
        f"(backend={args.backend}, tasks_dir={tasks_dir})",
        flush=True,
    )
    print(
        f"  export RSIBENCH_EDGEBENCH_JUDGE_URL=http://<judge-host>:{args.port}",
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
