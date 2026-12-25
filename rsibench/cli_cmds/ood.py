"""`rsibench ood` subcommand."""

from __future__ import annotations

import argparse


def add_ood_arguments(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument("--source-run", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--agent", required=True)
    p.add_argument("--source-bench", action="append", default=None)
    p.add_argument("--target-bench", action="append", default=None)
    p.add_argument("--backend", default="auto")
    p.add_argument("--readiness", choices=("smoke",), default="formal")
    p.add_argument("--test-rollouts-per-task", type=int, default=None)
    p.add_argument("--max-parallel", type=int, default=1)
    p.add_argument("--shuffle-seed", type=int, default=42)
    p.add_argument("--run-id", default=None)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the static OOD matrix without source-suite, API, E2B, or run access",
    )
    p.set_defaults(split_file=None)
    return p


def register_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    p = sub.add_parser(
        "ood",
        help="evaluate each frozen source-bench best harness on target benches",
    )
    add_ood_arguments(p)
    p.set_defaults(func=cmd_ood)
    return p


def cmd_ood(args: argparse.Namespace) -> int:
    from ..ood import run_ood
    from ._common import ensure_parser_defaults

    ensure_parser_defaults(args, add_ood_arguments)
    if not hasattr(args, "repo_root"):
        args.repo_root = "."

    return int(run_ood(args))
