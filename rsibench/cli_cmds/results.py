"""`rsibench results` subcommand."""

from __future__ import annotations

import argparse
from pathlib import Path


def register_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    p = sub.add_parser("results", help="view or export suite results")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--run")
    target.add_argument("--all", action="store_true")
    p.add_argument(
        "--match",
        default=None,
        help="with --all, include only suite ids starting with this prefix",
    )
    p.add_argument(
        "--format", choices=("table", "json", "csv"), default="table"
    )
    p.set_defaults(func=cmd_results)
    return p


def cmd_results(args: argparse.Namespace) -> int:
    from ..results import (
        collect_suite,
        format_results_csv,
        format_results_json,
        format_results_table,
        write_summaries,
    )

    root = Path(args.repo_root).resolve()
    if args.all:
        suites = sorted(path.parent for path in (root / "runs").glob("*/suite.json"))
        if args.match:
            suites = [suite for suite in suites if suite.name.startswith(args.match)]
        rows = [row for suite in suites for row in collect_suite(suite)]
    else:
        suite = Path(args.run)
        if not suite.is_absolute():
            suite = root / "runs" / suite
        rows = collect_suite(suite)
        if suite.is_dir():
            write_summaries(suite, rows)

    if args.format == "json":
        print(format_results_json(rows))
    elif args.format == "csv":
        print(format_results_csv(rows))
    else:
        print(format_results_table(rows))
    return 0
