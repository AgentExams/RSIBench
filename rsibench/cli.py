"""RSIBench command-line interface.

    rsibench preflight --bench terminal --agent pi --model gpt-5 --dry-run
    rsibench run --bench terminal --agent pi --model gpt-5 --dry-run
    rsibench resume --run-id <run_id> --backend docker
    rsibench continue-steps --run-id <run_id> --from-step 3 --total-steps 5 --backend docker
    rsibench results --run <run_id> --format table
    rsibench ood --source-run <run_id> --model gpt-5 --agent pi --dry-run
    rsibench toolchain verify --agent all
    rsibench report <result.json>
"""

from __future__ import annotations

import argparse
import sys


def _cmd_report(args: argparse.Namespace) -> int:
    from .report import write_report

    out = write_report(args.results_json, args.out)
    print(f"wrote {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    from .cli_cmds import ood, preflight, results, resume, run_formal, toolchain

    parser = argparse.ArgumentParser(prog="rsibench", description=__doc__)
    parser.add_argument("--repo-root", default=".", help="benchmark repository root")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="run a formal RSI benchmark cell or suite")
    run_formal.add_formal_run_arguments(p_run)
    p_run.set_defaults(func=run_formal.cmd_run_formal)

    preflight.register_parser(sub)
    resume.register_parsers(sub)
    results.register_parser(sub)
    toolchain.register_parser(sub)
    ood.register_parser(sub)

    p_report = sub.add_parser("report", help="render a single run HTML report")
    p_report.add_argument("results_json", metavar="RESULT_JSON")
    p_report.add_argument("-o", "--out", default=None)
    p_report.set_defaults(func=_cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
