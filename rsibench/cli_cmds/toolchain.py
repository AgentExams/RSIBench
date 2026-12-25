"""`rsibench toolchain` subcommand."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def register_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    p = sub.add_parser(
        "toolchain",
        help="install or verify pinned agent toolchains against toolchain.lock.json",
    )
    p.add_argument("action", choices=("install", "verify"))
    p.add_argument(
        "--agent",
        choices=("all", "pi", "claude-code", "codex"),
        default="all",
    )
    p.add_argument("--assets-dir", default=None)
    p.add_argument("--cache-root", default=None)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--no-controller", action="store_true")
    p.set_defaults(func=cmd_toolchain)
    return p


def cmd_toolchain(args: argparse.Namespace) -> int:
    from .. import toolchain

    root = Path(args.repo_root).resolve()
    agents = (
        sorted(toolchain.AGENT_COMPONENTS)
        if args.agent == "all"
        else [args.agent]
    )
    results: dict[str, Any] = {}
    try:
        for agent_name in agents:
            if args.action == "install":
                results[agent_name] = toolchain.ensure_for_agent(
                    root,
                    agent_name,
                    cache_root=args.cache_root,
                    offline=bool(args.offline),
                    include_controller=not bool(args.no_controller),
                    assets_dir=args.assets_dir,
                )
            else:
                results[agent_name] = toolchain.verify_offline(
                    root,
                    agent_name,
                    cache_root=args.cache_root,
                    assets_dir=args.assets_dir,
                    include_controller=not bool(args.no_controller),
                )
    except (toolchain.ToolchainError, OSError, ValueError) as exc:
        raise SystemExit(f"toolchain {args.action} failed: {exc}") from exc

    print(
        json.dumps(
            {
                "action": args.action,
                "agent": args.agent,
                "agents": results,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0
