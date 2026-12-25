"""`rsibench preflight` subcommand."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ._common import (
    catalog_root,
    ensure_parser_defaults,
    resolve_suite_backends,
    runtime_environment_name,
)


def add_preflight_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--agent", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--bench", default=None)
    p.add_argument("--backend", default=None)
    p.add_argument("--select", choices=("train", "self"), default="train")
    p.add_argument("--readiness", choices=("smoke",), default="formal")
    p.add_argument("--yes", action="store_true")
    p.add_argument(
        "--run-id",
        default=None,
        help="scope machine-readable preflight evidence to runs/<run-id>/preflight.json",
    )
    p.add_argument(
        "--output",
        default=None,
        help="write machine-readable JSON preflight evidence to PATH",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="print JSON preflight evidence to stdout",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print static preflight plan without API or E2B calls",
    )


def register_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    p = sub.add_parser(
        "preflight",
        help="validate selected endpoints, backends, agents, and benchmark packages",
    )
    add_preflight_arguments(p)
    p.set_defaults(func=cmd_preflight)
    return p


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _write_evidence(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_json_safe(report), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def cmd_preflight(args: argparse.Namespace) -> int:
    from ..catalog import ConfigCatalog
    from ..integrations.codex_transport import codex_uses_local_account
    from ..preflight.agent_preflight import (
        preflight_agent_harness,
        preflight_agent_runtime,
    )
    from ..preflight.bench_readiness import selected_bench_readiness_issues
    from ..preflight.docker_preflight import (
        preflight_docker_capacity,
        preflight_docker_endpoint,
        preflight_docker_verifier,
    )
    from ..preflight.e2b_preflight import (
        preflight_e2b_api_key,
        preflight_e2b_concurrent_capacity,
        preflight_e2b_endpoint,
    )
    from ..preflight.model_preflight import (
        PreflightResult,
        preflight_models,
        resolved_max_output_tokens,
    )
    from ..suite import expand_cells

    ensure_parser_defaults(args, add_preflight_arguments)
    if not hasattr(args, "repo_root"):
        args.repo_root = "."

    root = Path(args.repo_root).resolve()
    catalog = ConfigCatalog.load(catalog_root(root))
    try:
        cells = expand_cells(
            catalog,
            bench=args.bench,
            model=args.model,
            agent=args.agent,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    selected_benches = sorted({cell.bench for cell in cells})
    backend_name, backend_by_bench = resolve_suite_backends(
        catalog, args.backend, set(selected_benches)
    )
    readiness_mode = args.readiness or "formal"

    if args.dry_run:
        plan = {
            "schema_version": 1,
            "mode": "dry_run",
            "readiness": readiness_mode,
            "backend": backend_name,
            "cells": [
                {
                    "bench": cell.bench,
                    "model": cell.model,
                    "agent": cell.agent,
                    "backend": backend_by_bench[cell.bench].name,
                    "action": "static-check + backend-qualification",
                }
                for cell in cells
            ],
            "planned_cells": len(cells),
        }
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            print("DRY RUN preflight: no API or E2B calls will be made.")
            for row in plan["cells"]:
                print(
                    f"  {row['bench']}/{row['model']}/{row['agent']} "
                    f"backend={row['backend']} action={row['action']}"
                )
            print(f"Planned cells: {len(cells)}")
        return 0

    issues: list[str] = []
    readiness_issues = selected_bench_readiness_issues(
        root,
        [catalog.benches[name] for name in selected_benches],
        readiness=readiness_mode,
    )
    if readiness_issues:
        for bench_name, bench_problems in sorted(readiness_issues.items()):
            for problem in bench_problems:
                issues.append(f"bench {bench_name}: {problem}")
                if not args.json:
                    print(f"Benchmark readiness failure [{bench_name}]: {problem}")

    selected_models = sorted({cell.model for cell in cells})
    agents_by_model: dict[str, set[str]] = {}
    for cell in cells:
        agents_by_model.setdefault(cell.model, set()).add(cell.agent)

    local_codex_models = {
        name
        for name, agents in agents_by_model.items()
        if agents == {"codex"} and codex_uses_local_account()
    }
    if codex_uses_local_account() and local_codex_models != set(selected_models):
        issues.append(
            "RSIBENCH_CODEX_AUTH_MODE=chatgpt is valid only when every selected agent is codex"
        )

    claude_code_models = {
        name
        for name, agents in agents_by_model.items()
        if agents == {"claude-code"}
    }
    configured_models = [
        catalog.models[name]
        for name in selected_models
        if name not in local_codex_models
    ]
    model_results: dict[str, PreflightResult] = {
        name: PreflightResult(name, True, "") for name in local_codex_models
    }
    if configured_models:
        model_results.update(
            preflight_models(
                configured_models,
                claude_code_models=claude_code_models if claude_code_models else (),
            )
        )
    for name, res in sorted(model_results.items()):
        if not res.ok:
            issues.append(f"model {name}: {res.error}")
            if not args.json:
                print(f"Model preflight failure [{name}]: {res.error}")

    env_types = {
        runtime_environment_name(backend_by_bench[name]) for name in selected_benches
    }
    backend_report: dict[str, Any] = {}

    if "e2b" in env_types:
        key_res = preflight_e2b_api_key()
        e2b_info: dict[str, Any] = {"api_key_ok": key_res.ok, "error": key_res.error}
        if not key_res.ok:
            issues.append(f"e2b: {key_res.error}")
            if not args.json:
                print(f"E2B preflight failure: {key_res.error}")
        else:
            e2b_benches = [
                b
                for b in selected_benches
                if runtime_environment_name(backend_by_bench[b]) == "e2b"
            ]
            slot_count = max(
                1,
                max(
                    int(backend_by_bench[b].cpu_max_active or 1)
                    for b in e2b_benches
                ),
            )
            cap_res = preflight_e2b_concurrent_capacity(slot_count=slot_count)
            e2b_info["capacity"] = {
                "ok": cap_res.ok,
                "error": cap_res.error,
                "metrics": asdict(cap_res.metrics) if cap_res.metrics else None,
            }
            if not cap_res.ok:
                issues.append(f"e2b capacity: {cap_res.error}")
                if not args.json:
                    print(f"E2B capacity preflight failure: {cap_res.error}")
            e2b_models = sorted(
                {
                    cell.model
                    for cell in cells
                    if cell.bench in e2b_benches and model_results[cell.model].ok
                }
            )
            e2b_info["endpoints"] = {}
            for model_name in e2b_models:
                model_cfg = catalog.models[model_name]
                ep_res = preflight_e2b_endpoint(
                    model_cfg.resolve_endpoint(),
                    max_output_tokens=resolved_max_output_tokens(model_cfg),
                )
                e2b_info["endpoints"][model_name] = {
                    "ok": ep_res.ok,
                    "error": ep_res.error,
                }
                if not ep_res.ok:
                    issues.append(f"e2b endpoint {model_name}: {ep_res.error}")
                    if not args.json:
                        print(f"E2B endpoint preflight failure [{model_name}]: {ep_res.error}")
        backend_report["e2b"] = e2b_info

    if "docker" in env_types:
        cap = preflight_docker_capacity()
        ver = preflight_docker_verifier()
        docker_info: dict[str, Any] = {
            "capacity": asdict(cap),
            "verifier": asdict(ver),
            "endpoints": {},
        }
        if not cap.ok:
            detail = "; ".join(cap.errors) if cap.errors else "docker capacity check failed"
            issues.append(f"docker capacity: {detail}")
            if not args.json:
                print(f"Docker capacity preflight failure: {detail}")
        if not ver.ok:
            issues.append(f"docker verifier: {ver.error}")
            if not args.json:
                print(f"Docker verifier preflight failure: {ver.error}")
        if cap.ok:
            docker_models = sorted(
                {
                    cell.model
                    for cell in cells
                    if runtime_environment_name(backend_by_bench[cell.bench]) == "docker"
                    and model_results[cell.model].ok
                }
            )
            for model_name in docker_models:
                model_cfg = catalog.models[model_name]
                ep_res = preflight_docker_endpoint(
                    model_name,
                    model_cfg.resolve_endpoint(),
                    max_output_tokens=resolved_max_output_tokens(model_cfg),
                )
                docker_info["endpoints"][model_name] = {
                    "ok": ep_res.ok,
                    "error": ep_res.error,
                }
                if not ep_res.ok:
                    issues.append(f"docker endpoint {model_name}: {ep_res.error}")
                    if not args.json:
                        print(f"Docker endpoint preflight failure [{model_name}]: {ep_res.error}")
        backend_report["docker"] = docker_info

    agent_report: dict[str, Any] = {"harness": {}, "runtime": {}}
    for agent_name in sorted({cell.agent for cell in cells}):
        harness_res = preflight_agent_harness(root, agent=agent_name)
        agent_report["harness"][agent_name] = {
            "ok": harness_res.ok,
            "errors": list(harness_res.errors),
            "lock_sha256": harness_res.lock_sha256,
            "harness_dir": harness_res.harness_dir,
        }
        if not harness_res.ok:
            detail = "; ".join(harness_res.errors)
            issues.append(f"agent harness {agent_name}: {detail}")
            if not args.json:
                print(f"Agent harness preflight failure [{agent_name}]: {detail}")

    if not issues and len(env_types) == 1:
        runtime_backend = next(iter(env_types))
        for model_name, agent_name in sorted({(cell.model, cell.agent) for cell in cells}):
            rt_res = preflight_agent_runtime(
                root, model=model_name, agent=agent_name, backend=runtime_backend
            )
            agent_report["runtime"][f"{model_name}/{agent_name}"] = asdict(rt_res)
            if not rt_res.ok:
                issues.append(f"agent runtime {model_name}/{agent_name}: {rt_res.error}")
                if not args.json:
                    print(
                        f"Agent qualification failed [{model_name}/{agent_name}]: "
                        f"{rt_res.error}"
                    )
            elif not args.json:
                print(
                    f"Agent qualification passed: {model_name}/{agent_name} "
                    f"reward={rt_res.reward:.1f} tokens={rt_res.tokens}"
                )

    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ok": not issues,
        "readiness": readiness_mode,
        "backend": backend_name,
        "cells": [
            {
                "bench": cell.bench,
                "model": cell.model,
                "agent": cell.agent,
                "backend": backend_by_bench[cell.bench].name,
            }
            for cell in cells
        ],
        "bench_readiness_issues": readiness_issues,
        "models": {name: asdict(res) for name, res in sorted(model_results.items())},
        "backends": backend_report,
        "agents": agent_report,
        "issues": issues,
    }

    evidence_path: Path | None = None
    if args.output:
        evidence_path = Path(args.output)
    elif args.run_id:
        evidence_path = root / "runs" / str(args.run_id) / "preflight.json"
    if evidence_path is not None:
        _write_evidence(evidence_path, report)

    if args.json:
        print(json.dumps(_json_safe(report), indent=2))
    elif not issues:
        print(
            f"Preflight passed for {len(cells)} cell(s) across "
            f"{len(selected_benches)} benchmark(s)."
        )
    else:
        print(f"Preflight failed with {len(issues)} issue(s).")
    return 0 if not issues else 2
