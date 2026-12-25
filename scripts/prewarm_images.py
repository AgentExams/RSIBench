#!/usr/bin/env python3
"""Prewarm immutable OCI images for Docker or E2B sandboxes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rsibench.image_prewarm import (  # noqa: E402
    DockerImageAdapter,
    E2BTemplateAdapter,
    ImagePrewarmAdapter,
    load_manifest,
    run_prewarm,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--readiness-manifest", type=Path, required=True)
    parser.add_argument(
        "--provider",
        choices=("docker", "e2b"),
        required=True,
        help="Sandbox image backend to prewarm.",
    )
    parser.add_argument("--docker-host", default=None)
    parser.add_argument("--sandbox-timeout", type=int, default=300)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.qualify and not args.submit:
        raise SystemExit("--qualify requires --submit")
    if args.sandbox_timeout < 60:
        raise SystemExit("--sandbox-timeout must be at least 60 seconds")
    adapter: ImagePrewarmAdapter
    if args.provider == "docker":
        adapter = DockerImageAdapter(docker_host=args.docker_host)
    else:
        adapter = E2BTemplateAdapter(provider_name="e2b")
    payload = run_prewarm(
        adapter=adapter,
        requests=load_manifest(args.manifest),
        state_path=args.state,
        readiness_path=args.readiness_manifest,
        submit=args.submit,
        qualify=args.qualify,
        retry_failed=args.retry_failed,
        sandbox_timeout=args.sandbox_timeout,
    )
    print(json.dumps(payload["summary"], sort_keys=True))
    print(f"readiness_manifest={args.readiness_manifest}")
    return int(args.submit and payload["summary"]["failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
