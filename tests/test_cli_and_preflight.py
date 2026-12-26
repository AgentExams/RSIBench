"""Tests for formal + legacy CLI routing, preflight fail-closed checks, results, toolchain, and symmetry guards."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import pytest

from rsibench.cli import build_parser, main
from rsibench.ledger import Ledger
from rsibench.preflight.model_preflight import PreflightResult
from rsibench.types import Evaluation, GuardReport, ProposalOutcome, RoundRecord, TaskScore


REPO_ROOT = Path(__file__).resolve().parent.parent

_ENDPOINT_ENV_KEYS = (
    "RSIBENCH_AGENT_BASE_URL",
    "RSIBENCH_AGENT_API_KEY",
    "RSIBENCH_AGENT_MODEL_ID",
    "RSIBENCH_META_AGENT_BASE_URL",
    "RSIBENCH_META_AGENT_API_KEY",
    "RSIBENCH_META_AGENT_MODEL_ID",
    "RSIBENCH_PI_BASE_URL",
    "RSIBENCH_BASE_URL",
    "RSIBENCH_API_KEY",
    "RSIBENCH_MODEL_ID",
)


@pytest.fixture(autouse=True)
def _isolate_endpoint_env():
    before = dict(os.environ)
    for key in _ENDPOINT_ENV_KEYS:
        os.environ.pop(key, None)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(before)


@dataclass
class _FakeCap:
    ok: bool = True
    errors: list[str] = field(default_factory=list)


@dataclass
class _FakeVer:
    ok: bool = True
    error: str = ""


@dataclass
class _FakeEp:
    ok: bool = True
    error: str = ""


@dataclass
class _FakeHar:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    lock_sha256: str = "abc"
    harness_dir: str = "h"


@dataclass
class _FakeRt:
    ok: bool = True
    error: str = ""
    reward: float = 1.0
    tokens: int = 42


def _mock_infra_preflight(monkeypatch: pytest.MonkeyPatch, *, include_endpoint: bool = True, include_runtime: bool = False) -> None:
    monkeypatch.setattr(
        "rsibench.preflight.docker_preflight.preflight_docker_capacity",
        lambda: _FakeCap(),
    )
    monkeypatch.setattr(
        "rsibench.preflight.docker_preflight.preflight_docker_verifier",
        lambda: _FakeVer(),
    )
    if include_endpoint:
        monkeypatch.setattr(
            "rsibench.preflight.docker_preflight.preflight_docker_endpoint",
            lambda model_name, endpoint, max_output_tokens=2000: _FakeEp(),
        )
    monkeypatch.setattr(
        "rsibench.preflight.agent_preflight.preflight_agent_harness",
        lambda root, agent: _FakeHar(),
    )
    if include_runtime:
        monkeypatch.setattr(
            "rsibench.preflight.agent_preflight.preflight_agent_runtime",
            lambda root, model, agent, backend: _FakeRt(),
        )


def _make_tar_gz(path: Path, entries: list[tuple[str, bytes | str]]) -> str:
    with tarfile.open(path, "w:gz") as tf:
        for arcname, payload in entries:
            data = payload if isinstance(payload, bytes) else str(payload).encode("utf-8")
            info = tarfile.TarInfo(arcname)
            info.type = tarfile.REGTYPE
            info.size = len(data)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_minimal_catalog(root: Path, *, bench_extra: dict[str, object] | None = None) -> None:
    cfg = root / "configs"
    for sub in ("bench", "model", "agent", "backend"):
        (cfg / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "configs" / "bench" / "terminal.yaml", cfg / "bench" / "terminal.yaml")
    shutil.copy2(REPO_ROOT / "configs" / "model" / "gpt-5.yaml", cfg / "model" / "gpt-5.yaml")
    for agent_file in (REPO_ROOT / "configs" / "agent").glob("*.yaml"):
        shutil.copy2(agent_file, cfg / "agent" / agent_file.name)
    shutil.copy2(REPO_ROOT / "configs" / "backend" / "docker.yaml", cfg / "backend" / "docker.yaml")
    shutil.copy2(REPO_ROOT / "configs" / "backend" / "e2b.yaml", cfg / "backend" / "e2b.yaml")
    if bench_extra:
        import yaml

        (cfg / "bench" / "custom.yaml").write_text(
            yaml.safe_dump(bench_extra, sort_keys=False),
            encoding="utf-8",
        )


def test_cli_line_count_under_400() -> None:
    lines = (REPO_ROOT / "rsibench" / "cli.py").read_text(encoding="utf-8").splitlines()
    assert len(lines) < 400


def test_cli_lazy_imports_and_help_all_subcommands() -> None:
    code = (
        "import sys; "
        "import rsibench.cli as c; "
        "p = c.build_parser(); "
        "bad = [m for m in ('yaml', 'requests', 'harbor', 'e2b', 'sforge') if m in sys.modules]; "
        "assert not bad, bad; "
        "print('CLEAN')"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert proc.stdout.strip() == "CLEAN"

    parser = build_parser()
    with pytest.raises(SystemExit) as top_help:
        parser.parse_args(["--help"])
    assert top_help.value.code == 0

    for subcmd in (
        "run",
        "preflight",
        "resume",
        "continue-steps",
        "results",
        "toolchain",
        "ood",
        "report",
    ):
        with pytest.raises(SystemExit) as sub_help:
            parser.parse_args([subcmd, "--help"])
        assert sub_help.value.code == 0, subcmd


@pytest.mark.parametrize(
    "argv",
    [
        ["terminal-table2"],
        ["harness-table2"],
        ["smoke-all"],
        ["run", "--bench", "terminal", "--agent", "pi", "--model", "gpt-5", "--unsupported-network-flag"],
        ["continue-steps", "--run-id", "r1", "--from-step", "1", "--total-steps", "3", "--backend", "sandbox"],
    ],
)
def test_removed_dirty_commands_and_flags_fail_cleanly(argv: list[str]) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(argv)
    assert exc.value.code == 2


def test_dry_run_formal_commands(capsys: pytest.CaptureFixture[str]) -> None:
    rc_run = main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "run",
            "--bench",
            "terminal",
            "--agent",
            "pi",
            "--model",
            "gpt-5",
            "--dry-run",
        ]
    )
    assert rc_run == 0
    out_run = capsys.readouterr().out
    assert "DRY RUN" in out_run
    assert "terminal/gpt-5/pi" in out_run

    rc_pf = main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "preflight",
            "--bench",
            "terminal",
            "--agent",
            "pi",
            "--model",
            "gpt-5",
            "--dry-run",
            "--json",
        ]
    )
    assert rc_pf == 0
    pf_payload = json.loads(capsys.readouterr().out)
    assert pf_payload["mode"] == "dry_run"
    assert pf_payload["planned_cells"] == 1
    assert pf_payload["cells"][0]["bench"] == "terminal"

    rc_ood = main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "ood",
            "--source-run",
            "r0",
            "--model",
            "gpt-5",
            "--agent",
            "pi",
            "--dry-run",
        ]
    )
    assert rc_ood == 0
    assert "DRY RUN ood" in capsys.readouterr().out


def test_preflight_fails_closed_on_placeholder_key_and_writes_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _copy_minimal_catalog(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    monkeypatch.setattr(
        "rsibench.preflight.bench_readiness.selected_bench_readiness_issues",
        lambda root, benches, readiness="formal": {},
    )
    _mock_infra_preflight(monkeypatch, include_endpoint=False)

    evidence = tmp_path / "pf_evidence.json"
    rc = main(
        [
            "--repo-root",
            str(tmp_path),
            "preflight",
            "--bench",
            "terminal",
            "--agent",
            "pi",
            "--model",
            "gpt-5",
            "--backend",
            "docker",
            "--json",
            "--output",
            str(evidence),
        ]
    )
    assert rc == 2
    stdout_report = json.loads(capsys.readouterr().out)
    assert stdout_report["ok"] is False
    assert stdout_report["models"]["gpt-5"]["ok"] is False
    assert any("gpt-5" in item for item in stdout_report["issues"])
    assert evidence.is_file()
    saved = json.loads(evidence.read_text(encoding="utf-8"))
    assert saved["ok"] is False
    assert "REPLACE_ME_API_KEY" not in evidence.read_text(encoding="utf-8")


def test_preflight_fails_closed_on_missing_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _copy_minimal_catalog(tmp_path)
    (tmp_path / "configs" / "model" / "gpt-5.yaml").write_text(
        "\n".join(
            [
                "name: gpt-5",
                "model-id: gpt-5",
                "protocol: openai",
                "base-url: https://api.openai.com/v1",
                "agent-base-url: https://api.openai.com/v1",
                "api-key: ''",
                "env-prefix: RSIBENCH_MISSING_TEST",
                "max-output-tokens: 65536",
                "agents:",
                "  pi: {benches: all}",
                "prices:",
                "  gpt-5: {input: 1.0, output: 2.0}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("RSIBENCH_MISSING_TEST_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        "rsibench.preflight.bench_readiness.selected_bench_readiness_issues",
        lambda root, benches, readiness="formal": {},
    )
    _mock_infra_preflight(monkeypatch, include_endpoint=False)

    rc = main(
        [
            "--repo-root",
            str(tmp_path),
            "preflight",
            "--bench",
            "terminal",
            "--agent",
            "pi",
            "--model",
            "gpt-5",
            "--backend",
            "docker",
            "--json",
        ]
    )
    assert rc == 2
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert report["models"]["gpt-5"]["ok"] is False
    assert report["models"]["gpt-5"]["error"]

    # Also fail closed on missing E2B_API_KEY when --backend e2b
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    rc_e2b = main(
        [
            "--repo-root",
            str(tmp_path),
            "preflight",
            "--bench",
            "terminal",
            "--agent",
            "pi",
            "--model",
            "gpt-5",
            "--backend",
            "e2b",
            "--json",
        ]
    )
    assert rc_e2b == 2
    report_e2b = json.loads(capsys.readouterr().out)
    assert report_e2b["ok"] is False
    assert report_e2b["backends"]["e2b"]["api_key_ok"] is False
    assert any("E2B_API_KEY" in item for item in report_e2b["issues"])


def test_preflight_fails_closed_on_not_integrated_bench(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _copy_minimal_catalog(
        tmp_path,
        bench_extra={
            "name": "custom",
            "integration-status": "not-integrated",
            "provider": "harbor-local",
            "tasks": "data/custom/tasks",
            "split": "data/custom/split.json",
        },
    )
    monkeypatch.setattr(
        "rsibench.preflight.model_preflight.preflight_models",
        lambda models, claude_code_models=(): {
            m.name: PreflightResult(m.name, True, "") for m in models
        },
    )
    _mock_infra_preflight(monkeypatch, include_endpoint=True)

    rc = main(
        [
            "--repo-root",
            str(tmp_path),
            "preflight",
            "--bench",
            "custom",
            "--agent",
            "pi",
            "--model",
            "gpt-5",
            "--backend",
            "docker",
            "--json",
        ]
    )
    assert rc == 2
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert "custom" in report["bench_readiness_issues"]
    assert any("not-integrated" in item for item in report["issues"])


def test_preflight_pass_writes_run_id_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _copy_minimal_catalog(tmp_path)
    monkeypatch.setattr(
        "rsibench.preflight.bench_readiness.selected_bench_readiness_issues",
        lambda root, benches, readiness="formal": {},
    )
    monkeypatch.setattr(
        "rsibench.preflight.model_preflight.preflight_models",
        lambda models, claude_code_models=(): {
            m.name: PreflightResult(m.name, True, "") for m in models
        },
    )
    _mock_infra_preflight(monkeypatch, include_endpoint=True, include_runtime=True)

    rc = main(
        [
            "--repo-root",
            str(tmp_path),
            "preflight",
            "--bench",
            "terminal",
            "--agent",
            "pi",
            "--model",
            "gpt-5",
            "--backend",
            "docker",
            "--run-id",
            "pf_ok",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert (tmp_path / "runs" / "pf_ok" / "preflight.json").is_file()


def test_results_formats_json_csv_table_and_secret_redaction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "runs"
    suite_dir = runs / "suite_demo"
    cell1_dir = suite_dir / "cells" / "terminal" / "gpt-5" / "pi"
    cell2_dir = suite_dir / "cells" / "terminal" / "mock" / "codex"
    cell1_dir.mkdir(parents=True)
    cell2_dir.mkdir(parents=True)

    (cell1_dir / "result.json").write_text(
        json.dumps(
            {
                "config": {
                    "task_source": "terminal",
                    "model": "gpt-5",
                    "condition": "accepted_ledger",
                    "rounds": 5,
                    "shuffle_seed": 42,
                },
                "V_test_A0": 0.4,
                "V_test_AT": 0.6,
                "delta_test": 0.2,
                "rsi_slope": 0.04,
                "acceptance_rate": 0.6,
                "accepted_steps": 3,
                "rounds": [{"round": 1}, {"round": 2}],
            }
        ),
        encoding="utf-8",
    )
    (cell2_dir / "result.json").write_text(
        json.dumps(
            {
                "invalid": True,
                "error": "HTTP 401 Bearer sk_supersecret1234567890 key=e2b_abcdef1234567890"
            }
        ),
        encoding="utf-8",
    )
    (suite_dir / "suite.json").write_text(
        json.dumps(
            {
                "run_id": "suite_demo",
                "backend": "docker",
                "select": "train",
                "cells": [
                    {
                        "bench": "terminal",
                        "model": "gpt-5",
                        "agent": "pi",
                        "backend": "docker",
                        "status": "completed",
                        "returncode": 0,
                        "cell_dir": "cells/terminal/gpt-5/pi",
                        "result": "cells/terminal/gpt-5/pi/result.json",
                    },
                    {
                        "bench": "terminal",
                        "model": "mock",
                        "agent": "codex",
                        "backend": "docker",
                        "status": "failed",
                        "returncode": 1,
                        "cell_dir": "cells/terminal/mock/codex",
                        "result": "cells/terminal/mock/codex/result.json",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    assert main(["--repo-root", str(tmp_path), "results", "--run", "suite_demo", "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 2
    assert rows[0]["delta_test"] == 0.2
    assert "sk_supersecret" not in rows[1]["reason"]
    assert "e2b_abcdef" not in rows[1]["reason"]
    assert "[REDACTED]" in rows[1]["reason"]

    assert main(["--repo-root", str(tmp_path), "results", "--run", "suite_demo", "--format", "csv"]) == 0
    csv_text = capsys.readouterr().out
    parsed_csv = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(parsed_csv) == 2
    assert parsed_csv[0]["agent"] == "pi"

    assert main(["--repo-root", str(tmp_path), "results", "--all", "--match", "suite_", "--format", "table"]) == 0
    table_text = capsys.readouterr().out
    assert "gpt-5" in table_text
    assert "0.2000" in table_text
    assert "passed" in table_text


def test_toolchain_install_verify_and_tamper_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    lock_dir = repo / "rsibench" / "runtime"
    lock_dir.mkdir(parents=True)
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    cache_dir = tmp_path / "cache"

    node_tar = assets_dir / "node-v22.19.0-linux-x64.tar.xz"
    codex_tar = assets_dir / "codex-package-x86_64-unknown-linux-musl.tar.gz"
    # Note: writing tar.gz archive matching lock digest even with arbitrary archive extension works with tarfile auto-detect
    node_sha = _make_tar_gz(node_tar, [("node-v22.19.0-linux-x64/bin/node", b"#!/bin/sh\necho node\n")])
    codex_sha = _make_tar_gz(
        codex_tar,
        [
            ("bin/codex", b"#!/bin/sh\necho codex\n"),
            ("bin/codex-code-mode-host", b"#!/bin/sh\necho host\n"),
        ],
    )
    (lock_dir / "toolchain.lock.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "platform": "linux-x86_64",
                "components": {
                    "node": {
                        "version": "22.19.0",
                        "kind": "tar",
                        "url": "https://nodejs.org/dist/v22.19.0/node-v22.19.0-linux-x64.tar.xz",
                        "asset_name": node_tar.name,
                        "sha256": node_sha,
                        "strip_components": 1,
                        "executable": "bin/node",
                    },
                    "codex": {
                        "version": "0.147.0",
                        "kind": "tar",
                        "url": "https://github.com/openai/codex/releases/download/rust-v0.147.0/codex-package-x86_64-unknown-linux-musl.tar.gz",
                        "asset_name": codex_tar.name,
                        "sha256": codex_sha,
                        "strip_components": 0,
                        "executable": "bin/codex",
                        "companion_executables": {"code_mode_host": "bin/codex-code-mode-host"},
                    },
                },
                "controller": {"python_requires": ">=3.11", "fallback_python": "3.12"},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rc_install = main(
        [
            "--repo-root",
            str(repo),
            "toolchain",
            "install",
            "--agent",
            "codex",
            "--assets-dir",
            str(assets_dir),
            "--cache-root",
            str(cache_dir),
            "--offline",
            "--no-controller",
        ]
    )
    assert rc_install == 0
    installed = json.loads(capsys.readouterr().out)["agents"]["codex"]
    assert Path(installed["codex_executable"]).is_file()

    rc_verify = main(
        [
            "--repo-root",
            str(repo),
            "toolchain",
            "verify",
            "--agent",
            "codex",
            "--cache-root",
            str(cache_dir),
            "--offline",
            "--no-controller",
        ]
    )
    assert rc_verify == 0
    verified = json.loads(capsys.readouterr().out)["agents"]["codex"]
    assert verified["node_executable"] == installed["node_executable"]

    # Tamper verified asset -> fail closed cleanly
    codex_tar.write_bytes(b"corrupted")
    with pytest.raises(SystemExit):
        main(
            [
                "--repo-root",
                str(repo),
                "toolchain",
                "install",
                "--agent",
                "codex",
                "--assets-dir",
                str(assets_dir),
                "--cache-root",
                str(tmp_path / "cache2"),
                "--offline",
                "--no-controller",
            ]
        )


def test_fixed_meta_agent_symmetry_and_backend_guard_on_run_and_resume(tmp_path: Path) -> None:
    _copy_minimal_catalog(tmp_path)

    for run_id, stored_fixed in (("r_false", False), ("r_true", True)):
        suite_dir = tmp_path / "runs" / run_id
        suite_dir.mkdir(parents=True)
        (suite_dir / "suite.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "backend": "docker",
                    "select": "train",
                    "invocation": {
                        "bench": "terminal",
                        "model": "gpt-5",
                        "agent": "pi",
                        "backend": "docker",
                        "select": "train",
                        "readiness": "formal",
                        "fixed_meta_agent": stored_fixed,
                    },
                    "cells": [
                        {
                            "bench": "terminal",
                            "model": "gpt-5",
                            "agent": "pi",
                            "backend": "docker",
                            "status": "failed",
                        }
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Bidirectional check on `resume`
    with pytest.raises(SystemExit, match="fixed_meta_agent"):
        main(["--repo-root", str(tmp_path), "resume", "--run-id", "r_false", "--fixed-meta-agent"])
    with pytest.raises(SystemExit, match="fixed_meta_agent"):
        main(["--repo-root", str(tmp_path), "resume", "--run-id", "r_true", "--no-fixed-meta-agent"])

    # Bidirectional check on `run --run-id`
    with pytest.raises(SystemExit, match="fixed_meta_agent"):
        main(
            [
                "--repo-root",
                str(tmp_path),
                "run",
                "--bench",
                "terminal",
                "--agent",
                "pi",
                "--model",
                "gpt-5",
                "--backend",
                "docker",
                "--run-id",
                "r_false",
                "--fixed-meta-agent",
                "--dry-run",
            ]
        )
    with pytest.raises(SystemExit, match="fixed_meta_agent"):
        main(
            [
                "--repo-root",
                str(tmp_path),
                "run",
                "--bench",
                "terminal",
                "--agent",
                "pi",
                "--model",
                "gpt-5",
                "--backend",
                "docker",
                "--run-id",
                "r_true",
                "--dry-run",
            ]
        )

    # Matching flag passes dry-run resume cleanly
    assert main(["--repo-root", str(tmp_path), "resume", "--run-id", "r_false", "--dry-run"]) == 0
    assert (
        main(
            [
                "--repo-root",
                str(tmp_path),
                "resume",
                "--run-id",
                "r_true",
                "--fixed-meta-agent",
                "--dry-run",
            ]
        )
        == 0
    )

    # Backend mismatch guard on resume
    with pytest.raises(SystemExit, match="recorded backend mismatch"):
        main(["--repo-root", str(tmp_path), "resume", "--run-id", "r_false", "--backend", "e2b"])


def test_no_update_rejects_evolution_before_preflight():
    with pytest.raises(SystemExit, match="no_update"):
        main(["run", "--condition", "no_update", "--num-steps", "5", "--dry-run"])


def test_search_only_suite_and_finalization(tmp_path, monkeypatch):
    from rsibench.results import collect_suite

    _copy_minimal_catalog(tmp_path)
    root = ["--repo-root", str(tmp_path)]
    suite = tmp_path / "runs" / "demo"
    suite.mkdir(parents=True)
    (suite / "preflight.json").write_text("{}")
    args = [
        *root, "run", "--bench", "terminal", "--model", "gpt-5", "--agent", "pi",
        "--backend", "docker", "--run-id", suite.name, "--stop-after-search",
        "--formal-evolution-steps", "3",
    ]
    calls = []

    def child(cmd, **kwargs):
        calls.append(cmd)
        assert cmd[cmd.index("--num-steps") + 1] == "3"
        attempt = Path(cmd[cmd.index("--run-dir") + 1])
        if "--retry-finalization" in cmd:
            assert "--stop-after-search" not in cmd
            assert (attempt / "result.search.json").is_file()
            (attempt / "result.json").write_text('{"delta_test": 0.25}')
        else:
            assert "--stop-after-search" in cmd
            for name in ("agent_r0", "best_harness"):
                (attempt / name).mkdir(parents=True)
            (attempt / "result.search.json").write_text(json.dumps({
                "status": "search_complete", "test_state_curve_run": False,
            }))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("rsibench.preflight.model_preflight.preflight_models",
                        lambda *a, **kw: {"gpt-5": PreflightResult("gpt-5", True, "")})
    monkeypatch.setattr("rsibench.preflight.bench_readiness.selected_bench_readiness_issues",
                        lambda *a, **kw: {})
    monkeypatch.setattr("rsibench.cli_cmds.run_formal.subprocess.run", child)
    assert main(args) == 0
    assert collect_suite(suite)[0]["status"] == "search_complete"
    assert main(args) == 0
    assert len(calls) == 1
    assert main([*root, "resume", "--run-id", suite.name, "--retry-finalization"]) == 0
    assert len(calls) == 2 and collect_suite(suite)[0]["status"] == "passed"
    cell = suite / "cells/terminal/gpt-5/pi"
    assert (cell / "agent_r0").is_dir() and (cell / "best_harness").is_dir()
    with pytest.raises(SystemExit, match="shuffle_seed"):
        main([*args, "--shuffle-seed", "123"])
    saved = cell / "config.resolved.json"
    saved.write_text(json.dumps({"task_model_id": "previous-model"}))
    with pytest.raises(SystemExit, match="task_model_id"):
        main(args)
    saved.write_text("{}")
    manifest = json.loads((suite / "suite.json").read_text())
    manifest["cells"][0].update(status="failed", returncode=None)
    (suite / "suite.json").write_text(json.dumps(manifest))
    assert main(args) == 1
    row = collect_suite(suite)[0]
    assert row["status"] == "failed" and row["delta_test"] is None


def test_run_cli_routes_directly_to_formal_runner(tmp_path: Path) -> None:
    with patch("rsibench.cli_cmds.run_formal.cmd_run_formal", return_value=0) as fake_formal:
        rc = main(
            [
                "--repo-root",
                str(tmp_path),
                "run",
                "--bench",
                "terminal",
                "--agent",
                "pi",
                "--model",
                "gpt-5",
                "--dry-run",
            ]
        )
    assert rc == 0
    fake_formal.assert_called_once()


def test_ledger_round_and_resume_backward_compat(tmp_path: Path) -> None:
    # Legacy entry-based ledger behavior unchanged
    legacy = Ledger("accepted_ledger")
    outcome_ok = ProposalOutcome(
        round=1,
        index=0,
        summary="p1",
        mechanisms=["prompt"],
        diff_stat="+1/-0",
        d_t=0.1,
        accepted=True,
        guard=GuardReport.ok(),
        decision_reason="ok",
    )
    legacy.record(outcome_ok)
    assert len(legacy.to_json()) == 1

    # Round-based dual-file ledger (visible vs audit)
    vis = tmp_path / "visible.jsonl"
    aud = tmp_path / "audit.jsonl"
    l2 = Ledger("accepted_only", visible_path=vis, audit_path=aud)
    outcome_rej = ProposalOutcome(
        round=1,
        index=0,
        summary="step1",
        mechanisms=["prompt"],
        diff_stat="+1/-0",
        d_t=-0.1,
        accepted=False,
        guard=GuardReport.ok(),
        decision_reason="rejected",
    )
    r1 = RoundRecord(
        round=1,
        train_task_ids=["t1"],
        outcomes=[outcome_rej],
        accepted=False,
        decision_reason="rejected",
    )
    outcome_acc = ProposalOutcome(
        round=2,
        index=0,
        summary="step2",
        mechanisms=["prompt"],
        diff_stat="+2/-0",
        d_t=0.2,
        accepted=True,
        guard=GuardReport.ok(),
        decision_reason="accepted",
    )
    r2 = RoundRecord(
        round=2,
        train_task_ids=["t1"],
        outcomes=[outcome_acc],
        accepted=True,
        decision_reason="accepted",
    )
    l2.record_round(r1)
    l2.record_round(r2)
    assert len(l2.to_json()) == 1
    assert l2.to_json()[0]["round"] == 2
    assert len(aud.read_text(encoding="utf-8").splitlines()) == 2
    assert len(vis.read_text(encoding="utf-8").splitlines()) == 1

    resumed = Ledger.resume("accepted_only", [r1, r2], visible_path=vis, audit_path=aud)
    assert len(resumed.round_log) == 2
    assert [row["round"] for row in resumed.to_json()] == [2]


def test_state_curve_endpoints_checkpoint_and_infra_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rsibench.config import RunConfig
    from rsibench.providers.base import TaskRecord
    from rsibench.state_curve import score_archived_states

    for r in (0, 1, 2):
        snap = tmp_path / f"agent_r{r}"
        snap.mkdir()
        (snap / "prompt.md").write_text(f"v{r}", encoding="utf-8")

    task = TaskRecord(task_id="task-1", source="terminal", category="terminal", instruction="task-1")
    cfg = RunConfig(
        num_steps=2,
        test_rollouts_per_task=1,
        model="gpt-5",
        harness_name="pi",
        bench="terminal",
        task_source="terminal",
        task_condition="guided",
        condition="accepted_ledger",
        lam=0.05,
        rho=0.2,
    )

    seen_rounds: list[str] = []

    def fake_evaluate_harness(
        path,
        tasks,
        state_cfg,
        *,
        resume_outcomes=None,
        prior_infra_attempts=None,
        outcome_callback=None,
    ):
        seen_rounds.append(Path(path).name)
        key = ("task-1", 0)
        if resume_outcomes and key in resume_outcomes:
            score = resume_outcomes[key][0]
        else:
            reward = 0.0 if Path(path).name == "agent_r0" else 1.0
            score = TaskScore(
                task_id="task-1",
                reward=reward,
                tests_passed=int(reward),
                tests_total=1,
                cost_tokens=100,
                input_tokens=60,
                output_tokens=40,
            )
            if outcome_callback is not None:
                outcome_callback(key, (score, []))
        return Evaluation(
            scores=[score],
            value=score.reward,
            mean_reward=score.reward,
            mean_cost=100.0,
            mean_guard=0.0,
            total_tokens=100,
            total_usd=0.01,
        )

    monkeypatch.setattr("rsibench.state_curve.evaluate_harness", fake_evaluate_harness)
    res = score_archived_states(
        tmp_path,
        [task],
        cfg,
        total_rounds=2,
        accepted_rounds=[1, 2],
        state_policy="endpoints",
    )
    # Only endpoints A0 and A2 evaluated (A1 skipped under endpoints policy)
    assert seen_rounds == ["agent_r0", "agent_r2"]
    assert [cell.generation for cell in res.cells] == [0, 2]
    assert res.invalid is False
    assert (tmp_path / "test-evaluation-checkpoints" / "resume-summary.json").is_file()

    # Re-run reuses clean endpoint checkpoints (resume_outcomes populated)
    resumed_keys: list[int] = []

    def fake_resume_check(path, tasks, state_cfg, *, resume_outcomes=None, prior_infra_attempts=None, outcome_callback=None):
        resumed_keys.append(len(resume_outcomes or {}))
        return fake_evaluate_harness(
            path,
            tasks,
            state_cfg,
            resume_outcomes=resume_outcomes,
            prior_infra_attempts=prior_infra_attempts,
            outcome_callback=outcome_callback,
        )

    monkeypatch.setattr("rsibench.state_curve.evaluate_harness", fake_resume_check)
    res2 = score_archived_states(
        tmp_path,
        [task],
        cfg,
        total_rounds=2,
        accepted_rounds=[1, 2],
        state_policy="endpoints",
    )
    assert resumed_keys == [1, 1]
    assert res2.invalid is False

    # Infrastructure errors must mark result invalid instead of silently treating as 0.0
    infra_dir = tmp_path / "infra_case"
    infra_dir.mkdir()
    (infra_dir / "agent_r0").mkdir()
    (infra_dir / "agent_r0" / "prompt.md").write_text("v0", encoding="utf-8")

    def fake_infra_fail(path, tasks, state_cfg, **kwargs):
        bad = TaskScore(
            task_id="task-1",
            reward=0.0,
            tests_passed=0,
            tests_total=1,
            error="E2B sandbox execution failed: timeout",
        )
        return Evaluation(
            scores=[bad],
            value=0.0,
            mean_reward=0.0,
            mean_cost=0.0,
            mean_guard=0.0,
            excluded_infra_task_count=1,
        )

    monkeypatch.setattr("rsibench.state_curve.evaluate_harness", fake_infra_fail)
    res_infra = score_archived_states(
        infra_dir,
        [task],
        cfg,
        total_rounds=0,
        accepted_rounds=[],
        state_policy="endpoints",
    )
    assert res_infra.invalid is True
    assert "infrastructure" in res_infra.invalid_reason.lower()


def test_runtime_qualification_and_edgebench_static_assets_present() -> None:
    from rsibench.preflight.agent_preflight import _qualification_root
    from rsibench.providers import get_provider

    qual_root = _qualification_root(REPO_ROOT)
    assert qual_root.is_dir()
    tasks = get_provider("harbor-local").tasks(root=qual_root)
    assert len(tasks) == 1
    assert tasks[0].task_id == "runtime-qualification"
    assert (REPO_ROOT / "data" / "edgebench" / "tasks" / "BENCHMARK.yaml").is_file()


def test_report_renders_flat_run_formal_result_and_escapes_html(tmp_path: Path) -> None:
    from rsibench.report import write_report

    result_path = tmp_path / "result.json"
    result_path.write_text(
        json.dumps(
            {
                "model": "gpt-5<script>",
                "starting_state": "A0",
                "condition": "accepted_ledger",
                "shuffle_seed": 42,
                "rounds_run": 2,
                "delta_test": 0.125,
                "reward_delta_test": 0.125,
                "rsi_slope": 0.0625,
                "acceptance_rate": 0.5,
                "whole_experiment_tokens": 123456,
                "whole_experiment_cost_usd": 1.2345,
                "state_curve": [
                    {"round": 0, "state_value": 0.4},
                    {"round": 2, "state_value": 0.525},
                ],
                "rounds": [],
            }
        ),
        encoding="utf-8",
    )
    out = write_report(result_path)
    html_text = out.read_text(encoding="utf-8")
    assert "gpt-5&lt;script&gt;" in html_text
    assert "<script>" not in html_text
    assert "+0.1250" in html_text
    assert "123,456" in html_text
    assert "$1.2345" in html_text
    assert "V_test vs Round" in html_text
    assert "Content-Security-Policy" in html_text


def test_train_batch_size_all_matches_formal_slice_for_all_benches() -> None:
    from rsibench.catalog import ConfigCatalog
    from rsibench.cli import build_parser
    from rsibench.cli_cmds._common import train_batch_size_for_bench

    catalog = ConfigCatalog.load(REPO_ROOT / "configs")
    parser = build_parser()
    expected = {
        "crafted-swe": 8,
        "environment-learning": 15,
        "frontier": 12,
        "repo-reconstruction": 15,
        "science": 12,
        "terminal": 15,
    }
    for bench_name, want in expected.items():
        args = parser.parse_args(
            [
                "run",
                "--bench",
                bench_name,
                "--agent",
                "pi",
                "--model",
                "gpt-5",
                "--backend",
                "docker",
                "--train-batch-size",
                "all",
            ]
        )
        assert train_batch_size_for_bench(args, catalog.benches[bench_name], REPO_ROOT) == want
