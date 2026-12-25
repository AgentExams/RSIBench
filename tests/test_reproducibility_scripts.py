"""Offline regression tests for benchmark materialization, EdgeBench judge, and Pi online toolchain fallback."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rsibench.toolchain import (
    ToolchainError,
    ensure_component,
    verify_offline,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import edgebench_serve_judge as judge_mod  # noqa: E402
import materialize_benchmarks as mat_mod  # noqa: E402


def _write_split(path: Path, train: list[str], test: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"_meta": {"n": len(train) + len(test)}, "train": train, "test": test}),
        encoding="utf-8",
    )


def test_materialize_deepswe_frontier_programbench_terminal_roundtrip(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    # Stage bundled programbench verifier runtime
    verifier_dst = repo / "rsibench" / "runtime" / "programbench-verifier"
    verifier_dst.mkdir(parents=True)
    for fname in ("Dockerfile", "test.sh", "verify.py"):
        (verifier_dst / fname).write_text(f"# {fname}\n", encoding="utf-8")

    # 1. DeepSWE
    _write_split(repo / "data/deepswe/split.json", ["ds-a"], ["ds-b"])
    ds_up = tmp_path / "up_ds"
    for tid in ("ds-a", "ds-b"):
        tdir = ds_up / "tasks" / tid
        (tdir / "environment").mkdir(parents=True)
        (tdir / "environment" / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
        (tdir / "task.toml").write_text(
            f'[task]\nname = "deepswe/{tid}"\nbase_commit_hash = "abc1234"\n',
            encoding="utf-8",
        )
        (tdir / "pre_artifacts.sh").write_text(
            "#!/bin/sh\ngit diff --binary abc1234 HEAD > /logs/artifacts/model.patch\n",
            encoding="utf-8",
        )
    assert mat_mod.materialize_deepswe(repo_root=repo, upstream=ds_up) == ["ds-a", "ds-b"]
    assert 'name = "ds-a"' in (repo / "data/deepswe/tasks/ds-a/task.toml").read_text(encoding="utf-8")
    assert "GIT_INDEX_FILE" in (repo / "data/deepswe/tasks/ds-a/pre_artifacts.sh").read_text(encoding="utf-8")
    ok, _ = mat_mod.check_benchmark("crafted-swe", repo_root=repo)
    assert ok

    # 2. Frontier-Bench (including vpp-loss-divergence OpenMP thread cap)
    _write_split(repo / "data/frontier-bench/split.json", ["vpp-loss-divergence"], ["fb-b"])
    fb_up = tmp_path / "up_fb"
    for tid in ("vpp-loss-divergence", "fb-b"):
        tdir = fb_up / "tasks" / tid
        (tdir / "environment").mkdir(parents=True)
        (tdir / "tests").mkdir(parents=True)
        (tdir / "environment" / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
        (tdir / "task.toml").write_text(
            f'[task]\nname = "frontier/{tid}"\n',
            encoding="utf-8",
        )
        (tdir / "tests" / "test.sh").write_text(
            '#!/bin/sh\nORIGINAL_MASTER_PORT="${MASTER_PORT:-}"\necho ok\n',
            encoding="utf-8",
        )
    assert mat_mod.materialize_frontier(repo_root=repo, upstream=fb_up) == [
        "vpp-loss-divergence",
        "fb-b",
    ]
    vpp_test = (repo / "data/frontier-bench/tasks/vpp-loss-divergence/tests/test.sh").read_text(
        encoding="utf-8"
    )
    assert "export OMP_NUM_THREADS=1" in vpp_test
    ok, _ = mat_mod.check_benchmark("frontier", repo_root=repo)
    assert ok

    # 3. ProgramBench
    _write_split(repo / "data/programbench/split.json", ["org__tool.1234"], ["org__other.5678"])
    pb_up = tmp_path / "up_pb"
    for iid in ("org__tool.1234", "org__other.5678"):
        tdir = pb_up / "src" / "programbench" / "data" / "tasks" / iid
        tdir.mkdir(parents=True)
        (tdir / "task.yaml").write_text(
            "language: rust\ndifficulty: hard\nrepository: org/tool\ncommit: 1234\n",
            encoding="utf-8",
        )
        (tdir / "tests.json").write_text(
            json.dumps({"branches": {"main": {"tests": ["t1", "t2"], "ignored_tests": [{"name": "t2"}]}}}),
            encoding="utf-8",
        )
    assert mat_mod.materialize_programbench(repo_root=repo, upstream=pb_up) == [
        "org__tool.1234",
        "org__other.5678",
    ]
    spec = json.loads(
        (repo / "data/programbench/tasks/org__tool.1234/tests/verifier_spec.json").read_text(
            encoding="utf-8"
        )
    )
    assert spec["n_active_tests"] == 1
    assert spec["ignored_tests"] == ["main/t2"]
    ok, _ = mat_mod.check_benchmark("repo-reconstruction", repo_root=repo)
    assert ok

    # 4. Terminal-Bench 2.1
    _write_split(
        repo / "data/terminal-bench-2-1/pass3_nonperfect37_split.json",
        ["terminal-bench-alpha"],
        ["terminal-bench-beta"],
    )
    tb_up = tmp_path / "up_tb"
    for slug in ("alpha", "beta"):
        tdir = tb_up / "tasks" / slug
        (tdir / "environment").mkdir(parents=True)
        (tdir / "environment" / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
        (tdir / "task.toml").write_text(
            f'[task]\nname = "terminal-bench/{slug}"\n',
            encoding="utf-8",
        )
    assert mat_mod.materialize_terminal(repo_root=repo, upstream=tb_up) == [
        "terminal-bench-alpha",
        "terminal-bench-beta",
    ]
    ok, _ = mat_mod.check_benchmark("terminal", repo_root=repo)
    assert ok


def test_edgebench_judge_helpers_and_cli_validation(tmp_path: Path) -> None:
    empty = SimpleNamespace(score=None, total_tests=0, summary="", raw_output="boom")
    with pytest.raises(RuntimeError, match="no grading signal"):
        judge_mod._require_grading_signal(empty)

    ok_report = SimpleNamespace(score=0.5, total_tests=2, summary="half", raw_output="")
    assert judge_mod._require_grading_signal(ok_report) is ok_report

    task_spec = SimpleNamespace(judge=SimpleNamespace(eval_timeout=7200))
    assert judge_mod._capped_judge_timeout(task_spec, None, 3600) == 3600
    assert judge_mod._capped_judge_timeout(task_spec, 1200, 3600) == 1200

    # Refuses directory without BENCHMARK.yaml
    rc = judge_mod.main(["--tasks-dir", str(tmp_path), "--backend", "docker"])
    assert rc == 2

    # Unsupported internal backend flag is rejected by argparse
    with pytest.raises(SystemExit) as exc:
        judge_mod.main(["--tasks-dir", str(tmp_path), "--backend", "unsupported-backend"])
    assert exc.value.code == 2


def test_toolchain_pi_online_fallback_and_offline_verify(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    cache = tmp_path / "cache"
    lock_path = repo / "rsibench" / "runtime" / "toolchain.lock.json"
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "platform": "linux-x86_64",
                "components": {
                    "pi_source": {
                        "version": "0.82.1",
                        "kind": "git_repo",
                        "url": "https://github.com/earendil-works/pi",
                        "commit": "b4f293684bba718d59cc1157679bcf6157b3a7f5",
                    },
                    "pi_npm_cache": {
                        "version": "0.82.1",
                        "kind": "npm_cache",
                        "url": "https://github.com/earendil-works/pi",
                        "commit": "b4f293684bba718d59cc1157679bcf6157b3a7f5",
                    },
                    "pi_model_data": {
                        "version": "0.82.1",
                        "kind": "tar",
                        "url": "https://github.com/earendil-works/pi",
                        "commit": "b4f293684bba718d59cc1157679bcf6157b3a7f5",
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    # Pre-seed an installed pi_source checkout containing model data + package.json
    pi_src = cache / "installs" / "pi_source" / "0.82.1" / "source"
    model_data_src = pi_src / "packages" / "ai" / "src" / "providers" / "data"
    model_data_src.mkdir(parents=True)
    (model_data_src / "models.json").write_text('{"models": []}\n', encoding="utf-8")
    (pi_src / "package.json").write_text('{"name": "pi"}\n', encoding="utf-8")
    (pi_src / "package-lock.json").write_text('{"lockfileVersion": 3}\n', encoding="utf-8")
    (cache / "installs" / "pi_source" / "0.82.1" / ".rsibench-toolchain.json").write_text(
        json.dumps(
            {
                "name": "pi_source",
                "version": "0.82.1",
                "commit": "b4f293684bba718d59cc1157679bcf6157b3a7f5",
            }
        ),
        encoding="utf-8",
    )

    # Offline mode still fails closed before online build or --assets-dir
    with pytest.raises(ToolchainError, match="offline cache has no verified object"):
        ensure_component(repo, "pi_npm_cache", cache_root=cache, offline=True)

    # Online build populates pi_npm_cache and pi_model_data cleanly without --assets-dir
    def fake_npm_run(cmd, **kwargs):
        cache_idx = cmd.index("--cache")
        out_cache = Path(cmd[cache_idx + 1])
        (out_cache / "_cacache").mkdir(parents=True, exist_ok=True)
        (out_cache / "_cacache" / "index.json").write_text("{}\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    with (
        patch("rsibench.toolchain._resolve_npm_for_cache", return_value=("npm", {})),
        patch("rsibench.toolchain.subprocess.run", side_effect=fake_npm_run),
    ):
        npm_dir = ensure_component(repo, "pi_npm_cache", cache_root=cache, offline=False)
    data_dir = ensure_component(repo, "pi_model_data", cache_root=cache, offline=False)

    assert (npm_dir / "_cacache" / "index.json").is_file()
    assert (data_dir / "packages" / "ai" / "src" / "providers" / "data" / "models.json").is_file()

    # Subsequent offline verification succeeds cleanly
    verified = verify_offline(
        repo,
        components=["pi_source", "pi_npm_cache", "pi_model_data"],
        cache_root=cache,
    )
    assert Path(verified["pi_npm_cache_root"]).is_dir()
    assert Path(verified["pi_model_data_root"]).is_dir()
