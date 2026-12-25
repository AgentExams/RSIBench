"""Tests for Slice 1B accounting, usage metering, provenance, and artifacts."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsibench.artifacts import (
    ArtifactStore,
    copy_trial_trajectory,
    create_run_dir,
    normalize_trajectory,
)
from rsibench.experiment_usage import whole_experiment_usage
from rsibench.held_out_usage import PUBLIC_LIST_PRICES, held_out_test_usage
from rsibench.provenance import (
    _canonical_effective_config,
    _hash_tree,
    _redact_mapping,
    _redact_value,
    _source_manifest,
    build_run_provenance,
)
from rsibench.usage import UsageMeter


def test_usage_meter_thread_safe_and_resume() -> None:
    meter = UsageMeter(10_000)
    snap = meter.snapshot()

    def worker(idx: int) -> None:
        meter.charge(tokens=100 + idx, cost_usd=0.01 * (idx + 1))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(20)))

    assert meter.calls == 20
    assert meter.tokens_spent == sum(100 + i for i in range(20))
    assert meter.usd_spent == pytest.approx(sum(0.01 * (i + 1) for i in range(20)))
    assert meter.remaining == 10_000 - meter.tokens_spent

    delta_tok, delta_usd = meter.delta_since(snap)
    assert delta_tok == meter.tokens_spent
    assert delta_usd == pytest.approx(meter.usd_spent)

    resumed = UsageMeter.resume(
        10_000,
        tokens_spent=meter.tokens_spent,
        usd_spent=meter.usd_spent,
        calls=meter.calls,
    )
    assert resumed.tokens_spent == meter.tokens_spent
    assert resumed.usd_spent == pytest.approx(meter.usd_spent)
    assert resumed.calls == 20
    resumed.charge(tokens=50, cost_usd=0.25)
    assert resumed.calls == 21
    assert resumed.tokens_spent == meter.tokens_spent + 50


def test_held_out_test_usage_cache_aware_and_price_table(tmp_path: Path) -> None:
    # Public list contains clean public models only
    for expected_model in (
        "claude-opus-4-1",
        "claude-sonnet-4-5",
        "gpt-5",
        "gpt-5-mini",
        "deepseek-chat",
        "deepseek-reasoner",
        "mock",
    ):
        assert expected_model in PUBLIC_LIST_PRICES

    # Aggregate fallback: cache_read_tokens + cache_write_tokens are subsets of input_tokens
    a0 = SimpleNamespace(
        scores=[SimpleNamespace(task_id="t1"), SimpleNamespace(task_id="t2")],
        input_tokens=1_000_000,
        cache_read_tokens=800_000,
        cache_write_tokens=100_000,
        output_tokens=200_000,
        total_tokens=1_200_000,
        cells=[],
    )
    # Detailed Pi session for a_last
    trial_dir = tmp_path / "trial_t1"
    sessions_dir = trial_dir / "agent" / "pi" / "sessions"
    sessions_dir.mkdir(parents=True)
    (sessions_dir / "001.jsonl").write_text(
        json.dumps(
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "usage": {
                        "input": 100_000,
                        "cacheRead": 800_000,
                        "cacheWrite": 100_000,
                        "output": 200_000,
                        "totalTokens": 1_200_000,
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    a_last = SimpleNamespace(
        scores=[SimpleNamespace(task_id="t1"), SimpleNamespace(task_id="t2")],
        input_tokens=1_000_000,
        cache_read_tokens=800_000,
        cache_write_tokens=100_000,
        output_tokens=200_000,
        total_tokens=1_200_000,
        cells=[SimpleNamespace(artifact_ref=str(trial_dir))],
    )

    report = held_out_test_usage(
        a0, a_last, model="claude-sonnet-4-5", rollouts_per_task=3
    )
    # Uncached input = 100k * $3/M = $0.30
    # Cache read     = 800k * $0.30/M = $0.24
    # Cache write    = 100k * $3.75/M = $0.375
    # Output         = 200k * $15/M = $3.00
    # Total          = $3.915
    assert report["scope"] == "held_out_test_A0_and_A_last_only"
    assert report["rollouts_per_task"] == 3
    assert report["a0"]["uncached_input_tokens"] == 100_000
    assert report["a0"]["cache_read_input_tokens"] == 800_000
    assert report["a0"]["cache_write_input_tokens"] == 100_000
    assert report["a0"]["cost_usd"] == pytest.approx(3.915)
    assert report["a0"]["cost_status"] == "public_list_price_estimate_with_aggregate_fallback"
    assert report["a_last"]["cost_usd"] == pytest.approx(3.915)
    assert report["a_last"]["cost_status"] == "public_list_price_estimate"
    assert report["delta"]["cost_usd_per_task"] == pytest.approx(0.0)

    # Custom price_table override works cleanly
    custom = held_out_test_usage(
        a0,
        a_last,
        model="custom-eval-model",
        rollouts_per_task=1,
        price_table={
            "custom-eval-model": {
                "input_usd_per_million": 2.0,
                "cached_input_usd_per_million": 0.5,
                "cache_write_usd_per_million": 2.5,
                "output_usd_per_million": 10.0,
            }
        },
    )
    # 0.1*2 + 0.8*0.5 + 0.1*2.5 + 0.2*10 = 0.2 + 0.4 + 0.25 + 2.0 = 2.85
    assert custom["a0"]["cost_usd"] == pytest.approx(2.85)


def test_held_out_unknown_model_returns_none_not_zero() -> None:
    ep = SimpleNamespace(
        scores=[SimpleNamespace(task_id="t1")],
        input_tokens=5000,
        output_tokens=1000,
        total_tokens=6000,
    )
    report = held_out_test_usage(ep, ep, model="totally-unknown-model-v99", rollouts_per_task=1)
    assert report["pricing"] is None
    assert report["a0"]["cost_usd"] is None
    assert report["a0"]["cost_usd_per_task"] is None
    assert report["a0"]["cost_status"] == "missing_public_price"
    assert report["delta"]["cost_usd_per_task"] is None


def test_held_out_usage_rejects_non_test_phases() -> None:
    train_ep = SimpleNamespace(phase="train", scores=[], total_tokens=100)
    test_ep = SimpleNamespace(phase="test", scores=[], total_tokens=100)
    with pytest.raises(ValueError, match="standalone test endpoints"):
        held_out_test_usage(train_ep, test_ep, model="gpt-5", rollouts_per_task=1)


def test_whole_experiment_usage_non_overlapping_and_status() -> None:
    complete = whole_experiment_usage(
        meta_agent_tokens=1000,
        meta_agent_cost_usd=0.5,
        round_task_agent_tokens=2000,
        round_task_agent_cost_usd=1.0,
        state_curve_task_agent_tokens=5000,
        state_curve_task_agent_cost_usd=2.5,
        shared_ablation_tokens=400,
        shared_ablation_cost_usd=0.2,
        pi_source_ablation_tokens=600,
        pi_source_ablation_cost_usd=0.3,
        complete=True,
    )
    assert complete["status"] == "complete"
    assert complete["non_overlapping"] is True
    assert set(complete["components"]) == {
        "search_meta_agent",
        "search_task_agent",
        "held_out_state_curve",
        "shared_module_ablation",
        "pi_source_module_ablation",
    }
    assert complete["total_tokens"] == 9000
    assert complete["cost_usd"] == pytest.approx(4.5)

    partial_missing = whole_experiment_usage(
        meta_agent_tokens=1000,
        meta_agent_cost_usd=0.0,
        round_task_agent_tokens=500,
        round_task_agent_cost_usd=0.25,
        complete=False,
    )
    assert partial_missing["status"] == "partial"
    assert partial_missing["components"]["search_meta_agent"]["cost_usd"] is None
    assert partial_missing["components"]["search_meta_agent"]["cost_status"] == "missing_price"
    assert partial_missing["cost_usd"] is None


def test_provenance_redaction_and_determinism(tmp_path: Path) -> None:
    secret_payload = {
        "model": "gpt-5",
        "budget_tokens": 2_000_000,
        "task_token_budget": 60_000,
        "harbor_reward_key": "reward",
        "api_key": "sk-top-secret-1",
        "OPENAI_API_KEY": "sk-top-secret-2",
        "auth_token": "tok-top-secret-3",
        "clientSecret": "sec-top-secret-4",
        "db_password": "pw-top-secret-5",
        "service_credential": "cred-top-secret-6",
        "authorization": "Bearer jwt-top-secret-7",
        "bearer": "bearer-top-secret-8",
        "endpoint": "https://alice:hunter2@api.example.com/v1",
        "nested": {
            "my_key": "nested-key-9",
            "note": "Authorization header Bearer my-inline-jwt",
            "list": ["http://u:p@proxy.local:8080/x"],
        },
    }
    redacted = _redact_mapping(secret_payload)
    serialized = json.dumps(redacted)
    for leak in (
        "sk-top-secret-1",
        "sk-top-secret-2",
        "tok-top-secret-3",
        "sec-top-secret-4",
        "pw-top-secret-5",
        "cred-top-secret-6",
        "jwt-top-secret-7",
        "bearer-top-secret-8",
        "alice",
        "hunter2",
        "nested-key-9",
        "my-inline-jwt",
        "u:p@",
    ):
        assert leak not in serialized
    assert redacted["budget_tokens"] == 2_000_000
    assert redacted["task_token_budget"] == 60_000
    assert redacted["harbor_reward_key"] == "reward"
    assert redacted["endpoint"] == "https://[REDACTED]@api.example.com/v1"
    assert _redact_value("https://user:pass@host.org/path") == "https://[REDACTED]@host.org/path"

    # Changing a secret must not change effective_config_sha256
    c1 = _canonical_effective_config({"model": "gpt-5", "budget_tokens": 1000, "api_key": "a"})
    c2 = _canonical_effective_config({"model": "gpt-5", "budget_tokens": 1000, "api_key": "b"})
    assert c1 == c2

    wb = tmp_path / "workbench"
    wb.mkdir()
    (wb / "prompt.md").write_text("wb", encoding="utf-8")

    harness = tmp_path / "harness"
    harness.mkdir()
    (harness / "agent.py").write_text("def solve(): pass\n", encoding="utf-8")

    split = tmp_path / "splits.json"
    split.write_text('{"train": ["t1"], "test": ["t2"]}', encoding="utf-8")

    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    (tasks_dir / "t1.json").write_text('{"id": "t1"}', encoding="utf-8")

    src = tmp_path / "src"
    src.mkdir()
    (src / "mod.py").write_text("X = 1\n", encoding="utf-8")
    (src / ".env").write_text("SECRET=ignored\n", encoding="utf-8")
    (src / "__pycache__").mkdir()
    (src / "__pycache__" / "mod.cpython-312.pyc").write_bytes(b"\x00\x01")

    lock_file = tmp_path / "toolchain.lock.json"
    lock_file.write_text('{"schema_version": 1}', encoding="utf-8")

    m1 = _source_manifest(src)
    (src / ".env.local").write_text("TOKEN=still-ignored\n", encoding="utf-8")
    assert _source_manifest(src) == m1

    p1 = build_run_provenance(
        workbench=wb,
        initial_harness=harness,
        split_file=split,
        effective_config=secret_payload,
        runtimes={"python": "3.12.3", "api_key": "never-persist"},
        train_task_ids=["t1"],
        test_task_ids=["t2"],
        evaluation_protocol={"select": "test"},
        evaluator_runtime={"backend": "local"},
        source_roots=[src],
        task_defs_dir=tasks_dir,
        toolchain_lock_file=lock_file,
    )
    p2 = build_run_provenance(
        workbench=wb,
        initial_harness=harness,
        split_file=split,
        effective_config={**secret_payload, "api_key": "changed"},
        runtimes={"python": "3.12.3"},
        train_task_ids=["t1"],
        test_task_ids=["t2"],
        evaluation_protocol={"select": "test"},
        evaluator_runtime={"backend": "local"},
        source_roots=[src],
        task_defs_dir=tasks_dir,
        toolchain_lock_file=lock_file,
    )
    assert p1 == p2
    for field in (
        "code_sha256",
        "harness_tree_sha256",
        "initial_harness_sha256",
        "split_sha256",
        "task_defs_sha256",
        "toolchain_lock_sha256",
        "effective_config_sha256",
        "meta_workbench_sha256",
    ):
        assert len(p1[field]) == 64
    assert "api_key" not in p1["runtime_versions"]

    # Escaping symlink must fail closed in _hash_tree
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    escape_tree = tmp_path / "escape_tree"
    escape_tree.mkdir()
    os.symlink(outside, escape_tree / "leak.txt")
    with pytest.raises(ValueError, match="symlink escapes hashed tree"):
        _hash_tree(escape_tree)


def test_artifacts_store_atomic_and_posix_paths(tmp_path: Path) -> None:
    run_dir = create_run_dir(tmp_path / "run_001")
    with pytest.raises(FileExistsError):
        create_run_dir(run_dir)

    store = ArtifactStore(run_dir)
    out_json = store.step(1).root / "summary.json"
    store.write_json(out_json, {"ok": True})
    assert json.loads(out_json.read_text(encoding="utf-8")) == {"ok": True}
    assert store.relative(out_json) == "meta_workspace/archive/step_01/summary.json"

    traj_path = store.task_trajectory(1, "task_1", 0)
    assert store.relative(traj_path) == "meta_workspace/archive/step_01/task-agent/problems/task_1/repeat_00/trajectory.jsonl"
    with pytest.raises(ValueError, match="unsafe artifact id"):
        store.task_trajectory(1, "../escape", 0)

    # Normalize ATIF steps JSON into JSONL
    atif = tmp_path / "atif.json"
    atif.write_text(json.dumps({"steps": [{"step": 1}, {"step": 2}]}), encoding="utf-8")
    norm_dest = run_dir / "norm.jsonl"
    normalize_trajectory(atif, norm_dest)
    lines = [json.loads(line) for line in norm_dest.read_text(encoding="utf-8").splitlines()]
    assert lines == [{"step": 1}, {"step": 2}]

    # Copy trial trajectory picks Pi session cleanly
    trial = tmp_path / "trial"
    sess_dir = trial / "agent" / "pi" / "sessions"
    sess_dir.mkdir(parents=True)
    (sess_dir / "session.jsonl").write_text('{"event":"turn"}\n', encoding="utf-8")
    copied = copy_trial_trajectory(trial, store.selection_trajectory(1, "p1", None, 0, source="test"))
    assert copied is not None
    assert json.loads(copied.read_text(encoding="utf-8").strip()) == {"event": "turn"}
