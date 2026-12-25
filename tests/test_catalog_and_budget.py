"""Boundary tests for config catalog, RunConfig, runtime budgets, and training schedules."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rsibench.catalog import ConfigCatalog, EndpointConfig
from rsibench.causal_components import (
    CausalComponentsError,
    describe_causal_components,
    resolve_causal_components,
)
from rsibench.config import RunConfig, price_usage_for, rates_from_price_pair
from rsibench.runtime_budget import (
    SANDBOX_CLEANUP_BUFFER_SECONDS,
    resolve_runtime_budget,
    validate_sandbox_timeout,
)
from rsibench.selection import SelectionMode
from rsibench.training_schedule import generate_training_schedule
from rsibench.types import (
    Evaluation,
    EvaluationCell,
    GuardReport,
    InfrastructureAttempt,
    ProposalOutcome,
    RoundRecord,
    TaskScore,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_catalog_and_config_do_not_eagerly_import_yaml() -> None:
    code = (
        "import sys; "
        "import rsibench.catalog, rsibench.config, rsibench.types, "
        "rsibench.failure_policy, rsibench.infra_retry, "
        "rsibench.runtime_budget, rsibench.training_schedule; "
        "assert 'yaml' not in sys.modules, 'yaml imported eagerly!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_load_repo_catalog_and_experiments() -> None:
    catalog = ConfigCatalog.load(REPO_ROOT / "configs")
    assert set(catalog.backends) == {"docker", "e2b"}
    assert catalog.default_backend == "docker"
    assert set(catalog.agents) == {"pi", "claude-code", "codex"}
    assert set(catalog.benches) == {
        "terminal",
        "environment-learning",
        "crafted-swe",
        "science",
        "frontier",
        "repo-reconstruction",
    }
    assert set(catalog.models) == {
        "claude-sonnet-4-5",
        "claude-opus-4-1",
        "gpt-5",
        "openai-compatible",
        "anthropic-compatible",
    }

    import yaml

    exp_dir = REPO_ROOT / "configs" / "experiments"
    recipes = sorted(exp_dir.glob("*.yaml"))
    assert [p.name for p in recipes] == [
        "01_preflight.yaml",
        "02_smoke.yaml",
        "03_main.yaml",
        "04_ablation.yaml",
        "05_ood.yaml",
    ]
    for recipe in recipes:
        loaded = yaml.safe_load(recipe.read_text(encoding="utf-8"))
        assert isinstance(loaded, dict) and loaded.get("name")
        if recipe.name == "03_main.yaml":
            assert loaded["protocol"]["train_batch_size"] == "all"
        elif recipe.name == "04_ablation.yaml":
            assert loaded["protocol_defaults"]["train_batch_size"] == "all"


def test_all_benches_pass_formal_cell_protocol_with_default_cli_args() -> None:
    from rsibench.cli import build_parser
    from rsibench.cli_cmds._common import (
        resolve_backend,
        resolve_run_split_path,
        train_batch_size_for_bench,
    )
    from rsibench.cli_cmds.run_formal import _validate_formal_cell_protocol

    catalog = ConfigCatalog.load(REPO_ROOT / "configs")
    expected_batch_sizes = {
        "terminal": 15,
        "environment-learning": 15,
        "frontier": 12,
        "repo-reconstruction": 15,
        "science": 12,
        "crafted-swe": 8,
    }
    assert set(catalog.benches) == set(expected_batch_sizes)

    parser = build_parser()
    for bench_name, expected_batch_size in expected_batch_sizes.items():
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
            ]
        )
        bench_cfg = catalog.benches[bench_name]
        model_cfg = catalog.models[args.model]
        agent_cfg = catalog.agents[args.agent]
        backend_cfg = resolve_backend(catalog, args.backend)

        split_path = resolve_run_split_path(
            REPO_ROOT,
            bench_cfg,
            args,
            readiness_mode=args.readiness or "formal",
        )
        split = json.loads(split_path.read_text(encoding="utf-8"))
        full_train_size = len(split["train"])

        train_batch_size = train_batch_size_for_bench(args, bench_cfg, REPO_ROOT)
        cfg = RunConfig.from_cell(
            bench_cfg,
            model_cfg,
            agent_cfg,
            backend_cfg,
            num_steps=args.num_steps,
            shuffle_seed=args.shuffle_seed,
            train_batch_size=train_batch_size,
            test_rollouts_per_task=args.test_rollouts_per_task,
            train_rollouts_per_task=args.train_rollouts_per_task,
            proposals_per_step=args.proposals_per_step,
            without_replacement_until_exhausted=args.without_replacement_until_exhausted,
            condition=args.condition,
            select=args.select,
        )
        cfg.meta_strategy = str(args.meta_strategy or "direct")
        cfg.causal_components = str(args.causal_components or "")
        cfg.fixed_meta_agent = args.fixed_meta_agent

        assert cfg.train_batch_size == expected_batch_size, bench_name
        _validate_formal_cell_protocol(args, cfg, full_train_size=full_train_size)

        # Guard against regressions: drifting train_batch_size back to 8 on a
        # larger benchmark must be rejected by _validate_formal_cell_protocol.
        if expected_batch_size != 8:
            cfg.train_batch_size = 8
            with pytest.raises(SystemExit, match="train_batch_size"):
                _validate_formal_cell_protocol(args, cfg, full_train_size=full_train_size)


def test_catalog_rejects_unsupported_backend_and_protocol(tmp_path: Path) -> None:
    backend_dir = tmp_path / "backend"
    backend_dir.mkdir(parents=True)
    (backend_dir / "bad.yaml").write_text(
        "name: bad\nenvironment-type: unsupported-backend\ndefault: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported environment-type"):
        ConfigCatalog.load(tmp_path)

    (backend_dir / "bad.yaml").unlink()
    (backend_dir / "docker.yaml").write_text(
        "name: docker\nenvironment-type: docker\ndefault: true\n",
        encoding="utf-8",
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "bad_proto.yaml").write_text(
        "name: bad-proto\nprotocol: unsupported-protocol\nmax-output-tokens: 4096\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported protocol"):
        ConfigCatalog.load(tmp_path)

    with pytest.raises(ValueError, match="harbor_environment_type"):
        RunConfig(harbor_environment_type="unsupported-backend")
    with pytest.raises(ValueError, match="unsupported model_protocol"):
        RunConfig(model_protocol="unsupported-protocol")


def test_placeholder_detection_and_env_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = ConfigCatalog.load(REPO_ROOT / "configs")
    model = catalog.models["claude-sonnet-4-5"]
    prefix = model.endpoint.env_prefix
    for var in (
        f"{prefix}_BASE_URL",
        f"{prefix}_AGENT_BASE_URL",
        f"{prefix}_API_KEY",
        f"{prefix}_MODEL_ID",
        f"{prefix}_PROTOCOL",
        "RSIBENCH_API_KEY",
        "API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    ep = model.resolve_endpoint()
    assert ep.placeholder is True

    # Replacing only base_url still keeps placeholder=True because api_key is REPLACE_ME_API_KEY.
    monkeypatch.setenv(f"{prefix}_BASE_URL", "https://api.valid.test/v1")
    assert model.resolve_endpoint().placeholder is True

    monkeypatch.setenv(f"{prefix}_API_KEY", "sk-real-key-12345")
    ep_ready = model.resolve_endpoint()
    assert ep_ready.placeholder is False
    assert ep_ready.agent_base_url == "https://api.valid.test/v1"

    assert EndpointConfig(
        base_url="https://api.valid.test/v1",
        agent_base_url="https://api.valid.test/v1",
        api_key="sk-123",
        model_id="YOUR_MODEL_ID",
        protocol="openai",
        env_prefix="RSIBENCH_X",
    ).placeholder is True


def test_run_config_from_cell_and_json_configs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    catalog = ConfigCatalog.load(REPO_ROOT / "configs")
    monkeypatch.setenv("RSIBENCH_CLAUDE_SONNET_4_5_BASE_URL", "https://api.valid.test/v1")
    monkeypatch.setenv("RSIBENCH_CLAUDE_SONNET_4_5_API_KEY", "sk-valid")

    cfg = RunConfig.from_cell(
        catalog.benches["terminal"],
        catalog.models["claude-sonnet-4-5"],
        catalog.agents["claude-code"],
        catalog.backends["e2b"],
        select="train",
    )
    assert cfg.model == "claude-sonnet-4-5"
    assert cfg.harness_name == "claude-code"
    assert cfg.harbor_environment_type == "e2b"
    assert cfg.harbor_override_memory_mb == 16384
    assert cfg.claude_code_version == "2.1.87"
    assert cfg.claude_request_timeout_ms == 900000
    assert cfg.claude_max_retries == 2
    assert cfg.run_name == "claude-sonnet-4-5_claude-code_accepted_ledger_shuffle42"
    assert cfg.select == SelectionMode.TRAIN.value

    # Explicit JSON config files remain loadable and run_name stays seed-based when harness_name=="".
    custom_json = tmp_path / "custom.json"
    custom_json.write_text(
        json.dumps({"model": "gpt-5", "eta": 0.1, "eval_workers": 6}),
        encoding="utf-8",
    )
    loaded_cfg = RunConfig.load(custom_json)
    assert loaded_cfg.model == "gpt-5"
    assert loaded_cfg.run_name == "gpt-5_zero_accepted_ledger_seed0"
    assert loaded_cfg.eta == 0.1
    assert loaded_cfg.eval_workers == 6

    # Non-CLI configs may vary proposals_per_step when harness_name == "".
    multi = RunConfig(proposals_per_step=3, proposals_per_round=3)
    assert multi.proposals_per_step == 3
    with pytest.raises(ValueError, match="proposals_per_step"):
        RunConfig(harness_name="pi", proposals_per_step=2)

    # Tuple coercion for web_allowlist and RunConfig(**{**cfg.to_json()}) round-trip.
    cfg_allow = RunConfig.load(None, web_allowlist=["docs.python.org"])
    assert cfg_allow.web_allowlist == ("docs.python.org",)
    rebuilt = RunConfig(**{**cfg_allow.to_json(), "test_curve": True})
    assert rebuilt.test_curve is True


def test_pricing_and_has_price_for() -> None:
    cfg = RunConfig(
        model="gpt-5",
        model_id="vendor/gpt-5-deployment",
        prices={
            "gpt-5": {
                "input": 2.0,
                "output": 10.0,
                "cacheRead": 0.2,
                "cacheWrite": 2.5,
            }
        },
    )
    assert cfg.has_price_for("gpt-5") is True
    assert cfg.has_price_for("vendor/gpt-5-deployment") is True
    assert cfg.has_price_for("unpriced-local-model") is False

    cost = cfg.price_usage(
        "gpt-5",
        input_tokens=1_000_000,
        output_tokens=500_000,
        cache_read_tokens=400_000,
        cache_write_tokens=100_000,
    )
    # uncached=500k -> 1.0, cacheRead=400k -> 0.08, cacheWrite=100k -> 0.25, output=500k -> 5.0
    assert cost == pytest.approx(6.33)
    assert price_usage_for(
        {"price_for": lambda _: (4.0, 20.0)} if False else cfg,
        "gpt-5",
        total_tokens=1_000_000,
    ) == pytest.approx(6.0)
    assert rates_from_price_pair(10.0, 30.0) == {
        "input": 10.0,
        "output": 30.0,
        "cacheRead": 1.0,
        "cacheWrite": 12.5,
    }


def test_runtime_budget_four_independent_timeouts_and_lease_validation(tmp_path: Path) -> None:
    catalog = ConfigCatalog.load(REPO_ROOT / "configs")
    # Harbor bench with two task.toml files
    tasks_dir = tmp_path / "tasks"
    for tid, build_sec, agent_sec, ver_sec in [
        ("task_a", 120, 600, 180),
        ("task_b", 300, 1200, 240),
    ]:
        tdir = tasks_dir / tid
        tdir.mkdir(parents=True)
        (tdir / "task.toml").write_text(
            f"[environment]\nbuild_timeout_sec = {build_sec}\n"
            f"[agent]\ntimeout_sec = {agent_sec}\n"
            f"[verifier]\ntimeout_sec = {ver_sec}\n",
            encoding="utf-8",
        )
    bench_harbor = catalog.benches["terminal"]
    bench_harbor = type(bench_harbor)(
        name="terminal",
        provider="harbor-local",
        tasks=str(tasks_dir),
        split="nonexistent.json",
        values=bench_harbor.values,
    )
    cfg = RunConfig(
        cli_setup_timeout=600,
        cli_run_timeout=None,
        verifier_timeout=None,
        meta_run_timeout=900,
        num_steps=2,
        e2b_sandbox_timeout=3600,
    )
    budget = resolve_runtime_budget(bench_harbor, tmp_path, cfg)
    assert budget.build_max is not None and budget.build_max.seconds == 300
    assert budget.agent_max.seconds == 1200
    assert budget.verifier_max is not None and budget.verifier_max.seconds == 240
    assert budget.judge_max is None
    # setup(600) + agent(1200) + verifier(240) + buffer(900) = 2940
    assert budget.longest_continuous_sandbox.seconds == 2040 + SANDBOX_CLEANUP_BUFFER_SECONDS
    assert validate_sandbox_timeout(budget, cfg) == 2940

    # When meta_run_timeout pushes required lease above sandbox_timeout, validation must fail.
    too_short_cfg = RunConfig(
        cli_setup_timeout=600,
        meta_run_timeout=3000,
        num_steps=2,
        e2b_sandbox_timeout=3600,
    )
    with pytest.raises(ValueError, match="shorter than required lease"):
        validate_sandbox_timeout(budget, too_short_cfg)

    # EdgeBench JSON resolves agent + judge independently
    edge_dir = tmp_path / "edge"
    edge_dir.mkdir()
    (edge_dir / "env_task.json").write_text(
        '{"task_id": "env_1", "judge": {"eval_timeout": 1500}}',
        encoding="utf-8",
    )
    bench_edge = type(bench_harbor)(
        name="environment-learning",
        provider="edgebench",
        tasks=str(edge_dir),
        split="nonexistent.json",
        values=catalog.benches["environment-learning"].values,
    )
    edge_cfg = RunConfig(
        task_agent_backend="sforge",
        cli_setup_timeout=300,
        cli_run_timeout=1800,
        verifier_timeout=None,
        num_steps=0,
        e2b_sandbox_timeout=4000,
    )
    edge_budget = resolve_runtime_budget(bench_edge, tmp_path, edge_cfg)
    assert edge_budget.build_max is None
    assert edge_budget.verifier_max is None
    assert edge_budget.agent_max.seconds == 1800
    assert edge_budget.judge_max is not None and edge_budget.judge_max.seconds == 1500


def test_training_schedule_determinism_and_without_replacement() -> None:
    ids_a = ["t4", "t1", "t3", "t2", "t5"]
    ids_b = ["t2", "t5", "t1", "t4", "t3"]
    s1 = generate_training_schedule(
        ids_a,
        train_batch_size=2,
        num_steps=3,
        train_rollouts_per_task=3,
        shuffle_seed=42,
        without_replacement_until_exhausted=True,
    )
    s2 = generate_training_schedule(
        ids_b,
        train_batch_size=2,
        num_steps=3,
        train_rollouts_per_task=3,
        shuffle_seed=42,
        without_replacement_until_exhausted=True,
    )
    assert s1.to_json() == s2.to_json()
    assert s1.total_train_rollouts == 18
    assert s1.effective_train_epochs == pytest.approx(6 / 5)
    # First 5 drawn items across steps 1..3 must cover all 5 distinct tasks before repeating.
    drawn = [*s1.batch_for_step(1), *s1.batch_for_step(2), *s1.batch_for_step(3)]
    assert set(drawn[:5]) == set(ids_a)


def test_types_evaluation_helpers_and_causal_components() -> None:
    ev = Evaluation(
        value=0.4,
        mean_reward=0.5,
        mean_cost=0.1,
        mean_guard=0.0,
        scores=[
            TaskScore(task_id="ok", reward=1.0),
            TaskScore(task_id="agent_fail", reward=0.0, error="AgentTimeoutError: timed out"),
            TaskScore(task_id="infra_fail", reward=0.0, error="HTTP 503 Service Unavailable"),
        ],
        cells=[
            EvaluationCell(task_id="ok", repeat_index=0, reward=1.0),
            EvaluationCell(task_id="agent_fail", repeat_index=0, reward=0.0, error="AgentTimeoutError: timed out"),
            EvaluationCell(task_id="infra_fail", repeat_index=0, reward=0.0, error="HTTP 503 Service Unavailable"),
        ],
        infra_attempts=[
            InfrastructureAttempt(
                task_id="ok", repeat_index=0, attempt_index=0, error="HTTP 503", retryable=True
            ),
            InfrastructureAttempt(
                task_id="infra_fail", repeat_index=0, attempt_index=0, error="HTTP 503", retryable=True
            ),
        ],
    )
    assert set(ev.rewards_by_task()) == {"ok", "agent_fail"}
    assert ev.errored_tasks() == ["infra_fail"]
    assert ev.agent_failed_tasks() == {"agent_fail": "AgentTimeoutError: timed out"}
    assert ev.infra_contaminated_tasks() == ["infra_fail"]
    assert ev.infra_error_rate() == pytest.approx(1 / 3)
    assert ev.recovered_infra_attempts() == 1

    rec = RoundRecord(
        round=1,
        selection_task_ids=["secret_test_1"],
        outcomes=[
            ProposalOutcome(
                round=1,
                index=0,
                summary="edit",
                mechanisms=["planner"],
                diff_stat="1 file",
                d_t=0.1,
                accepted=True,
                guard=GuardReport.ok(),
            )
        ],
    )
    ledger_json = rec.to_ledger_json()
    assert "selection_task_ids" not in ledger_json
    restored = RoundRecord.from_json(rec.to_json())
    assert restored.selection_task_ids == ["secret_test_1"]

    comps = resolve_causal_components(RunConfig(meta_strategy="direct", causal_components="findings,review"))
    assert comps == frozenset({"findings", "review"})
    assert describe_causal_components(comps) == "direct+findings+review"
    with pytest.raises(ValueError, match="causal") as exc:
        RunConfig(meta_strategy="causal", causal_components="findings")
    assert isinstance(exc.value.__cause__, CausalComponentsError)
