"""Phase 4 boundary tests for Shared-6 / Pi Source-12 module ablation and OOD transfer."""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsibench.cli import main
from rsibench.config import RunConfig
from rsibench.ood import (
    OodValidationError,
    evaluate_frozen_ood_pair,
    plan_ood_matrix,
    run_ood,
    validate_source_checkpoint_provenance,
)
from rsibench.pi_source import (
    ChangeManifest,
    CommandSpec,
    PiSourceEvolution,
    SourceModuleRegistry,
    bind_pi_source_runtime,
    evaluate_pi_source_ablation,
    pi_shared_baseline_overlays,
)
from rsibench.shared_ablation import (
    evaluate_shared_ablation_variants,
    materialize_shared_ablation_variants,
)
from rsibench.shared_modules import SHARED_MODULE_IDS, inspect_shared_modules
from rsibench.types import Evaluation, EvaluationCell, TaskScore


REPO_ROOT = Path(__file__).resolve().parents[1]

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


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_shared_claude_harness(root: Path, *, prompt_text: str = "# Prompt A0\n", skill_text: str = "Skill A0\n") -> Path:
    _write(
        root / "manifest.json",
        json.dumps({"kind": "cli-agent", "agent": "claude-code"}) + "\n",
    )
    _write(
        root / "workspace/.rsibench/shared-modules.json",
        json.dumps({"schema_version": 1, "agent": "claude-code", "modules": list(SHARED_MODULE_IDS)}) + "\n",
    )
    _write(root / "workspace/CLAUDE.md", prompt_text)
    _write(root / "workspace/.claude/rules/rule.md", "# Rule\n")
    _write(root / "workspace/.claude/skills/demo/SKILL.md", f"---\nname: demo\ndescription: d\n---\n{skill_text}")
    _write(root / "workspace/.claude/settings.json", json.dumps({"hooks": {}}) + "\n")
    _write(root / "workspace/.mcp.json", json.dumps({"mcpServers": {}}) + "\n")
    _write(root / "workspace/.claude/agents/wf.md", "# Workflow\n")
    report = inspect_shared_modules(root)
    assert report.ok, report.diagnostics
    return root


def _make_eval(task_ids: list[str], rewards: dict[str, float], *, contaminated: bool = False) -> Evaluation:
    cells = []
    scores = []
    for tid in task_ids:
        r = rewards[tid]
        err = "E2B sandbox execution failed: timeout" if contaminated else None
        cells.append(
            EvaluationCell(
                task_id=tid,
                repeat_index=0,
                reward=None if err else r,
                cost_tokens=100,
                cost_usd=0.01,
                input_tokens=60,
                output_tokens=40,
                error=err,
            )
        )
        scores.append(
            TaskScore(
                task_id=tid,
                reward=0.0 if err else r,
                tests_passed=0 if err else int(r >= 1.0),
                tests_total=1,
                cost_tokens=100,
                cost_usd=0.01,
                input_tokens=60,
                output_tokens=40,
                error=err,
            )
        )
    mean = sum(s.reward for s in scores) / len(scores)
    return Evaluation(
        scores=scores,
        value=mean,
        mean_reward=mean,
        mean_cost=100.0,
        mean_guard=0.0,
        cells=cells,
        total_tokens=100 * len(task_ids),
        total_usd=0.01 * len(task_ids),
        input_tokens=60 * len(task_ids),
        output_tokens=40 * len(task_ids),
        scored_task_count=0 if contaminated else len(task_ids),
        total_task_count=len(task_ids),
        excluded_infra_task_count=len(task_ids) if contaminated else 0,
    )


def _create_simulated_pi_repo(root: Path) -> Path:
    files = {
        "package.json": json.dumps({"name": "pi-monorepo", "version": "0.82.1"}) + "\n",
        "package-lock.json": json.dumps({"name": "pi-monorepo", "lockfileVersion": 3}) + "\n",
        "packages/agent/src/agent-loop.ts": "export function runLoop() { return 1; }\n",
        "packages/agent/src/harness/agent-harness.ts": "export const harness = true;\n",
        "packages/coding-agent/package.json": json.dumps(
            {"name": "@earendil-works/pi-coding-agent", "version": "0.82.1"}
        ) + "\n",
        "packages/coding-agent/src/core/agent-session.ts": "export const SESSION_MODE = 'baseline';\n",
        "packages/coding-agent/src/core/sdk.ts": "export const SDK_ROOT = true;\n",
        "packages/coding-agent/src/core/session-manager.ts": "export const STORAGE = true;\n",
        "packages/coding-agent/src/core/messages.ts": "export const MSG = 1;\n",
        "packages/coding-agent/src/core/model-runtime.ts": "export const CTX = 1;\n",
        "packages/coding-agent/src/core/compaction/index.ts": "export const COMPACT = 1;\n",
        "packages/coding-agent/src/core/system-prompt.ts": "export const PROMPT = 1;\n",
        "packages/coding-agent/src/core/skills.ts": "export const SKILLS = 1;\n",
        "packages/coding-agent/src/core/resource-loader.ts": "export const LOADER = 1;\n",
        "packages/coding-agent/src/core/tools/read.ts": "export const READ_TOOL = 1;\n",
        "packages/coding-agent/src/core/event-bus.ts": "export const BUS = 1;\n",
        "packages/ai/src/api/openai-completions.ts": "export const PROVIDER = 1;\n",
        "packages/ai/src/models.ts": "export const FROZEN_MODELS = true;\n",
        ".pi/APPEND_SYSTEM.md": "# Baseline Prompt\n",
        "AGENTS.md": "# Rules\n",
        ".pi/skills/demo/SKILL.md": "---\nname: demo\ndescription: demo\n---\nBody\n",
        ".pi/extensions/hooks/hook.ts": "export default function () {}\n",
        ".pi/extensions/mcp/server.ts": "export default function () {}\n",
        ".pi/prompts/workflow.md": "# Workflow\n",
        "scripts/fake_build.py": (
            "import pathlib\n"
            "root = pathlib.Path.cwd()\n"
            "dist = root / 'packages/coding-agent/dist'\n"
            "dist.mkdir(parents=True, exist_ok=True)\n"
            "(dist / 'cli.js').write_text('console.log(\"0.82.1\");\\n', encoding='utf-8')\n"
        ),
        "scripts/fake_smoke.py": (
            "import pathlib, sys\n"
            "cli = pathlib.Path.cwd() / 'packages/coding-agent/dist/cli.js'\n"
            "if not cli.is_file():\n"
            "    sys.exit(1)\n"
        ),
    }
    for rel, content in files.items():
        _write(root / rel, content)
    return root


def _init_pi_controller(tmp_path: Path) -> PiSourceEvolution:
    pi_repo = _create_simulated_pi_repo(tmp_path / "upstream-pi")
    build = (CommandSpec("fake-build", (sys.executable, "scripts/fake_build.py"), 60),)
    smoke = (CommandSpec("fake-smoke", (sys.executable, "scripts/fake_smoke.py"), 60),)
    evo = PiSourceEvolution(
        tmp_path / "pi-source-evolution" / "controller",
        build_commands=build,
        smoke_commands=smoke,
        artifact_paths=("packages/coding-agent/dist/cli.js",),
        module_registry=SourceModuleRegistry.pi_default(),
    )
    evo.initialize(
        pi_repo,
        baseline_overlays=pi_shared_baseline_overlays(tmp_path / "missing-harness"),
    )
    return evo


# ---------------------------------------------------------------------------
# 1. Shared-6 module ablation: net-changed only, manifest integrity, checkpoint resume
# ---------------------------------------------------------------------------


def test_shared_ablation_materializes_evaluates_changed_only_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a0 = _make_shared_claude_harness(tmp_path / "a0")
    full = _make_shared_claude_harness(
        tmp_path / "full",
        prompt_text="# Prompt Improved\n",
        skill_text="Skill Improved\n",
    )
    variants_dir = tmp_path / "ablation" / "harnesses"
    manifest = materialize_shared_ablation_variants(a0, full, variants_dir)

    assert manifest["schema_version"] == 3
    assert manifest["changed_modules"] == ["SHARED_PROMPT", "SHARED_SKILLS"]
    assert manifest["skipped_unchanged_modules"] == [
        "SHARED_RULES",
        "SHARED_HOOKS",
        "SHARED_MCP",
        "SHARED_WORKFLOW",
    ]
    assert [row["id"] for row in manifest["variants"]] == [
        "only_SHARED_PROMPT",
        "only_SHARED_SKILLS",
    ]
    assert (variants_dir / "only_SHARED_PROMPT").is_dir()
    assert (variants_dir / "only_SHARED_SKILLS").is_dir()
    assert not (variants_dir / "only_SHARED_RULES").exists()
    assert not (variants_dir / "only_SHARED_HOOKS").exists()
    assert (variants_dir / "manifest.json").is_file()

    # Check manifest resume idempotency
    resumed_manifest = materialize_shared_ablation_variants(a0, full, variants_dir, resume=True)
    assert resumed_manifest == manifest

    tasks = [SimpleNamespace(task_id="t1", id="t1"), SimpleNamespace(task_id="t2", id="t2")]
    cfg = RunConfig(
        model="gpt-5",
        harness_name="claude-code",
        condition="accepted_ledger",
        select="train",
    )
    evaluated_paths: list[str] = []

    def fake_eval(harness, task_list, eval_cfg, *, repeats=1):
        name = Path(harness).name
        evaluated_paths.append(name)
        if name == "only_SHARED_PROMPT":
            return _make_eval(["t1", "t2"], {"t1": 1.0, "t2": 0.0})
        return _make_eval(["t1", "t2"], {"t1": 1.0, "t2": 1.0})

    monkeypatch.setattr("rsibench.ablation_evaluation.evaluate_harness", fake_eval)
    output_json = tmp_path / "ablation" / "results.json"
    report = evaluate_shared_ablation_variants(
        variants_dir, tasks, cfg, repeats=1, output_path=output_json
    )
    assert evaluated_paths == ["only_SHARED_PROMPT", "only_SHARED_SKILLS"]
    assert report["invalid"] is False
    assert report["changed_modules"] == ["SHARED_PROMPT", "SHARED_SKILLS"]
    assert report["additional_task_agent_tokens"] == 400
    assert output_json.is_file()
    assert output_json.with_suffix(".csv").is_file()

    # Second run resumes clean checkpoints with 0 evaluate_harness calls
    evaluated_paths.clear()
    report2 = evaluate_shared_ablation_variants(
        variants_dir, tasks, cfg, repeats=1, output_path=output_json
    )
    assert evaluated_paths == []
    assert report2["resumed_variant_ids"] == ["only_SHARED_PROMPT", "only_SHARED_SKILLS"]
    assert all(row["evaluation_source"] == "resumed_checkpoint" for row in report2["variants"])

    # Contaminated checkpoint must not be reused
    ckpt_prompt = tmp_path / "ablation" / "checkpoints" / "only_SHARED_PROMPT.json"
    ckpt_data = json.loads(ckpt_prompt.read_text(encoding="utf-8"))
    ckpt_data["evaluation"]["cells"][0]["error"] = "E2B sandbox execution failed: timeout"
    ckpt_prompt.write_text(json.dumps(ckpt_data), encoding="utf-8")

    report3 = evaluate_shared_ablation_variants(
        variants_dir, tasks, cfg, repeats=1, output_path=output_json
    )
    assert evaluated_paths == ["only_SHARED_PROMPT"]
    assert report3["resumed_variant_ids"] == ["only_SHARED_SKILLS"]


# ---------------------------------------------------------------------------
# 2. Pi Source-12 module ablation: skips unchanged, reuses dependency closure, resumes
# ---------------------------------------------------------------------------


def test_pi_source_ablation_skips_unchanged_reuses_closure_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evo = _init_pi_controller(tmp_path)

    # Gen 1: standalone change to PI_SRC_CODING_SESSION
    wt1 = evo.create_candidate("cand-1")
    _write(
        wt1 / "packages/coding-agent/src/core/agent-session.ts",
        "export const SESSION_MODE = 'improved';\n",
    )
    evo.record_candidate_manifest(
        "cand-1",
        {
            "schema_version": 1,
            "change_id": "chg-session",
            "layer": "agent_core_source",
            "primary_module": "PI_SRC_CODING_SESSION",
            "compound_modules": [],
            "files": ["packages/coding-agent/src/core/agent-session.ts"],
            "requires_rebuild": True,
            "failure_evidence": ["t1 failed"],
            "root_cause": "session",
            "mechanism": "improve session",
            "why_this_component": "session owner",
            "predicted_fixes": ["t1"],
            "regression_risks": ["none"],
            "targeted_checks": ["smoke"],
            "analysis_tags": ["test"],
        },
    )
    out1 = evo.repair_until_valid("cand-1", lambda ctx: "submit", max_attempts=1)
    assert out1.ready_for_performance_gate
    evo.accept(out1, performance_gate_passed=True, performance_gate_ref="gate1.json")

    # Gen 2: atomic compound change spanning PI_SRC_PROMPT_LOADER + PI_SRC_CONTEXT
    wt2 = evo.create_candidate("cand-2")
    _write(
        wt2 / "packages/coding-agent/src/core/system-prompt.ts",
        "export const PROMPT = 2;\n",
    )
    _write(
        wt2 / "packages/coding-agent/src/core/model-runtime.ts",
        "export const CTX = 2;\n",
    )
    evo.record_candidate_manifest(
        "cand-2",
        {
            "schema_version": 1,
            "change_id": "chg-compound",
            "layer": "agent_core_source",
            "primary_module": "PI_SRC_PROMPT_LOADER",
            "compound_modules": ["PI_SRC_CONTEXT"],
            "files": [
                "packages/coding-agent/src/core/system-prompt.ts",
                "packages/coding-agent/src/core/model-runtime.ts",
            ],
            "requires_rebuild": True,
            "failure_evidence": ["t2 failed"],
            "root_cause": "context+prompt",
            "mechanism": "sync prompt and context",
            "why_this_component": "both owners",
            "predicted_fixes": ["t2"],
            "regression_risks": ["none"],
            "targeted_checks": ["smoke"],
            "analysis_tags": ["test"],
        },
    )
    out2 = evo.repair_until_valid("cand-2", lambda ctx: "submit", max_attempts=1)
    assert out2.ready_for_performance_gate
    evo.accept(out2, performance_gate_passed=True, performance_gate_ref="gate2.json")

    baseline_harness = tmp_path / "agent_r0"
    _write(baseline_harness / "manifest.json", json.dumps({"kind": "cli-agent", "agent": "pi"}))
    _write(baseline_harness / "workspace/AGENTS.md", "# A0\n")

    tasks = [SimpleNamespace(task_id="t1", id="t1"), SimpleNamespace(task_id="t2", id="t2")]
    cfg = RunConfig(model="gpt-5", harness_name="pi", test_rollouts_per_task=1)

    eval_commits: list[str] = []

    def fake_eval(harness, task_list, variant_cfg, *, repeats=1):
        eval_commits.append(str(getattr(variant_cfg, "pi_source_commit", "")))
        return _make_eval(["t1", "t2"], {"t1": 1.0, "t2": 0.5})

    monkeypatch.setattr("rsibench.pi_source.ablation.evaluate_harness", fake_eval)
    output_path = tmp_path / "pi_ablation" / "results.json"
    report = evaluate_pi_source_ablation(
        evo,
        baseline_harness_dir=baseline_harness,
        test_tasks=tasks,
        cfg=cfg,
        output_path=output_path,
    )
    assert report["invalid"] is False
    assert set(report["changed_modules"]) == {
        "PI_SRC_CODING_SESSION",
        "PI_SRC_CONTEXT",
        "PI_SRC_PROMPT_LOADER",
    }
    assert len(report["skipped_unchanged_modules"]) == 9
    # Only 2 evaluations: PI_SRC_CODING_SESSION + 1 for the shared closure (PI_SRC_CONTEXT, PI_SRC_PROMPT_LOADER)
    assert len(eval_commits) == 2

    by_module = {row["module"]: row for row in report["variants"]}
    assert by_module["PI_SRC_AGENT_LOOP"]["evaluation_source"] == "skipped_unchanged_module"
    assert by_module["PI_SRC_CODING_SESSION"]["evaluation_source"] == "fresh_source_module_ablation"
    assert by_module["PI_SRC_CODING_SESSION"]["independently_identifiable"] is True

    closure_sources = [
        by_module["PI_SRC_CONTEXT"]["evaluation_source"],
        by_module["PI_SRC_PROMPT_LOADER"]["evaluation_source"],
    ]
    assert sorted(closure_sources) == ["fresh_source_module_ablation", "reused_dependency_closure"]
    assert by_module["PI_SRC_CONTEXT"]["independently_identifiable"] is False
    assert by_module["PI_SRC_PROMPT_LOADER"]["independently_identifiable"] is False
    # Reused closure must not double-count tokens
    assert report["additional_task_agent_tokens"] == 400

    # Resume from checkpoints: 0 extra evaluate_harness calls
    eval_commits.clear()
    report_resumed = evaluate_pi_source_ablation(
        evo,
        baseline_harness_dir=baseline_harness,
        test_tasks=tasks,
        cfg=cfg,
        output_path=output_path,
    )
    assert eval_commits == []
    assert "PI_SRC_CODING_SESSION" in report_resumed["resumed_modules"]


# ---------------------------------------------------------------------------
# 3. OOD matrix: planning, dry-run, frozen A0/A_last transfer, provenance fail-closed
# ---------------------------------------------------------------------------


def _copy_minimal_catalog(root: Path, *, include_extra_bench: bool = True) -> None:
    cfg = root / "configs"
    for sub in ("bench", "model", "agent", "backend"):
        (cfg / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "configs/bench/terminal.yaml", cfg / "bench/terminal.yaml")
    if include_extra_bench:
        shutil.copy2(REPO_ROOT / "configs/bench/science.yaml", cfg / "bench/science.yaml")
    shutil.copy2(REPO_ROOT / "configs/model/gpt-5.yaml", cfg / "model/gpt-5.yaml")
    for agent_file in (REPO_ROOT / "configs/agent").glob("*.yaml"):
        shutil.copy2(agent_file, cfg / "agent" / agent_file.name)
    shutil.copy2(REPO_ROOT / "configs/backend/docker.yaml", cfg / "backend/docker.yaml")
    shutil.copy2(REPO_ROOT / "configs/backend/e2b.yaml", cfg / "backend/e2b.yaml")


def _write_frozen_source_cell(
    cell_dir: Path,
    *,
    bench: str,
    model: str,
    agent: str,
    pi_source: bool = False,
    pi_pkg_root: Path | None = None,
) -> Path:
    a0 = cell_dir / "agent_r0"
    a_last = cell_dir / "best_harness"
    for idx, endpoint in enumerate((a0, a_last)):
        _write(endpoint / "manifest.json", json.dumps({"kind": "cli-agent", "agent": agent}) + "\n")
        _write(
            endpoint / "workspace/AGENTS.md",
            f"# {'A0' if idx == 0 else 'A1'}\n",
        )
        if pi_source:
            assert pi_pkg_root is not None
            bind_pi_source_runtime(
                endpoint,
                generation=idx,
                source_commit=f"commit-{idx}",
                package_root=pi_pkg_root,
                node_executable=sys.executable,
            )
    _write(
        cell_dir / "best_harness.json",
        json.dumps({"source_round": 1, "generation": 1, "path": "best_harness"}) + "\n",
    )
    _write(
        cell_dir / "result.json",
        json.dumps({"bench": bench, "model": model, "agent": agent, "accepted_rounds": [1]}) + "\n",
    )
    prov: dict[str, object] = {
        "schema_version": 1,
        "config": {
            "model": model,
            "harness_name": agent,
            "task_source": bench,
            "pi_source_mode": pi_source,
        },
    }
    if pi_source:
        prov["pi_source_evolution"] = {
            "schema_version": 1,
            "mode": "source",
            "meta_agent": "pi",
            "upstream_commit": "commit-0",
        }
    _write(cell_dir / "provenance.json", json.dumps(prov) + "\n")
    return cell_dir


def test_ood_planning_dry_run_execution_and_fail_closed_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _copy_minimal_catalog(tmp_path)

    from rsibench.catalog import ConfigCatalog

    catalog = ConfigCatalog.load(tmp_path / "configs")
    plan = plan_ood_matrix(
        catalog,
        source_run="src1",
        model="gpt-5",
        agent="pi",
        source_benches=["terminal"],
        target_benches=["science"],
        backend="docker",
    )
    assert len(plan.cells) == 1
    assert plan.cells[0].environment_type == "docker"

    # Reject unknown bench / disallowed backend
    with pytest.raises(OodValidationError, match="unknown benchmark"):
        plan_ood_matrix(catalog, source_run="src1", model="gpt-5", agent="pi", target_benches=["nope"])
    with pytest.raises(SystemExit, match="unknown backend"):
        plan_ood_matrix(catalog, source_run="src1", model="gpt-5", agent="pi", backend="unsupported-cluster")

    # Dry-run via CLI
    rc_dry = main(
        [
            "--repo-root",
            str(tmp_path),
            "ood",
            "--source-run",
            "src1",
            "--model",
            "gpt-5",
            "--agent",
            "pi",
            "--source-bench",
            "terminal",
            "--target-bench",
            "science",
            "--backend",
            "docker",
            "--dry-run",
        ]
    )
    assert rc_dry == 0
    assert "terminal -> science" in capsys.readouterr().out

    # Provenance validation: Pi source and workspace variants
    pi_pkg = tmp_path / "pi_pkg"
    _write(pi_pkg / "dist/cli.js", "console.log('0.82.1');\n")
    src_cell = _write_frozen_source_cell(
        tmp_path / "runs/src_run/cells/terminal/gpt-5/pi",
        bench="terminal",
        model="gpt-5",
        agent="pi",
        pi_source=True,
        pi_pkg_root=pi_pkg,
    )
    bundle = validate_source_checkpoint_provenance(
        src_cell, expected_bench="terminal", expected_model="gpt-5", expected_agent="pi"
    )
    assert bundle.pi_source_mode is True
    assert bundle.generation == 1

    # Fail closed on agent / model / bench / provenance mismatch
    with pytest.raises(OodValidationError, match="agent mismatch"):
        validate_source_checkpoint_provenance(
            src_cell, expected_bench="terminal", expected_model="gpt-5", expected_agent="codex"
        )
    with pytest.raises(OodValidationError, match="model mismatch"):
        validate_source_checkpoint_provenance(
            src_cell, expected_bench="terminal", expected_model="mock", expected_agent="pi"
        )
    with pytest.raises(OodValidationError, match="bench mismatch"):
        validate_source_checkpoint_provenance(
            src_cell, expected_bench="science", expected_model="gpt-5", expected_agent="pi"
        )

    # Missing provenance fails closed
    bad_cell = _write_frozen_source_cell(
        tmp_path / "runs/bad_src/cells/terminal/gpt-5/claude-code",
        bench="terminal",
        model="gpt-5",
        agent="claude-code",
    )
    (bad_cell / "provenance.json").unlink()
    with pytest.raises(OodValidationError, match="missing provenance.json"):
        validate_source_checkpoint_provenance(
            bad_cell, expected_bench="terminal", expected_model="gpt-5", expected_agent="claude-code"
        )

    # End-to-end mocked `rsibench ood` run on target benchmark test split -> ood_results.json + ood_summary.csv
    split_ids = [f"sci-te{i:02d}" for i in range(15, 0, -1)]
    selected_ids = sorted(split_ids[:8])
    _write(
        tmp_path / "data/science/split.json",
        json.dumps({"train": ["sci-tr1"], "test": split_ids}),
    )
    _write(
        tmp_path / "configs/bench/science.yaml",
        "\n".join(
            [
                "name: science",
                "provider: harbor-local",
                "tasks: data/science/tasks",
                "split: data/science/split.json",
                "test-size: 8",
            ]
        )
        + "\n",
    )

    class _FakeProvider:
        def tasks(self, root: str):
            return [
                SimpleNamespace(task_id=tid, id=tid)
                for tid in ["sci-tr1", *split_ids]
            ]

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("rsibench.providers.get_provider", lambda name: _FakeProvider())
    monkeypatch.setattr(
        "rsibench.preflight.bench_readiness.selected_bench_readiness_issues",
        lambda root, benches, readiness="formal": {},
    )
    monkeypatch.setattr(
        "rsibench.preflight.model_preflight.preflight_models",
        lambda models: {m.name: SimpleNamespace(ok=True, error="") for m in models},
    )

    ood_calls: list[tuple[str, str, int]] = []

    def fake_ood_eval(harness_dir, eval_tasks, eval_cfg, *, resume_outcomes=None, prior_infra_attempts=None, outcome_callback=None):
        endpoint_name = Path(harness_dir).name
        commit = str(getattr(eval_cfg, "pi_source_commit", ""))
        ood_calls.append((endpoint_name, commit, len(resume_outcomes or {})))
        assert [task.task_id for task in eval_tasks] == selected_ids
        rewards = {tid: float(i < 6) for i, tid in enumerate(selected_ids)}
        ev = _make_eval(selected_ids, rewards)
        if outcome_callback is not None:
            for cell in ev.cells:
                score = next(s for s in ev.scores if s.task_id == cell.task_id)
                outcome_callback((cell.task_id, cell.repeat_index), (score, []))
        return ev

    monkeypatch.setattr("rsibench.ood.evaluate_harness", fake_ood_eval)
    ood_args = [
        "--repo-root",
        str(tmp_path),
        "ood",
        "--source-run",
        "src_run",
        "--model",
        "gpt-5",
        "--agent",
        "pi",
        "--source-bench",
        "terminal",
        "--target-bench",
        "science",
        "--backend",
        "docker",
        "--test-rollouts-per-task",
        "1",
        "--run-id",
        "ood_test_1",
    ]
    baseline_path = tmp_path / "runs/src_run/cells/science/gpt-5/pi/result.json"
    with pytest.raises(SystemExit, match="target baseline for science/gpt-5/pi"):
        main(ood_args)
    for invalid_result in ({}, {"V_test_A0": True}, {"V_test_A0": float("nan")}, {"V_test_A0": 1.5}):
        _write(baseline_path, json.dumps(invalid_result))
        with pytest.raises(SystemExit, match="science/gpt-5/pi.*V_test_A0"):
            main(ood_args)
    assert ood_calls == []

    _write(baseline_path, json.dumps({"V_test_A0": 0.25}))
    assert main(ood_args) == 0
    assert ood_calls == [("best_harness", "commit-1", 0)]

    ood_json = tmp_path / "runs/ood_test_1/ood_results.json"
    ood_csv = tmp_path / "runs/ood_test_1/ood_summary.csv"
    assert ood_json.is_file()
    assert ood_csv.is_file()

    payload = json.loads(ood_json.read_text(encoding="utf-8"))
    assert payload["summary"] == {"total_pairs": 1, "completed_pairs": 1, "failed_pairs": 0}
    row = payload["results"][0]
    scores = {"a0_score": 0.25, "loaded_score": 0.75, "lift": 0.50}
    cell_result = json.loads((ood_json.parent / row["result"]).read_text(encoding="utf-8"))
    for key, expected in scores.items():
        assert row[key] == cell_result[key] == expected
    assert row["held_out_test_usage"]["scope"] == "held_out_test_A_last_only"

    csv_rows = list(csv.DictReader(ood_csv.open(encoding="utf-8")))
    assert len(csv_rows) == 1
    assert csv_rows[0]["source_bench"] == "terminal"
    assert csv_rows[0]["target_bench"] == "science"
    for key, expected in scores.items():
        assert float(csv_rows[0][key]) == expected

    # Re-evaluating the same pair with matching RunConfig reuses endpoint checkpoints
    ood_calls.clear()
    reuse_cfg = RunConfig.from_cell(
        catalog.benches["science"],
        catalog.models["gpt-5"],
        catalog.agents["pi"],
        catalog.backends["docker"],
        num_steps=0,
        condition="no_update",
        select="test",
        shuffle_seed=42,
        test_rollouts_per_task=1,
    )
    pair_res = evaluate_frozen_ood_pair(
        bundle,
        target_bench="science",
        test_tasks=[SimpleNamespace(task_id=tid) for tid in selected_ids],
        a0_score=0.25,
        cfg=reuse_cfg,
        pair_dir=tmp_path / "runs/ood_test_1/cells/terminal/science",
        repeats=1,
    )
    assert ood_calls == [("best_harness", "commit-1", 8)]
    assert set(pair_res["checkpoints"]) == {"A_last"}
    assert pair_res["checkpoints"]["A_last"]["reused_clean_cell_count"] == 8
