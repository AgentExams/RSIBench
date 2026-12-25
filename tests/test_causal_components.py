"""Phase 4 boundary tests for causal components (findings, targets, review)."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rsibench.agent_state import AgentState
from rsibench.causal_components import (
    CAUSAL_COMPONENTS,
    CausalComponentsError,
    describe_causal_components,
    parse_causal_components,
    resolve_causal_components,
)
from rsibench.config import RunConfig
from rsibench.counterfactual_gate import (
    CounterfactualGateError,
    build_counterfactual_contract,
    build_incremental_counterfactual_contract,
    validate_candidate_uses_findings,
    validate_counterfactual_findings,
)
from rsibench.ledger import Ledger
from rsibench.meta_workspace import TrajRecord
from rsibench.pi_source import (
    ChangeManifest,
    CommandSpec,
    PiSourceEvolution,
    SourceModuleRegistry,
    pi_shared_baseline_overlays,
)
from rsibench.pi_source.learning import collect_evolution_history
from rsibench.pi_source.meta_runner import PerformanceGateDecision, PiSourceMetaRunner
from rsibench.pi_source.performance_gate import LocalPiTargetedTrainingGate
from rsibench.pi_source.pi_adapter import PiSourceMetaAdapter
from rsibench.pi_source.round import (
    _add_improvement_regression_anchor,
    _frozen_validation_surface,
    _load_or_initialize_regression_anchors,
    run_pi_source_round,
)
from rsibench.providers.base import TaskRecord
from rsibench.training_batch import TrainingBatchEvaluation
from rsibench.types import Evaluation, EvaluationCell, TaskScore
from rsibench.usage import UsageMeter


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_manifest(
    change_id: str,
    *,
    files: tuple[str, ...] = ("packages/coding-agent/src/core/agent-session.ts",),
    predicted_fixes: tuple[str, ...] = ("t_mix1",),
    failure_evidence: tuple[str, ...] = (
        "task=t_mix1; failure_repeat=0; action=action_01",
    ),
    evidence_basis: str = "within_task_contrast",
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "change_id": change_id,
        "layer": "agent_core_source",
        "primary_module": "PI_SRC_CODING_SESSION",
        "compound_modules": [],
        "files": list(files),
        "requires_rebuild": True,
        "failure_evidence": list(failure_evidence),
        "evidence_basis": evidence_basis,
        "root_cause": "session behavior",
        "mechanism": "adjust session execution policy",
        "why_this_component": "core session controller",
        "predicted_fixes": list(predicted_fixes),
        "regression_risks": ["none"],
        "targeted_checks": ["agent-session"],
        "analysis_tags": ["test"],
    }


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


def _init_controller(tmp_path: Path) -> PiSourceEvolution:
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


def _make_pi_harness(root: Path) -> Path:
    _write(root / "manifest.json", json.dumps({"kind": "cli-agent", "agent": "pi"}) + "\n")
    _write(root / "workspace" / "AGENTS.md", "# Baseline\n")
    return root


def _make_training_eval(
    rewards_by_task: dict[str, list[float]],
    *,
    rollout_root: Path | None = None,
) -> TrainingBatchEvaluation:
    trajectories: list[TrajRecord] = []
    mean_by_task: dict[str, float] = {}
    for task_id, repeats in rewards_by_task.items():
        mean_by_task[task_id] = sum(repeats) / len(repeats)
        for rep_idx, reward in enumerate(repeats):
            trajectories.append(
                TrajRecord(
                    task_id=task_id,
                    repeat_index=rep_idx,
                    reward=reward,
                    passed=int(reward >= 1.0),
                    total=1,
                    tokens=10,
                    cost_usd=0.001,
                    output_excerpt="ok",
                )
            )
            if rollout_root is not None:
                rep_dir = rollout_root / task_id / f"repeat_{rep_idx:02d}"
                rep_dir.mkdir(parents=True, exist_ok=True)
                _write(rep_dir / "trajectory.jsonl", '{"event":"step"}\n')
                _write(
                    rep_dir / "score.json",
                    json.dumps(
                        {"task_id": task_id, "reward": reward, "trajectory": "trajectory.jsonl"}
                    )
                    + "\n",
                )
    return TrainingBatchEvaluation(
        task_ids=list(rewards_by_task),
        trajectories=trajectories,
        mean_reward=sum(mean_by_task.values()) / len(mean_by_task),
        clean_trajectories=len(trajectories),
        infra_errors=0,
        total_tokens=sum(r.tokens for r in trajectories),
        rewards_by_task=mean_by_task,
        scored_tasks=len(mean_by_task),
    )


def _make_eval_from_cells(
    cell_specs: list[tuple[str, int, float, str | None]],
    *,
    artifact_root: Path | None = None,
    source_commit: str | None = None,
) -> Evaluation:
    cells: list[EvaluationCell] = []
    by_task: dict[str, list[EvaluationCell]] = {}
    for tid, rep, reward, error in cell_specs:
        art_dir: str | None = None
        if artifact_root is not None:
            tdir = artifact_root / tid / f"repeat_{rep:02d}"
            tdir.mkdir(parents=True, exist_ok=True)
            _write(tdir / "result.json", json.dumps({"reward": reward, "error": error}) + "\n")
            _write(tdir / "agent" / "trajectory.json", '{"steps": 1}\n')
            art_dir = str(tdir)
        mech = (
            {"pi_source_runtime": {"verified": True, "source_commit": source_commit}}
            if source_commit
            else {}
        )
        cell = EvaluationCell(
            task_id=tid,
            repeat_index=rep,
            reward=None if error else reward,
            cost_tokens=15,
            cost_usd=0.002,
            error=error,
            artifact_ref=art_dir,
            mechanism_evidence=mech,
        )
        cells.append(cell)
        by_task.setdefault(tid, []).append(cell)
    scores = [
        TaskScore(
            task_id=tid,
            reward=sum(float(c.reward or 0.0) for c in group) / len(group),
            tests_passed=sum(int(float(c.reward or 0.0) >= 1.0) for c in group),
            tests_total=len(group),
            cost_tokens=sum(c.cost_tokens for c in group),
            cost_usd=sum(c.cost_usd for c in group),
        )
        for tid, group in by_task.items()
    ]
    mean = sum(s.reward for s in scores) / len(scores)
    return Evaluation(
        scores=scores,
        value=mean,
        mean_reward=mean,
        mean_cost=15.0,
        mean_guard=0.0,
        total_tokens=sum(c.cost_tokens for c in cells),
        total_usd=sum(c.cost_usd for c in cells),
        cells=cells,
    )


def _write_analysis_index(path: Path, task_details: list[dict[str, object]]) -> Path:
    return _write(
        path,
        json.dumps(
            {
                "schema_version": 1,
                "analysis_method": "unit-test",
                "within_task_contrast_count": sum(
                    1 for row in task_details if row.get("successful_repeats")
                ),
                "task_details": task_details,
            },
            indent=2,
        )
        + "\n",
    )


# ---------------------------------------------------------------------------
# 1. parse_causal_components & resolve_causal_components
# ---------------------------------------------------------------------------


def test_causal_component_parsing_and_resolution() -> None:
    assert parse_causal_components("") == frozenset()
    assert parse_causal_components("findings") == frozenset({"findings"})
    assert parse_causal_components(" targets , review ") == frozenset({"targets", "review"})
    assert parse_causal_components("findings,targets,review") == frozenset(CAUSAL_COMPONENTS)

    with pytest.raises(CausalComponentsError, match="unknown causal component"):
        parse_causal_components("findings,bogus")
    with pytest.raises(CausalComponentsError, match="repeat a token"):
        parse_causal_components("findings,findings")

    # meta_strategy="causal" implies all 3
    all_causal = resolve_causal_components(RunConfig(meta_strategy="causal", causal_components=""))
    assert all_causal == frozenset(CAUSAL_COMPONENTS)
    assert describe_causal_components(all_causal) == "causal"

    # Partial explicit spec under causal raises
    with pytest.raises(ValueError, match="implies all causal components"):
        RunConfig(meta_strategy="causal", causal_components="findings,targets")

    # Standalone and combined under direct
    for spec, label in (
        ("", "direct"),
        ("findings", "direct+findings"),
        ("targets", "direct+targets"),
        ("review", "direct+review"),
        ("review,findings", "direct+findings+review"),
    ):
        comps = resolve_causal_components(RunConfig(meta_strategy="direct", causal_components=spec))
        assert describe_causal_components(comps) == label


# ---------------------------------------------------------------------------
# 2. findings: validation, host runner enforcement, and no --continue leakage
# ---------------------------------------------------------------------------


def test_findings_contract_validation_and_runner_enforcement(tmp_path: Path) -> None:
    index_path = _write_analysis_index(
        tmp_path / "analysis" / "index.json",
        [
            {
                "task_id": "t_zero",
                "successful_repeats": [],
                "failed_repeats": [0, 1, 2],
                "rollout_action_counts": {"0": 4, "1": 3, "2": 2},
            },
            {
                "task_id": "t_mix",
                "successful_repeats": [2],
                "failed_repeats": [0, 1],
                "rollout_action_counts": {"0": 5, "1": 4},
            },
        ],
    )
    contract = build_counterfactual_contract([str(index_path.resolve())])
    # Mixed strictly precedes zero-pass
    assert [row["task_id"] for row in contract["required_tasks"]] == ["t_mix", "t_zero"]

    valid_findings = {
        "schema_version": 1,
        "findings": [
            {
                "task_id": "t_zero",
                "failure_repeat": 0,
                "pass_repeat": None,
                "wrong_action": "action_02: skipped validation",
                "verifier_consequence": "assertion failed",
                "pass_difference": "no same-task success exists",
                "counterfactual": "run unit tests before exiting",
            },
            {
                "task_id": "t_mix",
                "failure_repeat": 1,
                "pass_repeat": 2,
                "wrong_action": "action_03: overwrote config",
                "verifier_consequence": "missing key",
                "pass_difference": "repeat 2 merged keys instead",
                "counterfactual": "merge existing keys instead of overwriting",
            },
        ],
    }
    normalized = validate_counterfactual_findings(valid_findings, contract)
    assert [row["task_id"] for row in normalized["findings"]] == ["t_mix", "t_zero"]

    # Missing coverage -> fails
    with pytest.raises(CounterfactualGateError, match="missing counterfactual findings"):
        validate_counterfactual_findings(
            {"schema_version": 1, "findings": [valid_findings["findings"][1]]},
            contract,
        )

    # Bad action_NN -> fails
    bad_action = json.loads(json.dumps(valid_findings))
    bad_action["findings"][1]["wrong_action"] = "action_99: nonexistent"
    with pytest.raises(CounterfactualGateError, match="outside 1..4"):
        validate_counterfactual_findings(bad_action, contract)

    # Zero-pass with non-null pass_repeat -> fails
    bad_zero = json.loads(json.dumps(valid_findings))
    bad_zero["findings"][0]["pass_repeat"] = 1
    with pytest.raises(CounterfactualGateError, match="requires pass_repeat=null"):
        validate_counterfactual_findings(bad_zero, contract)

    # Citation checks
    assert validate_candidate_uses_findings(
        ["task=t_mix; failure_repeat=1; action=action_03"], "within_task_contrast", normalized
    ) == ()
    assert validate_candidate_uses_findings(["unrelated"], "within_task_contrast", normalized)
    assert validate_candidate_uses_findings(
        ["task=t_mix; failure_repeat=1"], "cross_task_pattern", normalized
    )

    # Incremental contract carries valid prior finding and refreshes only specified tasks
    inc = build_incremental_counterfactual_contract(
        [str(index_path.resolve())],
        prior_findings=normalized,
        refresh_task_ids=("t_mix",),
    )
    assert [row["task_id"] for row in inc["carried_findings"]] == ["t_zero"]
    assert [row["task_id"] for row in inc["refresh_tasks"]] == ["t_mix"]

    # PiSourceMetaRunner enforces host-side counterfactual-findings.json schema + coverage
    evo = _init_controller(tmp_path / "runner_case")
    bad_index = _write_analysis_index(
        tmp_path / "runner_case" / "analysis" / "index.json",
        [
            {
                "task_id": "t_mix1",
                "successful_repeats": [1],
                "failed_repeats": [0],
                "rollout_action_counts": {"0": 4},
            }
        ],
    )

    class _MissingFindingsAdapter:
        timeout_seconds = 60
        last_tokens = 0
        last_cost_usd = 0.0

        def __call__(self, request, attempt_root: Path):
            _write(
                Path(request.candidate_worktree) / "packages/coding-agent/src/core/agent-session.ts",
                "export const SESSION_MODE = 'edit-without-findings';\n",
            )
            return {
                "schema_version": 1,
                "decision": "submit",
                "rationale": "edit without writing findings",
                "manifest": ChangeManifest.from_mapping(_make_manifest("chg-nofind")).to_meta_submission_json(),
            }

    runner = PiSourceMetaRunner(evo, _MissingFindingsAdapter())
    rejected = runner.run_candidate(
        "round-01",
        failure_evidence=(str(bad_index.resolve()),),
        performance_gate=lambda o, p: pytest.fail("gate must not run without valid findings"),
        max_repair_attempts=1,
        post_validation_review=False,
        causal_findings=True,
        full_training_gate=True,
    )
    assert rejected.status == "source_validation_failed"
    assert rejected.validation_score == 0.0
    strategy_path = evo.records / "round-01" / "strategy-validation.json"
    assert strategy_path.is_file()
    assert not json.loads(strategy_path.read_text(encoding="utf-8"))["passed"]


def test_findings_session_isolated_from_edit_session_no_continue_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rsibench.integrations.harbor_meta_agent import _make_rsibench_meta_cls

    # Fake harbor base classes so RSIBenchMetaPi can be instantiated without Harbor installed
    import sys as _sys
    import types

    fake_harbor = types.ModuleType("harbor")
    fake_agents = types.ModuleType("harbor.agents")
    fake_installed = types.ModuleType("harbor.agents.installed")
    fake_base = types.ModuleType("harbor.agents.installed.base")
    fake_pi_mod = types.ModuleType("harbor.agents.installed.pi")
    fake_env_mod = types.ModuleType("harbor.environments")
    fake_env_base = types.ModuleType("harbor.environments.base")
    fake_models = types.ModuleType("harbor.models")
    fake_agent_models = types.ModuleType("harbor.models.agent")
    fake_ctx_mod = types.ModuleType("harbor.models.agent.context")

    class _BaseEnv:
        pass

    class _AgentCtx:
        pass

    class _FakePi:
        _OUTPUT_FILENAME = "pi.txt"

        def __init__(self, *args, **kwargs):
            self.model_name = "rsibench/gpt-5"
            self._extra_env = {}
            self.logs_dir = tmp_path / "logs"

        async def setup(self, environment):
            pass

        async def exec_as_agent(self, environment, command: str, env=None):
            return await environment.exec(command=command, user="agent")

        async def run(self, instruction, environment, context):
            pass

    fake_pi_mod.Pi = _FakePi
    fake_env_base.BaseEnvironment = _BaseEnv
    fake_ctx_mod.AgentContext = _AgentCtx
    monkeypatch.setitem(_sys.modules, "harbor", fake_harbor)
    monkeypatch.setitem(_sys.modules, "harbor.agents", fake_agents)
    monkeypatch.setitem(_sys.modules, "harbor.agents.installed", fake_installed)
    monkeypatch.setitem(_sys.modules, "harbor.agents.installed.base", fake_base)
    monkeypatch.setitem(_sys.modules, "harbor.agents.installed.pi", fake_pi_mod)
    monkeypatch.setitem(_sys.modules, "harbor.environments", fake_env_mod)
    monkeypatch.setitem(_sys.modules, "harbor.environments.base", fake_env_base)
    monkeypatch.setitem(_sys.modules, "harbor.models", fake_models)
    monkeypatch.setitem(_sys.modules, "harbor.models.agent", fake_agent_models)
    monkeypatch.setitem(_sys.modules, "harbor.models.agent.context", fake_ctx_mod)

    MetaPiCls = _make_rsibench_meta_cls("pi")
    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    harness_dir = _make_pi_harness(tmp_path / "harness")
    agent = MetaPiCls(
        rsibench_task_agent_dir=str(harness_dir),
        rsibench_source_candidate_dir=str(cand_dir),
        rsibench_source_prompt="Edit candidate source cleanly.",
        rsibench_source_max_repair_attempts=1,
    )

    recorded_pi_cmds: list[str] = []

    class _FakeExecResult:
        def __init__(self, return_code: int = 0, stdout: str = "", stderr: str = ""):
            self.return_code = return_code
            self.stdout = stdout
            self.stderr = stderr

    class _FakeEnvironment:
        async def exec(
            self,
            command: str,
            user: str = "root",
            env: dict[str, str] | None = None,
            cwd: str | None = None,
            timeout_sec: int | None = None,
        ):
            if "pi --print --mode json" in command:
                recorded_pi_cmds.append(command)
            if "test -f /logs/agent/pi-source-protocol-attempts" in command:
                return _FakeExecResult(0, "0\n")
            if "wc -c <" in command:
                return _FakeExecResult(0, "0\n")
            if "sys.exit(0 if value.get('required_tasks') else 3)" in command:
                return _FakeExecResult(0)
            return _FakeExecResult(0)

        async def upload_file(self, src: Path | str, dst: str) -> None:
            return None

        async def download_file(self, src: str, dst: Path | str) -> None:
            return None

    asyncio.run(agent.run("Edit candidate source cleanly.", _FakeEnvironment(), _AgentCtx()))

    assert len(recorded_pi_cmds) == 2
    findings_cmd, edit_cmd = recorded_pi_cmds
    assert "COUNTERFACTUAL EVIDENCE FILE PHASE" in findings_cmd
    assert "--continue" not in findings_cmd
    # Fresh edit session must NOT inherit --continue from the findings session
    assert "COUNTERFACTUAL GATE PASSED" in edit_cmd
    assert "/logs/agent/counterfactual-findings.json" in edit_cmd
    assert "--continue" not in edit_cmd


# ---------------------------------------------------------------------------
# 3. targets: mixed-first priority, anchors, targeted gate, post-accept refresh
# ---------------------------------------------------------------------------


def test_targets_mixed_before_zero_anchors_and_post_accept_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    training = _make_training_eval(
        {
            "t_anchor": [1.0, 1.0, 1.0],
            "t_zero1": [0.0, 0.0, 0.0],
            "t_mix_1of3": [1.0, 0.0, 0.0],
            "t_mix_2of3": [1.0, 1.0, 0.0],
            "t_zero2": [0.0, 0.0, 0.0],
        }
    )
    surface = _frozen_validation_surface(
        training,
        train_task_ids=["t_anchor", "t_zero1", "t_mix_1of3", "t_mix_2of3", "t_zero2"],
        repeats=3,
    )
    # 3/3 excluded; mixed (1/3, 2/3) strictly before 0/3
    assert surface == ("t_mix_1of3", "t_mix_2of3", "t_zero1", "t_zero2")

    # Deterministic initial 3/3 anchor + deterministic improvement anchor
    anchor_file = tmp_path / "anchors.json"
    anchors1 = _load_or_initialize_regression_anchors(
        anchor_file,
        training=training,
        train_task_ids=list(training.task_ids),
        repeats=3,
        selection_key="42:original:commit0",
    )
    assert anchors1 == ("t_anchor",)

    evo = _init_controller(tmp_path / "targets_evo")
    harness = _make_pi_harness(tmp_path / "pi_harness")
    wt = evo.create_candidate("cand-t1")
    _write(
        wt / "packages/coding-agent/src/core/agent-session.ts",
        "export const SESSION_MODE = 'targets-v1';\n",
    )
    evo.record_candidate_manifest(
        "cand-t1",
        _make_manifest(
            "chg-t1",
            predicted_fixes=("t_mix_1of3",),
            failure_evidence=("task=t_mix_1of3; failure_repeat=0; action=action_01",),
        ),
    )
    outcome = evo.repair_until_valid("cand-t1", lambda ctx: "submit", max_attempts=1)
    pkg = evo.runtime_package_root(outcome.validation)

    tasks = [
        TaskRecord(task_id=tid, source="test", category="terminal", instruction=tid)
        for tid in training.task_ids
    ]
    cfg = RunConfig(
        model="gpt-5",
        harness_name="pi",
        select="train",
        meta_strategy="direct",
        causal_components="targets",
        train_rollouts_per_task=3,
        test_rollouts_per_task=3,
        num_steps=1,
        budget_tokens=100_000,
    )

    gate = LocalPiTargetedTrainingGate(
        evo,
        harness_dir=harness,
        tasks=tasks,
        accepted_training=training,
        cfg=cfg,
        repeats=3,
        evidence_root=tmp_path / "gate_targets",
        eligible_target_task_ids=surface,
        anchor_task_ids=anchors1,
        direct_full_training=False,
    )

    # Anchor regression vetoes acceptance even when declared target improves
    def fake_eval_anchor_regressed(harness_dir, eval_tasks, eval_cfg, **kwargs) -> Evaluation:
        ids = [t.task_id for t in eval_tasks]
        assert set(ids) == {"t_mix_1of3", "t_anchor"}
        cells = []
        for rep in range(3):
            cells.append(("t_mix_1of3", rep, 1.0, None))
            cells.append(("t_anchor", rep, 0.0 if rep == 0 else 1.0, None))
        return _make_eval_from_cells(cells)

    monkeypatch.setattr(
        "rsibench.pi_source.performance_gate.evaluate_harness",
        fake_eval_anchor_regressed,
    )
    regressed = gate(outcome, pkg)
    assert regressed.passed is False
    assert regressed.reason == "targeted_training_regressed"

    # Full run_pi_source_round with causal_components="targets":
    # - evaluates only declared target + initial 3/3 anchor in gate
    # - adds deterministic improvement anchor
    # - refreshes only un-evaluated mixed task (t_mix_2of3), NOT t_zero1/t_zero2!
    run_dir = tmp_path / "rt"
    evo2 = _init_controller(run_dir)
    state = AgentState(run_dir, harness)
    ledger = Ledger(
        "accepted_ledger",
        run_dir / "meta_workspace" / "ledger.jsonl",
        audit_path=run_dir / "audit" / "ledger.full.jsonl",
    )
    tasks_map = {t.task_id: t for t in tasks}
    batch_calls: list[tuple[str, tuple[str, ...]]] = []

    def fake_round_batch(
        harness_dir: Path,
        ids: list[str],
        tmap: dict[str, object],
        cfg_arg: RunConfig,
        *,
        artifact_root: Path,
        **kwargs,
    ) -> TrainingBatchEvaluation:
        phase = "refresh" if "mixed-refresh" in str(artifact_root) else "baseline"
        batch_calls.append((phase, tuple(ids)))
        if phase == "baseline":
            return _make_training_eval(
                {
                    "t_anchor": [1.0, 1.0, 1.0],
                    "t_zero1": [0.0, 0.0, 0.0],
                    "t_mix_1of3": [1.0, 0.0, 0.0],
                    "t_mix_2of3": [1.0, 1.0, 0.0],
                    "t_zero2": [0.0, 0.0, 0.0],
                },
                rollout_root=artifact_root,
            )
        return _make_training_eval(
            {tid: [1.0, 0.0, 0.0] for tid in ids},
            rollout_root=artifact_root,
        )

    gate_seen_ids: list[tuple[str, ...]] = []

    def fake_gate_eval(harness_dir, eval_tasks, eval_cfg, **kwargs) -> Evaluation:
        ids = tuple(t.task_id for t in eval_tasks)
        gate_seen_ids.append(ids)
        cells = [(tid, rep, 1.0, None) for tid in ids for rep in range(3)]
        return _make_eval_from_cells(cells)

    class _TargetAdapter:
        timeout_seconds = 60
        last_tokens = 0
        last_cost_usd = 0.0

        def __call__(self, request, attempt_root: Path):
            _write(
                Path(request.candidate_worktree) / "packages/coding-agent/src/core/agent-session.ts",
                "export const SESSION_MODE = 'targets-accepted';\n",
            )
            return {
                "schema_version": 1,
                "decision": "submit",
                "rationale": "fix t_mix_1of3",
                "manifest": ChangeManifest.from_mapping(
                    _make_manifest(
                        "chg-t-acc",
                        predicted_fixes=("t_mix_1of3",),
                        failure_evidence=("task=t_mix_1of3; failure_repeat=0; action=action_01",),
                    )
                ).to_meta_submission_json(),
            }

    monkeypatch.setattr("rsibench.pi_source.round.run_training_batch", fake_round_batch)
    monkeypatch.setattr("rsibench.pi_source.round.bind_pi_source_runtime", lambda *a, **k: None)
    monkeypatch.setattr("rsibench.pi_source.performance_gate.evaluate_harness", fake_gate_eval)

    runner = PiSourceMetaRunner(evo2, _TargetAdapter())
    rec = run_pi_source_round(
        1,
        state,
        tasks_map,
        list(training.task_ids),
        UsageMeter(cfg.budget_tokens),
        ledger,
        cfg,
        controller=evo2,
        meta_runner=runner,
        test_tasks=tasks,
        max_repair_attempts=1,
        max_performance_attempts=1,
    )
    assert rec.accepted is True
    assert gate_seen_ids == [("t_mix_1of3", "t_anchor")]
    assert batch_calls == [
        ("baseline", tuple(training.task_ids)),
        ("refresh", ("t_mix_2of3",)),
    ]
    promoted_meta = rec.meta_selection["promoted_training_evidence"]
    assert promoted_meta["refreshed_remaining_mixed_task_ids"] == ["t_mix_2of3"]
    assert promoted_meta["selected_improvement_anchor_task_id"] == "t_mix_1of3"
    assert promoted_meta["next_round_anchor_task_ids"] == ["t_anchor", "t_mix_1of3"]

    # Verify deterministic improvement anchor selection stability across identical inputs
    anchor_file_a = tmp_path / "anchor_a.json"
    anchor_file_b = tmp_path / "anchor_b.json"
    payload = json.dumps({"schema_version": 1, "original_anchor_task_ids": ["t_anchor"], "improvement_anchor_task_ids": []})
    anchor_file_a.write_text(payload, encoding="utf-8")
    anchor_file_b.write_text(payload, encoding="utf-8")
    ev_path = _write(
        tmp_path / "ev.json",
        json.dumps(
            {
                "target_task_ids": ["t_a", "t_b"],
                "task_scores": [
                    {"task_id": "t_a", "delta": 0.5},
                    {"task_id": "t_b", "delta": 0.5},
                ],
            }
        ),
    )
    sel_a = _add_improvement_regression_anchor(
        anchor_file_a, gate_evidence_ref=str(ev_path), selection_key="42:1:abc123:improvement-anchor"
    )
    sel_b = _add_improvement_regression_anchor(
        anchor_file_b, gate_evidence_ref=str(ev_path), selection_key="42:1:abc123:improvement-anchor"
    )
    assert sel_a == sel_b and sel_a in {"t_a", "t_b"}


# ---------------------------------------------------------------------------
# 4. review: independent B_review <= 300s without resetting B_edit + reflection archiving
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("has_reviewer", [True, False], ids=["review-rejects", "reviewer-missing"])
def test_review_independent_budget_cap_and_reflection_archiving_on_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_reviewer: bool
) -> None:
    evo = _init_controller(tmp_path / "review_case")
    harness = _make_pi_harness(tmp_path / "pi_harness_rev")
    adapter = PiSourceMetaAdapter(
        controller=evo,
        registry=SourceModuleRegistry.pi_default(),
        node_executable=sys.executable,
        api_key="test-key",
        base_url="https://api.example.com/v1",
        model_id="gpt-5",
        timeout_seconds=1200,
        run_config=RunConfig(model="gpt-5", harness_name="pi"),
        harness_dir=harness,
        direct_mode=True,
        causal_components=("review",),
    )

    # Start candidate B_edit budget
    adapter.begin_candidate(wall_clock_seconds=1200)
    edit_deadline = adapter._candidate_deadline
    edit_deadline_ms = adapter._candidate_deadline_epoch_ms
    assert edit_deadline is not None and edit_deadline_ms is not None

    # Begin post-review budget: must set independent B_review <= 300s WITHOUT resetting B_edit!
    before_review = time.monotonic()
    adapter.begin_post_review_budget()
    assert adapter._candidate_deadline == edit_deadline
    assert adapter._candidate_deadline_epoch_ms == edit_deadline_ms
    assert adapter._post_review_deadline is not None
    assert adapter._post_review_deadline_epoch_ms is not None
    review_window = adapter._post_review_deadline - before_review
    assert 0.0 < review_window <= 300.5

    # Simulate session checkpoint + review_candidate Harbor launch
    ckpt = tmp_path / "ckpt"
    _write(ckpt / "s.jsonl", "{}\n")
    adapter._session_checkpoint_dir = ckpt
    captured_harbor: dict[str, object] = {}

    def fake_harbor_source(*args, **kwargs):
        from rsibench.integrations.harbor_meta_agent import PiSourceHarborResult

        captured_harbor["deadline_epoch_ms"] = kwargs.get("deadline_epoch_ms")
        captured_harbor["source_review_mode"] = kwargs.get("source_review_mode")
        cfg_passed = args[4]
        captured_harbor["meta_run_timeout"] = cfg_passed.meta_run_timeout
        payload = {
            "schema_version": 1,
            "decision": "revise",
            "implementation_judgment": "not_triggered",
            "behavior_judgment": "inconclusive",
            "score_judgment": "likely_noise",
            "failure_disposition": "hypothesis_ineffective",
            "runtime_trigger_evidence": [],
            "rationale": "Score improved on noise; mechanism never triggered.",
            "next_direction": "Target the resource loader instead.",
        }
        return PiSourceHarborResult(
            trial_dir="",
            session_dir=None,
            counterfactual_findings_path=None,
            stdout=json.dumps(payload),
            stderr="",
            tokens=55,
            cost_usd=0.005,
            patch="",
            self_check_passed=False,
            session_resumed=True,
            error=None,
            submission_json=payload,
        )

    monkeypatch.setattr(
        "rsibench.integrations.harbor_meta_agent.run_harbor_pi_source_meta_agent",
        fake_harbor_source,
    )

    # Run PiSourceMetaRunner with post_validation_review=True where gate passes but review rejects ("revise")
    gen0 = evo.accepted_commit()

    class _ReviewableAdapter:
        timeout_seconds = 1200

        def __init__(self, inner: PiSourceMetaAdapter) -> None:
            self._inner = inner
            self.last_tokens = 0
            self.last_cost_usd = 0.0
            self.last_duration_seconds = 0.0

        def begin_candidate(self, **kw):
            self._inner.begin_candidate(**kw)

        def end_candidate(self):
            self._inner.end_candidate()

        def begin_post_review_budget(self):
            self._inner.begin_post_review_budget()

        def __call__(self, request, attempt_root: Path):
            _write(
                Path(request.candidate_worktree) / "packages/coding-agent/src/core/agent-session.ts",
                "export const SESSION_MODE = 'review-reject-test';\n",
            )
            self._inner._session_checkpoint_dir = ckpt
            self.last_tokens = 20
            self.last_cost_usd = 0.002
            return {
                "schema_version": 1,
                "decision": "submit",
                "rationale": "submit for review",
                "manifest": ChangeManifest.from_mapping(_make_manifest("chg-rev")).to_meta_submission_json(),
            }

        def review_candidate(self, request, review_root: Path):
            out = self._inner.review_candidate(request, review_root)
            self.last_tokens = self._inner.last_tokens
            self.last_cost_usd = self._inner.last_cost_usd
            self.last_duration_seconds = self._inner.last_duration_seconds
            return out

    if not has_reviewer:
        monkeypatch.delattr(_ReviewableAdapter, "review_candidate")
    wrapped = _ReviewableAdapter(adapter)
    runner = PiSourceMetaRunner(evo, wrapped)

    def passing_gate(outcome, pkg):
        ev_path = _write(
            tmp_path / "gate_rev" / "result.json",
            json.dumps(
                {
                    "passed": True,
                    "candidate_evaluation": {
                        "cells": [
                            {
                                "task_id": "t_mix1",
                                "repeat_index": 0,
                                "reward": 1.0,
                                "mechanism_evidence": {
                                    "pi_source_runtime": {
                                        "verified": True,
                                        "source_commit": outcome.source_commit,
                                    }
                                },
                            }
                        ]
                    },
                }
            ),
        )
        return PerformanceGateDecision(
            passed=True,
            evidence_ref=str(ev_path),
            reason="direct_full_training_improved",
            feedback_ref=None,
            target_task_ids=("t_mix1",),
            eligible_target_task_ids=("t_mix1",),
            anchor_task_ids=(),
            evaluated_task_ids=("t_mix1",),
            candidate_iteration=1,
            physical_gate_attempt=1,
            total_tokens=10,
            total_usd=0.001,
            candidate_rollouts=1,
            archive_root=str(tmp_path / "gate_rev"),
            incumbent_score=0.0,
            candidate_score=1.0,
            incumbent_cached=True,
            task_agent_tokens=10,
            task_agent_usd=0.001,
        )

    res = runner.run_candidate(
        "round-01",
        failure_evidence=("index.json",),
        performance_gate=passing_gate,
        max_repair_attempts=1,
        post_validation_review=True,
        causal_findings=False,
        full_training_gate=True,
    )
    if not has_reviewer:
        assert res.status == "meta_runtime_failed"
        assert "must implement review_candidate for causal review" in res.reason
        assert evo.accepted_commit() == gen0
        assert not res.post_validation_reviews
        assert not (tmp_path / "gate_rev" / "post-review").exists()
        return
    assert runner.meta_tokens_spent == 75
    assert runner.meta_usd_spent == pytest.approx(0.007)
    assert res.status == "rejected"
    assert res.reason == "meta_post_review_rejected_causal_lift"
    assert evo.accepted_commit() == gen0
    assert captured_harbor["source_review_mode"] is True
    assert 1 <= int(captured_harbor["meta_run_timeout"]) <= 300
    assert len(res.post_validation_reviews) == 1
    rev = res.post_validation_reviews[0]
    assert rev.decision == "revise"
    ref_path = Path(rev.reflection_ref)
    assert ref_path.is_file()
    assert (ref_path.parent / "reflection.md").is_file()

    # Reflection is preserved in evolution history for next round
    history = collect_evolution_history(evo.root)
    assert history["attempts"][0]["status"] == "rejected"
    assert history["attempts"][0]["performance_attempts"][0]["reflection"]["decision"] == "revise"


def test_staged_counterfactual_gate_package_runs_isolated(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    staged = tmp_path / "_rsibench_gate"
    staged.mkdir()
    (staged / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(repo_root / "rsibench" / "counterfactual_gate.py", staged / "counterfactual_gate.py")
    shutil.copy2(repo_root / "rsibench" / "submission_parser.py", staged / "submission_parser.py")

    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "import runpy; sys.argv = ['counterfactual_gate', '--help']; "
                "runpy.run_module('_rsibench_gate.counterfactual_gate', run_name='__main__')"
            ),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--contract" in proc.stdout
