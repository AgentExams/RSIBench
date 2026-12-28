"""Boundary tests for direct full-TRAIN gate, clean-subset salvage, single-rollout protocol, and Meta budget exhaustion."""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsibench.agent_state import AgentState
from rsibench.config import RunConfig
from rsibench.failure_policy import (
    FailureDisposition,
    classify_failure,
    is_meta_budget_exhaustion,
)
from rsibench.ledger import Ledger
from rsibench.pi_source import (
    ChangeManifest,
    CommandSpec,
    PiSourceEvolution,
    SourceModuleRegistry,
    pi_shared_baseline_overlays,
)
from rsibench.pi_source.meta_runner import PiSourceMetaRunner
from rsibench.pi_source.performance_gate import LocalPiTargetedTrainingGate
from rsibench.pi_source.round import (
    _promote_targeted_training_evidence,
    run_pi_source_round,
)
from rsibench.training_batch import TrainingBatchEvaluation
from rsibench.meta_workspace import TrajRecord
from rsibench.types import (
    Evaluation,
    EvaluationCell,
    Proposal,
    TaskScore,
)
from rsibench.transition import _direct_train_gate, run_round
from rsibench.usage import UsageMeter

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_manifest(
    change_id: str,
    *,
    files: tuple[str, ...] = (
        "packages/coding-agent/src/core/agent-session.ts",
    ),
    predicted_fixes: tuple[str, ...] = ("t1", "t2"),
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "change_id": change_id,
        "layer": "agent_core_source",
        "primary_module": "PI_SRC_CODING_SESSION",
        "compound_modules": [],
        "files": list(files),
        "requires_rebuild": True,
        "failure_evidence": ["t1 repeat 0 failed"],
        "root_cause": "session policy",
        "mechanism": "adjust session behavior",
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


def _build_valid_candidate(
    evo: PiSourceEvolution,
    candidate_id: str,
    change_id: str,
    *,
    predicted_fixes: tuple[str, ...] = ("t1", "t2"),
):
    wt = evo.create_candidate(candidate_id)
    _write(
        wt / "packages/coding-agent/src/core/agent-session.ts",
        f"export const SESSION_MODE = '{change_id}';\n",
    )
    evo.record_candidate_manifest(
        candidate_id,
        _make_manifest(change_id, predicted_fixes=predicted_fixes),
    )
    outcome = evo.repair_until_valid(candidate_id, lambda ctx: "submit", max_attempts=1)
    assert outcome.ready_for_performance_gate
    assert outcome.validation is not None
    return outcome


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
        cell = EvaluationCell(
            task_id=tid,
            repeat_index=rep,
            reward=None if error else reward,
            cost_tokens=15,
            cost_usd=0.002,
            error=error,
            artifact_ref=art_dir,
        )
        cells.append(cell)
        by_task.setdefault(tid, []).append(cell)

    scores: list[TaskScore] = []
    for tid, group in by_task.items():
        clean = [c.reward for c in group if c.error is None and c.reward is not None]
        err = next((c.error for c in group if c.error), None)
        scores.append(
            TaskScore(
                task_id=tid,
                reward=(sum(clean) / len(clean)) if clean else 0.0,
                tests_passed=sum(int(r >= 1.0) for r in clean),
                tests_total=len(group),
                cost_tokens=sum(c.cost_tokens for c in group),
                cost_usd=sum(c.cost_usd for c in group),
                error=err,
            )
        )
    clean_rewards = [s.reward for s in scores if not s.error]
    mean = sum(clean_rewards) / len(clean_rewards) if clean_rewards else 0.0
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


def _make_claude_harness(root: Path) -> Path:
    src = REPO_ROOT / "harnesses" / "claude_code_agent"
    if src.is_dir():
        shutil.copytree(src, root)
        return root
    _write(
        root / "manifest.json",
        json.dumps({"kind": "cli-agent", "agent": "claude-code"}) + "\n",
    )
    _write(root / "workspace" / "CLAUDE.md", "# Baseline\n")
    return root


def _make_pi_harness(root: Path) -> Path:
    src = REPO_ROOT / "harnesses" / "pi_agent"
    if src.is_dir():
        shutil.copytree(src, root)
        return root
    _write(
        root / "manifest.json",
        json.dumps({"kind": "cli-agent", "agent": "pi"}) + "\n",
    )
    _write(root / "workspace" / "AGENTS.md", "# Baseline\n")
    return root


# ---------------------------------------------------------------------------
# 1. _direct_train_gate boundary conditions
# ---------------------------------------------------------------------------


def test_direct_train_gate_boundaries() -> None:
    tasks = ["t1", "t2", "t3", "t4"]

    # Strict mean increase + >= 2 distinct improved tasks + no severe regression -> accepted
    accepted = _direct_train_gate(
        {"t1": 0.0, "t2": 0.0, "t3": 1.0, "t4": 0.0},
        {"t1": 1.0, "t2": 2.0 / 3.0, "t3": 1.0, "t4": 0.0},
        tasks,
        rollouts_per_task=3,
    )
    assert accepted["accepted"] is True
    assert accepted["reason"] == "accepted"
    assert accepted["improved_task_ids"] == ["t1", "t2"]
    assert accepted["severe_regression_task_ids"] == []
    assert accepted["severe_regression_rule"] == "baseline_1_to_candidate_at_most_1_of_3"

    # Mean increases on ONLY 1 distinct task -> rejected
    single_task = _direct_train_gate(
        {"t1": 0.0, "t2": 1.0, "t3": 1.0, "t4": 0.0},
        {"t1": 1.0, "t2": 1.0, "t3": 1.0, "t4": 0.0},
        tasks,
        rollouts_per_task=3,
    )
    assert single_task["accepted"] is False
    assert single_task["reason"] == "train_insufficient_distinct_task_improvements"
    assert single_task["improved_task_count"] == 1

    for paired_ids in (["t1"], ["t1", "t1"]):
        single_pair = _direct_train_gate(
            {"t1": 0.0}, {"t1": 1.0}, paired_ids, rollouts_per_task=3
        )
        assert single_pair["reason"] == "train_insufficient_distinct_task_improvements"
        assert single_pair["improved_task_count"] == 1
        assert single_pair["minimum_improved_task_count"] == 2

    # Severe regression veto: 3/3 (1.0) -> 1/3 (<= 1/3) rejected even when >= 2 tasks improve and mean lifts
    severe_one_third = _direct_train_gate(
        {"t1": 0.0, "t2": 0.0, "t3": 1.0, "t4": 0.0},
        {"t1": 1.0, "t2": 1.0, "t3": 1.0 / 3.0, "t4": 0.0},
        tasks,
        rollouts_per_task=3,
    )
    assert severe_one_third["accepted"] is False
    assert severe_one_third["reason"] == "train_severe_task_regression"
    assert severe_one_third["severe_regression_task_ids"] == ["t3"]
    assert severe_one_third["mean_difference"] > 0.0

    # Severe regression veto at 0/3 (0.0)
    severe_zero = _direct_train_gate(
        {"t1": 0.0, "t2": 0.0, "t3": 1.0, "t4": 0.0},
        {"t1": 1.0, "t2": 1.0, "t3": 0.0, "t4": 0.0},
        tasks,
        rollouts_per_task=3,
    )
    assert severe_zero["accepted"] is False
    assert severe_zero["reason"] == "train_severe_task_regression"

    # Non-severe regression: 3/3 (1.0) -> 2/3 while mean increases and >= 2 tasks improve -> accepted
    non_severe = _direct_train_gate(
        {"t1": 0.0, "t2": 0.0, "t3": 1.0, "t4": 0.0},
        {"t1": 1.0, "t2": 1.0, "t3": 2.0 / 3.0, "t4": 0.0},
        tasks,
        rollouts_per_task=3,
    )
    assert non_severe["accepted"] is True
    assert non_severe["reason"] == "accepted"
    assert non_severe["severe_regression_task_ids"] == []

    # Equal mean (==) -> rejected
    equal_mean = _direct_train_gate(
        {"t1": 0.0, "t2": 0.0, "t3": 1.0, "t4": 1.0},
        {"t1": 1.0 / 3.0, "t2": 1.0 / 3.0, "t3": 2.0 / 3.0, "t4": 2.0 / 3.0},
        tasks,
        rollouts_per_task=3,
    )
    assert equal_mean["accepted"] is False
    assert equal_mean["reason"] == "train_mean_does_not_improve"

    # NaN / inf -> rejected
    for bad_val in (math.nan, math.inf, -math.inf):
        non_finite = _direct_train_gate(
            {"t1": 0.0, "t2": 0.0},
            {"t1": bad_val, "t2": 1.0},
            ["t1", "t2"],
            rollouts_per_task=3,
        )
        assert non_finite["accepted"] is False
        assert non_finite["reason"] == "train_non_finite_difference"
        assert non_finite["mean_difference"] is None

    # Empty paired tasks -> rejected
    empty_gate = _direct_train_gate({}, {}, [], rollouts_per_task=3)
    assert empty_gate["accepted"] is False
    assert empty_gate["reason"] == "train_no_paired_tasks"


# ---------------------------------------------------------------------------
# 2. Single-rollout protocol (train_rollouts_per_task == 1)
# ---------------------------------------------------------------------------


def test_direct_train_gate_single_rollout() -> None:
    gate = _direct_train_gate(
        {"t1": 0.0, "t2": 0.0, "t3": 1.0},
        {"t1": 1.0, "t2": 1.0, "t3": 0.0},
        ["t1", "t2", "t3"],
        rollouts_per_task=1,
    )
    assert gate["accepted"] is False
    assert gate["reason"] == "train_severe_task_regression"
    assert gate["severe_regression_task_ids"] == ["t3"]
    assert gate["severe_regression_rule"] == "baseline_1_to_candidate_at_most_1_of_3"
    assert gate["rollouts_per_task"] == 1


@pytest.mark.parametrize(
    ("side", "failure"),
    [
        ("candidate", "none"),
        ("current", "unresolved"),
        ("candidate", "unresolved"),
        ("current", "recovered"),
        ("candidate", "recovered"),
        ("current", "invalid"),
        ("candidate", "invalid"),
    ],
)
def test_workspace_round_training_and_single_rollout_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, failure: str
) -> None:
    # End-to-end CLI run_round under select="train", meta_strategy="direct", train_rollouts_per_task=1
    run_dir = tmp_path / "run_cli_r1"
    harness = _make_claude_harness(tmp_path / "claude_harness")
    state = AgentState(run_dir, harness)
    ledger = Ledger(
        "accepted_ledger",
        run_dir / "meta_workspace" / "ledger.jsonl",
        audit_path=run_dir / "audit" / "ledger.full.jsonl",
    )
    cfg = RunConfig(
        model="gpt-5",
        harness_name="claude-code",
        select="train",
        meta_strategy="direct",
        train_rollouts_per_task=1,
        test_rollouts_per_task=1,
        num_steps=1,
        proposals_per_step=1,
        budget_tokens=100_000,
    )
    train_ids = ["t1", "t2", "t3", "t4"]
    tasks = {tid: SimpleNamespace(task_id=tid, id=tid) for tid in train_ids}

    meta_calls = []

    def fake_run_training_batch(
        harness_dir: Path,
        task_ids: list[str],
        tasks_map: dict[str, object],
        cfg_arg: RunConfig,
        *,
        artifact_root: Path,
        **kwargs,
    ) -> TrainingBatchEvaluation:
        is_candidate = "proposal_" in str(artifact_root)
        rewards = (
            {"t1": [1.0], "t2": [1.0], "t3": [0.0], "t4": [0.0]}
            if is_candidate
            else {"t1": [0.0], "t2": [0.0], "t3": [1.0], "t4": [0.0]}
        )
        affected = side == ("candidate" if is_candidate else "current")
        if affected and failure in {"invalid", "unresolved"}:
            del rewards["t4"]
        batch = _make_training_eval(rewards, rollout_root=artifact_root)
        batch.task_ids = list(task_ids)
        if affected and failure in {"recovered", "unresolved"}:
            batch.physical_infra_attempts = 1
            batch.recovered_infra_attempts = int(failure == "recovered")
        if affected and failure == "invalid":
            batch.invalid_task_ids = ["t4"]
        return batch

    def fake_meta_agent(harness_dir: Path, cfg_arg: RunConfig, t: int, *, index: int = 0):
        from rsibench.integrations.harbor_meta_agent import MetaAgentResult

        meta_calls.append(t)
        prop = Proposal(
            round=t,
            index=index,
            raw_text="{}",
            summary="improve coding prompt",
            mechanisms=["prompt"],
            files={"workspace/CLAUDE.md": "# Improved\n"},
        )
        return MetaAgentResult(proposals=[prop], tokens=100, cost_usd=0.01)

    monkeypatch.setattr("rsibench.transition.run_training_batch", fake_run_training_batch)
    monkeypatch.setattr(
        "rsibench.integrations.harbor_meta_agent.run_harbor_meta_agent",
        fake_meta_agent,
    )

    rec = run_round(
        1,
        state,
        tasks,
        train_ids,
        UsageMeter(cfg.budget_tokens),
        ledger,
        cfg,
        schedule_sha256="sched-1",
    )
    assert rec.accepted is False
    if side == "current" and failure in {"unresolved", "invalid"}:
        assert meta_calls == []
        assert rec.fatal_infrastructure_error
        if failure == "unresolved":
            assert rec.decision_reason == "training_infrastructure_error"
        else:
            assert "t4" in rec.fatal_infrastructure_error
        return

    assert meta_calls == [1]
    if failure == "unresolved":
        assert rec.fatal_infrastructure_error
        assert rec.outcomes[-1].decision_reason == "candidate_training_infrastructure_error"
        assert not rec.statistical_decision
        return

    assert rec.decision_reason == "train_severe_task_regression"
    assert rec.acceptance_rule == "train_two_task_nonregression"
    assert rec.statistical_decision is not None
    assert rec.statistical_decision["rollouts_per_task"] == 1
    assert rec.statistical_decision["severe_regression_rule"] == "baseline_1_to_candidate_at_most_1_of_3"
    assert rec.statistical_decision["n_pairs"] == (3 if failure == "invalid" else 4)
    assert (run_dir / "meta_workspace" / "archive" / "step_01" / "validation" / "candidate_00" / "verdict.json").is_file()


@pytest.mark.parametrize(
    ("first", "regressions", "stopped"),
    [
        ([1, 1, 1, 0, 0, 0, 0], 0, False),  # tie
        ([0, 0, 1, 0, 0, 0, 0], 2, False),  # lower mean
        ([0, 0, 0, 1, 1, 1, 1], 3, True),  # higher mean
    ],
)
def test_direct_screen_feedback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first: list[int],
    regressions: int,
    stopped: bool,
) -> None:
    evo = _init_controller(tmp_path)
    outcome = _build_valid_candidate(evo, "cand-screen", "chg-screen")
    baseline = {f"t{i}": [float(i <= 3)] * 3 for i in range(1, 8)}
    calls: list[int] = []

    def fake_eval(harness, tasks, cfg, *, repeats, resume_outcomes=None, **kwargs):
        calls.append(repeats)
        if repeats == 3:
            assert set(resume_outcomes) == {(tid, 0) for tid in baseline}
        return _make_eval_from_cells(
            [
                (tid, rep, float(score) if rep == 0 else 1.0, None)
                for tid, score in zip(baseline, first)
                for rep in range(repeats)
            ]
        )

    monkeypatch.setattr("rsibench.pi_source.performance_gate.evaluate_harness", fake_eval)
    gate = LocalPiTargetedTrainingGate(
        evo,
        harness_dir=_make_pi_harness(tmp_path / "pi_harness"),
        tasks=[SimpleNamespace(task_id=tid) for tid in baseline],
        accepted_training=_make_training_eval(baseline),
        cfg=RunConfig(model="gpt-5", harness_name="pi", train_rollouts_per_task=3),
        repeats=3,
        evidence_root=tmp_path / "gate",
        direct_full_training=True,
    )
    decision = gate(outcome, evo.runtime_package_root(outcome.validation))
    assert calls == ([1] if stopped else [1, 3])
    assert decision.passed is (not stopped)
    assert decision.reason == (
        "direct_full_training_pass1_screen_rejected" if stopped else "direct_full_training_improved"
    )
    evidence = json.loads(Path(decision.evidence_ref).read_text(encoding="utf-8"))
    screen = evidence["screening"]
    assert screen["mean_improvement_required"] is False
    assert screen["strict_total_improvement"] is (sum(first) > 3)
    assert screen["screen_rejected"] is stopped
    assert len(screen["pass1_regression_task_ids"]) == regressions
    assert decision.candidate_rollouts == len(baseline) * (1 if stopped else 3)
    feedback = Path(decision.feedback_ref).read_text(encoding="utf-8")
    assert f"Pass@1 regressions: `{regressions}`" in feedback
    assert "Configured repeats per task: `3`" in feedback
    assert "The first-repeat mean is diagnostic" in feedback
    assert "3 or more tasks" in feedback
    assert "pass@1 does not strictly improve" not in feedback
    assert ("skipped the remaining repeats" in feedback) is stopped
    assert f"Recorded candidate rollouts: `{decision.candidate_rollouts}`" in feedback


def test_single_rollout_protocol_pi_source_gate_and_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evo = _init_controller(tmp_path)
    harness = _make_pi_harness(tmp_path / "pi_harness")
    outcome = _build_valid_candidate(evo, "cand-r1", "chg-r1")
    pkg = evo.runtime_package_root(outcome.validation)

    task_ids = ["t1", "t2", "t3"]
    tasks = [SimpleNamespace(task_id=tid, id=tid) for tid in task_ids]
    baseline_training = _make_training_eval({"t1": [0.0], "t2": [0.0], "t3": [1.0]})
    cfg = RunConfig(
        model="gpt-5",
        harness_name="pi",
        select="train",
        meta_strategy="direct",
        train_rollouts_per_task=1,
        test_rollouts_per_task=1,
        num_steps=1,
        budget_tokens=100_000,
    )

    eval_calls: list[int] = []

    def fake_eval_two_improved(
        harness_dir, eval_tasks, eval_cfg, *, repeats=None, **kwargs
    ) -> Evaluation:
        eval_calls.append(int(repeats or 0))
        return _make_eval_from_cells(
            [("t1", 0, 1.0, None), ("t2", 0, 1.0, None), ("t3", 0, 1.0, None)]
        )

    monkeypatch.setattr(
        "rsibench.pi_source.performance_gate.evaluate_harness",
        fake_eval_two_improved,
    )
    gate = LocalPiTargetedTrainingGate(
        evo,
        harness_dir=harness,
        tasks=tasks,
        accepted_training=baseline_training,
        cfg=cfg,
        repeats=1,
        evidence_root=tmp_path / "gate_r1",
        eligible_target_task_ids=task_ids,
        direct_full_training=True,
        max_physical_attempts=1,
    )
    decision = gate(outcome, pkg)
    # Single-rollout protocol skips pass-1 screening -> only one evaluate_harness call
    assert eval_calls == [1]
    assert decision.passed is True
    assert decision.reason == "direct_full_training_improved"
    evidence = json.loads(Path(decision.evidence_ref).read_text(encoding="utf-8"))
    assert evidence["repeats"] == 1
    assert evidence["screening"] is None
    feedback = Path(decision.feedback_ref).read_text(encoding="utf-8")
    assert "pass@" not in feedback.lower()
    assert "Recorded candidate rollouts: `3`" in feedback

    # Only 1 improved task under repeats=1 still fails distinct-task requirement
    def fake_eval_one_improved(
        harness_dir, eval_tasks, eval_cfg, *, repeats=None, **kwargs
    ) -> Evaluation:
        return _make_eval_from_cells(
            [("t1", 0, 1.0, None), ("t2", 0, 0.0, None), ("t3", 0, 1.0, None)]
        )

    monkeypatch.setattr(
        "rsibench.pi_source.performance_gate.evaluate_harness",
        fake_eval_one_improved,
    )
    gate_reject = gate(outcome, pkg)
    assert gate_reject.passed is False
    assert gate_reject.reason == "direct_full_training_insufficient_task_improvements"

    # Full run_pi_source_round with train_rollouts_per_task == 1 promotes clean evidence
    run_dir = tmp_path / "pi_round_r1"
    evo2 = _init_controller(run_dir)
    state = AgentState(run_dir, harness)
    ledger = Ledger(
        "accepted_ledger",
        run_dir / "meta_workspace" / "ledger.jsonl",
        audit_path=run_dir / "audit" / "ledger.full.jsonl",
    )
    tasks_map = {t.task_id: t for t in tasks}

    def fake_baseline_batch(
        harness_dir: Path,
        ids: list[str],
        tmap: dict[str, object],
        cfg_arg: RunConfig,
        *,
        artifact_root: Path,
        **kwargs,
    ) -> TrainingBatchEvaluation:
        return _make_training_eval(
            {"t1": [0.0], "t2": [0.0], "t3": [1.0]},
            rollout_root=artifact_root,
        )

    def fake_candidate_eval(
        harness_dir, eval_tasks, eval_cfg, *, repeats=None, **kwargs
    ) -> Evaluation:
        art = tmp_path / "cand_eval_arts"
        return _make_eval_from_cells(
            [("t1", 0, 1.0, None), ("t2", 0, 1.0, None), ("t3", 0, 1.0, None)],
            artifact_root=art,
        )

    class _AcceptingAdapter:
        timeout_seconds = 60

        def __call__(self, request, attempt_root: Path):
            _write(
                Path(request.candidate_worktree) / "packages/coding-agent/src/core/agent-session.ts",
                "export const SESSION_MODE = 'pi-r1-improved';\n",
            )
            return {
                "schema_version": 1,
                "decision": "submit",
                "rationale": "improved session logic",
                "manifest": ChangeManifest.from_mapping(
                    _make_manifest("chg-pi-r1", predicted_fixes=("t1", "t2"))
                ).to_meta_submission_json(),
            }

    monkeypatch.setattr("rsibench.pi_source.round.run_training_batch", fake_baseline_batch)
    monkeypatch.setattr("rsibench.pi_source.round.bind_pi_source_runtime", lambda *a, **k: None)
    monkeypatch.setattr("rsibench.pi_source.performance_gate.evaluate_harness", fake_candidate_eval)

    runner = PiSourceMetaRunner(evo2, _AcceptingAdapter())
    record = run_pi_source_round(
        1,
        state,
        tasks_map,
        task_ids,
        UsageMeter(cfg.budget_tokens),
        ledger,
        cfg,
        controller=evo2,
        meta_runner=runner,
        test_tasks=tasks,
        max_repair_attempts=1,
        max_performance_attempts=1,
    )
    assert record.accepted is True
    assert record.decision_reason == "accepted"
    assert record.meta_selection["accepted_generation"] == 1
    promoted_ref = Path(record.meta_selection["promoted_training_evidence"]["evidence_ref"])
    assert json.loads(promoted_ref.read_text(encoding="utf-8"))["evaluation"]["mean_reward"] == 1.0


# ---------------------------------------------------------------------------
# 3. Clean-subset salvage & _promote_targeted_training_evidence consistency
# ---------------------------------------------------------------------------


def test_clean_subset_salvage_and_promote_targeted_training_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evo = _init_controller(tmp_path)
    harness = _make_pi_harness(tmp_path / "pi_harness")
    outcome = _build_valid_candidate(evo, "cand-salvage", "chg-salvage")
    pkg = evo.runtime_package_root(outcome.validation)

    task_ids = ["t1", "t2", "t3", "t4"]
    tasks = [SimpleNamespace(task_id=tid, id=tid) for tid in task_ids]
    prior_rollouts = tmp_path / "prior_rollouts"
    baseline_training = _make_training_eval(
        {
            "t1": [0.0, 0.0, 0.0],
            "t2": [0.0, 0.0, 0.0],
            "t3": [1.0, 1.0, 1.0],
            "t4": [0.0, 0.0, 0.0],
        },
        rollout_root=prior_rollouts,
    )
    prior_evidence_ref = tmp_path / "prior_evidence.json"
    _write(prior_evidence_ref, "{}\n")

    cfg = RunConfig(
        model="gpt-5",
        harness_name="pi",
        select="train",
        meta_strategy="direct",
        train_rollouts_per_task=3,
        test_rollouts_per_task=3,
        num_steps=1,
        budget_tokens=100_000,
    )

    def fake_salvage_eval(
        harness_dir, eval_tasks, eval_cfg, *, repeats=None, resume_outcomes=None, **kwargs
    ) -> Evaluation:
        reps = int(repeats or 3)
        art_root = tmp_path / f"eval_art_rep{reps}"
        specs: list[tuple[str, int, float, str | None]] = []
        for rep in range(reps):
            specs.extend(
                [
                    ("t1", rep, 1.0, None),
                    ("t2", rep, 1.0, None),
                    ("t3", rep, 1.0, None),
                ]
            )
            if rep == 0:
                # Simulate infra timeout on repeat 0 and incomplete remaining repeats
                specs.append(("t4", rep, 0.0, "E2B sandbox execution timed out"))
        return _make_eval_from_cells(specs, artifact_root=art_root)

    monkeypatch.setattr(
        "rsibench.pi_source.performance_gate.evaluate_harness",
        fake_salvage_eval,
    )
    gate = LocalPiTargetedTrainingGate(
        evo,
        harness_dir=harness,
        tasks=tasks,
        accepted_training=baseline_training,
        cfg=cfg,
        repeats=3,
        evidence_root=tmp_path / "gate_salvage",
        eligible_target_task_ids=task_ids,
        direct_full_training=True,
        max_physical_attempts=2,
    )

    # Attempt 1: infra retries not exhausted yet -> fails contaminated
    attempt1 = gate(outcome, pkg)
    assert attempt1.passed is False
    assert attempt1.reason == "targeted_training_infrastructure_contaminated"

    # Attempt 2: infra retries exhausted -> clean subset (3/4 >= 0.75) wins and accepts
    attempt2 = gate(outcome, pkg)
    assert attempt2.passed is True
    assert attempt2.reason == "direct_full_training_improved_on_clean_subset"
    assert attempt2.candidate_iteration == 1
    ev2 = json.loads(Path(attempt2.evidence_ref).read_text(encoding="utf-8"))
    assert ev2["contamination_salvage"]["applied"] is True
    assert ev2["contamination_salvage"]["contaminated_task_ids"] == ["t4"]
    feedback = Path(attempt2.feedback_ref).read_text(encoding="utf-8")
    assert "Recorded candidate rollouts: `10`" in feedback

    # Accept generation in controller so generation() advances cleanly, then promote
    gen = evo.accept(
        outcome,
        performance_gate_passed=True,
        performance_gate_ref=attempt2.evidence_ref,
    )
    assert gen == 1

    updated, promoted_evidence, rollout_root, promoted_targets = _promote_targeted_training_evidence(
        controller=evo,
        training=baseline_training,
        prior_rollout_root=prior_rollouts,
        prior_evidence_ref=prior_evidence_ref,
        gate_evidence_ref=attempt2.evidence_ref,
        training_root=tmp_path / "training_pool",
        round_archive=tmp_path / "round_archive",
        round_no=1,
        train_task_ids=task_ids,
        cfg=cfg,
    )
    assert set(promoted_targets) == {"t1", "t2", "t3"}
    assert "t4" not in promoted_targets
    # Deferred task retains its prior baseline trajectories
    t4_rows = [r for r in updated.trajectories if r.task_id == "t4"]
    assert len(t4_rows) == 3
    assert all(r.reward == 0.0 and r.error is None for r in t4_rows)
    assert updated.rewards_by_task["t1"] == 1.0
    assert updated.rewards_by_task["t2"] == 1.0
    promoted_payload = json.loads(promoted_evidence.read_text(encoding="utf-8"))
    assert promoted_payload["deferred_contaminated_task_ids"] == ["t4"]
    assert (rollout_root / "t1" / "repeat_00" / "score.json").is_file()

    # Negative guard: if a *promoted* (non-deferred) task carries an infra error, still fail closed
    tampered_ref = tmp_path / "tampered_gate.json"
    tampered = json.loads(Path(attempt2.evidence_ref).read_text(encoding="utf-8"))
    for cell in tampered["candidate_evaluation"]["cells"]:
        if cell["task_id"] == "t1" and cell["repeat_index"] == 0:
            cell["error"] = "E2B sandbox execution timed out"
            break
    tampered_ref.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="accepted target evidence is infrastructure-contaminated"):
        _promote_targeted_training_evidence(
            controller=evo,
            training=baseline_training,
            prior_rollout_root=prior_rollouts,
            prior_evidence_ref=prior_evidence_ref,
            gate_evidence_ref=str(tampered_ref),
            training_root=tmp_path / "training_pool_tampered",
            round_archive=tmp_path / "round_archive_tampered",
            round_no=2,
            train_task_ids=task_ids,
            cfg=cfg,
        )


# ---------------------------------------------------------------------------
# 4. Meta budget exhaustion (graceful round rejection without crash)
# ---------------------------------------------------------------------------


def test_meta_budget_exhaustion_graceful_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert is_meta_budget_exhaustion("meta_budget_exhausted_no_valid_modification")
    assert is_meta_budget_exhaustion(
        "RuntimeError: Pi source Meta-agent exhausted its wall-clock budget before submitting"
    )
    assert is_meta_budget_exhaustion(
        "harbor pi source meta trial failed: HarborControllerTimeoutError: harbor controller exceeded 600s total wall-clock budget"
    )
    assert is_meta_budget_exhaustion(
        "harbor meta-agent trial exception: AgentTimeoutError: timed out"
    )
    # Generic task-agent controller timeout (missing 'meta') must NOT match
    assert not is_meta_budget_exhaustion(
        "HarborControllerTimeoutError: harbor controller exceeded 600s total wall-clock budget"
    )
    assert classify_failure("meta_budget_exhausted_no_valid_modification") is FailureDisposition.AGENT

    # 1) PiSourceMetaRunner handles Meta budget exhaustion gracefully
    evo = _init_controller(tmp_path / "runner_case")
    gen0 = evo.accepted_commit()

    class _BudgetExhaustedAdapter:
        timeout_seconds = 60

        def __call__(self, request, attempt_root: Path):
            raise RuntimeError("Pi source Meta-agent exhausted its wall-clock budget without submission")

    runner = PiSourceMetaRunner(evo, _BudgetExhaustedAdapter())
    result = runner.run_candidate(
        "round-01",
        failure_evidence=("index.json",),
        performance_gate=lambda o, p: None,  # type: ignore[arg-type, return-value]
        post_validation_review=False,
        direct_mode=True,
    )
    assert result.status == "rejected"
    assert result.reason == "meta_budget_exhausted_no_valid_modification"
    assert result.rejection_owner == "meta_budget"
    assert result.validation_score is None
    assert evo.accepted_commit() == gen0

    # 2) run_pi_source_round records clean rejected RoundRecord without crashing
    pi_run_dir = tmp_path / "pi_budget_round"
    evo2 = _init_controller(pi_run_dir)
    pi_harness = _make_pi_harness(tmp_path / "pi_harness_budget")
    state = AgentState(pi_run_dir, pi_harness)
    ledger = Ledger(
        "accepted_ledger",
        pi_run_dir / "meta_workspace" / "ledger.jsonl",
        audit_path=pi_run_dir / "audit" / "ledger.full.jsonl",
    )
    cfg = RunConfig(
        model="gpt-5",
        harness_name="pi",
        select="train",
        meta_strategy="direct",
        train_rollouts_per_task=1,
        test_rollouts_per_task=1,
        num_steps=1,
        budget_tokens=100_000,
    )
    train_ids = ["t1", "t2"]
    tasks_map = {tid: SimpleNamespace(task_id=tid, id=tid) for tid in train_ids}

    monkeypatch.setattr(
        "rsibench.pi_source.round.run_training_batch",
        lambda hd, ids, tmap, c, *, artifact_root, **kw: _make_training_eval(
            {"t1": [0.0], "t2": [0.0]}, rollout_root=artifact_root
        ),
    )
    monkeypatch.setattr("rsibench.pi_source.round.bind_pi_source_runtime", lambda *a, **k: None)

    runner2 = PiSourceMetaRunner(evo2, _BudgetExhaustedAdapter())
    pi_record = run_pi_source_round(
        1,
        state,
        tasks_map,
        train_ids,
        UsageMeter(cfg.budget_tokens),
        ledger,
        cfg,
        controller=evo2,
        meta_runner=runner2,
        test_tasks=list(tasks_map.values()),
    )
    assert pi_record.accepted is False
    assert pi_record.decision_reason == "meta_budget_exhausted_no_valid_modification"
    assert pi_record.validation_score is None
    assert pi_record.fatal_infrastructure_error is None
    assert pi_record.meta_selection["downstream_evaluation_skipped"] is True

    # 3) transition.run_round rejects gracefully when Harbor Meta-agent raises budget exhaustion
    cli_run_dir = tmp_path / "cli_budget_round"
    cli_harness = _make_claude_harness(tmp_path / "claude_harness_budget")
    cli_state = AgentState(cli_run_dir, cli_harness)
    cli_ledger = Ledger(
        "accepted_ledger",
        cli_run_dir / "meta_workspace" / "ledger.jsonl",
        audit_path=cli_run_dir / "audit" / "ledger.full.jsonl",
    )
    cli_cfg = RunConfig(
        model="gpt-5",
        harness_name="claude-code",
        select="train",
        meta_strategy="direct",
        train_rollouts_per_task=1,
        test_rollouts_per_task=1,
        num_steps=1,
        budget_tokens=100_000,
    )

    monkeypatch.setattr(
        "rsibench.transition.run_training_batch",
        lambda hd, ids, tmap, c, *, artifact_root, **kw: _make_training_eval(
            {"t1": [0.0], "t2": [0.0]}, rollout_root=artifact_root
        ),
    )

    def fake_budget_exhausted_meta(*args, **kwargs):
        raise RuntimeError(
            "harbor meta-agent trial failed: HarborControllerTimeoutError: "
            "harbor controller exceeded 60s total wall-clock budget"
        )

    monkeypatch.setattr(
        "rsibench.integrations.harbor_meta_agent.run_harbor_meta_agent",
        fake_budget_exhausted_meta,
    )
    cli_record = run_round(
        1,
        cli_state,
        tasks_map,
        train_ids,
        UsageMeter(cli_cfg.budget_tokens),
        cli_ledger,
        cli_cfg,
        schedule_sha256="sched-budget",
    )
    assert cli_record.accepted is False
    assert cli_record.decision_reason == "meta_budget_exhausted_no_valid_modification"
    assert cli_record.fatal_infrastructure_error is None
    assert (cli_run_dir / "meta_workspace" / "archive" / "step_01" / "decision.json").is_file()
