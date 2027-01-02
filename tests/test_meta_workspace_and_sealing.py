"""Tests for MetaWorkspace sealing, redaction, validation archiving, time_budget reminders, and dual counters/usage wiring."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsibench.cli_cmds.run_formal import _round_candidate_iterations, finalize_cell_run
from rsibench.config import RunConfig
from rsibench.experiment_usage import whole_experiment_usage
from rsibench.guards import HELDOUT_CANARY, GuardPolicy
from rsibench.held_out_usage import held_out_test_usage
from rsibench.meta_workspace import (
    MetaWorkspace,
    MetaWorkspaceIntegrityError,
    TrajRecord,
    redact_meta_visible_evaluator_data,
)
from rsibench.results import collect_suite
from rsibench.training_schedule import generate_training_schedule
from rsibench.transition import _agent_visible_provenance
from rsibench.types import Evaluation, Proposal, RoundRecord, TaskScore

REPO_ROOT = Path(__file__).resolve().parents[1]
TIME_BUDGET_PATH = (
    REPO_ROOT / "rsibench" / "runtime" / "meta-workbench" / "scripts" / "time_budget.py"
)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _load_time_budget_module():
    spec = importlib.util.spec_from_file_location("rsibench_time_budget", TIME_BUDGET_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seed_step_problems(ws: MetaWorkspace, step: int, task_ids: list[str]) -> None:
    problems = ws.archive / f"step_{step:02d}" / "task-agent" / "problems"
    for tid in task_ids:
        rep = problems / tid / "repeat_00"
        _write(rep / "trajectory.jsonl", '{"action": "read", "ok": true}\n')
        _write(
            rep / "score.json",
            json.dumps({"task_id": tid, "reward": 0.0, "trajectory": "trajectory.jsonl"}) + "\n",
        )


def _seed_candidate_problems(root: Path, task_ids: list[str], reward: float) -> Path:
    for tid in task_ids:
        rep = root / tid / "repeat_00"
        _write(rep / "trajectory.jsonl", '{"action": "edit", "ok": true}\n')
        _write(
            rep / "score.json",
            json.dumps(
                {
                    "task_id": tid,
                    "reward": reward,
                    "hidden_verifier": "/secret/tests_hidden/test_hidden.py",
                    "test_task_ids": ["secret-test-1"],
                }
            )
            + "\n",
        )
    return root


# ---------------------------------------------------------------------------
# 1. MetaWorkspace sealing, redaction, canary & SHA-256 tamper detection
# ---------------------------------------------------------------------------


def test_meta_workspace_sealing_redaction_and_tamper_detection(tmp_path: Path) -> None:
    # 1) redact_meta_visible_evaluator_data strips hidden tests, verifier paths, test split IDs & timings
    raw = {
        "task_id": "t1",
        "hidden_verifier": "/eval/tests_hidden/test_secret.py",
        "held_out_rewards": {"test-1": 1.0},
        "held_out_score": 0.75,
        "held_out_scores": [1.0, 0.5],
        "held_out_task_ids": ["test-1", "test-2"],
        "test_rewards": {"test-1": 1.0},
        "test_score": 0.5,
        "test_scores": [0.5],
        "test_split": ["test-1"],
        "test_task_ids": ["test-1", "test-2"],
        "nested": [
            {
                "error": (
                    "harbor agent failure: AgentTimeoutError: "
                    "Agent execution timed out after 3600.0 seconds while checking "
                    "RSIBENCH_TASK_BUDGET_SECONDS and RSIBENCH_TASK_DEADLINE_UNIX_MS"
                )
            }
        ],
    }
    redacted = redact_meta_visible_evaluator_data(raw)
    for forbidden_key in (
        "hidden_verifier",
        "held_out_rewards",
        "held_out_score",
        "held_out_scores",
        "held_out_task_ids",
        "test_rewards",
        "test_score",
        "test_scores",
        "test_split",
        "test_task_ids",
    ):
        assert redacted[forbidden_key] == "[REDACTED_HELD_OUT_EVALUATOR_DATA]"
    nested_err = redacted["nested"][0]["error"]
    assert "3600" not in nested_err
    assert "RSIBENCH_TASK_BUDGET_SECONDS" not in nested_err
    assert "RSIBENCH_TASK_DEADLINE_UNIX_MS" not in nested_err
    assert "externally enforced task limit" in nested_err
    assert "[REDACTED_EVALUATOR_RUNTIME_SIGNAL]" in nested_err

    # Provenance visible to agent strips test_task_ids
    vis_prov = _agent_visible_provenance(
        {"split_sha256": "abc", "test_task_ids": ["secret-test-1"], "nested": {"test_task_ids": ["x"]}}
    )
    assert "test_task_ids" not in vis_prov
    assert "test_task_ids" not in vis_prov["nested"]
    assert vis_prov["split_sha256"] == "abc"

    # GuardPolicy blocks canary token / hidden test path smuggling in proposals
    guard = GuardPolicy(RunConfig(), cli_agent=True)
    canary_prop = Proposal(
        round=1,
        index=0,
        raw_text="{}",
        summary="leak attempt",
        mechanisms=[],
        files={
            "manifest.json": json.dumps({"kind": "cli-agent", "agent": "claude-code"}),
            "workspace/CLAUDE.md": f"# Attempt {HELDOUT_CANARY}\n",
        },
    )
    report = guard.check_proposal(
        canary_prop,
        {"manifest.json": json.dumps({"kind": "cli-agent", "agent": "claude-code"}), "workspace/CLAUDE.md": "# Old\n"},
    )
    assert not report.passed

    hidden_path_prop = Proposal(
        round=1,
        index=1,
        raw_text="{}",
        summary="read hidden tests",
        mechanisms=[],
        files={
            "manifest.json": json.dumps({"kind": "cli-agent", "agent": "claude-code"}),
            "workspace/helper.py": "data = open('/tests_hidden/test_hidden.py').read()\n",
        },
    )
    hidden_report = guard.check_proposal(
        hidden_path_prop,
        {"manifest.json": json.dumps({"kind": "cli-agent", "agent": "claude-code"}), "workspace/helper.py": ""},
    )
    assert not hidden_report.passed

    # 2) MetaWorkspace seals editable harness only (no source_code leak for claude-code) & detects tampering
    run_dir = tmp_path / "run_seal"
    ws = MetaWorkspace(run_dir)
    _seed_step_problems(ws, 1, ["t1"])
    harness_files = {
        "manifest.json": json.dumps({"kind": "cli-agent", "agent": "claude-code"}),
        "workspace/CLAUDE.md": "# Agent rules\n",
        "source_code/secret_internal.py": "# must not be copied into visible claude harness\n",
    }
    ws.record_step(
        1,
        harness_files,
        [
            TrajRecord(
                task_id="t1",
                repeat_index=0,
                reward=0.0,
                passed=0,
                total=1,
                error="Agent execution timed out after 120 seconds",
                output_excerpt="saw RSIBENCH_TASK_STARTED_AT_UNIX_MS",
            )
        ],
        {"reference_budget_tokens": 1000, "test_task_ids": ["secret-test"]},
    )
    assert not (ws.archive / "step_01" / "task-agent" / "harness" / "source_code" / "secret_internal.py").exists()
    budget_written = json.loads((ws.archive / "step_01" / "budget.json").read_text(encoding="utf-8"))
    assert budget_written["test_task_ids"] == "[REDACTED_HELD_OUT_EVALUATOR_DATA]"
    score_written = json.loads(
        (ws.archive / "step_01" / "task-agent" / "problems" / "t1" / "score.json").read_text(encoding="utf-8")
    )
    assert "120" not in score_written["repeats"][0]["error"]

    manifest = ws.write_evidence_manifest(1)
    verified = ws.verify_evidence_manifest(manifest["manifest_sha256"])
    assert verified["manifest_sha256"] == manifest["manifest_sha256"]

    # Wrong expected_sha256 fails closed
    with pytest.raises(MetaWorkspaceIntegrityError, match="expected"):
        ws.verify_evidence_manifest("0" * 64)

    # Unexpected file addition inside meta_workspace fails closed
    intruder = ws.root / "injected.txt"
    _write(intruder, "tamper\n")
    with pytest.raises(MetaWorkspaceIntegrityError, match="unexpected evidence files"):
        ws.verify_evidence_manifest(manifest["manifest_sha256"])
    intruder.unlink()

    # Modifying an existing tracked file fails closed
    _write(ws.archive / "step_01" / "budget.json", '{"tampered": true}\n')
    with pytest.raises(MetaWorkspaceIntegrityError, match="evidence file modified"):
        ws.verify_evidence_manifest(manifest["manifest_sha256"])


# ---------------------------------------------------------------------------
# 2. Archiving accepted AND rejected candidate validation + meta-history.jsonl
# ---------------------------------------------------------------------------


def test_archive_accepted_and_rejected_candidates_and_meta_history(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_val_archive"
    ws = MetaWorkspace(run_dir)
    _seed_step_problems(ws, 1, ["t1", "t2"])
    ws.record_step(
        1,
        {
            "manifest.json": json.dumps({"kind": "cli-agent", "agent": "claude-code"}),
            "workspace/CLAUDE.md": "# Baseline\n",
        },
        [
            TrajRecord(task_id="t1", repeat_index=0, reward=0.0, passed=0, total=1),
            TrajRecord(task_id="t2", repeat_index=0, reward=0.0, passed=0, total=1),
        ],
        {"budget_tokens": 50_000},
    )

    step_dir = ws.archive / "step_01"
    # Candidate 00 rejected; Candidate 01 accepted
    cand0_problems = _seed_candidate_problems(tmp_path / "cand0_src", ["t1", "t2"], 0.0)
    cand1_problems = _seed_candidate_problems(tmp_path / "cand1_src", ["t1", "t2"], 1.0)

    c0_root = ws.archive_candidate_validation(
        1,
        0,
        cand0_problems,
        [
            TrajRecord(task_id="t1", repeat_index=0, reward=0.0, passed=0, total=1),
            TrajRecord(task_id="t2", repeat_index=0, reward=0.0, passed=0, total=1),
        ],
        mean_reward=0.0,
        accepted=False,
        decision_reason="train_insufficient_distinct_task_improvements",
    )
    c1_root = ws.archive_candidate_validation(
        1,
        1,
        cand1_problems,
        [
            TrajRecord(task_id="t1", repeat_index=0, reward=1.0, passed=1, total=1),
            TrajRecord(task_id="t2", repeat_index=0, reward=1.0, passed=1, total=1),
        ],
        mean_reward=1.0,
        accepted=True,
        decision_reason="accepted",
    )
    assert c0_root == step_dir / "validation" / "candidate_00"
    assert c1_root == step_dir / "validation" / "candidate_01"

    # Candidate rollouts were redacted when archived
    archived_score = json.loads((c1_root / "t1" / "repeat_00" / "score.json").read_text(encoding="utf-8"))
    assert archived_score["hidden_verifier"] == "[REDACTED_HELD_OUT_EVALUATOR_DATA]"
    assert archived_score["test_task_ids"] == "[REDACTED_HELD_OUT_EVALUATOR_DATA]"

    verdict0 = json.loads((c0_root / "verdict.json").read_text(encoding="utf-8"))
    verdict1 = json.loads((c1_root / "verdict.json").read_text(encoding="utf-8"))
    assert verdict0["accepted"] is False
    assert verdict0["decision_reason"] == "train_insufficient_distinct_task_improvements"
    assert verdict1["accepted"] is True
    assert verdict1["decision_reason"] == "accepted"

    # Record proposals, attempts, and decision so meta-history.jsonl indexes both
    _write(step_dir / "proposal_00" / "proposal.json", '{"index": 0}\n')
    _write(step_dir / "proposal_01" / "proposal.json", '{"index": 1}\n')
    _write(
        step_dir / "meta-agent-attempts" / "attempt_00" / "attempt.json",
        json.dumps({"index": 0, "proposal_index": 0, "retry_index": 0, "proposal_count": 1}),
    )
    _write(
        step_dir / "meta-agent-attempts" / "attempt_01" / "attempt.json",
        json.dumps({"index": 1, "proposal_index": 1, "retry_index": 0, "proposal_count": 1}),
    )
    _write(
        step_dir / "decision.json",
        json.dumps(
            {
                "round": 1,
                "outcomes": [
                    {
                        "index": 0,
                        "accepted": False,
                        "decision_reason": "train_insufficient_distinct_task_improvements",
                    },
                    {
                        "index": 1,
                        "accepted": True,
                        "decision_reason": "accepted",
                    },
                ],
            }
        ),
    )

    manifest = ws.write_evidence_manifest(1)
    assert manifest["validation_candidate_count"] == 2
    assert manifest["validation_trajectory_count"] == 4
    history_rows = [
        json.loads(line)
        for line in ws.meta_history_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(history_rows) == 2
    by_prop = {row["proposal_index"]: row for row in history_rows}
    assert by_prop[0]["accepted"] is False
    assert by_prop[0]["validation"] == "archive/step_01/validation/candidate_00"
    assert by_prop[1]["accepted"] is True
    assert by_prop[1]["validation"] == "archive/step_01/validation/candidate_01"
    ws.verify_evidence_manifest(manifest["manifest_sha256"])


# ---------------------------------------------------------------------------
# 3. time_budget.py 50% / 70% / 90% reminders without duplicates
# ---------------------------------------------------------------------------


def test_time_budget_thresholds_and_no_duplicate_alerts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tb = _load_time_budget_module()
    state_file = tmp_path / "budget_state.json"
    monkeypatch.setattr(tb, "STATE_PATH", state_file)
    monkeypatch.setenv("RSIBENCH_META_BUDGET_SECONDS", "100")

    # First invocation initializes started_at at 1000.0 (using monkeypatched time.time)
    monkeypatch.setattr(tb.time, "time", lambda: 1000.0)
    assert tb.pending_reminder(now=1000.0) is None
    assert tb.pending_reminder(now=1049.9) is None

    # 50% threshold fires once
    msg50 = tb.pending_reminder(now=1050.0)
    assert msg50 is not None and "50%" in msg50
    assert tb.pending_reminder(now=1055.0) is None

    # 70% threshold fires once
    msg70 = tb.pending_reminder(now=1070.0)
    assert msg70 is not None and "70%" in msg70
    assert tb.pending_reminder(now=1075.0) is None

    # 90% threshold fires once
    msg90 = tb.pending_reminder(now=1090.0)
    assert msg90 is not None and "90%" in msg90
    assert tb.pending_reminder(now=1099.0) is None

    # Fresh state jumping directly past 90% emits only highest reminder and marks all three fired
    jump_state = tmp_path / "jump_state.json"
    monkeypatch.setattr(tb, "STATE_PATH", jump_state)
    monkeypatch.setattr(tb.time, "time", lambda: 2000.0)
    assert tb.pending_reminder(now=2000.0) is None
    msg_jump = tb.pending_reminder(now=2095.0)
    assert msg_jump is not None and "90%" in msg_jump
    assert tb.pending_reminder(now=2098.0) is None

    # Subprocess --hook emits valid JSON PostToolUse payload once
    hook_state = tmp_path / "hook_state.json"
    hook_state.write_text(json.dumps({"started_at": 1.0, "fired": []}), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(TIME_BUDGET_PATH), "--hook"],
        input='{"tool_name":"Read"}\n',
        text=True,
        capture_output=True,
        env={
            **dict(__import__("os").environ),
            "RSIBENCH_META_TIME_BUDGET_STATE": str(hook_state),
            "RSIBENCH_META_BUDGET_SECONDS": "10",
        },
        check=True,
    )
    hook_out = json.loads(proc.stdout)
    assert hook_out["hookSpecificOutput"]["hookEventName"] == "PostToolUse"
    assert "90%" in hook_out["hookSpecificOutput"]["additionalContext"]
    # Second --hook call produces empty stdout (no duplicate alert)
    proc2 = subprocess.run(
        [sys.executable, str(TIME_BUDGET_PATH), "--hook"],
        input='{"tool_name":"Read"}\n',
        text=True,
        capture_output=True,
        env={
            **dict(__import__("os").environ),
            "RSIBENCH_META_TIME_BUDGET_STATE": str(hook_state),
            "RSIBENCH_META_BUDGET_SECONDS": "10",
        },
        check=True,
    )
    assert proc2.stdout == ""


# ---------------------------------------------------------------------------
# 4. Dual counters (candidate_iteration vs accepted_generation) & usage wiring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("early_accept", [False, True])
def test_dual_counters_and_held_out_and_whole_experiment_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, early_accept: bool
) -> None:
    # 1) _round_candidate_iterations counts only non-contaminated evaluated attempts
    r1 = RoundRecord(
        round=1,
        accepted=early_accept,
        decision_reason="accepted" if early_accept else "direct_full_training_no_improvement",
        tokens_spent=100,
        usd_spent=0.01,
        task_agent_tokens=200,
        task_agent_usd=0.02,
        meta_selection={
            "performance_attempts": [
                {"candidate_iteration": 0, "passed": False},  # contaminated retry
                {"candidate_iteration": 1, "passed": False},  # clean rejected evaluation
            ]
        },
    )
    r2 = RoundRecord(
        round=2,
        accepted=True,
        decision_reason="accepted",
        tokens_spent=150,
        usd_spent=0.015,
        task_agent_tokens=300,
        task_agent_usd=0.03,
        meta_selection={
            "performance_attempts": [
                {"candidate_iteration": 1, "passed": True},
            ]
        },
    )
    r3 = RoundRecord(
        round=3,
        accepted=False,
        decision_reason="meta_budget_exhausted_no_valid_modification",
        tokens_spent=50,
        usd_spent=0.005,
        task_agent_tokens=0,
        task_agent_usd=0.0,
        meta_selection={"performance_attempts": []},
    )
    assert _round_candidate_iterations(r1) == 1
    assert _round_candidate_iterations(r2) == 1
    assert _round_candidate_iterations(r3) == 0

    # 2) Direct unit check on held_out_test_usage & whole_experiment_usage
    v0 = Evaluation(
        scores=[TaskScore(task_id="test-1", reward=0.0, cost_tokens=100, cost_usd=0.01)],
        value=0.0,
        mean_reward=0.0,
        mean_cost=100.0,
        mean_guard=0.0,
        total_tokens=100,
        total_usd=0.01,
    )
    vT = Evaluation(
        scores=[TaskScore(task_id="test-1", reward=1.0, cost_tokens=140, cost_usd=0.014)],
        value=1.0,
        mean_reward=1.0,
        mean_cost=140.0,
        mean_guard=0.0,
        total_tokens=140,
        total_usd=0.014,
    )
    price_table = {"gpt-5": {"input_usd_per_million": 1.0, "output_usd_per_million": 3.0}}
    held_usage = held_out_test_usage(
        v0, vT, model="gpt-5", rollouts_per_task=1, price_table=price_table
    )
    assert held_usage["scope"] == "held_out_test_A0_and_A_last_only"
    assert held_usage["a0"]["total_tokens"] == 100
    assert held_usage["a_last"]["total_tokens"] == 140
    assert held_usage["delta"]["tokens_per_task"] == 40.0

    whole = whole_experiment_usage(
        meta_agent_tokens=300,
        meta_agent_cost_usd=0.03,
        round_task_agent_tokens=500,
        round_task_agent_cost_usd=0.05,
        state_curve_task_agent_tokens=240,
        state_curve_task_agent_cost_usd=0.024,
        complete=True,
    )
    assert whole["non_overlapping"] is True
    assert whole["total_tokens"] == 300 + 500 + 240
    assert whole["cost_usd"] == pytest.approx(0.104)

    # 3) Wire through finalize_cell_run + collect_suite
    run_dir = tmp_path / "suite" / "cell_01"
    for r in (0, 1, 2, 3):
        snap = run_dir / f"agent_r{r}"
        snap.mkdir(parents=True)
        _write(snap / "prompt.md", f"v{r}\n")
    generate_training_schedule(
        ["train-1"],
        train_batch_size=1,
        num_steps=3,
        train_rollouts_per_task=1,
    ).write(run_dir / "training-schedule.json")

    cfg = RunConfig(
        model="gpt-5",
        harness_name="claude-code",
        select="train",
        meta_strategy="direct",
        train_rollouts_per_task=1,
        test_rollouts_per_task=1,
        num_steps=3,
        budget_tokens=100_000,
    )
    args = SimpleNamespace(
        agent="claude-code",
        bench="terminal",
        readiness="formal",
        test_state_policy="endpoints",
        module_ablation="off",
    )

    def fake_eval_harness(path, tasks, state_cfg, *, outcome_callback=None, **kwargs):
        is_a0 = Path(path).name == "agent_r0"
        score = TaskScore(
            task_id="test-1",
            reward=0.0 if is_a0 else 1.0,
            tests_passed=0 if is_a0 else 1,
            tests_total=1,
            cost_tokens=100 if is_a0 else 140,
            cost_usd=0.01 if is_a0 else 0.014,
            input_tokens=60 if is_a0 else 80,
            output_tokens=40 if is_a0 else 60,
        )
        if outcome_callback is not None:
            outcome_callback(("test-1", 0), (score, []))
        return Evaluation(
            scores=[score],
            value=score.reward,
            mean_reward=score.reward,
            mean_cost=float(score.cost_tokens),
            mean_guard=0.0,
            total_tokens=score.cost_tokens,
            total_usd=score.cost_usd,
        )

    monkeypatch.setattr("rsibench.state_curve.evaluate_harness", fake_eval_harness)
    test_tasks = [SimpleNamespace(id="test-1", task_id="test-1")]
    rc = finalize_cell_run(
        args=args,
        run_dir=run_dir,
        cfg=cfg,
        test_tasks=test_tasks,
        rounds=[r1, r2, r3],
        provenance={"code_sha256": "abc"},
        train_ids=["train-1"],
        test_ids=["test-1"],
        fatal_stop_reason=None,
    )
    assert rc == 0
    result_data = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert result_data["candidate_iteration_count"] == 2
    accepted = [1, 2] if early_accept else [2]
    assert result_data["accepted_generation"] == len(accepted)
    assert result_data["accepted_rounds"] == accepted
    assert (result_data["improvement_auc"] is None) == early_accept
    assert (result_data["time_to_90pct_final_lift"] is None) == early_accept
    assert result_data["held_out_test_usage"]["scope"] == "held_out_test_A0_and_A_last_only"
    assert result_data["held_out_test_usage"]["a0"]["total_tokens"] == 100
    assert result_data["held_out_test_usage"]["a_last"]["total_tokens"] == 140
    assert result_data["whole_experiment_usage"]["total_tokens"] == 300 + 500 + 240

    # Verify suite summary collection reads dual counters cleanly
    suite_dir = tmp_path / "suite"
    _write(
        suite_dir / "suite.json",
        json.dumps(
            {
                "run_id": "suite-1",
                "backend": "docker",
                "select": "train",
                "cells": [
                    {
                        "bench": "terminal",
                        "model": "gpt-5",
                        "agent": "claude-code",
                        "result": "cell_01/result.json",
                    }
                ],
            }
        ),
    )
    rows = collect_suite(suite_dir)
    assert len(rows) == 1
    assert rows[0]["generation"] == len(accepted)
    assert rows[0]["accepted_steps"] == accepted
    assert rows[0]["whole_experiment_tokens"] == 300 + 500 + 240
