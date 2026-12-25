"""Crash recovery transaction and resume contract tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsibench.agent_state import AgentState
from rsibench.config import RunConfig
from rsibench.infra_retry import is_429_resume_eligible
from rsibench.ledger import Ledger
from rsibench.pi_source import (
    ACCEPTED_REF,
    CommandSpec,
    PiSourceEvolution,
    SourceModuleRegistry,
    archive_evaluation_rollouts,
    pi_shared_baseline_overlays,
)
from rsibench.pi_source.commit_resume import commit_replay_plan
from rsibench.round_resume import (
    RoundResumeValidationError,
    complete_accepted_pi_source_round,
    discover_interrupted_pi_source_meta_edit,
    discover_pending_candidate_validation_cell_journals,
    discover_pending_pi_source_commit_replay,
    discover_pending_pi_source_training_cell_journals,
    discover_pending_training_cell_journal,
    is_contaminated_round_resume_eligible,
    load_candidate_validation_cell_journal,
    load_pi_source_training_cell_journal,
    load_training_cell_journal,
    prepare_candidate_validation_cell_journal,
    prepare_pi_source_commit_resume,
    prepare_pi_source_training_cell_journal,
    prepare_training_cell_journal,
    rollback_interrupted_pi_source_meta_edit,
    validate_resume_provenance,
    verify_fixed_meta_agent_symmetry,
    write_candidate_validation_cell_checkpoint,
    write_training_cell_checkpoint,
)
from rsibench.training_batch import (
    TrainingBatchEvaluation,
    TrainingCellOutcome,
    run_training_batch,
    training_evidence_to_json,
)
from rsibench.meta_workspace import TrajRecord
from rsibench.task_result import ProviderResult
from rsibench.types import (
    EvaluationCell,
    InfrastructureAttempt,
    TaskScore,
)
from rsibench.usage import UsageMeter

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_pi_harness(root: Path) -> Path:
    src = REPO_ROOT / "harnesses" / "pi_agent"
    if src.is_dir():
        shutil.copytree(src, root)
        return root
    _write(root / "manifest.json", json.dumps({"kind": "cli-agent", "agent": "pi"}) + "\n")
    _write(root / "workspace" / "AGENTS.md", "# Baseline\n")
    return root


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


def _init_controller(run_dir: Path) -> PiSourceEvolution:
    pi_repo = _create_simulated_pi_repo(run_dir / "_upstream_pi")
    build = (CommandSpec("fake-build", (sys.executable, "scripts/fake_build.py"), 60),)
    smoke = (CommandSpec("fake-smoke", (sys.executable, "scripts/fake_smoke.py"), 60),)
    evo = PiSourceEvolution(
        run_dir / "pi-source-evolution" / "controller",
        build_commands=build,
        smoke_commands=smoke,
        artifact_paths=("packages/coding-agent/dist/cli.js",),
        module_registry=SourceModuleRegistry.pi_default(),
    )
    evo.initialize(
        pi_repo,
        baseline_overlays=pi_shared_baseline_overlays(run_dir / "missing-harness"),
    )
    return evo


def _make_manifest(change_id: str, *, predicted_fixes: tuple[str, ...] = ("t1", "t2")) -> dict[str, object]:
    return {
        "schema_version": 1,
        "change_id": change_id,
        "layer": "agent_core_source",
        "primary_module": "PI_SRC_CODING_SESSION",
        "compound_modules": [],
        "files": ["packages/coding-agent/src/core/agent-session.ts"],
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


def _make_cell_artifact(root: Path, task_id: str, repeat_index: int, reward: float) -> Path:
    art = root / task_id / f"repeat_{repeat_index:02d}"
    _write(art / "trajectory.jsonl", '{"step": 1}\n')
    _write(
        art / "score.json",
        json.dumps({"task_id": task_id, "reward": reward, "trajectory": "trajectory.jsonl"}) + "\n",
    )
    return art


# ---------------------------------------------------------------------------
# Stage (a): Partial training cell journal crash recovery
# ---------------------------------------------------------------------------


def test_crash_recovery_stage_a_partial_training_cell_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run_stage_a"
    harness = _make_pi_harness(tmp_path / "harness")
    cfg = RunConfig(
        model="gpt-5",
        harness_name="pi",
        select="train",
        meta_strategy="direct",
        train_rollouts_per_task=2,
        test_rollouts_per_task=2,
        eval_workers=1,
    )
    prov = {"split_sha256": "s1", "code_sha256": "c1"}
    cfg._provenance = prov
    task_ids = ["t1", "t2"]
    tasks = {tid: SimpleNamespace(task_id=tid, id=tid) for tid in task_ids}
    schedule_sha = "sched-a"

    journal = prepare_training_cell_journal(
        run_dir,
        step=1,
        generation=0,
        harness_dir=harness,
        task_ids=task_ids,
        cfg=cfg,
        schedule_sha256=schedule_sha,
    )
    assert discover_pending_training_cell_journal(run_dir) == journal

    # Also verify Pi-source training cell journal discovery & symmetry
    pi_journal = prepare_pi_source_training_cell_journal(
        run_dir,
        round_no=1,
        phase="baseline-pool",
        generation=0,
        harness_dir=harness,
        task_ids=task_ids,
        cfg=cfg,
        schedule_sha256=schedule_sha,
    )
    assert discover_pending_pi_source_training_cell_journals(run_dir) == [pi_journal]

    # Write clean durable checkpoints for (t1, 0) and (t2, 0), leaving (t1, 1) and (t2, 1) incomplete
    art_root = run_dir / "rollouts"
    for tid, rew in (("t1", 1.0), ("t2", 0.0)):
        c_art = _make_cell_artifact(art_root, tid, 0, rew)
        outcome = TrainingCellOutcome(
            trajectory=TrajRecord(
                task_id=tid,
                repeat_index=0,
                reward=rew,
                passed=int(rew >= 1.0),
                total=1,
                tokens=20,
            ),
            physical_infra_attempts=0,
            recovered_infra_attempts=0,
            artifact_root=c_art,
        )
        write_training_cell_checkpoint(journal, run_dir=run_dir, outcome=outcome)
        write_training_cell_checkpoint(pi_journal, run_dir=run_dir, outcome=outcome)

    # Attempting to checkpoint an infra-failed cell fails closed
    bad_art = _make_cell_artifact(art_root, "t1", 1, 0.0)
    with pytest.raises(RoundResumeValidationError, match="invalid training cell"):
        write_training_cell_checkpoint(
            journal,
            run_dir=run_dir,
            outcome=TrainingCellOutcome(
                trajectory=TrajRecord(
                    task_id="t1", repeat_index=1, reward=0.0, error="E2B sandbox timeout"
                ),
                artifact_root=bad_art,
            ),
        )

    loaded = load_training_cell_journal(
        journal,
        run_dir=run_dir,
        expected_step=1,
        expected_generation=0,
        expected_harness_dir=harness,
        expected_task_ids=task_ids,
        expected_cfg=cfg,
        expected_schedule_sha256=schedule_sha,
        expected_provenance=prov,
    )
    assert set(loaded) == {("t1", 0), ("t2", 0)}
    pi_loaded = load_pi_source_training_cell_journal(
        pi_journal,
        run_dir=run_dir,
        round_no=1,
        phase="baseline-pool",
        generation=0,
        harness_dir=harness,
        task_ids=task_ids,
        cfg=cfg,
        schedule_sha256=schedule_sha,
        provenance=prov,
    )
    assert set(pi_loaded) == {("t1", 0), ("t2", 0)}

    # Resume training batch: ONLY missing repeat 1 cells should be executed
    launched: list[str] = []

    def fake_run_cli_agent(hdir, task, cfg_arg, *, capture=True):
        launched.append(task.task_id)
        return ProviderResult(
            task_id=task.task_id,
            reward=1.0,
            passed=1,
            total=1,
            tokens=30,
            actual_usd=0.002,
            events=[{"kind": "run", "rc": 0}],
        )

    monkeypatch.setattr("rsibench.task_agent.run_cli_agent", fake_run_cli_agent)
    batch = run_training_batch(
        harness,
        task_ids,
        tasks,
        cfg,
        artifact_root=art_root,
        resume_cells=loaded,
        outcome_callback=lambda o: write_training_cell_checkpoint(
            journal, run_dir=run_dir, outcome=o
        ),
    )
    assert launched == ["t1", "t2"]  # only repeat_index=1 for t1 and t2!
    assert len(batch.trajectories) == 4
    reloaded = load_training_cell_journal(
        journal,
        run_dir=run_dir,
        expected_step=1,
        expected_generation=0,
        expected_harness_dir=harness,
        expected_task_ids=task_ids,
        expected_cfg=cfg,
        expected_schedule_sha256=schedule_sha,
        expected_provenance=prov,
    )
    assert set(reloaded) == {("t1", 0), ("t1", 1), ("t2", 0), ("t2", 1)}

    # Artifact hash tampering fails closed
    _write(art_root / "t1" / "repeat_00" / "score.json", '{"tampered": true}\n')
    with pytest.raises(RoundResumeValidationError, match="artifact hash mismatch"):
        load_training_cell_journal(
            journal,
            run_dir=run_dir,
            expected_step=1,
            expected_generation=0,
            expected_harness_dir=harness,
            expected_task_ids=task_ids,
            expected_cfg=cfg,
            expected_schedule_sha256=schedule_sha,
            expected_provenance=prov,
        )


# ---------------------------------------------------------------------------
# Stage (b): Interrupted Pi Meta edit worktree rollback
# ---------------------------------------------------------------------------


def test_crash_recovery_stage_b_interrupted_pi_meta_edit_rollback(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_stage_b"
    evo = _init_controller(run_dir)
    gen0_commit = evo.accepted_commit()

    # Simulate dirty worktree created during round 1 Meta edit before hard kill
    cand_wt = evo.create_candidate("round-01")
    _write(
        cand_wt / "packages/coding-agent/src/core/agent-session.ts",
        "export const SESSION_MODE = 'dirty-uncommitted';\n",
    )
    mixed_refresh = run_dir / "pi-source-training-cells" / "round_01" / "mixed-refresh"
    _write(mixed_refresh / "manifest.json", '{"phase":"mixed-refresh"}\n')

    assert discover_interrupted_pi_source_meta_edit(run_dir) == 1

    rollback = rollback_interrupted_pi_source_meta_edit(
        run_dir,
        round_no=1,
        stored_code_sha256="sha-old",
        resumed_code_sha256="sha-new",
    )
    assert rollback["interrupted_round"] == 1
    assert rollback["discarded_training_journals"] == ["round_01/mixed-refresh"]
    assert not cand_wt.exists()
    assert not (evo.records / "round-01").exists()
    assert not mixed_refresh.exists()
    # refs/rsibench/accepted remains untouched at gen0_commit
    actual_accepted = subprocess.run(
        ["git", f"--git-dir={evo.git_dir}", "rev-parse", ACCEPTED_REF],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert actual_accepted == gen0_commit
    assert evo.accepted_commit() == gen0_commit

    audit_dir = run_dir / rollback["audit_path"]
    assert (audit_dir / "working-tree.patch").is_file()
    assert "dirty-uncommitted" in (audit_dir / "working-tree.patch").read_text(encoding="utf-8")
    resume_meta = json.loads((audit_dir / "resume.json").read_text(encoding="utf-8"))
    assert resume_meta["stored_code_sha256"] == "sha-old"
    assert resume_meta["resumed_code_sha256"] == "sha-new"

    # Negative guard: committed round cannot be rolled back
    _write(run_dir / "pi-source-evolution" / "rounds" / "round-01" / "decision.json", "{}\n")
    with pytest.raises(RoundResumeValidationError, match="cannot rollback committed"):
        rollback_interrupted_pi_source_meta_edit(run_dir, round_no=1)


# ---------------------------------------------------------------------------
# Stage (c): Candidate validation cell journal crash recovery
# ---------------------------------------------------------------------------


def test_crash_recovery_stage_c_candidate_validation_cell_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run_stage_c"
    harness = _make_pi_harness(tmp_path / "harness_c")
    cfg = RunConfig(
        model="gpt-5",
        harness_name="pi",
        select="test",
        test_rollouts_per_task=2,
        eval_workers=1,
        infra_retries=0,
    )
    prov = {"split_sha256": "s1", "code_sha256": "c1"}
    cfg._provenance = prov
    task_ids = ["t1", "t2"]

    journal = prepare_candidate_validation_cell_journal(
        run_dir,
        step=1,
        generation=0,
        harness_dir=harness,
        task_ids=task_ids,
        repeats=2,
        cfg=cfg,
        proposal_index=0,
        selection_source="test",
        schedule_sha256="sched-c",
    )
    assert discover_pending_candidate_validation_cell_journals(run_dir) == [journal]

    # Clean completed cell (t1, 0) + infra-failed cell (t2, 0)
    write_candidate_validation_cell_checkpoint(
        journal,
        run_dir=run_dir,
        key=("t1", 0),
        outcome=(
            TaskScore(task_id="t1", repeat_index=0, reward=1.0, tests_passed=1, tests_total=1, cost_tokens=50),
            [],
        ),
    )
    prior_attempt = InfrastructureAttempt(
        task_id="t2",
        repeat_index=0,
        attempt_index=0,
        error="E2B sandbox execution timed out",
        retryable=True,
        category="infra_retryable",
        cost_tokens=10,
    )
    write_candidate_validation_cell_checkpoint(
        journal,
        run_dir=run_dir,
        key=("t2", 0),
        outcome=(
            TaskScore(
                task_id="t2",
                repeat_index=0,
                reward=0.0,
                error="E2B sandbox execution timed out",
                cost_tokens=10,
            ),
            [prior_attempt],
        ),
    )

    resume_outcomes, prior_attempts = load_candidate_validation_cell_journal(
        journal,
        run_dir=run_dir,
        expected_step=1,
        expected_generation=0,
        expected_harness_dir=harness,
        expected_task_ids=task_ids,
        expected_repeats=2,
        expected_cfg=cfg,
        expected_proposal_index=0,
        expected_selection_source="test",
        expected_schedule_sha256="sched-c",
        expected_provenance=prov,
    )
    # Clean cell is reused; failed cell is NOT in resume_outcomes but preserves prior infra attempt
    assert set(resume_outcomes) == {("t1", 0)}
    assert set(prior_attempts) == {("t2", 0)}
    assert prior_attempts[("t2", 0)][0].error == "E2B sandbox execution timed out"

    # Simulate resumed evaluation using evaluator._collect_scores_with_cells
    from rsibench.evaluator import _collect_scores_with_cells

    tasks = [SimpleNamespace(task_id="t1", id="t1"), SimpleNamespace(task_id="t2", id="t2")]
    executed: list[str] = []

    def score_one(task) -> TaskScore:
        executed.append(task.task_id)
        return TaskScore(task_id=task.task_id, reward=1.0, tests_passed=1, tests_total=1, cost_tokens=20)

    collapsed, cells, attempts = _collect_scores_with_cells(
        tasks,
        score_one,
        cfg,
        repeats=2,
        resume_outcomes=resume_outcomes,
        prior_infra_attempts=prior_attempts,
        outcome_callback=lambda key, outcome: write_candidate_validation_cell_checkpoint(
            journal, run_dir=run_dir, key=key, outcome=outcome
        ),
    )
    # (t1, 0) skipped; only (t1, 1), (t2, 0), (t2, 1) ran!
    assert executed == ["t1", "t2", "t2"]
    assert len(cells) == 4
    assert len(attempts) == 1
    assert attempts[0].task_id == "t2"


# ---------------------------------------------------------------------------
# Stage (d): Post-accept() half-committed round completion
# ---------------------------------------------------------------------------


def test_crash_recovery_stage_d_post_accept_commit_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run_stage_d"
    harness = _make_pi_harness(tmp_path / "harness_d")
    evo = _init_controller(run_dir)
    gen0_commit = evo.accepted_commit()

    cfg = RunConfig(
        model="gpt-5",
        harness_name="pi",
        select="train",
        meta_strategy="direct",
        train_rollouts_per_task=1,
        test_rollouts_per_task=1,
        num_steps=3,
        budget_tokens=100_000,
    )
    prov = {
        "code_sha256": "code-1",
        "meta_workbench_sha256": "wb-1",
        "split_sha256": "split-1",
        "runtime_versions": {"pi": "0.82.1"},
        "train_task_ids_sha256": "train-sha",
        "test_task_ids_sha256": "test-sha",
        "evaluation_protocol_sha256": "proto-sha",
        "evaluator_runtime_sha256": "eval-sha",
        "task_definitions_sha256": "tasks-sha",
    }
    cfg._provenance = prov
    task_ids = ["t1", "t2"]
    splits = {"train": task_ids, "test": ["test-1"]}
    schedule = {"schedule_sha256": "sched-d", "train_task_ids": task_ids}

    _write(run_dir / "config.resolved.json", json.dumps(cfg.to_json()))
    _write(run_dir / "training-schedule.json", json.dumps(schedule))
    _write(run_dir / "splits.resolved.json", json.dumps(splits))
    _write(run_dir / "provenance.json", json.dumps(prov))

    # Initialize state & empty ledgers matching pre-crash state after round 1 accept()
    state = AgentState(run_dir, harness)
    ledger = Ledger(
        "accepted_ledger",
        run_dir / "meta_workspace" / "ledger.jsonl",
        audit_path=run_dir / "audit" / "ledger.full.jsonl",
    )

    # Prior baseline evidence at generation 0
    source_root = run_dir / "pi-source-evolution"
    prior_rollouts = source_root / "archive" / "round-01" / "baseline" / "rollouts"
    _make_cell_artifact(prior_rollouts, "t1", 0, 0.0)
    _make_cell_artifact(prior_rollouts, "t2", 0, 0.0)
    prior_training = TrainingBatchEvaluation(
        task_ids=task_ids,
        trajectories=[
            TrajRecord(task_id="t1", repeat_index=0, reward=0.0, passed=0, total=1, tokens=10),
            TrajRecord(task_id="t2", repeat_index=0, reward=0.0, passed=0, total=1, tokens=10),
        ],
        mean_reward=0.0,
        clean_trajectories=2,
        infra_errors=0,
        total_tokens=20,
        rewards_by_task={"t1": 0.0, "t2": 0.0},
        scored_tasks=2,
    )
    prior_evidence_path = source_root / "training" / f"gen-000-{gen0_commit[:12]}.json"
    prior_payload = training_evidence_to_json(prior_training, generation=0, source_round=1)
    prior_payload["rollout_root"] = str(prior_rollouts.resolve())
    _write(prior_evidence_path, json.dumps(prior_payload))
    evo.record_training_cache(
        source_root / "training" / "current.json",
        {"accepted_generation": 0},
        evidence_ref=str(prior_evidence_path.resolve()),
    )
    _write(
        source_root / "rounds" / "round-01" / "training-cache-decision.json",
        json.dumps({"round": 1, "training_task_ids": task_ids}),
    )

    # Build & validate round-01 candidate
    cand_wt = evo.create_candidate("round-01")
    _write(
        cand_wt / "packages/coding-agent/src/core/agent-session.ts",
        "export const SESSION_MODE = 'round-01-win';\n",
    )
    evo.record_candidate_manifest("round-01", _make_manifest("chg-round-01"))
    outcome = evo.repair_until_valid("round-01", lambda ctx: "submit", max_attempts=1)
    assert outcome.ready_for_performance_gate and outcome.validation is not None

    # Write paid meta process record & paid gate attempt evidence
    record_root = evo.records / "round-01"
    _write(
        record_root / "meta-attempt-01" / "pi-meta-process.json",
        json.dumps({"total_tokens": 500, "cost_usd": 0.05}),
    )
    cand_eval_dir = (
        source_root / "archive" / "round-01" / "candidates" / "round-01" / "attempt-01" / "target-validation"
    )
    cand_cells = [
        EvaluationCell(task_id="t1", repeat_index=0, reward=1.0, cost_tokens=40, cost_usd=0.004),
        EvaluationCell(task_id="t2", repeat_index=0, reward=1.0, cost_tokens=40, cost_usd=0.004),
    ]
    from rsibench.types import Evaluation

    cand_eval = Evaluation(
        scores=[
            TaskScore(task_id="t1", reward=1.0, tests_passed=1, tests_total=1, cost_tokens=40, cost_usd=0.004),
            TaskScore(task_id="t2", reward=1.0, tests_passed=1, tests_total=1, cost_tokens=40, cost_usd=0.004),
        ],
        value=1.0,
        mean_reward=1.0,
        mean_cost=40.0,
        mean_guard=0.0,
        total_tokens=80,
        total_usd=0.008,
        cells=cand_cells,
    )
    # Create artifact dirs for archive_evaluation_rollouts
    for cell in cand_cells:
        cdir = tmp_path / "cand_artifacts" / cell.task_id
        _write(cdir / "agent" / "trajectory.json", '{"steps": 1}\n')
        _write(cdir / "result.json", '{"reward": 1.0}\n')
        cell.artifact_ref = str(cdir)
    archived_rollouts = archive_evaluation_rollouts(cand_eval, cand_eval_dir / "rollouts")
    gate_evidence_path = cand_eval_dir / "result.json"
    from dataclasses import asdict

    _write(
        gate_evidence_path,
        json.dumps(
            {
                "schema_version": 1,
                "passed": True,
                "reason": "direct_full_training_improved",
                "target_task_ids": task_ids,
                "eligible_target_task_ids": task_ids,
                "anchor_task_ids": [],
                "evaluated_task_ids": task_ids,
                "repeats": 1,
                "baseline_mean": 0.0,
                "candidate_mean": 1.0,
                "physical_gate_attempt": 1,
                "archived_candidate_rollouts": archived_rollouts,
                "candidate_evaluation": asdict(cand_eval),
            }
        ),
    )
    _write(
        record_root / "performance-gate" / "decision.json",
        json.dumps(
            {
                "schema_version": 1,
                "passed": True,
                "source_commit": outcome.source_commit,
                "evidence_ref": str(gate_evidence_path.resolve()),
                "runtime_package_root": str(evo.runtime_package_root(outcome.validation)),
            }
        ),
    )

    # Crash happens immediately AFTER controller.accept(), BEFORE decision.json / ledger / agent_r1
    gen = evo.accept(
        outcome,
        performance_gate_passed=True,
        performance_gate_ref=str(gate_evidence_path.resolve()),
    )
    assert gen == 1
    assert not (source_root / "rounds" / "round-01" / "decision.json").is_file()
    assert not (run_dir / "agent_r1").exists()

    plan = discover_pending_pi_source_commit_replay(run_dir, expected_steps=3)
    assert plan is not None
    assert plan.round_no == 1
    assert plan.generation == 1
    assert plan.accepted_commit == outcome.source_commit

    # Prove recovery does NOT re-run rollouts or Meta work
    monkeypatch.setattr(
        "rsibench.training_batch.run_training_batch",
        lambda *a, **k: pytest.fail("must not rerun training batch"),
    )
    monkeypatch.setattr(
        "rsibench.evaluator.evaluate_harness",
        lambda *a, **k: pytest.fail("must not rerun evaluate_harness"),
    )
    monkeypatch.setattr("rsibench.pi_source.round.bind_pi_source_runtime", lambda *a, **k: None)

    decisions, replay_plan, record = prepare_pi_source_commit_resume(
        run_dir,
        cfg=cfg,
        schedule=schedule,
        splits=splits,
        current_provenance=prov,
        expected_steps=3,
    )
    assert decisions == []
    meter = UsageMeter(cfg.budget_tokens)
    completed = complete_accepted_pi_source_round(
        replay_plan,
        state,
        meter,
        ledger,
        cfg,
        controller=evo,
        record=record,
    )
    assert completed.accepted is True
    assert completed.round == 1
    assert completed.tokens_spent == 500
    assert completed.meta_selection["commit_completed_by_resume"] is True
    assert (run_dir / "agent_r1").is_dir()
    assert (source_root / "rounds" / "round-01" / "decision.json").is_file()
    assert len((run_dir / "meta_workspace" / "ledger.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert len((run_dir / "audit" / "ledger.full.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert json.loads((source_root / "training" / "current.json").read_text(encoding="utf-8"))["source_commit"] == outcome.source_commit
    assert (run_dir / "audit" / "pi-source-commit-resume" / "attempt-01" / "resume.json").is_file()
    # Replay is no longer pending after completion
    assert discover_pending_pi_source_commit_replay(run_dir, expected_steps=3) is None


# ---------------------------------------------------------------------------
# Resume contracts: 429 unwrapping, fixed_meta_agent symmetry, code_sha256 drift
# ---------------------------------------------------------------------------


def test_wrapped_429_contaminated_round_unwrapping(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_429"
    evidence_path = run_dir / "pi-source-evolution" / "training" / "gen-000.json"
    wrapped_msg = (
        "Pi source training infrastructure contaminated: 1 unresolved attempt(s); "
        "only 2 of 3 training task(s) survived"
    )
    assert not is_429_resume_eligible(wrapped_msg)
    assert is_429_resume_eligible("APIRateLimitError: HTTP 429 Too Many Requests")

    _write(
        evidence_path,
        json.dumps(
            {
                "evaluation": {
                    "trajectories": [
                        {"task_id": "t1", "error": None},
                        {"task_id": "t2", "error": None},
                        {"task_id": "t3", "error": "Provider API error: HTTP 429 Too Many Requests"},
                    ]
                }
            }
        ),
    )
    latest_decision = {
        "fatal_infrastructure_error": wrapped_msg,
        "train_infra_errors": 1,
        "train_evidence_ref": str(evidence_path),
    }
    assert is_contaminated_round_resume_eligible(
        run_dir,
        search_result={"invalid_reason": wrapped_msg},
        latest_decision=latest_decision,
        require_429_only=True,
    )

    # Non-429 fatal error (HTTP 401) must return False under require_429_only=True
    _write(
        evidence_path,
        json.dumps(
            {
                "evaluation": {
                    "trajectories": [
                        {"task_id": "t3", "error": "HTTP 401 Unauthorized"},
                    ]
                }
            }
        ),
    )
    assert not is_contaminated_round_resume_eligible(
        run_dir,
        search_result={"invalid_reason": wrapped_msg},
        latest_decision=latest_decision,
        require_429_only=True,
    )

    # Path escaping run_dir must fail closed
    outside = tmp_path / "outside.json"
    _write(
        outside,
        json.dumps({"evaluation": {"trajectories": [{"task_id": "t3", "error": "HTTP 429"}]}}),
    )
    assert not is_contaminated_round_resume_eligible(
        run_dir,
        latest_decision={
            "fatal_infrastructure_error": wrapped_msg,
            "train_infra_errors": 1,
            "train_evidence_ref": str(outside),
        },
        require_429_only=True,
    )


def test_bidirectional_fixed_meta_agent_symmetry_and_code_sha256_drift() -> None:
    # Matching both False and True pass
    assert verify_fixed_meta_agent_symmetry(
        {"fixed_meta_agent": False},
        RunConfig(fixed_meta_agent=False),
        stored_provenance={"pi_source_evolution": {"fixed_meta_agent": False, "meta_runtime_follows_accepted_generation": True}},
        current_provenance={"pi_source_evolution": {"fixed_meta_agent": False, "meta_runtime_follows_accepted_generation": True}},
    ) is False
    assert verify_fixed_meta_agent_symmetry(
        {"fixed_meta_agent": True},
        RunConfig(fixed_meta_agent=True),
        stored_provenance={"pi_source_evolution": {"fixed_meta_agent": True, "meta_runtime_follows_accepted_generation": False}},
        current_provenance={"pi_source_evolution": {"fixed_meta_agent": True, "meta_runtime_follows_accepted_generation": False}},
    ) is True

    # Mismatch in BOTH directions fails closed
    with pytest.raises(RoundResumeValidationError, match="fixed_meta_agent mismatch"):
        verify_fixed_meta_agent_symmetry(
            {"fixed_meta_agent": False},
            RunConfig(fixed_meta_agent=True),
        )
    with pytest.raises(RoundResumeValidationError, match="fixed_meta_agent mismatch"):
        verify_fixed_meta_agent_symmetry(
            {"fixed_meta_agent": True},
            RunConfig(fixed_meta_agent=False),
        )
    # Provenance-only mismatch also fails closed
    with pytest.raises(RoundResumeValidationError, match="meta_runtime_follows_accepted_generation"):
        verify_fixed_meta_agent_symmetry(
            None,
            RunConfig(fixed_meta_agent=False),
            stored_provenance={"pi_source_evolution": {"meta_runtime_follows_accepted_generation": False}},
        )

    # code_sha256 drift fails closed by default, succeeds with allow_infra_patch_resume=True
    stored_prov = {
        "code_sha256": "old-code-sha",
        "split_sha256": "same-split",
        "evaluator_runtime_sha256": "old-eval-sha",
    }
    current_prov = {
        "code_sha256": "new-code-sha",
        "split_sha256": "same-split",
        "evaluator_runtime_sha256": "new-eval-sha",
    }
    with pytest.raises(RoundResumeValidationError, match="code_sha256 drift"):
        validate_resume_provenance(
            stored_prov,
            current_prov,
            allow_infra_patch_resume=False,
        )

    cfg = RunConfig(fixed_meta_agent=False)
    audit = validate_resume_provenance(
        stored_prov,
        current_prov,
        allow_infra_patch_resume=True,
        stored_config={"fixed_meta_agent": False},
        current_cfg=cfg,
    )
    assert audit["stored_code_sha256"] == "old-code-sha"
    assert audit["resumed_code_sha256"] == "new-code-sha"
    assert audit["code_sha256_changed"] is True
    assert audit["allow_infra_patch_resume"] is True
    assert hasattr(cfg, "_resume_checkpoint_provenance_sha256")

    # Even with allow_infra_patch_resume=True, split_sha256 drift fails closed
    with pytest.raises(RoundResumeValidationError, match="split_sha256"):
        validate_resume_provenance(
            stored_prov,
            {**current_prov, "split_sha256": "changed-split"},
            allow_infra_patch_resume=True,
        )
