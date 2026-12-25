"""Hermetic offline container/provider boundary tests + skipif live Docker smoke."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsibench.config import RunConfig
from rsibench.evaluator import _collect_scores_with_cells
from rsibench.failure_policy import (
    FailureDisposition,
    classify_failure,
    provider_refusal_failure_kind,
)
from rsibench.integrations import harbor_backend as hb
from rsibench.integrations import harbor_meta_agent as hma
from rsibench.integrations import harbor_task_agent as hta
from rsibench.integrations import sforge_e2b_backend as seb
from rsibench.integrations import sforge_task_agent as sta
from rsibench.pi_source.pi_adapter import PiSourceMetaAdapter
from rsibench.submission_parser import (
    extract_final_submission_json,
    extract_submission_from_events,
    parse_jsonl_events,
)
from rsibench.types import TaskScore

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return True
    except (subprocess.SubprocessError, OSError):
        return False


# ---------------------------------------------------------------------------
# 1. Harbor missing reward / RewardFileNotFoundError / verifier crash
# ---------------------------------------------------------------------------


def test_harbor_normalize_result_missing_reward_and_verifier_crash(tmp_path: Path) -> None:
    task = SimpleNamespace(task_id="task-miss", id="task-miss")

    # (a) RewardFileNotFoundError -> infra error (NEVER clean 0.0)
    exc_result = SimpleNamespace(
        trial_name="t-reward-missing",
        agent_result=SimpleNamespace(
            n_input_tokens=100, n_output_tokens=20, n_cache_tokens=0, n_cache_write_tokens=0, cost_usd=0.01
        ),
        exception_info=SimpleNamespace(
            exception_type="RewardFileNotFoundError",
            exception_message="/logs/verifier/reward.txt missing",
            exception_traceback="Traceback...",
        ),
        verifier_result=None,
    )
    res_exc = hb.normalize_result(task, exc_result, reward_key="reward")
    assert res_exc.error is not None
    assert "RewardFileNotFoundError" in res_exc.error
    assert classify_failure(res_exc.error) is FailureDisposition.INFRA_RETRYABLE
    assert any(e.get("kind") == "infrastructure_error" for e in res_exc.events)

    # (b) Verifier crashed / returned no rewards -> infra error
    no_vr_result = SimpleNamespace(
        trial_name="t-no-vr",
        agent_result=SimpleNamespace(
            n_input_tokens=80, n_output_tokens=10, n_cache_tokens=0, n_cache_write_tokens=0, cost_usd=0.005
        ),
        exception_info=None,
        verifier_result=None,
    )
    res_no_vr = hb.normalize_result(task, no_vr_result, reward_key="reward")
    assert res_no_vr.error is not None
    assert "infrastructure error" in res_no_vr.error
    assert classify_failure(res_no_vr.error) is FailureDisposition.INFRA_RETRYABLE

    # (c) Missing reward_key in rewards -> INFRA_FATAL key mismatch
    mismatch_result = SimpleNamespace(
        trial_name="t-mismatch",
        agent_result=None,
        exception_info=None,
        verifier_result=SimpleNamespace(rewards={"other_metric": 1.0}),
    )
    res_mismatch = hb.normalize_result(task, mismatch_result, reward_key="reward")
    assert res_mismatch.error is not None
    assert "reward key mismatch" in res_mismatch.error
    assert classify_failure(res_mismatch.error) is FailureDisposition.INFRA_FATAL

    # (d) Non-numeric reward (NaN) -> infra error
    nan_result = SimpleNamespace(
        trial_name="t-nan",
        agent_result=None,
        exception_info=None,
        verifier_result=SimpleNamespace(rewards={"reward": math.nan}),
    )
    res_nan = hb.normalize_result(task, nan_result, reward_key="reward")
    assert res_nan.error is not None
    assert "non-numeric" in res_nan.error

    # (e) Legitimate clean failure (reward=0.0, no error) -> NOT infra error
    clean_fail_result = SimpleNamespace(
        trial_name="t-clean-zero",
        agent_result=None,
        exception_info=None,
        verifier_result=SimpleNamespace(rewards={"reward": 0.0}),
    )
    res_clean = hb.normalize_result(task, clean_fail_result, reward_key="reward")
    assert res_clean.error is None
    assert res_clean.reward == 0.0


# ---------------------------------------------------------------------------
# 2. Content-policy / cyber-safeguard HTTP 400 refusal -> model 0.0, NO INFRA_FATAL latch
# ---------------------------------------------------------------------------


def test_provider_refusal_http_400_scored_zero_without_fatal_latch(tmp_path: Path) -> None:
    cyber_msg = "HTTP 400: cyber safeguard policy refusal: triggered cyber-related safeguards"
    content_msg = "HTTP 400: request blocked by content policy: safety filter"
    filter_msg = "HTTP 400: provider finish_reason: content_filter"

    for msg, expected_kind in (
        (cyber_msg, "provider_cyber_safeguard_refusal"),
        (content_msg, "provider_request_content_refusal"),
        (filter_msg, "provider_content_filter"),
    ):
        assert classify_failure(msg) is FailureDisposition.AGENT
        assert provider_refusal_failure_kind(msg) == expected_kind

    # Plain HTTP 400 without refusal marker remains INFRA_FATAL
    assert classify_failure("HTTP 400: invalid parameter temperature") is FailureDisposition.INFRA_FATAL

    # Harbor normalize_result scores refusal as 0.0 (error=None) even if partial reward existed
    trial_dir = tmp_path / "trial_refusal"
    _write(
        trial_dir / "agent" / "claude-code.txt",
        json.dumps({"type": "result", "is_error": True, "result": cyber_msg}) + "\n",
    )
    task = SimpleNamespace(task_id="cyber-task", id="cyber-task")
    result = SimpleNamespace(
        trial_name="trial_refusal",
        agent_result=SimpleNamespace(
            n_input_tokens=50, n_output_tokens=0, n_cache_tokens=0, n_cache_write_tokens=0, cost_usd=0.0
        ),
        exception_info=None,
        verifier_result=SimpleNamespace(rewards={"reward": 0.5}),
    )
    normalized = hb.normalize_result(task, result, reward_key="reward", trial_dir=trial_dir)
    assert normalized.error is None
    assert normalized.reward == 0.0
    assert normalized.agent_error == cyber_msg
    assert any(
        ev.get("kind") == "score_override" and ev.get("failure_kind") == "provider_cyber_safeguard_refusal"
        for ev in normalized.events
    )

    # Evaluator _collect_scores_with_cells does NOT latch INFRA_FATAL on refusal (error=None or error=AGENT)
    tasks = [
        SimpleNamespace(task_id="t1", id="t1"),
        SimpleNamespace(task_id="t2", id="t2"),
        SimpleNamespace(task_id="t3", id="t3"),
    ]
    cfg = RunConfig(test_rollouts_per_task=1, eval_workers=1, infra_retries=0)
    seen: list[str] = []

    def score_refusal_first(task_obj) -> TaskScore:
        seen.append(task_obj.task_id)
        if task_obj.task_id == "t1":
            return TaskScore(
                task_id="t1",
                reward=0.0,
                error=cyber_msg,
                agent_error=cyber_msg,
            )
        return TaskScore(task_id=task_obj.task_id, reward=1.0, tests_passed=1, tests_total=1)

    scores, cells, attempts = _collect_scores_with_cells(tasks, score_refusal_first, cfg, repeats=1)
    assert seen == ["t1", "t2", "t3"]
    assert [c.reward for c in cells] == [0.0, 1.0, 1.0]
    assert attempts == []
    assert all("skipped after fatal" not in (s.error or "") for s in scores)

    # Contrast: true INFRA_FATAL on t1 DOES latch fatal_seen and skips t2, t3
    seen_fatal: list[str] = []

    def score_fatal_first(task_obj) -> TaskScore:
        seen_fatal.append(task_obj.task_id)
        return TaskScore(task_id="t1", reward=0.0, error="HTTP 401 Unauthorized")

    fatal_scores, _, _ = _collect_scores_with_cells(tasks, score_fatal_first, cfg, repeats=1)
    assert seen_fatal == ["t1"]
    assert "skipped after fatal infrastructure error" in (fatal_scores[1].error or "")
    assert "skipped after fatal infrastructure error" in (fatal_scores[2].error or "")


# ---------------------------------------------------------------------------
# 3. sforge_task_agent._normalize & _terminal_agent_error precedence
# ---------------------------------------------------------------------------


def test_sforge_terminal_agent_error_precedence_over_missing_judge(tmp_path: Path) -> None:
    task = SimpleNamespace(task_id="edge-1", id="edge-1")

    # Pi message_end terminal error
    pi_err = sta._terminal_agent_error(
        "\n".join(
            [
                json.dumps({"type": "tool_output", "text": "HTTP 503 ignored inside tool output"}),
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "stopReason": "error",
                            "errorMessage": "request blocked by content policy",
                        },
                    }
                ),
            ]
        )
    )
    assert pi_err is not None and "content policy" in pi_err

    # Claude type=result is_error=true
    claude_err = sta._terminal_agent_error(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "result",
                        "is_error": True,
                        "result": "HTTP 400: request blocked by content policy: safety filter",
                    }
                ),
            ]
        )
    )
    assert (
        claude_err
        == "Claude Code terminal error: HTTP 400: request blocked by content policy: safety filter"
    )

    # Claude recovered final segment (last type=result has is_error=false) -> None
    claude_ok = sta._terminal_agent_error(
        "\n".join(
            [
                json.dumps({"type": "result", "is_error": True, "result": "transient HTTP 503"}),
                json.dumps({"type": "result", "is_error": False, "result": "done"}),
            ]
        )
    )
    assert claude_ok is None

    # Codex turn.failed
    codex_err = sta._terminal_agent_error(
        json.dumps({"type": "turn.failed", "error": {"message": "context_length_exceeded"}})
    )
    assert codex_err == "Codex terminal error: message=context_length_exceeded"

    # Codex recovered turn.completed -> None
    codex_ok = sta._terminal_agent_error(
        "\n".join(
            [
                json.dumps({"type": "turn.failed", "error": {"message": "HTTP 503"}}),
                json.dumps({"type": "turn.completed"}),
            ]
        )
    )
    assert codex_ok is None

    # _normalize: detected_agent_error takes precedence over missing-judge fallback!
    missing_judge_trial = tmp_path / "trial_no_judge"
    missing_judge_trial.mkdir()
    fake_run_res = SimpleNamespace(
        best_score=None,
        best_pass_rate=0.0,
        best_round=None,
        total_rounds=1,
        agent_submissions=0,
        auto_submissions=0,
        timed_out=False,
        runtime_seconds=5.0,
        resume_count=0,
        archive=None,
        agent_output="",
    )
    res_agent_precedence = sta._normalize(
        task,
        fake_run_res,
        capture=False,
        trial_dir=missing_judge_trial,
        detected_agent_error=f"SForge agent failure: {claude_err}",
    )
    assert res_agent_precedence.error is None
    assert res_agent_precedence.reward == 0.0
    assert res_agent_precedence.agent_error == f"SForge agent failure: {claude_err}"

    # _normalize: when detected_agent_error is None AND no authoritative judge evidence -> infra error
    res_missing_judge = sta._normalize(
        task,
        fake_run_res,
        capture=False,
        trial_dir=missing_judge_trial,
        detected_agent_error=None,
    )
    assert res_missing_judge.error is not None
    assert "authoritative judge completion evidence" in res_missing_judge.error
    assert classify_failure(res_missing_judge.error) is FailureDisposition.INFRA_RETRYABLE


# ---------------------------------------------------------------------------
# 4. Host harbor_meta_agent & pi_adapter 429 retries + prose-wrapped JSON extraction
# ---------------------------------------------------------------------------


def test_host_harbor_meta_agent_and_pi_adapter_429_retry_and_prose_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {
        "schema_version": 1,
        "decision": "submit",
        "rationale": "Fix session handling",
        "manifest": {
            "schema_version": 1,
            "change_id": "chg-1",
            "layer": "agent_core_source",
            "primary_module": "PI_SRC_CODING_SESSION",
            "compound_modules": [],
            "files": ["packages/coding-agent/src/core/agent-session.ts"],
            "requires_rebuild": True,
            "failure_evidence": ["t1 failed"],
            "root_cause": "root",
            "mechanism": "mech",
            "why_this_component": "why",
            "predicted_fixes": ["t1"],
            "regression_risks": ["none"],
            "targeted_checks": ["check"],
            "analysis_tags": ["tag"],
        },
    }
    prose_wrapped = (
        "Here is my analysis of the failing trace.\n\n"
        "```json\n"
        + json.dumps(payload, indent=2)
        + "\n```\nLet me know if you need anything else."
    )
    pi_stdout = "\n".join(
        [
            json.dumps({"type": "tool_call", "name": "read"}),
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": prose_wrapped}],
                    },
                }
            ),
        ]
    )

    # PiSourceMetaAdapter extracts prose-wrapped JSON identically to submission_parser
    required = ("schema_version", "decision", "rationale", "manifest")
    parsed_adapter = PiSourceMetaAdapter._final_json_from_events(pi_stdout, required_keys=required)
    parsed_shared = extract_submission_from_events(
        parse_jsonl_events(pi_stdout), required_keys=required
    )
    assert parsed_adapter == parsed_shared == payload
    assert extract_final_submission_json(prose_wrapped, required_keys=required) == payload

    # run_harbor_pi_source_meta_agent retries HTTP 429 via run_with_infra_retries
    harness_dir = tmp_path / "pi_harness"
    src_harness = REPO_ROOT / "harnesses" / "pi_agent"
    if src_harness.is_dir():
        shutil.copytree(src_harness, harness_dir)
    else:
        _write(harness_dir / "manifest.json", json.dumps({"kind": "cli-agent", "agent": "pi"}))
        _write(harness_dir / "workspace" / "AGENTS.md", "# Rules\n")

    workbench_dir = REPO_ROOT / "rsibench" / "runtime" / "meta-workbench"
    npm_cache = tmp_path / "npm_cache"
    cache_tgz = _write(npm_cache / "pi-cache.tgz", "cache")
    _write(npm_cache / "artifact-path.txt", str(cache_tgz))
    monkeypatch.setenv("RSIBENCH_TOOLCHAIN_PI_NPM_CACHE_ROOT", str(npm_cache))

    fake_node = _write(tmp_path / "node_root" / "bin" / "node", "node")
    trials_dir = tmp_path / "trials"
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    ev_dir = tmp_path / "ev"
    ev_dir.mkdir()

    cfg = RunConfig(
        model="gpt-5",
        harness_name="pi",
        infra_retries=1,
        harbor_environment_type="e2b",
        harbor_trials_dir=str(trials_dir),
        meta_workbench_dir=str(workbench_dir),
        base_url="https://api.example.test/v1",
        model_id="gpt-5",
        model_protocol="openai",
    )
    cfg.pi_source_node_executable = str(fake_node)
    monkeypatch.setenv("RSIBENCH_API_KEY", "test-key-for-mock")
    monkeypatch.setattr(
        hma._hb,
        "require_harbor",
        lambda min_version=hma._hb.DEFAULT_HARBOR_MIN_VERSION: SimpleNamespace(
            TrialConfig=lambda **kw: SimpleNamespace(trial_name=f"trial-{len(calls)}", **kw),
            TaskConfig=lambda **kw: SimpleNamespace(**kw),
            AgentConfig=lambda **kw: SimpleNamespace(**kw),
            EnvironmentConfig=lambda **kw: SimpleNamespace(**kw),
            VerifierConfig=lambda **kw: SimpleNamespace(**kw),
        ),
    )
    monkeypatch.setattr(hma._hb, "environment_config_fields", lambda hb_mod, c: {"type": "e2b"})
    monkeypatch.setattr(
        hma,
        "_meta_adapter",
        lambda hd, c, kw: ("pkg:Agent", {"OPENAI_API_KEY": "k"}, kw, [], "gpt-5"),
    )
    monkeypatch.setattr(hma, "_mount_pi_toolchain_for_meta", lambda c, env, mounts: None)
    monkeypatch.setattr(hma, "_reserve_launch_resources", lambda c: SimpleNamespace(release=lambda: None))
    monkeypatch.setattr("rsibench.infra_retry.retry_delay_seconds", lambda *a, **k: 0.0)

    calls: list[int] = []

    def fake_run_trial(hb_mod, config, timeout):
        idx = len(calls)
        calls.append(idx)
        tname = f"trial-{idx}"
        tdir = trials_dir / tname
        if idx == 0:
            tdir.mkdir(parents=True, exist_ok=True)
            return SimpleNamespace(
                trial_name=tname,
                exception_info=SimpleNamespace(
                    exception_type="APIRateLimitError",
                    exception_message="HTTP 429 Too Many Requests",
                ),
                agent_result=SimpleNamespace(n_input_tokens=10, n_output_tokens=0, cost_usd=0.001),
            )
        _write(tdir / "agent" / "pi.txt", pi_stdout + "\n")
        _write(tdir / "agent" / "pi-source.diff", "diff --git a/a b/a\n")
        return SimpleNamespace(
            trial_name=tname,
            exception_info=None,
            agent_result=SimpleNamespace(n_input_tokens=100, n_output_tokens=50, cost_usd=0.02),
        )

    monkeypatch.setattr(hma, "_run_trial_with_controller_timeout", fake_run_trial)
    res = hma.run_harbor_pi_source_meta_agent(
        harness_dir,
        cand_dir,
        ev_dir,
        "edit prompt",
        cfg,
        accepted_package_root=pkg_dir,
        source_commit="deadbeef",
        generation=0,
    )
    assert len(calls) == 2
    assert res.error is None
    assert res.submission_json == payload
    assert res.tokens == 160
    assert any(ev.get("kind") == "meta_infra_retry" for ev in res.provider_events)


# ---------------------------------------------------------------------------
# 5. Container cleanup & error isolation on trial exception
# ---------------------------------------------------------------------------


def test_container_cleanup_and_trial_exception_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # (a) E2BBackend kills partially created sandbox if extra_hosts/setup fails, and cleanup_container is idempotent
    killed: list[str] = []

    class _FakeSandbox:
        sandbox_id = "sbx-1"
        files = SimpleNamespace(
            write=lambda p, data: (_ for _ in ()).throw(RuntimeError("upload failed"))
        )
        commands = SimpleNamespace(run=lambda *a, **kw: SimpleNamespace(exit_code=0))

        def kill(self):
            killed.append("killed")

    fake_e2b_mod = types.ModuleType("e2b")
    fake_e2b_mod.Sandbox = SimpleNamespace(create=lambda **kw: _FakeSandbox())
    monkeypatch.setitem(sys.modules, "e2b", fake_e2b_mod)
    monkeypatch.setenv("E2B_API_KEY", "e2b-test-key")
    monkeypatch.setattr(
        seb,
        "_sforge_backend_types",
        lambda: (object, object),
    )

    backend = seb.E2BBackend()
    monkeypatch.setattr(backend, "_ensure_template", lambda img: "tpl-1")

    bundle_path = _write(tmp_path / "bundle.tgz", "tgz-bytes")
    monkeypatch.setattr(backend, "_image_tmp_bundle", lambda img: bundle_path)
    with pytest.raises(seb.SForgeE2BOperationError, match="upload"):
        backend.create_container("img", "ctr-fail")
    assert killed == ["killed"]
    assert not backend.container_exists("ctr-fail")

    monkeypatch.setattr(backend, "_image_tmp_bundle", lambda img: None)
    handle = backend.create_container("img", "ctr-ok")
    assert backend.container_exists("ctr-ok")

    # Even if sandbox.kill() raises during cleanup, handle is removed cleanly
    handle.sandbox.kill = lambda: (_ for _ in ()).throw(RuntimeError("already dead"))
    backend.cleanup_container(handle)
    assert not backend.container_exists("ctr-ok")

    # (b) harbor_task_agent isolates HarborControllerTimeoutError into _infra_error ProviderResult
    pi_harness = tmp_path / "pi_h"
    src_h = REPO_ROOT / "harnesses" / "pi_agent"
    if src_h.is_dir():
        shutil.copytree(src_h, pi_harness)
    else:
        _write(pi_harness / "manifest.json", json.dumps({"kind": "cli-agent", "agent": "pi"}))
        _write(pi_harness / "workspace" / "AGENTS.md", "# Rules\n")

    harbor_dir = tmp_path / "harbor_task"
    _write(harbor_dir / "task.toml", 'version = "1.0"\n[verifier]\ntimeout_sec = 60\n')
    task = SimpleNamespace(
        task_id="t-iso",
        id="t-iso",
        metadata={"harbor_dir": str(harbor_dir), "reward_key": "reward"},
    )
    cfg = RunConfig(
        model="gpt-5",
        harness_name="pi",
        harbor_environment_type="e2b",
        harbor_trials_dir=str(tmp_path / "h_trials"),
        base_url="https://api.example.test/v1",
        model_id="gpt-5",
        model_protocol="openai",
    )
    monkeypatch.setenv("RSIBENCH_API_KEY", "test-key")
    monkeypatch.setattr(
        hta._hb,
        "require_harbor",
        lambda min_version=hta._hb.DEFAULT_HARBOR_MIN_VERSION: SimpleNamespace(
            TrialConfig=lambda **kw: SimpleNamespace(trial_name="t-iso-1", **kw),
            TaskConfig=lambda **kw: SimpleNamespace(**kw),
            AgentConfig=lambda **kw: SimpleNamespace(**kw),
            EnvironmentConfig=lambda **kw: SimpleNamespace(**kw),
            VerifierConfig=lambda **kw: SimpleNamespace(**kw),
        ),
    )
    monkeypatch.setattr(hta._hb, "environment_config_fields", lambda hb_mod, c: {"type": "e2b"})
    monkeypatch.setattr(hta, "_pi_source_runtime_bundle", lambda c: tmp_path / "missing-bundle")

    def raise_timeout(hb_mod, config):
        raise hta._hb.HarborControllerTimeoutError("harbor controller exceeded 60s")

    monkeypatch.setattr(hta._hb, "run_trial_sync", raise_timeout)
    isolated = hta.run_harbor_task_agent(pi_harness, task, cfg)
    assert isolated.error is not None
    assert "HarborControllerTimeoutError" in isolated.error
    assert classify_failure(isolated.error) is FailureDisposition.INFRA_RETRYABLE

    # (c) sforge_task_agent._exception_result classifies infra vs agent exceptions cleanly
    agent_exc = sta._exception_result(task, RuntimeError("context length exceeded"))
    assert agent_exc.error is None
    assert agent_exc.agent_error is not None
    assert "context length exceeded" in agent_exc.agent_error

    infra_exc = sta._exception_result(task, RuntimeError("E2B sandbox execution failed"))
    assert infra_exc.error is not None
    assert "sforge run_agent failed" in infra_exc.error


# ---------------------------------------------------------------------------
# 6. Live Docker verifier smoke test (cleanly skipped when daemon unavailable)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _docker_available(), reason="Docker daemon is not available")
def test_live_docker_verifier_positive_and_negative_smoke(tmp_path: Path) -> None:
    test_sh = REPO_ROOT / "rsibench" / "runtime" / "harbor" / "harness-improving" / "tests" / "test.sh"
    assert test_sh.is_file()

    image = "alpine:3.20"
    for candidate in ("alpine:3.20", "alpine:3.23", "python:3.12-slim", "python:3.11-slim"):
        if subprocess.run(["docker", "image", "inspect", candidate], capture_output=True).returncode == 0:
            image = candidate
            break

    try:
        cid = subprocess.run(
            ["docker", "run", "-d", "--rm", image, "sleep", "120"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except subprocess.CalledProcessError as exc:
        pytest.skip(f"Docker base image {image} unavailable offline: {exc.stderr or exc}")

    try:
        has_tools = subprocess.run(
            ["docker", "exec", cid, "sh", "-lc", "command -v bash >/dev/null 2>&1 && command -v git >/dev/null 2>&1"],
            capture_output=True,
            text=True,
        )
        if has_tools.returncode != 0:
            try:
                subprocess.run(
                    [
                        "docker",
                        "exec",
                        cid,
                        "sh",
                        "-lc",
                        "if command -v apk >/dev/null 2>&1; then apk add --no-cache bash git >/dev/null; elif command -v apt-get >/dev/null 2>&1; then apt-get update -qq && apt-get install -y -qq --no-install-recommends bash git >/dev/null; else exit 1; fi",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError:
                pytest.skip("Docker container lacks bash/git and package mirror is unreachable offline")

        subprocess.run(
            ["docker", "exec", cid, "sh", "-lc", "mkdir -p /tests /app/task-agent-harness/workspace"],
            check=True,
            capture_output=True,
            text=True,
        )
        lf_test_sh = tmp_path / "test.sh"
        lf_test_sh.write_bytes(test_sh.read_bytes().replace(b"\r\n", b"\n"))
        subprocess.run(
            ["docker", "cp", str(lf_test_sh), f"{cid}:/tests/test.sh"],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["docker", "exec", cid, "chmod", "+x", "/tests/test.sh"],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                "docker",
                "exec",
                cid,
                "sh",
                "-lc",
                "cd /app/task-agent-harness && git init -q && git config user.email t@t && git config user.name t && echo base > workspace/AGENTS.md && git add -A && git commit -qm base",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        # Negative: pristine unchanged workspace -> reward=0
        subprocess.run(["docker", "exec", cid, "bash", "/tests/test.sh"], check=True)
        neg_reward = subprocess.run(
            ["docker", "exec", cid, "cat", "/logs/verifier/reward.txt"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert neg_reward == "0"

        # Positive: edited workspace -> reward=1
        subprocess.run(
            ["docker", "exec", cid, "sh", "-lc", "echo improved >> /app/task-agent-harness/workspace/AGENTS.md"],
            check=True,
        )
        subprocess.run(["docker", "exec", cid, "bash", "/tests/test.sh"], check=True)
        pos_reward = subprocess.run(
            ["docker", "exec", cid, "cat", "/logs/verifier/reward.txt"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert pos_reward == "1"
    finally:
        subprocess.run(["docker", "stop", "-t", "2", cid], capture_output=True)
