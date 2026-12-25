"""Tests for rsibench.pi_source (Module Protocol v2, evolution, runtime, resources, evidence)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from rsibench.config import RunConfig
from rsibench.failure_policy import FailureDisposition, classify_failure
from rsibench.pi_source import (
    ACCEPTED_REF,
    GENERATION_REF_PREFIX,
    MODULE_PROTOCOL_VERSION,
    PI_EVOLVABLE_MODULES,
    PI_SOURCE_MODULES,
    PI_SOURCE_MODULE_GUIDANCE,
    SHARED_RESOURCE_MODULES,
    ChangeManifest,
    CommandSpec,
    PiResourceInfrastructureError,
    PiResourceReport,
    PiSourceEvolution,
    PiSourceEvolutionError,
    PiSourceRuntimeError,
    SourceModuleRegistry,
    archive_candidate_source,
    archive_protocol_records,
    bind_pi_source_runtime,
    config_for_pi_source_runtime,
    find_official_pi_session,
    is_nonrecoverable_pi_provider_error,
    parse_pi_mechanism_evidence,
    parse_pi_provider_retry_events,
    parse_pi_terminal_error,
    parse_pi_transcript_terminal_error,
    pi_provider_error_summary,
    pi_shared_baseline_overlays,
    preflight_pi_resources,
    preserve_pi_activation_report,
    read_pi_source_runtime,
    rematerialize_pi_append_system,
    resolve_resource_preflight_script,
    validate_official_pi_session,
    write_pi_source_audit,
    write_reflection_files,
    write_round_archive_index,
)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_manifest(
    change_id: str,
    *,
    layer: str = "agent_core_source",
    primary_module: str = "PI_SRC_CODING_SESSION",
    compound_modules: list[str] | tuple[str, ...] = (),
    files: list[str] | tuple[str, ...] = (
        "packages/coding-agent/src/core/agent-session.ts",
    ),
    requires_rebuild: bool = True,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "change_id": change_id,
        "layer": layer,
        "primary_module": primary_module,
        "compound_modules": list(compound_modules),
        "files": list(files),
        "requires_rebuild": requires_rebuild,
        "failure_evidence": ["task-1 repeat 0 failed"],
        "root_cause": "session step limit",
        "mechanism": "adjust agent session behavior",
        "why_this_component": "core session controller",
        "predicted_fixes": ["task-1"],
        "regression_risks": ["none"],
        "targeted_checks": ["agent-session"],
        "analysis_tags": ["test"],
    }


def _create_simulated_pi_repo(root: Path) -> Path:
    """Create a realistic Pi v0.82.1 source tree covering all 18 modules + frozen files."""
    files = {
        "package.json": json.dumps({"name": "pi-monorepo", "version": "0.82.1"}) + "\n",
        "package-lock.json": json.dumps({"name": "pi-monorepo", "lockfileVersion": 3}) + "\n",
        "packages/agent/src/agent-loop.ts": "export function runLoop() { return 1; }\n",
        "packages/agent/src/harness/agent-harness.ts": "export const harness = true;\n",
        "packages/coding-agent/package.json": json.dumps(
            {"name": "@earendil-works/pi-coding-agent", "version": "0.82.1"}
        ) + "\n",
        "packages/coding-agent/src/core/agent-session.ts": (
            "export const SESSION_MODE = 'baseline';\n"
        ),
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
        ".pi/APPEND_SYSTEM.md": "# Baseline Prompt\nFollow verification discipline.\n",
        "AGENTS.md": "# Rules\nAlways test changes.\n",
        ".pi/skills/demo/SKILL.md": "---\nname: demo\ndescription: demo skill\n---\nBody\n",
        ".pi/extensions/hooks/hook.ts": "export default function () {}\n",
        ".pi/extensions/mcp/server.ts": "export default function () {}\n",
        ".pi/prompts/workflow.md": "# Workflow\nStep 1\n",
        "scripts/fake_build.py": (
            "import json, pathlib, sys\n"
            "root = pathlib.Path.cwd()\n"
            "src = (root / 'packages/coding-agent/src/core/agent-session.ts').read_text(encoding='utf-8')\n"
            "if 'SYNTAX_BROKEN' in src:\n"
            "    sys.stderr.write('simulated tsc error: SYNTAX_BROKEN\\n')\n"
            "    sys.exit(2)\n"
            "dist = root / 'packages/coding-agent/dist'\n"
            "dist.mkdir(parents=True, exist_ok=True)\n"
            "(dist / 'cli.js').write_text(\n"
            "    'if (process.argv.includes(\"--version\")) { console.log(\"0.82.1\"); }\\n'\n"
            "    'if (process.env.PI_SMOKE_FAIL === \"1\") { process.exit(3); }\\n',\n"
            "    encoding='utf-8',\n"
            ")\n"
        ),
        "scripts/fake_smoke.py": (
            "import os, pathlib, sys\n"
            "root = pathlib.Path.cwd()\n"
            "cli = root / 'packages/coding-agent/dist/cli.js'\n"
            "if not cli.is_file():\n"
            "    sys.stderr.write('missing dist/cli.js\\n')\n"
            "    sys.exit(1)\n"
            "src = (root / 'packages/coding-agent/src/core/agent-session.ts').read_text(encoding='utf-8')\n"
            "if 'SMOKE_FAIL' in src:\n"
            "    sys.stderr.write('simulated cli smoke failure\\n')\n"
            "    sys.exit(4)\n"
            "sys.stdout.write('0.82.1\\n')\n"
        ),
    }
    for rel, content in files.items():
        _write(root / rel, content)
    return root


def _fake_commands() -> tuple[tuple[CommandSpec, ...], tuple[CommandSpec, ...]]:
    build = (CommandSpec("fake-build", (sys.executable, "scripts/fake_build.py"), 60),)
    smoke_argv: tuple[str, ...]
    if shutil.which("node"):
        smoke_argv = ("node", "packages/coding-agent/dist/cli.js", "--version")
    else:  # pragma: no cover
        smoke_argv = (sys.executable, "scripts/fake_smoke.py")
    smoke = (
        CommandSpec("fake-cli-smoke", smoke_argv, 60),
        CommandSpec("fake-behavior-smoke", (sys.executable, "scripts/fake_smoke.py"), 60),
    )
    return build, smoke


# ---------------------------------------------------------------------------
# 1. Module Protocol v2 invariants
# ---------------------------------------------------------------------------


def test_module_protocol_v2_invariants(tmp_path: Path) -> None:
    assert MODULE_PROTOCOL_VERSION == 2
    assert len(PI_SOURCE_MODULES) == 12
    assert len(SHARED_RESOURCE_MODULES) == 6
    assert len(PI_EVOLVABLE_MODULES) == 18

    source_ids = [m.module_id for m in PI_SOURCE_MODULES]
    shared_ids = [m.module_id for m in SHARED_RESOURCE_MODULES]
    assert all(mid.startswith("PI_SRC_") for mid in source_ids)
    assert all(mid.startswith("SHARED_") for mid in shared_ids)

    # PI_SRC_SESSION_STORAGE must be retired
    assert "PI_SRC_SESSION_STORAGE" not in source_ids
    assert "PI_SRC_SESSION_STORAGE" not in PI_SOURCE_MODULE_GUIDANCE

    # PI_SRC_RESOURCE_LOADER split out from PI_SRC_SKILL_LOADER
    assert "PI_SRC_RESOURCE_LOADER" in source_ids
    assert "PI_SRC_SKILL_LOADER" in source_ids

    registry = SourceModuleRegistry.pi_default()
    catalog = registry.catalog()
    assert catalog["module_protocol_version"] == 2
    assert len(catalog["modules"]) == 18

    resource_owner = registry.owner_for_path(
        "packages/coding-agent/src/core/resource-loader.ts"
    )
    skill_owner = registry.owner_for_path("packages/coding-agent/src/core/skills.ts")
    assert resource_owner is not None
    assert skill_owner is not None
    assert resource_owner.module_id == "PI_SRC_RESOURCE_LOADER"
    assert skill_owner.module_id == "PI_SRC_SKILL_LOADER"

    # sdk.ts, package.json, package-lock.json, and retired session-manager.ts are frozen/fixed
    assert registry.is_frozen("packages/coding-agent/src/core/sdk.ts")
    assert registry.owner_for_path("packages/coding-agent/src/core/sdk.ts") is None
    assert registry.is_fixed_or_generated("package.json")
    assert registry.is_fixed_or_generated("package-lock.json")
    assert registry.is_fixed_or_generated("packages/coding-agent/package.json")
    assert registry.owner_for_path("packages/coding-agent/src/core/session-manager.ts") is None

    # Non-overlapping path ownership across the full simulated source tree
    repo_root = _create_simulated_pi_repo(tmp_path / "pi-src")
    audit = registry.audit_pi_source_tree(repo_root)
    assert audit.ok, f"ambiguous={audit.ambiguous_files}, missing={audit.missing_module_surfaces}"
    assert audit.ambiguous_files == {}
    assert audit.missing_module_surfaces == ()
    assert "packages/coding-agent/src/core/sdk.ts" in audit.frozen_source_files
    assert "packages/coding-agent/src/core/session-manager.ts" in audit.frozen_source_files

    audit_path = write_pi_source_audit(repo_root, tmp_path / "audit.json")
    assert json.loads(audit_path.read_text(encoding="utf-8"))["ok"] is True

    # Edit surface restriction rejects edits to excluded modules
    restricted = SourceModuleRegistry.pi_for_edit_surface(["PI_SRC_RESOURCE_LOADER"])
    manifest = ChangeManifest.from_mapping(
        _make_manifest(
            "chg-skill",
            primary_module="PI_SRC_SKILL_LOADER",
            files=["packages/coding-agent/src/core/skills.ts"],
        )
    )
    validation = restricted.validate_manifest(
        manifest, ["packages/coding-agent/src/core/skills.ts"]
    )
    assert not validation.ok
    assert any("PI_SRC_SKILL_LOADER" in diag for diag in validation.diagnostics)


# ---------------------------------------------------------------------------
# 2. PiSourceEvolution lifecycle (Git worktree, rejections, build/smoke, promotion)
# ---------------------------------------------------------------------------


def test_pi_source_evolution_lifecycle_and_gates(tmp_path: Path) -> None:
    pi_repo = _create_simulated_pi_repo(tmp_path / "upstream-pi")
    build_cmds, smoke_cmds = _fake_commands()
    evo = PiSourceEvolution(
        tmp_path / "store",
        build_commands=build_cmds,
        smoke_commands=smoke_cmds,
        artifact_paths=("packages/coding-agent/dist/cli.js",),
        module_registry=SourceModuleRegistry.pi_default(),
    )

    gen0_commit = evo.initialize(
        pi_repo,
        baseline_overlays=pi_shared_baseline_overlays(tmp_path / "missing-harness"),
    )
    assert evo.generation() == 0
    assert evo.accepted_commit() == gen0_commit
    assert evo.accepted_source_root().is_dir()

    # Check clean generation 0 build
    gen0_pkg = evo.accepted_runtime_package_root()
    assert (gen0_pkg / "dist/cli.js").is_file()

    # Candidate 1: rejected (frozen file edit: sdk.ts and package.json)
    cand_frozen = evo.create_candidate("cand-frozen")
    _write(
        cand_frozen / "packages/coding-agent/src/core/sdk.ts",
        "export const SDK_ROOT = false;\n",
    )
    _write(cand_frozen / "package.json", '{"name": "tampered"}\n')
    evo.record_candidate_manifest(
        "cand-frozen",
        _make_manifest(
            "chg-frozen",
            files=["packages/coding-agent/src/core/sdk.ts", "package.json"],
        ),
    )
    frozen_outcome = evo.repair_until_valid("cand-frozen", lambda ctx: "submit", max_attempts=1)
    assert not frozen_outcome.ready_for_performance_gate
    assert frozen_outcome.validation is not None
    assert frozen_outcome.validation.failed_phase == "manifest"
    assert frozen_outcome.validation.feedback_path is not None
    rejected_commit = evo.reject("cand-frozen", reason="frozen_file_edit")
    assert rejected_commit == frozen_outcome.source_commit
    assert evo.accepted_commit() == gen0_commit

    # Candidate 2: comment-only diff rejection after prior rejected commit
    cand_comment = evo.create_candidate("cand-comment")
    _write(
        cand_comment / "packages/coding-agent/src/core/agent-session.ts",
        "export const SESSION_MODE = 'baseline';\n// just a comment\n/* block */\n",
    )
    assert not evo.has_executable_source_change(
        gen0_commit, evo.submit_candidate("cand-comment", attempt=1)[0]
    )

    # Candidate 3: valid candidate passes clean build + CLI smoke and promotes atomically
    cand_ok = evo.create_candidate("cand-ok")
    assert (
        "export const SESSION_MODE = 'baseline';"
        in (evo.accepted_source_root() / "packages/coding-agent/src/core/agent-session.ts").read_text(
            encoding="utf-8"
        )
    )
    _write(
        cand_ok / "packages/coding-agent/src/core/agent-session.ts",
        "export const SESSION_MODE = 'improved';\n",
    )
    evo.record_candidate_manifest("cand-ok", _make_manifest("chg-session-v1"))

    # Also exercise comment-only resubmission rejection followed by real edit
    attempts_seen: list[int] = []

    def _editor(ctx):
        attempts_seen.append(ctx.attempt)
        if ctx.attempt == 1:
            # No executable change relative to cand_ok's current state if comparing against
            # a commit that already has baseline; simulate comment-only vs gen0 first:
            _write(
                ctx.worktree / "packages/coding-agent/src/core/agent-session.ts",
                "export const SESSION_MODE = 'baseline';\n// comment-only\n",
            )
            return "submit"
        _write(
            ctx.worktree / "packages/coding-agent/src/core/agent-session.ts",
            "export const SESSION_MODE = 'improved';\n",
        )
        return "submit"

    outcome = evo.repair_until_valid(
        "cand-ok",
        _editor,
        max_attempts=2,
        required_executable_change_from=gen0_commit,
    )
    assert attempts_seen == [1, 2]
    assert outcome.ready_for_performance_gate
    assert outcome.validation is not None
    assert outcome.validation.passed
    assert outcome.validation.artifact_sha256
    pkg_root = evo.runtime_package_root(outcome.validation)
    assert (pkg_root / "dist/cli.js").is_file()

    # Cannot accept without passing performance gate
    with pytest.raises(PiSourceEvolutionError):
        evo.accept(
            outcome,
            performance_gate_passed=False,
            performance_gate_ref="gate-fail",
        )

    gen1 = evo.accept(
        outcome,
        performance_gate_passed=True,
        performance_gate_ref="records/gate-1.json",
    )
    assert gen1 == 1
    assert evo.generation() == 1
    assert evo.accepted_commit() == outcome.source_commit
    ref_head = subprocess.check_output(
        ["git", "--git-dir", str(evo.git_dir), "rev-parse", ACCEPTED_REF],
        text=True,
        encoding="utf-8",
    ).strip()
    assert ref_head == outcome.source_commit
    gen1_ref = subprocess.check_output(
        [
            "git",
            "--git-dir",
            str(evo.git_dir),
            "rev-parse",
            f"{GENERATION_REF_PREFIX}001",
        ],
        text=True,
        encoding="utf-8",
    ).strip()
    assert gen1_ref == outcome.source_commit

    # Runtime binding & config pinning
    harness_dir = tmp_path / "harness"
    harness_dir.mkdir()
    bind_pi_source_runtime(
        harness_dir,
        generation=gen1,
        source_commit=outcome.source_commit,
        package_root=evo.accepted_runtime_package_root(),
        node_executable=sys.executable,
    )
    binding = read_pi_source_runtime(harness_dir)
    assert binding is not None
    assert binding.generation == 1
    assert binding.source_commit == outcome.source_commit
    pinned_cfg, pinned_binding = config_for_pi_source_runtime(
        harness_dir, RunConfig(pi_package_root="", pi_source_runtime_override=False)
    )
    assert pinned_binding is not None
    assert pinned_cfg.pi_source_generation == 1
    assert pinned_cfg.pi_source_commit == outcome.source_commit

    # Ablation variants check keep-one byte ownership
    variants = evo.run_ablation_variants(module_ids=["PI_SRC_CODING_SESSION", "PI_SRC_TOOL_RUNTIME"])
    by_mod = {v.module: v for v in variants}
    assert by_mod["PI_SRC_CODING_SESSION"].passed is True
    assert by_mod["PI_SRC_CODING_SESSION"].replayed_change_ids == ("chg-session-v1",)
    assert by_mod["PI_SRC_TOOL_RUNTIME"].action == "skip_unchanged_module"

    # Rollback atomically moves refs/rsibench/accepted back to gen-000
    rolled = evo.rollback(0, reason="test_rollback")
    assert rolled == gen0_commit
    assert evo.generation() == 0
    assert evo.accepted_commit() == gen0_commit


def test_pi_source_evolution_smoke_failure_preserves_diagnostics(tmp_path: Path) -> None:
    pi_repo = _create_simulated_pi_repo(tmp_path / "upstream-pi")
    build_cmds, smoke_cmds = _fake_commands()
    evo = PiSourceEvolution(
        tmp_path / "store",
        build_commands=build_cmds,
        smoke_commands=smoke_cmds,
        module_registry=SourceModuleRegistry.pi_default(),
    )
    evo.initialize(pi_repo)
    cand = evo.create_candidate("cand-smoke-fail")
    _write(
        cand / "packages/coding-agent/src/core/agent-session.ts",
        "export const SESSION_MODE = 'SMOKE_FAIL';\n",
    )
    evo.record_candidate_manifest("cand-smoke-fail", _make_manifest("chg-smoke-fail"))
    outcome = evo.repair_until_valid("cand-smoke-fail", lambda ctx: "submit", max_attempts=1)
    assert not outcome.ready_for_performance_gate
    assert outcome.reason == "external_validation_failed"
    assert outcome.validation is not None
    assert outcome.validation.failed_phase == "smoke"
    assert outcome.validation.feedback_path is not None
    assert "simulated cli smoke failure" in outcome.validation.feedback_path.read_text(
        encoding="utf-8"
    )


def test_pi_source_runtime_missing_cli_fails_closed(tmp_path: Path) -> None:
    harness = tmp_path / "harness"
    harness.mkdir()
    with pytest.raises(PiSourceRuntimeError):
        bind_pi_source_runtime(
            harness,
            generation=0,
            source_commit="abc123",
            package_root=tmp_path / "nonexistent-pkg",
            node_executable=sys.executable,
        )


# ---------------------------------------------------------------------------
# 3. APPEND_SYSTEM.md re-materialization & activation report preservation
# ---------------------------------------------------------------------------


def test_append_system_rematerialization_and_activation_preservation_on_nonzero_exit(
    tmp_path: Path,
) -> None:
    # Re-materialize rendered APPEND_SYSTEM.md from accepted source into stale task workspace
    source_tree = tmp_path / "accepted-source"
    rendered_bytes = "# Rendered Prompt\nMust run adversarial check.\n"
    _write(source_tree / ".pi/APPEND_SYSTEM.md", rendered_bytes)

    task_workspace = tmp_path / "task-workspace"
    _write(task_workspace / ".pi/APPEND_SYSTEM.md", "# Stale static prompt\n")

    written = rematerialize_pi_append_system(source_tree, task_workspace)
    assert written == (task_workspace / ".pi/APPEND_SYSTEM.md").resolve()
    assert written.read_text(encoding="utf-8") == rendered_bytes

    # Simulate pre-run activation report followed by non-zero agent exit that mutated .pi/
    pre_report = PiResourceReport(
        ok=True,
        version="0.82.1",
        extensions=(".pi/extensions/hooks/hook.ts",),
        tools=("bash", "custom_check"),
        skills=("demo",),
        diagnostics=(),
        harness_sha256="sha-prerendered-111",
        module_sha256={"SHARED_PROMPT": "prompt-sha-111"},
    )
    trial_dir = tmp_path / "trial"
    activation_path = trial_dir / "agent" / "pi-resource-preflight.json"
    postrun_path = trial_dir / "agent" / "pi-resource-postrun.json"

    preserve_pi_activation_report(pre_report, activation_path)

    # Agent runs, mutates harness, and exits non-zero with a terminal error session
    _write(task_workspace / ".pi/APPEND_SYSTEM.md", "# Rewritten by formatter\n")
    _write(
        trial_dir / "agent" / "pi" / "sessions" / "s1.jsonl",
        json.dumps(
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "stopReason": "error",
                    "errorMessage": "HTTP 500 internal error",
                },
            }
        )
        + "\n",
    )
    _write(
        trial_dir / "agent" / "pi.txt",
        json.dumps({"type": "tool_execution_start", "toolCallId": "c1", "toolName": "custom_check"})
        + "\n"
        + json.dumps(
            {
                "type": "tool_execution_end",
                "toolCallId": "c1",
                "toolName": "custom_check",
                "isError": False,
            }
        )
        + "\n",
    )

    drifted_report = PiResourceReport(
        ok=True,
        version="0.82.1",
        extensions=(".pi/extensions/hooks/hook.ts",),
        tools=("bash", "custom_check"),
        skills=("demo",),
        diagnostics=(),
        harness_sha256="sha-mutated-999",
        module_sha256={"SHARED_PROMPT": "prompt-sha-999"},
    )
    preserve_pi_activation_report(
        drifted_report,
        activation_path,
        post_run_report=drifted_report,
        post_run_path=postrun_path,
    )

    # Pre-run activation fingerprint is preserved, post-run drift recorded separately
    preserved = json.loads(activation_path.read_text(encoding="utf-8"))
    postrun = json.loads(postrun_path.read_text(encoding="utf-8"))
    assert preserved["harness_sha256"] == "sha-prerendered-111"
    assert postrun["harness_sha256"] == "sha-mutated-999"

    # Evidence extraction still picks up pre-run activation tools & terminal error
    evidence = parse_pi_mechanism_evidence(trial_dir)
    assert evidence["extensions_loaded"] == [".pi/extensions/hooks/hook.ts"]
    assert evidence["custom_tools_registered"] == ["custom_check"]
    assert evidence["successful_custom_tools"] == ["custom_check"]
    assert parse_pi_terminal_error(trial_dir) == (
        "official Pi session ended with error: HTTP 500 internal error"
    )


# ---------------------------------------------------------------------------
# 4. Evidence extraction & Resources redaction / toolchain.lock integration
# ---------------------------------------------------------------------------


def test_evidence_error_retry_and_mechanism_extraction(tmp_path: Path) -> None:
    # Provider error summaries normalize cleanly and match failure_policy
    content_filter = pi_provider_error_summary(
        {"stopReason": "error", "errorMessage": "finish_reason: content_filter"}
    )
    assert content_filter == "Pi provider response error: provider finish_reason: content_filter"
    assert classify_failure(content_filter) is FailureDisposition.AGENT

    policy_refusal = pi_provider_error_summary(
        {
            "stopReason": "error",
            "errorMessage": "400: request blocked by content policy: gateway | SECRET=abc",
        }
    )
    assert policy_refusal == "Pi provider response error: provider request content policy refusal"
    assert "SECRET=abc" not in policy_refusal
    assert classify_failure(policy_refusal) is FailureDisposition.AGENT

    val_err = pi_provider_error_summary(
        {
            "stopReason": "error",
            "errorMessage": "400 ValidationException: There was an issue with the format or content of your request.",
        }
    )
    assert classify_failure(val_err) is FailureDisposition.INFRA_RETRYABLE

    quota_err = pi_provider_error_summary(
        {"stopReason": "error", "errorMessage": "HTTP 403 daily_limit_exceeded"}
    )
    assert classify_failure(quota_err) is FailureDisposition.INFRA_FATAL
    assert is_nonrecoverable_pi_provider_error("account quota reached")

    # Earlier error followed by final clean assistant answer -> no terminal error
    transcript = "\n".join(
        [
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "stopReason": "error",
                        "errorMessage": "HTTP 503",
                    },
                }
            ),
            json.dumps(
                {
                    "type": "message_end",
                    "message": {"role": "assistant", "stopReason": "stop", "content": []},
                }
            ),
        ]
    )
    assert parse_pi_transcript_terminal_error(transcript) is None

    # Retry events + memory roundtrip + compaction verification across two sessions
    trial = tmp_path / "trial-rich"
    _write(
        trial / "agent/pi-resource-preflight.json",
        json.dumps(
            {
                "ok": True,
                "version": "0.82.1",
                "extensions": [".pi/extensions/mcp/m.ts"],
                "tools": ["mcp__search"],
                "skills": ["debug"],
                "diagnostics": [],
            }
        ),
    )
    _write(
        trial / "agent/pi.txt",
        "\n".join(
            [
                json.dumps({"type": "auto_retry_start", "errorMessage": "HTTP 502"}),
                json.dumps(
                    {
                        "type": "custom",
                        "customType": "rsibench:mechanism",
                        "data": {"kind": "session_before_compact"},
                    }
                ),
                json.dumps({"type": "compaction_start"}),
                json.dumps(
                    {
                        "type": "tool_execution_start",
                        "toolCallId": "m1",
                        "toolName": "mcp__search",
                    }
                ),
                json.dumps(
                    {
                        "type": "tool_execution_end",
                        "toolCallId": "m1",
                        "toolName": "mcp__search",
                        "isError": False,
                    }
                ),
            ]
        )
        + "\n",
    )
    _write(
        trial / "agent/pi/sessions/001.jsonl",
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "custom",
                        "customType": "rsibench:mechanism",
                        "data": {
                            "kind": "memory_write",
                            "key": "k1",
                            "value_sha256": "deadbeef",
                            "persisted": True,
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "message",
                        "message": {"role": "assistant", "stopReason": "stop"},
                    }
                ),
            ]
        )
        + "\n",
    )
    _write(
        trial / "agent/pi/sessions/002.jsonl",
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "custom",
                        "customType": "rsibench:mechanism",
                        "data": {
                            "kind": "memory_retrieve",
                            "key": "k1",
                            "value_sha256": {"k1": "deadbeef"},
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "custom",
                        "customType": "rsibench:mechanism",
                        "data": {
                            "kind": "memory_inject",
                            "target": "system_prompt",
                            "value_sha256": {"k1": "deadbeef"},
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "message",
                        "message": {"role": "assistant", "stopReason": "stop"},
                    }
                ),
            ]
        )
        + "\n",
    )
    # Bump mtime order deterministically
    os.utime(trial / "agent/pi/sessions/001.jsonl", (1_000_000_000, 1_000_000_000))
    os.utime(trial / "agent/pi/sessions/002.jsonl", (2_000_000_000, 2_000_000_000))

    assert find_official_pi_session(trial) == trial / "agent/pi/sessions/002.jsonl"
    assert validate_official_pi_session(trial) is None
    retries = parse_pi_provider_retry_events(trial)
    assert len(retries) == 1 and retries[0]["count"] == 1
    ev = parse_pi_mechanism_evidence(trial)
    assert ev["mcp_calls"] == 1
    assert ev["compaction_policy_verified"] is True
    assert ev["memory_roundtrip_verified"] is True


def test_resources_redaction_and_toolchain_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "super-secret-api-key-99999"
    monkeypatch.setenv("RSIBENCH_TEST_API_KEY", secret)

    fake_repo = tmp_path / "repo"
    script = _write(
        fake_repo / "rsibench/runtime/pi/resource_preflight.mjs",
        "import fs from 'node:fs';\n"
        "const [pkgRoot, workspace, agentDir] = process.argv.slice(2);\n"
        f"console.error('stderr leaked {secret}');\n"
        "console.log(JSON.stringify({\n"
        "  ok: false,\n"
        "  version: '0.82.1',\n"
        "  extensions: [],\n"
        "  tools: [],\n"
        "  skills: [],\n"
        f"  diagnostics: ['failed loading with {secret}'],\n"
        "  harness_sha256: 'abc',\n"
        "  module_sha256: {},\n"
        "  module_files: {},\n"
        "  fixed_sha256: 'def',\n"
        "}));\n"
        "process.exit(2);\n",
    )
    assert resolve_resource_preflight_script(fake_repo) == script.resolve()
    default_script = resolve_resource_preflight_script()
    assert default_script.is_file()
    assert default_script.as_posix().endswith("rsibench/runtime/pi/resource_preflight.mjs")

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()
    artifact = tmp_path / "out/preflight.json"

    # Version mismatch against toolchain.lock.json raises PiResourceInfrastructureError
    with pytest.raises(PiResourceInfrastructureError, match="pinned version 0.82.1"):
        preflight_pi_resources(
            ws,
            RunConfig(pi_package_root=str(pkg), pi_agent_version="0.80.0"),
            script_path=script,
        )

    if not shutil.which("node"):  # pragma: no cover
        pytest.skip("node executable not available on PATH")

    report = preflight_pi_resources(
        ws,
        RunConfig(pi_package_root=str(pkg), pi_agent_version="0.82.1"),
        artifact_path=artifact,
        script_path=script,
    )
    assert report.ok is False
    assert all(secret not in d for d in report.diagnostics)
    assert any("[REDACTED]" in d for d in report.diagnostics)


def test_archive_helpers(tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    _write(wt / "src/a.ts", "export const A = 1;\n")
    _write(wt / ".git/HEAD", "ref: refs/heads/main\n")
    _write(wt / "dist/a.js", "compiled\n")
    patch = _write(tmp_path / "source.patch", "diff --git a/a b/a\n")

    archived = archive_candidate_source(wt, tmp_path / "arch", patch_source=patch)
    snap = Path(archived["snapshot_root"])
    assert (snap / "src/a.ts").is_file()
    assert not (snap / ".git").exists()
    assert not (snap / "dist").exists()
    assert Path(archived["source_patch"]).is_file()

    records = tmp_path / "records"
    _write(records / "change-manifest.json", '{"ok": true}\n')
    res = archive_protocol_records(records, tmp_path / "attempt", meta_attempt=1)
    assert "resolved_manifest" in res

    idx = write_round_archive_index(tmp_path / "round", round_no=1, baseline_paths={})
    assert idx.is_file()
    resp_path, md_path = write_reflection_files(
        tmp_path / "reflect",
        request={"round": 1},
        response={"decision": "reject", "rationale": "no gain"},
    )
    assert resp_path.is_file() and md_path.is_file()


def test_cross_slice_edit_surface_and_shared_projection(tmp_path: Path) -> None:
    from rsibench.edit_surface import resolve as resolve_edit_surface
    from rsibench.pi_source import materialize_pi_shared_harness

    surface = resolve_edit_surface("skills,resource-loader", "pi")
    registry = SourceModuleRegistry.pi_for_edit_surface(surface.module_ids)
    assert set(registry.by_id) == {"SHARED_SKILLS", "PI_SRC_RESOURCE_LOADER"}

    base_harness = Path(__file__).resolve().parents[1] / "harnesses" / "pi_agent"
    assert base_harness.is_dir()
    overlays = pi_shared_baseline_overlays(base_harness)
    assert overlays[".pi/APPEND_SYSTEM.md"] == (
        base_harness / "workspace/.pi/APPEND_SYSTEM.md"
    ).resolve()

    source_tree = _create_simulated_pi_repo(tmp_path / "src-tree")
    projected = tmp_path / "projected-harness"
    report = materialize_pi_shared_harness(base_harness, source_tree, projected)
    assert report.ok
    assert "SHARED_PROMPT" in report.module_sha256
    assert (projected / "workspace/.pi/APPEND_SYSTEM.md").read_text(
        encoding="utf-8"
    ) == "# Baseline Prompt\nFollow verification discipline.\n"

