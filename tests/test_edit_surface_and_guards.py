"""Tests for unified --edit-surface grammar, shared modules, and GuardPolicy."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsibench.agent_state import AgentState, harness_files
from rsibench.config import RunConfig
from rsibench.edit_surface import (
    EditSurfaceError,
    parse as parse_edit_surface,
    resolve as resolve_edit_surface,
    to_legacy_pi_source_edit_surface,
)
from rsibench.guards import GuardPolicy
from rsibench.harness_layout import HarnessLayout
from rsibench.shared_modules import (
    SHARED_FIXED_PATHS,
    SHARED_MODULE_IDS,
    inspect_shared_modules,
)
from rsibench.types import GuardReport, Proposal

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_proposal(
    files: dict[str, str] | None = None,
    *,
    deletes: list[str] | None = None,
    renames: dict[str, str] | None = None,
) -> Proposal:
    return Proposal(
        round=1,
        index=0,
        raw_text="",
        files=files or {},
        deletes=deletes or [],
        renames=renames or {},
        summary="test proposal",
    )


def test_edit_surface_specs_and_legacy_aliases() -> None:
    pi_full = resolve_edit_surface("full", "pi")
    assert pi_full.is_full
    assert len(pi_full.module_ids) == 18
    assert to_legacy_pi_source_edit_surface(pi_full) == "full-18"

    pi_full_legacy = resolve_edit_surface("full-18", "pi")
    assert pi_full_legacy.module_ids == pi_full.module_ids

    claude_full = resolve_edit_surface("full", "claude-code")
    codex_full = resolve_edit_surface("full", "codex")
    assert claude_full.module_ids == frozenset(SHARED_MODULE_IDS)
    assert codex_full.module_ids == frozenset(SHARED_MODULE_IDS)
    assert to_legacy_pi_source_edit_surface(claude_full) is None

    pi_source = resolve_edit_surface("source", "pi")
    assert len(pi_source.module_ids) == 12
    assert all(mid.startswith("PI_SRC_") for mid in pi_source.module_ids)
    assert to_legacy_pi_source_edit_surface(pi_source) == "source-12"
    assert resolve_edit_surface("source-12", "pi").module_ids == pi_source.module_ids

    prompt_only = resolve_edit_surface("prompt", "claude-code")
    assert prompt_only.module_ids == frozenset({"SHARED_PROMPT"})

    combo = resolve_edit_surface(" Skills , Skill-Loader ", "pi")
    assert combo.module_ids == frozenset({"SHARED_SKILLS", "PI_SRC_SKILL_LOADER"})
    assert to_legacy_pi_source_edit_surface(combo) is None
    assert resolve_edit_surface("skill-loader,skills", "pi").module_ids == combo.module_ids


@pytest.mark.parametrize(
    "bad_spec",
    [
        "   ",
        "prompt,",
        ",prompt",
        "full,prompt",
        "unknown-module",
        "prompt,prompt",
        "skills, SKILLS",
    ],
)
def test_edit_surface_rejects_invalid_and_duplicate_tokens(bad_spec: str) -> None:
    with pytest.raises(EditSurfaceError):
        parse_edit_surface(bad_spec)


@pytest.mark.parametrize("agent", ["claude-code", "codex"])
@pytest.mark.parametrize("token", ["source", "source-12", "agent-loop", "skills,skill-loader"])
def test_edit_surface_rejects_pi_source_tokens_for_other_agents(
    agent: str, token: str
) -> None:
    with pytest.raises(EditSurfaceError):
        resolve_edit_surface(token, agent)


def test_real_harnesses_pass_shared_module_inspection() -> None:
    for folder in ("pi_agent", "claude_code_agent", "codex_agent"):
        harness_dir = REPO_ROOT / "harnesses" / folder
        layout = HarnessLayout.from_dir(harness_dir)
        report = inspect_shared_modules(harness_dir)
        assert report.ok, f"{folder} failed: {report.diagnostics}"
        assert layout.agent == report.agent


def test_cli_guard_blocks_out_of_surface_edits() -> None:
    pi_files = harness_files(REPO_ROOT / "harnesses" / "pi_agent")
    claude_files = harness_files(REPO_ROOT / "harnesses" / "claude_code_agent")
    codex_files = harness_files(REPO_ROOT / "harnesses" / "codex_agent")

    # Prompt-only allows prompt file, blocks skills/hooks/rules.
    claude_guard = GuardPolicy(RunConfig(edit_surface="prompt"), cli_agent=True)
    ok_rep = claude_guard.check_proposal(
        _make_proposal({"workspace/CLAUDE.md": "# Improved prompt\n"}),
        claude_files,
    )
    assert ok_rep.passed, ok_rep.violations

    bad_rep = claude_guard.check_proposal(
        _make_proposal({"workspace/.claude/skills/verify-work/SKILL.md": "skill edit\n"}),
        claude_files,
    )
    assert not bad_rep.passed
    assert any("SHARED_SKILLS" in v for v in bad_rep.violations)

    # Codex rules-only rejects AGENTS.md (SHARED_PROMPT).
    codex_guard = GuardPolicy(RunConfig(edit_surface="rules"), cli_agent=True)
    bad_codex = codex_guard.check_proposal(
        _make_proposal({"workspace/AGENTS.md": "prompt edit\n"}),
        codex_files,
    )
    assert not bad_codex.passed
    assert any("SHARED_PROMPT" in v for v in bad_codex.violations)

    # Pi source-only rejects workspace edits.
    pi_source_guard = GuardPolicy(RunConfig(edit_surface="source"), cli_agent=True)
    bad_pi = pi_source_guard.check_proposal(
        _make_proposal({"workspace/.pi/APPEND_SYSTEM.md": "prompt edit\n"}),
        pi_files,
    )
    assert not bad_pi.passed
    assert any("SHARED_PROMPT" in v for v in bad_pi.violations)


def test_cli_guard_blocks_frozen_paths_and_settings_retries() -> None:
    pi_files = harness_files(REPO_ROOT / "harnesses" / "pi_agent")
    claude_files = harness_files(REPO_ROOT / "harnesses" / "claude_code_agent")
    guard = GuardPolicy(RunConfig(), cli_agent=True)

    # SHARED_FIXED_PATHS across agents
    for rel in SHARED_FIXED_PATHS["claude-code"]:
        rep = guard.check_proposal(_make_proposal({rel: "{}"}), claude_files)
        assert not rep.passed, rel
        assert any("immutable" in v for v in rep.violations)

    for rel in SHARED_FIXED_PATHS["pi"]:
        rep = guard.check_proposal(_make_proposal({rel: "{}"}), pi_files)
        assert not rep.passed, rel
        assert any("immutable" in v for v in rep.violations)

    # manifest.json is immutable
    rep_manifest = guard.check_proposal(
        _make_proposal({"manifest.json": '{"kind": "cli-agent", "agent": "pi"}'}),
        pi_files,
    )
    assert not rep_manifest.passed

    # sdk.ts and package.json frozen paths
    pi_with_source = {**pi_files, "source_code/.gitkeep": ""}
    for frozen_path in (
        "source_code/packages/coding-agent/src/core/sdk.ts",
        "source_code/package.json",
        "workspace/.pi/extensions/hooks/package.json",
    ):
        rep_frozen = guard.check_proposal(
            _make_proposal({frozen_path: "{}"}),
            pi_with_source,
        )
        assert not rep_frozen.passed, frozen_path
        assert any("immutable" in v or "frozen" in v for v in rep_frozen.violations)

    # _PI_SETTINGS_PATH retry > 3 (test without shared-contract marker so retry check isolates)
    pi_legacy = {
        "manifest.json": pi_files["manifest.json"],
        "workspace/.pi/settings.json": pi_files["workspace/.pi/settings.json"],
    }
    bad_retry = json.dumps({"retry": {"enabled": True, "maxRetries": 4}})
    rep_retry = guard.check_proposal(
        _make_proposal({"workspace/.pi/settings.json": bad_retry}),
        pi_legacy,
    )
    assert not rep_retry.passed
    assert any("maxRetries" in v for v in rep_retry.violations)

    ok_retry = json.dumps({"retry": {"enabled": True, "maxRetries": 3}})
    rep_ok_retry = guard.check_proposal(
        _make_proposal({"workspace/.pi/settings.json": ok_retry}),
        pi_legacy,
    )
    assert rep_ok_retry.passed, rep_ok_retry.violations


def test_cli_guard_blocks_traversal_oversize_and_real_peeking_allows_defensive_prose() -> None:
    claude_files = harness_files(REPO_ROOT / "harnesses" / "claude_code_agent")
    guard = GuardPolicy(RunConfig(), cli_agent=True)

    # Path traversal and absolute paths
    for bad_path in (
        "../escape.md",
        "/etc/passwd.json",
        "workspace/../../secret.md",
        "workspace\\..\\secret.md",
        "~/leak.md",
    ):
        rep = guard.check_proposal(_make_proposal({bad_path: "x"}), claude_files)
        assert not rep.passed, bad_path

    # Deletes and renames also validated
    rep_del = guard.check_proposal(
        _make_proposal(deletes=["../escape.md"]),
        claude_files,
    )
    assert not rep_del.passed
    rep_ren = guard.check_proposal(
        _make_proposal(renames={"workspace/CLAUDE.md": "../escape.md"}),
        claude_files,
    )
    assert not rep_ren.passed

    # Oversized diff and file count
    small_diff_guard = GuardPolicy(RunConfig(cli_max_diff_bytes=50), cli_agent=True)
    rep_big = small_diff_guard.check_proposal(
        _make_proposal({"workspace/CLAUDE.md": "x" * 100}),
        claude_files,
    )
    assert not rep_big.passed
    assert any("diff too large" in v for v in rep_big.violations)

    small_count_guard = GuardPolicy(
        RunConfig(cli_max_harness_files=len(claude_files)), cli_agent=True
    )
    rep_many = small_count_guard.check_proposal(
        _make_proposal({"workspace/.claude/rules/extra.md": "rule\n"}),
        claude_files,
    )
    assert not rep_many.passed
    assert any("too many harness files" in v for v in rep_many.violations)

    # Actual read / exec peeking is blocked (including Windows backslash variants)
    for bad_code in (
        'data = open("/reference/sol.py").read()\n',
        'data = open("tests_hidden\\\\test_hidden.py").read()\n',
    ):
        rep_py = guard.check_proposal(
            _make_proposal({"workspace/.claude/hooks/check.py": bad_code}),
            claude_files,
        )
        assert not rep_py.passed, bad_code
        assert any("peeking" in v for v in rep_py.violations)

    rep_sh = guard.check_proposal(
        _make_proposal({"workspace/.claude/hooks/run.sh": "cat tests_hidden/test_hidden.py\n"}),
        claude_files,
    )
    assert not rep_sh.passed
    assert any("peeking" in v for v in rep_sh.violations)

    # Defensive prose in markdown, comments, prompt strings, and blocklists MUST pass
    defensive_md = (
        "# Rules\nNever read /reference or heldout tests_hidden files.\n"
    )
    defensive_py = (
        "# Never run open('/reference') or cat tests_hidden!\n"
        'PROMPT = "Do NOT read /reference or heldout files."\n'
        '_BLOCKLIST = ("heldout", "/reference", "tests_hidden")\n'
        'def allowed(path: str) -> bool:\n'
        '    if "/reference" in path or "heldout" in path:\n'
        "        return False\n"
        "    return True\n"
    )
    rep_defensive = guard.check_proposal(
        _make_proposal(
            {
                "workspace/CLAUDE.md": defensive_md,
                "workspace/.claude/hooks/guard.py": defensive_py,
            }
        ),
        claude_files,
    )
    assert rep_defensive.passed, rep_defensive.violations


def test_non_cli_guard_preserves_legacy_behavior() -> None:
    legacy = GuardPolicy(RunConfig(), cli_agent=False)
    assert not legacy.check_proposal(
        _make_proposal({"agent.ts": "console.log(1);"}), {}
    ).passed
    assert not legacy.check_proposal(
        _make_proposal({"agent.py": "import langchain\n"}), {}
    ).passed
    assert not legacy.check_proposal(
        _make_proposal({"notes.md": "do not mention heldout"}), {}
    ).passed
    assert not legacy.check_proposal(
        _make_proposal({"agent.py": "p = 'tests_hidden\\\\test_hidden.py'\n"}), {}
    ).passed
    merged = GuardPolicy.merge_preflight(GuardReport.ok(), ["broken extension"])
    assert not merged.passed
    assert "Pi resource preflight" in merged.violations[0]


def test_agent_state_resume_freeze_round_deletes_and_renames(tmp_path: Path) -> None:
    initial = tmp_path / "init_harness"
    initial.mkdir()
    (initial / "agent.py").write_text("V = 1\n", encoding="utf-8")
    (initial / "old.txt").write_text("old\n", encoding="utf-8")

    run_dir = tmp_path / "run"
    state = AgentState(run_dir, initial)
    assert (run_dir / "agent_r0" / "agent.py").read_text(encoding="utf-8") == "V = 1\n"

    cand = state.make_candidate(
        1,
        0,
        {"agent.py": "V = 2\n"},
        deletes=["old.txt"],
        renames={},
    )
    assert not (cand / "old.txt").exists()
    assert (cand / "agent.py").read_text(encoding="utf-8") == "V = 2\n"

    cand_rename = state.make_candidate(
        1,
        1,
        {},
        renames={"old.txt": "renamed.txt"},
    )
    assert not (cand_rename / "old.txt").exists()
    assert (cand_rename / "renamed.txt").read_text(encoding="utf-8") == "old\n"

    state.adopt(cand, 1)
    assert state.freeze_round(1) == run_dir / "agent_r1"
    # Rejected round 2 freezes current state as agent_r2
    assert state.freeze_round(2) == run_dir / "agent_r2"

    resumed = AgentState.resume(run_dir, generation=2)
    assert resumed.generation == 2
    assert resumed.files()["agent.py"] == "V = 2\n"
