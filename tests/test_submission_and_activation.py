"""Tests for canonical submission JSON parsing and git patch capture."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from rsibench.agents import (
    available as available_agents,
    capture_git_patch,
    capture_git_patch_command,
    get_agent_spec,
    record_git_head_command,
)
from rsibench.config import RunConfig
from rsibench.submission_parser import (
    extract_final_submission_json,
    extract_json_objects,
    extract_submission_from_events,
    parse_jsonl_events,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_CHECK_PATH = (
    REPO_ROOT
    / "rsibench"
    / "runtime"
    / "meta-workbench"
    / "scripts"
    / "candidate_check.py"
)


def _load_sandbox_candidate_check():
    spec = importlib.util.spec_from_file_location(
        "sandbox_candidate_check", CANDIDATE_CHECK_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SUBMISSION = {
    "schema_version": 1,
    "decision": "submit",
    "rationale": "Fix edge case with braces {x} in prompt.",
    "manifest": {"change_id": "c1", "nested": {"ok": True}},
}
REQUIRED_KEYS = ("schema_version", "decision", "rationale", "manifest")


@pytest.mark.parametrize(
    "morphology",
    [
        # 1. Pure JSON
        json.dumps(SUBMISSION),
        # 2. Fenced JSON
        f"```json\n{json.dumps(SUBMISSION, indent=2)}\n```",
        # 3. Analysis preamble + fenced JSON
        "I inspected the failing trajectories (note {unclosed brace in prose).\n\n"
        f"```json\n{json.dumps(SUBMISSION)}\n```",
        # 4. Analysis preamble + fenced JSON + trailing prose
        "Root cause analysis complete.\n"
        f"```\n{json.dumps(SUBMISSION)}\n```\n"
        "All checks passed on disk; note {stray} remark.",
        # 5. Unfenced trailing JSON
        "Analysis complete. Submitting final payload below:\n"
        f"{json.dumps(SUBMISSION)}",
        # 6. Multi-JSON stream (earlier draft + final corrected submission)
        'Draft candidate: {"decision": "draft", "step": 1}\n'
        "Actually wait, corrected submission:\n"
        f"```json\n{json.dumps(SUBMISSION)}\n```",
    ],
)
def test_submission_parser_and_candidate_check_agree_across_morphologies(
    morphology: str,
) -> None:
    sandbox = _load_sandbox_candidate_check()

    host_objs = extract_json_objects(morphology)
    sandbox_objs = sandbox.extract_json_objects(morphology)
    assert host_objs == sandbox_objs
    assert SUBMISSION in host_objs

    host_final = extract_final_submission_json(
        morphology, required_keys=REQUIRED_KEYS
    )
    sandbox_final = sandbox.extract_final_submission_json(
        morphology, required_keys=REQUIRED_KEYS
    )
    assert host_final == SUBMISSION
    assert sandbox_final == host_final

    # CLI mode parity in candidate_check.py
    proc = subprocess.run(
        [
            sys.executable,
            str(CANDIDATE_CHECK_PATH),
            "--extract-submission",
            "-",
            "--required-key",
            "schema_version",
            "--required-key",
            "decision",
            "--required-key",
            "rationale",
            "--required-key",
            "manifest",
        ],
        input=morphology,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == SUBMISSION


def test_submission_parser_from_jsonl_events_parity() -> None:
    sandbox = _load_sandbox_candidate_check()

    # Pi-style JSONL stream: toolCall turn with example JSON must be ignored,
    # earlier draft overruled by final assistant text.
    pi_stream = "\n".join(
        [
            "not-json-noise",
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": '{"decision": "tool_turn"}'},
                            {"type": "toolCall", "id": "call_1", "name": "read"},
                        ],
                    },
                }
            ),
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "First draft:\n"
                                    + json.dumps({**SUBMISSION, "rationale": "old"})
                                ),
                            }
                        ],
                    },
                }
            ),
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Here is the corrected submission:\n"
                                    f"```json\n{json.dumps(SUBMISSION)}\n```\n"
                                    "Done."
                                ),
                            }
                        ],
                    },
                }
            ),
        ]
    )

    host_events = parse_jsonl_events(pi_stream)
    sandbox_events = sandbox.parse_jsonl_events(pi_stream)
    assert host_events == sandbox_events

    host_sub = extract_submission_from_events(
        host_events, required_keys=REQUIRED_KEYS
    )
    sandbox_sub = sandbox.extract_submission_from_events(
        sandbox_events, required_keys=REQUIRED_KEYS
    )
    assert host_sub == SUBMISSION
    assert sandbox_sub == host_sub

    # Also verify Codex and Claude Code event shapes
    codex_stream = json.dumps(
        {
            "type": "item.completed",
            "item": {
                "type": "agent_message",
                "text": f"Summary:\n{json.dumps(SUBMISSION)}",
            },
        }
    )
    claude_stream = json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": f"```json\n{json.dumps(SUBMISSION)}\n```",
        }
    )
    for stream in (codex_stream, claude_stream):
        assert (
            extract_submission_from_events(
                parse_jsonl_events(stream), required_keys=REQUIRED_KEYS
            )
            == SUBMISSION
        )
        assert (
            sandbox.extract_submission_from_events(
                sandbox.parse_jsonl_events(stream), required_keys=REQUIRED_KEYS
            )
            == SUBMISSION
        )


def test_capture_git_patch_captures_modified_untracked_and_deleted(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str, cwd: Path = repo) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return proc.stdout

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test User")
    (repo / "tracked.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "remove_me.txt").write_text("obsolete\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "initial")

    # Apply all three mutation classes in the working tree
    (repo / "tracked.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (repo / "remove_me.txt").unlink()
    new_file = repo / "pkg" / "new_module.py"
    new_file.parent.mkdir(parents=True)
    new_file.write_text("VALUE = 42\n", encoding="utf-8")

    patch_path = tmp_path / "artifacts" / "model.patch"
    patch = capture_git_patch(repo, output_path=patch_path)
    assert patch_path.is_file()
    assert patch_path.read_text(encoding="utf-8") == patch

    # Must contain tracked edit, untracked new file, and deleted file
    assert "return a + b" in patch
    assert "new file mode" in patch and "pkg/new_module.py" in patch
    assert "deleted file mode" in patch and "remove_me.txt" in patch

    # Real git index must NOT be mutated
    assert git("diff", "--cached") == ""
    status = git("status", "--porcelain")
    assert "?? pkg/" in status

    # Patch applies cleanly to a fresh clone at HEAD and reproduces the exact tree
    clone = tmp_path / "clone"
    git("clone", "-q", str(repo), str(clone), cwd=tmp_path)
    subprocess.run(
        ["git", "apply", "--whitespace=nowarn", str(patch_path)],
        cwd=clone,
        check=True,
    )
    assert (clone / "tracked.py").read_text(encoding="utf-8") == "def add(a, b):\n    return a + b\n"
    assert not (clone / "remove_me.txt").exists()
    assert (clone / "pkg" / "new_module.py").read_text(encoding="utf-8") == "VALUE = 42\n"


def test_agent_specs_and_shared_patch_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for env_key in (
        "RSIBENCH_PI_BASE_URL",
        "RSIBENCH_AGENT_BASE_URL",
        "RSIBENCH_BASE_URL",
        "BASE_URL",
    ):
        monkeypatch.delenv(env_key, raising=False)

    assert available_agents() == ["claude-code", "codex", "pi"]

    for name in ("claude-code", "codex", "pi", "pi-agent"):
        spec = get_agent_spec(name)
        assert "GIT_INDEX_FILE" in spec.capture_patch_command("/app")
        assert "git rev-parse HEAD" in spec.record_head_command("/app")

    assert "GIT_INDEX_FILE" in capture_git_patch_command("/app")
    assert "git rev-parse HEAD" in record_git_head_command("/app")

    cfg = RunConfig(
        model="gpt-5",
        base_url="https://api.example.com",
        model_id="gpt-5",
        model_protocol="openai",
    )
    pi_spec = get_agent_spec("pi")
    models_cfg = pi_spec.models_config(cfg)
    assert models_cfg["providers"]["rsibench"]["baseUrl"] == "https://api.example.com/v1"

    pi_bundle = pi_spec.bundle_files(REPO_ROOT / "harnesses" / "pi_agent")
    assert any(bf.container_path.endswith("/.pi/APPEND_SYSTEM.md") for bf in pi_bundle)
    claude_bundle = get_agent_spec("claude-code").bundle_files(
        REPO_ROOT / "harnesses" / "claude_code_agent"
    )
    assert any(bf.container_path.endswith("/CLAUDE.md") for bf in claude_bundle)
    codex_bundle = get_agent_spec("codex").bundle_files(
        REPO_ROOT / "harnesses" / "codex_agent"
    )
    assert any(bf.container_path.endswith("/AGENTS.md") for bf in codex_bundle)
