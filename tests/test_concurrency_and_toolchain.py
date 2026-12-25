"""Tests for Slice 1B cross-process concurrency and pinned toolchain."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from rsibench.concurrency import acquire_model_slot, model_pool_key
from rsibench.toolchain import (
    ToolchainError,
    _extract_tar,
    _safe_members,
    ensure_component,
    ensure_for_agent,
    load_lock,
    lock_digest,
    verify_offline,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _spawn_slot_holder(
    *,
    slot_root: Path,
    base_url: str,
    model_id: str,
    harness: str,
    capacity: int,
    run_dir: Path | None = None,
    hold_seconds: float = 10.0,
) -> subprocess.Popen[str]:
    script = """
import json, os, sys, time
from rsibench.concurrency import acquire_model_slot

args = json.loads(sys.argv[1])
with acquire_model_slot(
    args["base_url"],
    args["model_id"],
    args["harness"],
    args["capacity"],
    run_dir=args["run_dir"],
    poll_interval=0.02,
):
    print("ACQUIRED", flush=True)
    if args["hold_seconds"] > 0:
        time.sleep(args["hold_seconds"])
print("RELEASED", flush=True)
"""
    env = os.environ.copy()
    env["RSIBENCH_MODEL_SLOT_ROOT"] = str(slot_root)
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    payload = json.dumps(
        {
            "base_url": base_url,
            "model_id": model_id,
            "harness": harness,
            "capacity": capacity,
            "run_dir": str(run_dir) if run_dir is not None else None,
            "hold_seconds": hold_seconds,
        }
    )
    return subprocess.Popen(
        [sys.executable, "-c", script, payload],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )


def test_concurrency_unlimited_noop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RSIBENCH_MODEL_SLOT_ROOT", str(tmp_path))
    run_dir = tmp_path / "run"
    with acquire_model_slot("https://api.example.com/v1", "gpt-5", "pi", 0, run_dir=run_dir) as res:
        assert res is None
    with acquire_model_slot("https://api.example.com/v1", "gpt-5", "pi", -3, run_dir=run_dir) as res:
        assert res is None
    assert not (tmp_path / "rsibench-model-active-slots").exists()
    assert not (run_dir / "model_admission.jsonl").exists()


def test_concurrency_cross_process_blocking_and_kill_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slot_root = tmp_path / "slots"
    run_dir = tmp_path / "run"
    monkeypatch.setenv("RSIBENCH_MODEL_SLOT_ROOT", str(slot_root))

    # Credentials in base_url must not change bucket key or leak
    k1 = model_pool_key("https://user:secret@api.example.com/v1/", "gpt-5", "pi")
    k2 = model_pool_key("https://api.example.com/v1", "gpt-5", "pi")
    assert k1 == k2

    # Spawn 2 holders filling capacity=2
    p1 = _spawn_slot_holder(
        slot_root=slot_root,
        base_url="https://api.example.com/v1",
        model_id="gpt-5",
        harness="pi",
        capacity=2,
        run_dir=run_dir,
        hold_seconds=30.0,
    )
    p2 = _spawn_slot_holder(
        slot_root=slot_root,
        base_url="https://api.example.com/v1",
        model_id="gpt-5",
        harness="pi",
        capacity=2,
        run_dir=run_dir,
        hold_seconds=30.0,
    )
    try:
        assert p1.stdout and p1.stdout.readline().strip() == "ACQUIRED"
        assert p2.stdout and p2.stdout.readline().strip() == "ACQUIRED"

        # Different (base_url, model_id, harness) bucket must NOT block!
        with acquire_model_slot(
            "https://api.example.com/v1",
            "gpt-5",
            "codex",
            capacity=1,
            timeout=1.0,
        ) as other_res:
            assert other_res is not None

        # Same bucket 3rd caller must block and emit queued event -> TimeoutError
        with pytest.raises(TimeoutError):
            with acquire_model_slot(
                "https://api.example.com/v1",
                "gpt-5",
                "pi",
                capacity=2,
                run_dir=run_dir,
                timeout=0.2,
                poll_interval=0.02,
            ):
                pass

        # Spawn 3rd subprocess waiting in queue
        p3 = _spawn_slot_holder(
            slot_root=slot_root,
            base_url="https://api.example.com/v1",
            model_id="gpt-5",
            harness="pi",
            capacity=2,
            run_dir=run_dir,
            hold_seconds=0.05,
        )
        try:
            time.sleep(0.15)
            # p3 must still be blocked waiting
            assert p3.poll() is None

            # Kill p1 abruptly without graceful exit: OS must release slot cleanly!
            p1.kill()
            p1.wait(timeout=5)

            assert p3.stdout and p3.stdout.readline().strip() == "ACQUIRED"
            assert p3.stdout.readline().strip() == "RELEASED"
            assert p3.wait(timeout=5) == 0
        finally:
            if p3.poll() is None:
                p3.kill()
                p3.wait()
    finally:
        for proc in (p1, p2):
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    # Check slot directory location & admission audit log events
    assert (slot_root / "rsibench-model-active-slots" / k2).is_dir()
    audit_file = run_dir / "model_admission.jsonl"
    events = [
        json.loads(line)["event"]
        for line in audit_file.read_text(encoding="utf-8").splitlines()
    ]
    assert "queued" in events
    assert "acquired" in events
    assert "released" in events


def test_toolchain_lock_is_clean() -> None:
    lock_path = REPO_ROOT / "rsibench" / "runtime" / "toolchain.lock.json"
    assert lock_path.is_file()
    assert not (REPO_ROOT / "runtime").exists()

    loaded = load_lock(REPO_ROOT)
    assert loaded["schema_version"] == 1
    assert "release" not in loaded
    assert len(lock_digest(REPO_ROOT)) == 64

    for comp in loaded["components"].values():
        assert "private" not in comp
        assert "redistribution" not in comp
        url = comp.get("url", "")
        assert url.startswith(
            (
                "https://nodejs.org/dist/v22.19.0/",
                "https://github.com/earendil-works/pi",
                "https://downloads.claude.ai/claude-code-releases/",
                "https://github.com/openai/codex/releases/",
                "https://github.com/astral-sh/uv/releases/",
            )
        )


def _make_tar_gz(path: Path, entries: list[tuple[str, bytes | str, str]]) -> str:
    """Create tar.gz from (arcname, content_or_linktarget, kind['file'|'sym']) entries."""
    with tarfile.open(path, "w:gz") as tar:
        for arcname, payload, kind in entries:
            info = tarfile.TarInfo(arcname)
            if kind == "sym":
                info.type = tarfile.SYMTYPE
                info.linkname = str(payload)
                tar.addfile(info)
            else:
                data = payload if isinstance(payload, bytes) else str(payload).encode("utf-8")
                info.type = tarfile.REGTYPE
                info.size = len(data)
                info.mode = 0o755
                tar.addfile(info, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_toolchain_safe_tar_extraction(tmp_path: Path) -> None:
    # Reject ../escape even with strip_components=1
    traversal_tar = tmp_path / "traversal.tar.gz"
    _make_tar_gz(traversal_tar, [("../escape.txt", "bad", "file")])
    with tarfile.open(traversal_tar, "r:gz") as tf:
        with pytest.raises(ToolchainError, match="unsafe archive member"):
            _safe_members(tf, strip=0)
        with pytest.raises(ToolchainError, match="unsafe archive member"):
            _safe_members(tf, strip=1)

    # Reject /abs/path even with strip_components=1
    abs_tar = tmp_path / "abs.tar.gz"
    _make_tar_gz(abs_tar, [("/abs/path.txt", "bad", "file")])
    with tarfile.open(abs_tar, "r:gz") as tf:
        with pytest.raises(ToolchainError, match="unsafe archive member"):
            _safe_members(tf, strip=0)
        with pytest.raises(ToolchainError, match="unsafe archive member"):
            _safe_members(tf, strip=1)

    # Reject escaping symlinks
    escape_sym_tar = tmp_path / "escape_sym.tar.gz"
    _make_tar_gz(escape_sym_tar, [("bin/evil", "../../outside", "sym")])
    with pytest.raises(ToolchainError, match="unsafe archive link"):
        _extract_tar(escape_sym_tar, tmp_path / "out_bad", {"strip_components": 0})

    abs_sym_tar = tmp_path / "abs_sym.tar.gz"
    _make_tar_gz(abs_sym_tar, [("bin/evil", "/etc/passwd", "sym")])
    with pytest.raises(ToolchainError, match="unsafe archive link"):
        _extract_tar(abs_sym_tar, tmp_path / "out_bad2", {"strip_components": 0})

    # Allow safe in-tree relative symlink
    good_tar = tmp_path / "good.tar.gz"
    _make_tar_gz(
        good_tar,
        [
            ("pkg/lib/real.txt", "ok", "file"),
            ("pkg/bin/link.txt", "../lib/real.txt", "sym"),
        ],
    )
    dest = tmp_path / "out_good"
    _extract_tar(good_tar, dest, {"strip_components": 1})
    assert (dest / "lib" / "real.txt").read_text(encoding="utf-8") == "ok"
    assert (dest / "bin" / "link.txt").read_text(encoding="utf-8") == "ok"


def test_toolchain_sha256_mismatch_and_offline_assets_roundtrip(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    lock_dir = repo / "rsibench" / "runtime"
    lock_dir.mkdir(parents=True)
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    cache_dir = tmp_path / "cache"

    node_tar = assets_dir / "node-v22.19.0-linux-x64.tar.xz"
    node_sha = _make_tar_gz(
        node_tar,
        [("node-v22.19.0/bin/node", "#!/bin/sh\necho node\n", "file")],
    )
    codex_tar = assets_dir / "codex-package-x86_64-unknown-linux-musl.tar.gz"
    codex_sha = _make_tar_gz(
        codex_tar,
        [
            ("bin/codex", "#!/bin/sh\necho codex\n", "file"),
            ("bin/codex-code-mode-host", "#!/bin/sh\necho host\n", "file"),
        ],
    )

    lock_payload = {
        "schema_version": 1,
        "platform": "linux-x86_64",
        "components": {
            "node": {
                "version": "22.19.0",
                "kind": "tar",
                "url": "https://nodejs.org/dist/v22.19.0/node-v22.19.0-linux-x64.tar.xz",
                "asset_name": "node-v22.19.0-linux-x64.tar.xz",
                "sha256": node_sha,
                "strip_components": 1,
                "executable": "bin/node",
            },
            "codex": {
                "version": "0.147.0",
                "kind": "tar",
                "url": "https://github.com/openai/codex/releases/download/rust-v0.147.0/codex-package-x86_64-unknown-linux-musl.tar.gz",
                "asset_name": "codex-package-x86_64-unknown-linux-musl.tar.gz",
                "sha256": codex_sha,
                "strip_components": 0,
                "executable": "bin/codex",
                "companion_executables": {
                    "code_mode_host": "bin/codex-code-mode-host"
                },
            },
        },
        "controller": {"python_requires": ">=3.11", "fallback_python": "3.12"},
    }
    (lock_dir / "toolchain.lock.json").write_text(
        json.dumps(lock_payload, indent=2), encoding="utf-8"
    )

    # Roundtrip ensure + verify offline with --assets-dir
    installed = ensure_for_agent(
        repo,
        "codex",
        cache_root=cache_dir,
        offline=True,
        include_controller=False,
        assets_dir=assets_dir,
    )
    assert Path(installed["codex_executable"]).is_file()
    assert Path(installed["codex_code_mode_host_executable"]).is_file()
    assert Path(installed["node_executable"]).is_file()

    # Verify offline using only cache (no assets_dir needed once installed)
    verified = verify_offline(repo, "codex", cache_root=cache_dir)
    assert verified["codex_executable"] == installed["codex_executable"]

    # CLI roundtrip via python -m rsibench.toolchain verify --offline --assets-dir
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "rsibench.toolchain",
            "verify",
            "--repo-root",
            str(repo),
            "--agent",
            "codex",
            "--cache-root",
            str(cache_dir),
            "--assets-dir",
            str(assets_dir),
            "--offline",
            "--no-controller",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    cli_out = json.loads(completed.stdout)
    assert cli_out["codex_executable"] == installed["codex_executable"]

    # SHA-256 mismatch must fail closed
    bad_assets = tmp_path / "bad_assets"
    bad_assets.mkdir()
    _make_tar_gz(
        bad_assets / "codex-package-x86_64-unknown-linux-musl.tar.gz",
        [("bin/codex", "tampered", "file")],
    )
    _make_tar_gz(
        bad_assets / "node-v22.19.0-linux-x64.tar.xz",
        [("node-v22.19.0/bin/node", "tampered", "file")],
    )
    with pytest.raises(ToolchainError, match="SHA256 mismatch"):
        ensure_for_agent(
            repo,
            "codex",
            cache_root=tmp_path / "bad_cache",
            offline=True,
            include_controller=False,
            assets_dir=bad_assets,
        )

    # Tampering with cached object after install must fail verify_offline closed
    cached_codex_obj = Path(installed["codex_artifact"])
    cached_codex_obj.write_bytes(b"corrupted-object-bytes")
    with pytest.raises(ToolchainError, match="SHA256"):
        verify_offline(repo, "codex", cache_root=cache_dir)


def test_toolchain_git_repo_and_npm_cache_assets(tmp_path: Path) -> None:
    src_repo = tmp_path / "pi_upstream"
    src_repo.mkdir()
    subprocess.run(["git", "init", str(src_repo)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(src_repo), "config", "user.email", "test@example.com"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(src_repo), "config", "user.name", "Test"],
        check=True,
        capture_output=True,
    )
    (src_repo / "README.md").write_text("pi pinned\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(src_repo), "add", "README.md"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(src_repo), "commit", "-m", "init"], check=True, capture_output=True)
    commit = subprocess.check_output(
        ["git", "-C", str(src_repo), "rev-parse", "HEAD"], text=True
    ).strip()

    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    bundle = assets_dir / "pi-source.git.bundle"
    subprocess.run(
        ["git", "-C", str(src_repo), "bundle", "create", str(bundle), "HEAD"],
        check=True,
        capture_output=True,
    )
    npm_archive = assets_dir / "pi_npm_cache.tar.gz"
    npm_sha = _make_tar_gz(npm_archive, [("npm-cache/pkg.json", "{}", "file")])
    npm_archive.with_name(npm_archive.name + ".sha256").write_text(
        f"{npm_sha}  {npm_archive.name}\n", encoding="utf-8"
    )

    repo = tmp_path / "repo"
    (repo / "rsibench" / "runtime").mkdir(parents=True)
    lock_payload = {
        "schema_version": 1,
        "platform": "linux-x86_64",
        "components": {
            "pi_source": {
                "version": "0.82.1",
                "kind": "git_repo",
                "url": "https://github.com/earendil-works/pi",
                "asset_name": "pi-source.git.bundle",
                "commit": commit,
            },
            "pi_npm_cache": {
                "version": "0.82.1",
                "kind": "npm_cache",
                "url": "https://github.com/earendil-works/pi",
                "strip_components": 1,
            },
        },
    }
    (repo / "rsibench" / "runtime" / "toolchain.lock.json").write_text(
        json.dumps(lock_payload, indent=2), encoding="utf-8"
    )

    cache_dir = tmp_path / "cache"
    pi_dir = ensure_component(
        repo, "pi_source", cache_root=cache_dir, offline=True, assets_dir=assets_dir
    )
    assert (pi_dir / "source" / "README.md").read_text(encoding="utf-8") == "pi pinned\n"

    npm_dir = ensure_component(
        repo, "pi_npm_cache", cache_root=cache_dir, offline=True, assets_dir=assets_dir
    )
    assert (npm_dir / "pkg.json").read_text(encoding="utf-8") == "{}"

    verified = verify_offline(
        repo, components=["pi_source", "pi_npm_cache"], cache_root=cache_dir
    )
    assert Path(verified["pi_source_root"]).is_dir()
    assert Path(verified["pi_npm_cache_root"]).is_dir()

