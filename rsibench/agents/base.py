"""Real coding-agent CLIs as the evolvable harness (H_t).

A CLI agent is a real coding-agent binary that runs headless inside a
sandbox. What the RSI loop evolves is the agent's *editable surface* — its
system prompt, settings, subagents, skills, hooks, MCP, and project
instructions.

An :class:`AgentSpec` is the fixed, non-editable contract for one agent kind:
how to install the CLI, how to inject a harness bundle, how to invoke it
headless, which env vars carry model credentials, and how to capture git diffs
without mutating the task repository's index.
"""

from __future__ import annotations

import abc
import os
import shlex
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ..config import RunConfig

#: Ensure the tools every CLI's Node bootstrap needs (curl + xz for the Node
#: tarball, ca-certificates for TLS). Runs as root; a no-op when present.
ENSURE_NODE_PREREQS = (
    "bash -lc 'command -v curl >/dev/null 2>&1 && command -v xz >/dev/null 2>&1 || "
    "{ (apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y "
    "curl xz-utils ca-certificates) || (apk add --no-cache curl xz ca-certificates) || "
    "(yum install -y curl xz ca-certificates); }'"
)


def record_git_head_command(
    repo_dir: str,
    output_path: str = "/tmp/rsibench-task-start-head",
) -> str:
    """Shell command that records the repository's starting HEAD commit."""
    return (
        f"set -eu; cd {shlex.quote(repo_dir)}; "
        f"git rev-parse HEAD > {shlex.quote(output_path)}"
    )


def capture_git_patch_command(
    repo_dir: str,
    output_path: str = "/logs/artifacts/model.patch",
    *,
    start_head_file: str = "/tmp/rsibench-task-start-head",
    binary: bool = True,
) -> str:
    """Capture tracked edits, untracked new files, and deletions via a temp index."""
    quoted_root = shlex.quote(repo_dir)
    quoted_out = shlex.quote(output_path)
    quoted_head = shlex.quote(start_head_file)
    parent_dir = shlex.quote(str(PurePosixPath(output_path).parent))
    binary_flag = " --binary" if binary else ""
    return (
        f"set -eu; mkdir -p {parent_dir}; "
        f"cd {quoted_root}; "
        f'start="$(cat {quoted_head})"; '
        'tmp_index="/tmp/rsibench-model-patch-index.$$"; '
        "trap 'rm -f \"$tmp_index\"' EXIT; "
        'GIT_INDEX_FILE="$tmp_index" git read-tree "$start"; '
        'GIT_INDEX_FILE="$tmp_index" git add -A -- .; '
        f'GIT_INDEX_FILE="$tmp_index" git diff --cached{binary_flag} '
        f'"$start" -- . > {quoted_out}; '
        f"test -f {quoted_out}"
    )


def capture_git_patch(
    repo_dir: Path | str,
    *,
    base_ref: str = "HEAD",
    binary: bool = True,
    output_path: Path | str | None = None,
) -> str:
    """Capture a complete git patch (modified, untracked, and deleted files).

    Uses an isolated temporary ``GIT_INDEX_FILE`` so the repository's real
    ``.git/index`` and working-tree status are never mutated.
    """
    repo = Path(repo_dir)
    if not repo.is_dir():
        raise ValueError(f"git repository directory does not exist: {repo}")
    head_proc = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", base_ref],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if head_proc.returncode != 0:
        raise RuntimeError(
            f"failed to resolve git base ref {base_ref!r} in {repo}: "
            + (head_proc.stderr or head_proc.stdout).strip()
        )
    base_commit = head_proc.stdout.strip()
    with tempfile.TemporaryDirectory(prefix="rsibench-git-index-") as tmpdir:
        tmp_index = Path(tmpdir) / "index"
        env = os.environ.copy()
        env["GIT_INDEX_FILE"] = str(tmp_index)
        for cmd in (
            ["git", "-C", str(repo), "read-tree", base_commit],
            ["git", "-C", str(repo), "add", "-A", "--", "."],
        ):
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"git index capture command failed ({' '.join(cmd)}): "
                    + (proc.stderr or proc.stdout).strip()
                )
        diff_cmd = ["git", "-C", str(repo), "diff", "--cached"]
        if binary:
            diff_cmd.append("--binary")
        diff_cmd.extend([base_commit, "--", "."])
        diff_proc = subprocess.run(
            diff_cmd,
            env=env,
            capture_output=True,
            check=False,
        )
        if diff_proc.returncode != 0:
            err_msg = diff_proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git diff capture failed: {err_msg}")
        patch_bytes = diff_proc.stdout
        if output_path is not None:
            dest = Path(output_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(patch_bytes)
        return patch_bytes.decode("utf-8", errors="replace")


@dataclass
class BundleFile:
    """One file to materialize inside the sandbox before the agent runs.

    ``container_path`` is absolute inside the sandbox; ``text`` is its content.
    ``executable`` marks scripts that need ``chmod +x``.
    """

    container_path: str
    text: str
    executable: bool = False


class AgentSpec(abc.ABC):
    """Fixed contract for a CLI agent kind."""

    #: Registry key, also the ``agent`` field in a harness manifest.
    name: str = "base"

    #: Unix user the CLI runs as.
    run_user: str = "agent"

    #: Where the agent works inside the sandbox (task workspace is staged here).
    work_dir: str = "/home/agent/work"

    #: Env-var names the CLI reads for credentials / routing.
    api_key_env: str = "ANTHROPIC_AUTH_TOKEN"
    api_base_env: str | None = "ANTHROPIC_BASE_URL"
    model_env: str | None = "ANTHROPIC_MODEL"

    #: Shell commands (run as root) that install the CLI into the sandbox.
    install_cmds: tuple[str, ...] = ()

    # -- credentials ------------------------------------------------------
    def env(self, cfg: RunConfig, model: str | None = None) -> dict[str, str]:
        """LLM-credential env injected into the sandbox at create time."""
        base_url = (
            os.environ.get("RSIBENCH_AGENT_BASE_URL")
            or cfg.base_url
            or os.environ.get("RSIBENCH_BASE_URL")
            or os.environ.get("BASE_URL", "")
        )
        key = (
            os.environ.get("RSIBENCH_AGENT_API_KEY")
            or os.environ.get("RSIBENCH_API_KEY")
            or os.environ.get("API_KEY", "")
        )
        model_id = (
            model
            or os.environ.get("RSIBENCH_AGENT_MODEL_ID")
            or cfg.model_id
            or os.environ.get("RSIBENCH_MODEL_ID")
            or os.environ.get("MODEL_NAME", "")
        )
        env: dict[str, str] = {}
        if key:
            env[self.api_key_env] = key
        if base_url and self.api_base_env:
            env[self.api_base_env] = base_url
        if model_id and self.model_env:
            env[self.model_env] = model_id
        self.augment_env(env, cfg, model_id)
        return env

    def augment_env(self, env: dict[str, str], cfg: RunConfig, model: str | None) -> None:
        """Agent-specific env tweaks, applied after the generic vars."""

    # -- bundle injection -------------------------------------------------
    @abc.abstractmethod
    def bundle_files(self, harness_dir: Path) -> list[BundleFile]:
        """Files to write into the sandbox from the harness bundle (A_t)."""

    def setup_cmds(self) -> list[str]:
        """Shell commands (run as root) after the bundle is written."""
        return [
            f"id -u {self.run_user} >/dev/null 2>&1 || "
            f"useradd -m -s /bin/bash {self.run_user}",
            f"mkdir -p {self.work_dir} && chown -R {self.run_user} "
            f"{_home_of(self.work_dir)}",
        ]

    # -- invocation -------------------------------------------------------
    @abc.abstractmethod
    def run_command(self, prompt_path: str, workdir: str) -> str:
        """Headless shell command that runs the agent on the prompt file."""

    @staticmethod
    def record_head_command(
        repo_dir: str,
        output_path: str = "/tmp/rsibench-task-start-head",
    ) -> str:
        return record_git_head_command(repo_dir, output_path=output_path)

    @staticmethod
    def capture_patch_command(
        repo_dir: str,
        output_path: str = "/logs/artifacts/model.patch",
        *,
        start_head_file: str = "/tmp/rsibench-task-start-head",
        binary: bool = True,
    ) -> str:
        return capture_git_patch_command(
            repo_dir,
            output_path=output_path,
            start_head_file=start_head_file,
            binary=binary,
        )


def iter_bundle_files(root: Path):
    """Yield every regular file under ``root`` (sorted, skipping __pycache__)."""
    if not root.is_dir():
        return
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            yield p


def _home_of(work_dir: str) -> str:
    """/home/agent/work -> /home/agent (so chown covers the whole home)."""
    p = Path(work_dir)
    for parent in p.parents:
        if parent.parent == Path("/home"):
            return str(parent)
    return work_dir
