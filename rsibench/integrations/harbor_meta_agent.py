"""Native-Harbor meta-agent execution (Harbor ``harness-improving`` task).

The meta-agent is a real coding-agent CLI running **inside a native Harbor
trial**, editing the task-agent's harness on disk under ``/app/task-agent-harness/``.
Output collection captures the ``git diff`` of the edited surface and applies
that patch onto a host-side copy of the original harness to reconstruct
``Proposal.files``.

All submission JSON / event-stream parsing routes through
:mod:`rsibench.submission_parser` so host and sandbox agree 100%.
Transient Harbor/provider failures (429s, sandbox outages) are retried via
:func:`rsibench.infra_retry.run_with_infra_retries` so they do not burn an
evolution round.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..agents.claude_code import ClaudeCodeAgent
from ..agents.codex import CodexAgent
from ..edit_surface import EditSurfaceError, resolve as resolve_edit_surface
from ..config import RunConfig
from ..failure_policy import FailureDisposition, classify_failure
from ..harness_layout import HarnessLayout
from ..infra_retry import run_with_infra_retries
from ..meta_workbench import DEFAULT_WORKBENCH_DIR, MetaWorkbench
from ..pi_source.resources import (
    PiResourceInfrastructureError,
    resolve_pi_node_executable,
)
from ..proposals import classify_mechanisms
from ..resources import reserve_launch_resources as _reserve_launch_resources
from ..selection import MetaSelection, parse_meta_selection
from ..shared_modules import shared_module_contract_json
from ..submission_parser import (
    extract_final_submission_json,
    extract_submission_from_events,
    parse_jsonl_events,
)
from ..types import Proposal
from . import harbor_backend as _hb
from .codex_transport import codex_uses_local_account, resolve_codex_auth_json


async def _upload_counterfactual_gate_package(
    environment: Any, *, required: bool
) -> None:
    """Stage counterfactual_gate + submission_parser as /app/_rsibench_gate."""
    pkg_root = Path(__file__).resolve().parents[1]
    gate_file = pkg_root / "counterfactual_gate.py"
    parser_file = pkg_root / "submission_parser.py"
    if not gate_file.is_file() or not parser_file.is_file():
        if required:
            raise RuntimeError(
                "causal mode requires counterfactual_gate.py and "
                "submission_parser.py in rsibench package"
            )
        return
    await environment.exec(
        command="mkdir -p /app/_rsibench_gate && : > /app/_rsibench_gate/__init__.py",
        user="root",
    )
    await environment.upload_file(
        gate_file, "/app/_rsibench_gate/counterfactual_gate.py"
    )
    await environment.upload_file(
        parser_file, "/app/_rsibench_gate/submission_parser.py"
    )

#: Where the meta-agent edits the task-agent harness inside the container.
_EDIT_SURFACE = "/app/task-agent-harness"
#: Tag pinned on the proposal baseline commit: diff against baseline, not HEAD.
_PROPOSAL_BASELINE_TAG = "rsibench-proposal-baseline"
_META_WORKSPACE_PATH = "/app/meta_workspace"
_SOURCE_EDIT_SURFACE = "/app/pi-source-candidate"
_SOURCE_BASELINE_TAG = "rsibench-source-baseline"
_SOURCE_EVIDENCE_PATH = "/app/pi-source-evidence"
_REVIEW_CURRENT = "/app/review-current"
_REVIEW_CANDIDATE = "/app/review-candidate"
_REVIEW_OUTPUT = "/app/review-output"
#: Default harness-improving task-package location (overridable via cfg).
_DEFAULT_TASK_PKG = "rsibench/runtime/harbor/harness-improving"
_TIME_BUDGET_EVENTS_PATH = "/logs/agent/meta-time-budget-events.jsonl"
_PI_META_TIME_BUDGET_EXTENSION = "/app/.pi/extensions/rsibench-meta-time-budget.ts"
_PI_SOURCE_TIME_BUDGET_EXTENSION = "/tmp/rsibench-meta-time-budget.ts"

_PI_SOURCE_NO_FINAL_CONTINUATION = (
    "SUBMISSION REJECTED BY THE CONTROLLER (REPAIR-ONLY FEEDBACK): {error}\n"
    "Continue the same Pi session and cumulative worktree. Do not restart the edit. "
    "This schema/no-final/no-diff controller error is not downstream task evidence: "
    "never cite it as failure_evidence, root cause, mechanism, or a predicted task "
    "fix. Preserve the valid training-trajectory causal objective. Before returning, "
    "verify that the cumulative worktree actually contains the claimed change; if you "
    "have not edited it yet, use edit/write now. "
    "Read /app/pi-source-evidence/response.schema.json, which is the authoritative "
    "response contract. Return ONLY one corrected JSON object satisfying that exact "
    "schema. Do not add controller-owned fields or reuse obsolete fields. Submit "
    "before the shared deadline."
)
_PI_SOURCE_COUNTERFACTUAL_PROMPT = """COUNTERFACTUAL EVIDENCE FILE PHASE.
You have normal read/edit/write tools. Before changing the candidate implementation,
write the required evidence artifact directly to
/logs/agent/counterfactual-findings.json. Read the layered training analysis index,
overview, and the detail plus raw successful and failed trajectories for EVERY task
listed in refresh_tasks in /app/pi-source-evidence/counterfactual-contract.json. On
the first round refresh_tasks contains every non-all-pass task, ordered with mixed
tasks first and zero-pass tasks second. carried_findings are
controller-validated cross-round evidence: they are already present in the output
file and must remain field-for-field unchanged. For each refresh task,
identify the causally critical failed action or judgment, its external-verifier
consequence, and a concrete counterfactual that could have changed that task's
outcome. For a mixed task, also explain what the cited passing repeat did
differently. For a zero-pass task, state that no same-task success exists and use
the verifier plus failed action/observation sequence instead. The first syntactic
divergence is only a navigation aid.

Use write or edit to create exactly this JSON object in that file:
{"schema_version":1,"findings":[{"task_id":"...","failure_repeat":0,
"pass_repeat":1,"wrong_action":"action_NN: concrete action or judgment",
"verifier_consequence":"...","pass_difference":"...",
"counterfactual":"..."}]}
Preserve every carried finding, add exactly one finding for every refresh task, and
finish with exactly one finding for every required task and no other task. This artifact
records evidence only; it must not name or select the module to edit. After the file
is complete, end this phase with a brief confirmation. The controller will validate
the file, archive this analysis session, and start a fresh Direct editing session that
receives the validated artifact by its exact path. Do not select or edit a mechanism
in this findings session.

The contract's eligible_target_tasks is the frozen non-all-pass target surface for
the whole evolution round. required_tasks uses the same mixed-first, zero-pass-second
order, so the initial findings file prepares both phases. Candidate selection must
prioritize a mixed task while any mixed task remains; later candidate iterations can
then move directly to the prepared zero-pass findings. Only the targets you currently
declare are validated before acceptance. After a candidate is accepted, the controller
reruns the remaining mixed tasks on the new accepted harness and refreshes their
findings for the next evolution round; zero-pass tasks are not automatically rerun.

For a task whose successful_repeats list is non-empty, pass_repeat must name one of
those repeats and pass_difference must describe what it did differently. For every
task whose successful_repeats list is empty, write pass_repeat as JSON null and use
pass_difference to state that no same-task success exists, then ground the
counterfactual in the external verifier and the failed action/observation sequence.
"""

_SHARED_FINDINGS_PROMPT = """
CAUSAL FINDINGS PHASE. This is a separate evidence-analysis session. Read
/app/meta_workspace/causal-contract.json and the raw TRAIN trajectories under
/app/meta_workspace/archive. Write /logs/agent/counterfactual-findings.json with
exactly the schema and task coverage required by that contract. Every finding
must identify a concrete failed action_NN, its verifier consequence, the
same-task passing difference when one exists, and a falsifiable counterfactual.
Do not edit the harness, select a module, or propose an implementation. End after
the findings artifact is complete; the controller validates it before starting a
fresh editing session.
"""

_SHARED_CAUSAL_EDIT_PROMPT = """
CAUSAL CONTROLLER TREATMENT. This is a fresh editing session, not a continuation
of the findings conversation. First read the controller-validated artifact at
/logs/agent/counterfactual-findings.json and the frozen contract at
/app/meta_workspace/causal-contract.json. Use those files as the evidence basis;
do not redo or invent findings from hidden conversation state. Choose one or more
target_task_ids from eligible_target_tasks (prioritize a mixed task when the
contract contains one), and write
/logs/agent/causal-manifest.json as exactly:
{"schema_version":1,"target_task_ids":["..."],"prediction":"...",
 "failure_evidence":["task=<id>; failure_repeat=<n>; action=action_NN; ..."]}
Then edit the harness. The controller will reject the candidate before rollout
validation if either artifact is missing or invalid.
Do not use held-out TEST evidence; none is mounted.
"""

_TRAJECTORY_FIRST_PROMPT = """
TRAJECTORY-FIRST EDITING REQUIREMENT. Do not edit any harness or source file
until you have inspected the frozen TRAIN evidence. First inventory the failed
tasks. Whenever any task has both passing and failing repeats, prioritize one of
those mixed tasks and read at least one complete passing rollout and one complete
failing rollout for that same task, including tool arguments, observations, and
the external-verifier outcome. Cite their exact artifact paths and identify the
specific action or judgment where the outcomes diverged before choosing an edit.
Only when no mixed task exists may you begin from zero-pass tasks, grounded in
their full failed rollout and verifier evidence. Aggregate scores, summaries, and
final-error text alone are insufficient evidence for an edit. Multiple edits are
allowed when independently supported; do not force unrelated failures into one
mechanism. Held-out TEST artifacts are unavailable and must not be requested.
"""

_PI_TIME_BUDGET_EXTENSION_TS = """import { execFileSync } from "node:child_process";

const TIME_BUDGET_SCRIPT = "/app/meta-workbench/scripts/time_budget.py";

function pollReminder(): string | null {
  try {
    const out = execFileSync("python3", [TIME_BUDGET_SCRIPT], {
      encoding: "utf-8",
      timeout: 5000,
    }).trim();
    return out || null;
  } catch {
    return null;
  }
}

export default function metaTimeBudgetExtension(pi: any): void {
  const timers = new Set<ReturnType<typeof setTimeout>>();

  const deliver = () => {
    const msg = pollReminder();
    if (msg && typeof pi.sendUserMessage === "function") {
      pi.sendUserMessage(msg, { deliverAs: "steer" });
    }
  };

  pi.on("session_start", () => {
    const rawBudget = Number(process.env.RSIBENCH_META_BUDGET_SECONDS || "0");
    if (!Number.isFinite(rawBudget) || rawBudget <= 0) return;
    pollReminder();
    for (const frac of [0.5, 0.7, 0.9]) {
      const delay = Math.max(0, Math.floor(rawBudget * 1000 * frac));
      const timer = setTimeout(() => {
        timers.delete(timer);
        deliver();
      }, delay);
      timers.add(timer);
      timer.unref?.();
    }
  });

  pi.on("turn_end", () => {
    deliver();
  });

  pi.on("session_shutdown", () => {
    for (const timer of timers) clearTimeout(timer);
    timers.clear();
  });
}
"""


def _apply_meta_time_budget_env(
    env: dict[str, str],
    budget_seconds: float | None,
    *,
    started_epoch_ms: int | None = None,
    deadline_epoch_ms: int | None = None,
) -> None:
    """Populate 50%/70%/90% time-budget env vars for all Meta-agent runtimes."""
    if budget_seconds is None or budget_seconds <= 0:
        return
    env["RSIBENCH_META_BUDGET_SECONDS"] = str(float(budget_seconds))
    env["RSIBENCH_META_TIME_BUDGET_EVENTS"] = _TIME_BUDGET_EVENTS_PATH
    now_ms = int(time.time() * 1000)
    start_ms = started_epoch_ms if started_epoch_ms is not None else now_ms
    end_ms = (
        deadline_epoch_ms
        if deadline_epoch_ms is not None
        else start_ms + max(1, int(float(budget_seconds) * 1000))
    )
    env["RSIBENCH_META_STARTED_EPOCH_MS"] = str(start_ms)
    env["RSIBENCH_META_DEADLINE_EPOCH_MS"] = str(end_ms)


def _shared_runtime_files(harness_dir: Path | str) -> dict[str, bytes]:
    """Return the accepted harness bytes at their Task runtime paths."""
    root = Path(harness_dir)
    layout = HarnessLayout.from_dir(root)
    workspace = root / "workspace"
    if not workspace.is_dir():
        workspace = root
    files: dict[str, bytes] = {}
    for path in sorted(item for item in workspace.rglob("*") if item.is_file()):
        if "__pycache__" in path.parts:
            continue
        files[path.relative_to(workspace).as_posix()] = path.read_bytes()
    if layout.agent == "pi":
        source_code = root / "source_code"
        if source_code.is_dir():
            for path in sorted(
                item for item in source_code.rglob("*") if item.is_file()
            ):
                if "__pycache__" in path.parts:
                    continue
                relative = path.relative_to(source_code).as_posix()
                files[f"source_code/{relative}"] = path.read_bytes()

    return files


def _harness_sha256(harness_dir: Path | str) -> str:
    """Hash the exact accepted files loaded by the shared Task wrapper."""
    digest = hashlib.sha256()
    for relative, content in sorted(_shared_runtime_files(harness_dir).items()):
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(content)
        digest.update(b"\0")
    return digest.hexdigest()


def _shared_runtime_manifest(harness_dir: Path | str) -> dict[str, Any]:
    files = _shared_runtime_files(harness_dir)
    return {
        "schema_version": 1,
        "runtime_harness_sha256": _harness_sha256(harness_dir),
        "files": [
            {
                "path": relative,
                "sha256": hashlib.sha256(content).hexdigest(),
            }
            for relative, content in sorted(files.items())
        ],
    }


def _mount_pi_toolchain_for_meta(
    cfg: RunConfig, env: dict[str, str], mounts: list[dict[str, Any]]
) -> str | None:
    """Expose the pinned official Pi + Node 22 runtime to the meta workbench."""
    if _hb.uses_unmounted_sandbox(cfg):
        env["RSIBENCH_PI_PACKAGE_ROOT"] = (
            "/opt/rsibench-pi/node_modules/@earendil-works/pi-coding-agent"
        )
        env["RSIBENCH_PI_NODE_EXECUTABLE"] = "/opt/rsibench-node/bin/node"
        env["PI_OFFLINE"] = "1"
        return None

    package_value = str(cfg.pi_package_root or "").strip()
    package_root = Path(package_value).resolve() if package_value else None
    if package_root is None or not (package_root / "dist" / "cli.js").is_file():
        return f"official Pi package root is missing or incomplete: {package_value}"
    try:
        requested_node = str(cfg.pi_source_node_executable or "node").strip()
        node_executable = resolve_pi_node_executable(
            package_root, requested=requested_node
        )
    except PiResourceInfrastructureError as exc:
        return f"official Pi Node runtime is unavailable: {exc}"
    node_path = Path(node_executable)
    if not node_path.is_file():
        return f"official Pi Node runtime is missing: {node_path}"
    if len(package_root.parents) < 4:
        return f"official Pi package root has an invalid layout: {package_root}"
    mount_root = package_root.parents[3]
    env["RSIBENCH_PI_PACKAGE_ROOT"] = str(package_root)
    env["RSIBENCH_PI_NODE_EXECUTABLE"] = str(node_path)
    mounts.append(
        {
            "type": "bind",
            "source": str(mount_root),
            "target": str(mount_root),
            "read_only": True,
        }
    )
    if not node_path.is_relative_to(mount_root):
        node_root = node_path.parents[1]
        mounts.append(
            {
                "type": "bind",
                "source": str(node_root),
                "target": str(node_root),
                "read_only": True,
            }
        )
    return None


def _make_rsibench_meta_cls(agent: str) -> type:
    """Add the Meta role to the exact RSIBench Task Agent wrapper."""
    from .harbor_task_agent import (
        _make_rsibench_claude_code_cls,
        _make_rsibench_codex_cls,
        _make_rsibench_pi_cls,
    )

    factories = {
        "claude-code": _make_rsibench_claude_code_cls,
        "codex": _make_rsibench_codex_cls,
        "pi": _make_rsibench_pi_cls,
    }
    factory = factories.get(agent)
    if factory is None:
        raise ValueError(f"unsupported meta-agent: {agent}")
    BaseAgent = factory()
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext

    class RSIBenchMetaAgent(BaseAgent):
        """A coding-agent CLI editing the task-agent harness."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            src = kwargs.pop("rsibench_task_agent_dir", None)
            self._rsibench_task_agent_dir = Path(src) if src else None
            source_candidate = kwargs.pop("rsibench_source_candidate_dir", None)
            self._rsibench_source_candidate_dir = (
                Path(source_candidate) if source_candidate else None
            )
            source_evidence = kwargs.pop("rsibench_source_evidence_dir", None)
            self._rsibench_source_evidence_dir = (
                Path(source_evidence) if source_evidence else None
            )
            source_session = kwargs.pop("rsibench_source_session_dir", None)
            self._rsibench_source_session_dir = (
                Path(source_session) if source_session else None
            )
            source_findings = kwargs.pop(
                "rsibench_source_counterfactual_findings", None
            )
            self._rsibench_source_counterfactual_findings = (
                Path(source_findings) if source_findings else None
            )
            self._rsibench_source_resume_session = bool(
                kwargs.pop("rsibench_source_resume_session", False)
            )
            self._rsibench_source_review_mode = bool(
                kwargs.pop("rsibench_source_review_mode", False)
            )
            self._rsibench_source_prompt = str(
                kwargs.pop("rsibench_source_prompt", "") or ""
            )
            source_stop_hook = kwargs.pop("rsibench_source_stop_hook", None)
            self._rsibench_source_stop_hook = (
                Path(source_stop_hook) if source_stop_hook else None
            )
            self._rsibench_source_deadline_epoch_ms = int(
                kwargs.pop("rsibench_source_deadline_epoch_ms", 0) or 0
            )
            self._rsibench_source_max_repair_attempts = max(
                1,
                int(kwargs.pop("rsibench_source_max_repair_attempts", 3) or 3),
            )
            npm_cache_artifact = kwargs.pop(
                "rsibench_pi_npm_cache_artifact", None
            )
            self._rsibench_pi_npm_cache_artifact = (
                Path(npm_cache_artifact) if npm_cache_artifact else None
            )
            meta_workspace = kwargs.pop("rsibench_meta_workspace_dir", None)
            self._rsibench_meta_workspace_dir = (
                Path(meta_workspace) if meta_workspace else None
            )
            self._rsibench_review_mode = bool(
                kwargs.pop("rsibench_review_mode", False)
            )
            candidate = kwargs.pop("rsibench_candidate_dir", None)
            self._rsibench_candidate_dir = Path(candidate) if candidate else None
            workbench = kwargs.pop("rsibench_workbench_dir", None)
            self._rsibench_workbench_dir = Path(workbench) if workbench else None
            self._rsibench_workbench_sha256 = str(
                kwargs.pop("rsibench_workbench_sha256", "")
            )
            self._rsibench_meta_mechanism_gate = bool(
                kwargs.pop("rsibench_meta_mechanism_gate", False)
            )
            self._rsibench_causal_mode = bool(
                kwargs.pop("rsibench_causal_mode", False)
            )
            self._rsibench_shared_runtime_sha256 = str(
                kwargs.pop("rsibench_shared_runtime_sha256", "")
            )
            self._rsibench_shared_runtime_manifest = kwargs.pop(
                "rsibench_shared_runtime_manifest", None
            )
            self._rsibench_meta_workspace_sha256 = str(
                kwargs.pop("rsibench_meta_workspace_sha256", "")
            )
            self._rsibench_edit_surface = kwargs.pop("rsibench_edit_surface", None)
            kwargs["rsibench_harness_dir"] = src
            kwargs["rsibench_capture"] = False
            self._rsibench_target_agent: str | None = None
            super().__init__(*args, **kwargs)

        async def _install_time_budget_hooks(
            self, environment: BaseEnvironment, workbench: MetaWorkbench
        ) -> None:
            """Install 50%/70%/90% time-budget hooks for Claude Code, Codex, and Pi."""
            if agent == "claude-code":
                await environment.exec(
                    command="mkdir -p /app/.claude", user="root"
                )
                await environment.upload_file(
                    workbench.settings, "/app/.claude/settings.json"
                )
                return

            if agent == "codex":
                hook_entry = json.dumps(
                    {
                        "type": "command",
                        "command": "python3 /app/meta-workbench/scripts/time_budget.py --hook",
                        "timeout": 10,
                    }
                )
                merge_script = (
                    "import json, pathlib; "
                    "p = pathlib.Path('/app/.codex/hooks.json'); "
                    "p.parent.mkdir(parents=True, exist_ok=True); "
                    "data = json.loads(p.read_text()) if p.is_file() else {'hooks': {}}; "
                    "hooks = data.setdefault('hooks', {}); "
                    "post = hooks.setdefault('PostToolUse', []); "
                    f"post.append({{'hooks': [{hook_entry}]}}); "
                    "p.write_text(json.dumps(data, indent=2) + '\\n'); "
                    "cfg = pathlib.Path('/app/.codex/config.toml'); "
                    "txt = cfg.read_text() if cfg.is_file() else ''; "
                    "cfg.write_text(txt.rstrip() + '\\n\\n[features]\\ncodex_hooks = true\\n') "
                    "if 'codex_hooks' not in txt else None"
                )
                await environment.exec(
                    command=f"python3 -c {shlex.quote(merge_script)}",
                    user="root",
                )
                return

            if agent == "pi":
                await environment.exec(
                    command=(
                        "mkdir -p /app/.pi/extensions && "
                        f"printf %s {shlex.quote(_PI_TIME_BUDGET_EXTENSION_TS)} "
                        f"> {_PI_META_TIME_BUDGET_EXTENSION} && "
                        f"cp {_PI_META_TIME_BUDGET_EXTENSION} "
                        f"{_PI_SOURCE_TIME_BUDGET_EXTENSION}"
                    ),
                    user="root",
                )

        async def _reset_runtime_time_budget_clock(
            self, environment: BaseEnvironment
        ) -> None:
            """Anchor the 50%/70%/90% time-budget state when agent execution starts."""
            env = getattr(self, "_extra_env", None) or {}
            raw_budget = str(env.get("RSIBENCH_META_BUDGET_SECONDS", "") or "").strip()
            if not raw_budget:
                return
            try:
                budget_sec = float(raw_budget)
            except ValueError:
                return
            if budget_sec <= 0:
                return
            now_ms = int(time.time() * 1000)
            env["RSIBENCH_META_STARTED_EPOCH_MS"] = str(now_ms)
            env["RSIBENCH_META_DEADLINE_EPOCH_MS"] = str(
                now_ms + max(1, int(budget_sec * 1000))
            )
            state_payload = json.dumps({"started_at": time.time(), "fired": []})
            await environment.exec(
                command=(
                    f"printf %s {shlex.quote(state_payload)} "
                    "> /tmp/rsibench-meta-time-budget.json"
                ),
                user="root",
            )

        async def setup(self, environment: BaseEnvironment) -> None:
            await super().setup(environment)
            await self._inject(environment)

        async def _inject(self, environment: BaseEnvironment) -> None:
            async def upload_harness(src: Path | None, target: str) -> None:
                await environment.exec(
                    command=f"mkdir -p {shlex.quote(target)}", user="root"
                )
                if src is None or not src.is_dir():
                    return
                try:
                    layout = HarnessLayout.from_dir(src)
                except ValueError:
                    await environment.upload_dir(src, target)
                else:
                    self._rsibench_target_agent = layout.agent
                    for root_name in layout.meta_visible_roots:
                        visible = src / root_name
                        if visible.is_dir():
                            await environment.upload_dir(
                                visible, f"{target}/{root_name}"
                            )

            async def upload_target_workbench(target_agent: str) -> MetaWorkbench:
                workbench_dir = self._rsibench_workbench_dir
                if workbench_dir is None:
                    raise RuntimeError("frozen meta workbench directory is required")
                workbench = MetaWorkbench.load(workbench_dir)
                workbench.assert_hash(self._rsibench_workbench_sha256)
                for source, target in workbench.container_uploads(agent=target_agent):
                    await environment.exec(
                        command=f"mkdir -p {shlex.quote(str(Path(target).parent))}",
                        user="root",
                    )
                    await environment.upload_file(source, target)
                return workbench

            if self._rsibench_source_candidate_dir is not None:
                await environment.exec(
                    command=(
                        f"rm -rf {_SOURCE_EDIT_SURFACE} {_SOURCE_EVIDENCE_PATH}; "
                        f"mkdir -p {_SOURCE_EDIT_SURFACE} {_SOURCE_EVIDENCE_PATH}"
                    ),
                    user="root",
                )
                await environment.upload_dir(
                    self._rsibench_source_candidate_dir, _SOURCE_EDIT_SURFACE
                )
                self._rsibench_target_agent = "pi"
                workbench = await upload_target_workbench("pi")
                await self._install_time_budget_hooks(environment, workbench)
                if not self._rsibench_source_review_mode:
                    candidate_check = (
                        Path(__file__).resolve().parents[1]
                        / "runtime"
                        / "meta-workbench"
                        / "scripts"
                        / "candidate_check.py"
                    )
                    await environment.upload_file(
                        candidate_check, "/app/rsibench-source-candidate-check.py"
                    )
                    cache_artifact = self._rsibench_pi_npm_cache_artifact
                    if cache_artifact is None or not cache_artifact.is_file():
                        raise RuntimeError(
                            "pinned Pi npm-cache artifact is required for in-sandbox "
                            "candidate validation"
                        )
                    await environment.upload_file(
                        cache_artifact, "/tmp/rsibench-pi-npm-cache.tar.gz"
                    )
                    unpacked = await environment.exec(
                        command=(
                            "rm -rf /opt/rsibench-pi-npm-cache; "
                            "mkdir -p /opt/rsibench-pi-npm-cache; "
                            "tar -xf /tmp/rsibench-pi-npm-cache.tar.gz "
                            "--strip-components=1 -C /opt/rsibench-pi-npm-cache; "
                            "chmod -R a+rX /opt/rsibench-pi-npm-cache; "
                            "rm -f /tmp/rsibench-pi-npm-cache.tar.gz"
                        ),
                        user="root",
                    )
                    if unpacked.return_code != 0:
                        detail = (
                            unpacked.stderr
                            or unpacked.stdout
                            or "unknown npm-cache extraction error"
                        ).strip()
                        raise RuntimeError(
                            "could not prepare pinned Pi npm cache in Meta sandbox: "
                            + detail
                        )
                if (
                    self._rsibench_source_evidence_dir is not None
                    and self._rsibench_source_evidence_dir.is_dir()
                ):
                    await environment.upload_dir(
                        self._rsibench_source_evidence_dir, _SOURCE_EVIDENCE_PATH
                    )
                if (
                    self._rsibench_source_stop_hook is not None
                    and self._rsibench_source_stop_hook.is_file()
                ):
                    await environment.upload_file(
                        self._rsibench_source_stop_hook,
                        "/app/rsibench-meta-stop-hook.ts",
                    )
                if (
                    self._rsibench_source_session_dir is not None
                    and self._rsibench_source_session_dir.is_dir()
                ):
                    await environment.exec(
                        command="mkdir -p /logs/agent/pi/sessions", user="root"
                    )
                    await environment.upload_dir(
                        self._rsibench_source_session_dir,
                        "/logs/agent/pi/sessions",
                    )
                    await environment.exec(
                        command="chown -R agent:agent /logs/agent/pi/sessions",
                        user="root",
                    )
                if (
                    self._rsibench_source_counterfactual_findings is not None
                    and self._rsibench_source_counterfactual_findings.is_file()
                ):
                    await environment.upload_file(
                        self._rsibench_source_counterfactual_findings,
                        "/logs/agent/counterfactual-findings.json",
                    )
                await _upload_counterfactual_gate_package(environment, required=False)
                await environment.exec(
                    command=(
                        f"rm -rf {_SOURCE_EDIT_SURFACE}/.git; "
                        f"chown -R agent:agent {_SOURCE_EDIT_SURFACE}; "
                        f"chmod -R a-w {_SOURCE_EVIDENCE_PATH}; "
                        "rm -rf /app/.pi /app/AGENTS.md /app/CLAUDE.md; "
                        "printf %s 'RSIBench Pi source Meta-agent. Follow the "
                        "controller instruction exactly. Edit only "
                        f"{_SOURCE_EDIT_SURFACE}.\n' > /app/AGENTS.md"
                    ),
                    user="root",
                )
                if self._rsibench_source_review_mode:
                    await environment.exec(
                        command=f"chmod -R a-w {_SOURCE_EDIT_SURFACE}", user="root"
                    )
                return

            if self._rsibench_review_mode:
                await upload_harness(self._rsibench_task_agent_dir, _REVIEW_CURRENT)
                await upload_harness(self._rsibench_candidate_dir, _REVIEW_CANDIDATE)
                await environment.exec(
                    command=(
                        f"mkdir -p {_REVIEW_OUTPUT} && "
                        f"chown -R agent:agent {_REVIEW_OUTPUT} && "
                        f"for d in {_REVIEW_CURRENT} {_REVIEW_CANDIDATE}; do "
                        "git -C $d init -q && git -C $d add -A && "
                        "git -C $d -c user.email=r@r -c user.name=r commit -q "
                        "-m review-baseline; chmod -R a-w $d; done"
                    ),
                    user="root",
                )
            else:
                await upload_harness(self._rsibench_task_agent_dir, _EDIT_SURFACE)

            meta_workspace = self._rsibench_meta_workspace_dir
            if meta_workspace is not None and meta_workspace.is_dir():
                await environment.upload_dir(meta_workspace, _META_WORKSPACE_PATH)
            await environment.exec(
                command=f"mkdir -p {shlex.quote(_META_WORKSPACE_PATH)}",
                user="root",
            )
            target_agent = self._rsibench_target_agent
            if target_agent not in {"claude-code", "codex", "pi"}:
                raise RuntimeError(
                    f"could not resolve task-agent harness type: {target_agent!r}"
                )
            context = {
                "agent": self._rsibench_target_agent,
                "meta_runtime": {
                    "mode": "shared",
                    "agent": agent,
                    "harness_sha256": self._rsibench_shared_runtime_sha256,
                    "role_overlay": "frozen-meta-workbench",
                },
                "editable_roots": ["workspace"],
                "task_agent_harness": _EDIT_SURFACE,
                "shared_modules": {
                    "contract": "/app/meta_workspace/shared-module-contract.json",
                    "module_ids": [
                        "SHARED_PROMPT",
                        "SHARED_RULES",
                        "SHARED_SKILLS",
                        "SHARED_HOOKS",
                        "SHARED_MCP",
                        "SHARED_WORKFLOW",
                    ],
                    "ablation": "run_only_when_full_differs_from_a0",
                    **(
                        {
                            "edit_surface_restricted_to": sorted(
                                self._rsibench_edit_surface
                            ),
                            "edit_surface_statement": (
                                "the editable surface for this experiment is "
                                "restricted to "
                                + ", ".join(sorted(self._rsibench_edit_surface))
                                + "; every round's edit must stay within it"
                            ),
                        }
                        if self._rsibench_edit_surface is not None
                        else {}
                    ),
                },
                "pi": {
                    "skill_root": "workspace/.pi/skills/<name>/SKILL.md",
                    "module_contract": "/app/meta_workspace/shared-module-contract.json",
                    "prompt": "workspace/.pi/APPEND_SYSTEM.md",
                    "fixed_extension_manifest": "workspace/.pi/extensions/rsibench/package.json",
                    "shared_entrypoints": {
                        "SHARED_HOOKS": "workspace/.pi/extensions/hooks/index.ts",
                        "SHARED_MCP": "workspace/.pi/extensions/mcp/index.ts",
                    },
                    "developer_docs": "/app/meta-workbench/docs/pi/overview.md",
                }
                if self._rsibench_target_agent == "pi"
                else None,
            }
            context_text = json.dumps(context, ensure_ascii=True, indent=2) + "\n"
            await environment.exec(
                command=(
                    f"printf %s {shlex.quote(context_text)} > "
                    f"{_META_WORKSPACE_PATH}/harness-context.json"
                ),
                user="root",
            )
            if meta_workspace is not None and meta_workspace.is_dir():
                await environment.exec(
                    command=f"chmod -R a-w {shlex.quote(_META_WORKSPACE_PATH)}",
                    user="root",
                )
            workbench = await upload_target_workbench(target_agent)
            if self._rsibench_causal_mode and not self._rsibench_review_mode:
                await _upload_counterfactual_gate_package(environment, required=True)

            evidence_sha = self._rsibench_meta_workspace_sha256
            if evidence_sha:
                evidence_check = await environment.exec(
                    command=(
                        "python3 /app/meta-workbench/scripts/meta_workspace_check.py "
                        "--workspace /app/meta_workspace "
                        f"--expected-sha256 {shlex.quote(evidence_sha)} "
                        "--output /logs/agent/meta-workspace-preflight.json"
                    ),
                    user="root",
                )
                if evidence_check.return_code != 0:
                    detail = (
                        evidence_check.stderr
                        or evidence_check.stdout
                        or "unknown evidence mismatch"
                    ).strip()
                    raise RuntimeError(
                        "Meta workspace upload verification failed: " + detail
                    )

            filtered_contract = json.dumps(
                shared_module_contract_json(
                    target_agent, modules=self._rsibench_edit_surface
                ),
                ensure_ascii=True,
                indent=2,
            ) + "\n"
            await environment.exec(
                command=(
                    f"printf %s {shlex.quote(filtered_contract)} > "
                    f"{_META_WORKSPACE_PATH}/shared-module-contract.json"
                ),
                user="root",
            )

            manifest = self._rsibench_shared_runtime_manifest
            if not isinstance(manifest, dict):
                raise RuntimeError("shared Task runtime manifest is required")
            with tempfile.NamedTemporaryFile(
                "w", suffix="_shared_runtime.json", delete=False, encoding="utf-8"
            ) as handle:
                json.dump(manifest, handle)
                manifest_path = Path(handle.name)
            try:
                await environment.upload_file(
                    manifest_path, "/tmp/rsibench-shared-runtime.json"
                )
            finally:
                manifest_path.unlink(missing_ok=True)
            verified = await environment.exec(
                command=(
                    "python3 /app/meta-workbench/scripts/shared_runtime_check.py "
                    "--root /app --manifest /tmp/rsibench-shared-runtime.json "
                    "--output /logs/agent/shared-meta-runtime.json "
                    f"--agent {shlex.quote(agent)}"
                ),
                user="root",
            )
            if verified.return_code != 0:
                detail = (
                    verified.stderr or verified.stdout or "unknown runtime mismatch"
                ).strip()
                raise RuntimeError(f"shared Task runtime verification failed: {detail}")

            role_prompt = "/app/CLAUDE.md" if agent == "claude-code" else "/app/AGENTS.md"
            await environment.upload_file(workbench.agent_md, role_prompt)
            await self._install_time_budget_hooks(environment, workbench)
            await environment.exec(
                command="chmod -R a-w /app/meta-workbench 2>/dev/null || true",
                user="root",
            )

        async def _verify_claude_meta_reads(self, environment: BaseEnvironment) -> None:
            if agent != "claude-code":
                return
            target_skills = {
                "pi": "pi-resource-engineering",
                "claude-code": "claude-harness-engineering",
                "codex": "codex-harness-engineering",
            }
            target_skill = target_skills[self._rsibench_target_agent]
            arguments = [
                "python3",
                "/app/meta-workbench/scripts/meta_runtime_check.py",
                "--trace",
                "/logs/agent/claude-code.txt",
            ]
            required_paths = [
                "/app/meta-workbench/AGENT.md",
                "/app/meta_workspace/harness-context.json",
                "/app/meta_workspace/AGENT.md",
                "/app/meta_workspace/ledger.jsonl",
                "/app/meta_workspace/meta-history.jsonl",
                "/app/meta-workbench/skills/trajectory-diagnosis/SKILL.md",
                "/app/meta-workbench/skills/proposal-verification/SKILL.md",
                f"/app/meta-workbench/skills/{target_skill}/SKILL.md",
                f"/app/meta-workbench/docs/{self._rsibench_target_agent}/overview.md",
            ]
            for path in required_paths:
                arguments.extend(("--required-read", path))
            result = await environment.exec(command=shlex.join(arguments))
            if result.return_code != 0:
                detail = (result.stderr or result.stdout or "unknown error").strip()
                raise RuntimeError(
                    "Claude Code did not read the frozen Meta role resources: "
                    + detail
                )

        async def _verify_proposal_checks(
            self, environment: BaseEnvironment
        ) -> None:
            """Independently rerun frozen checks for every nonempty proposal."""
            target_agent = self._rsibench_target_agent
            if target_agent not in {"claude-code", "codex", "pi"}:
                raise RuntimeError(
                    f"unsupported task-agent proposal target: {target_agent!r}"
                )
            surface = shlex.quote(_EDIT_SURFACE)
            staged = await environment.exec(command=f"git -C {surface} add -A")
            if staged.return_code != 0:
                raise RuntimeError(
                    "could not stage Meta proposal for verification: "
                    + (staged.stderr or staged.stdout or "unknown git error").strip()
                )
            changed = await environment.exec(
                command=(
                    f"git -C {surface} diff --cached --quiet --exit-code "
                    f"$(git -C {surface} rev-parse -q --verify "
                    f"{_PROPOSAL_BASELINE_TAG} >/dev/null && "
                    f"echo {_PROPOSAL_BASELINE_TAG})"
                )
            )
            if changed.return_code == 0:
                raise RuntimeError(
                    "AgentCapabilityError: mandatory Meta proposal is empty"
                )
            if changed.return_code != 1:
                raise RuntimeError(
                    "could not inspect staged Meta proposal: "
                    + (changed.stderr or changed.stdout or "unknown git error").strip()
                )

            checks = [
                (
                    "diff-scope",
                    "python3 /app/meta-workbench/scripts/diff_scope_check.py "
                    f"--repo {_EDIT_SURFACE} --agent {target_agent}",
                ),
                (
                    "proposal-guard",
                    "python3 /app/meta-workbench/scripts/proposal_guard.py "
                    f"--agent {target_agent} --harness {_EDIT_SURFACE}",
                ),
                (
                    "candidate-attestation",
                    "python3 /app/meta-workbench/scripts/candidate_check.py "
                    f"--agent {target_agent} --harness {_EDIT_SURFACE} "
                    "--output /logs/agent/candidate-self-check.json "
                    "--verify-attestation",
                ),
                (
                    "candidate-independent",
                    "python3 /app/meta-workbench/scripts/candidate_check.py "
                    f"--agent {target_agent} --harness {_EDIT_SURFACE} "
                    "--output /logs/agent/candidate-external-check.json",
                ),
            ]
            for name, check in checks:
                output = f"/logs/agent/proposal-check-{name}.txt"
                result = await environment.exec(
                    command=(
                        "mkdir -p /logs/agent; "
                        f"{check} > {output} 2>&1; "
                        f"status=$?; cat {output}; exit $status"
                    )
                )
                if result.return_code != 0:
                    detail = (
                        result.stderr or result.stdout or f"{name} exited nonzero"
                    ).strip()
                    raise RuntimeError(
                        "AgentCapabilityError: "
                        f"Meta proposal {name} check failed: {detail}"
                    )

        async def run(
            self, instruction: str, environment: BaseEnvironment, context: AgentContext
        ) -> None:
            await self._reset_runtime_time_budget_clock(environment)
            if self._rsibench_source_candidate_dir is not None:
                surface = shlex.quote(_SOURCE_EDIT_SURFACE)
                if not self._rsibench_source_review_mode:
                    await environment.exec(
                        command=(
                            f"cd {surface} && git init -q && git add -A && "
                            "git -c user.email=r@r -c user.name=r commit -q "
                            "-m rsibench-source-meta-baseline && "
                            f"git tag -f {_SOURCE_BASELINE_TAG}"
                        ),
                        user="root",
                    )
                try:
                    if not self.model_name or "/" not in self.model_name:
                        raise ValueError(
                            "Pi source Meta model name must be provider/model"
                        )
                    provider, model = self.model_name.split("/", 1)
                    if self._rsibench_source_review_mode:
                        session_check = await environment.exec(
                            command=(
                                "find /logs/agent/pi/sessions -maxdepth 1 -type f "
                                "-name '*.jsonl' -size +0c -print -quit | grep -q ."
                            ),
                            user="root",
                        )
                        if session_check.return_code != 0:
                            raise RuntimeError(
                                "Pi source post-review requested without a restored "
                                "same-session checkpoint"
                            )
                        await environment.exec(
                            command=(
                                "mkdir -p /logs/agent; "
                                f"test -f /logs/agent/{self._OUTPUT_FILENAME} || "
                                f": > /logs/agent/{self._OUTPUT_FILENAME}; "
                                f"wc -c < /logs/agent/{self._OUTPUT_FILENAME} > "
                                "/logs/agent/pi-source-review-events-start-byte"
                            ),
                            user="root",
                        )
                        current_instruction = self._rsibench_source_prompt or instruction
                        continuation = 1
                        while True:
                            await self.exec_as_agent(
                                environment,
                                command=(
                                    ". ~/.nvm/nvm.sh; "
                                    "pi --print --mode json --session-dir "
                                    "/logs/agent/pi/sessions --continue --offline "
                                    "--approve --no-skills --no-prompt-templates "
                                    "--no-context-files --tools read,grep,find,ls "
                                    "--no-extensions "
                                    f"--provider {shlex.quote(provider)} "
                                    f"--model {shlex.quote(model)} "
                                    f"{shlex.quote(current_instruction)} "
                                    "2>&1 </dev/null | grep -v "
                                    "'\"type\":\"message_update\"' | stdbuf -oL tee -a "
                                    f"/logs/agent/{self._OUTPUT_FILENAME}"
                                ),
                            )
                            await environment.exec(
                                command=(
                                    "start=$(cat /logs/agent/"
                                    "pi-source-review-events-start-byte); "
                                    f"tail -c +$((start + 1)) /logs/agent/{self._OUTPUT_FILENAME} "
                                    "> /logs/agent/pi-source-review-events.jsonl"
                                ),
                                user="root",
                            )
                            checked = await environment.exec(
                                command=(
                                    "PYTHONPATH=/app python3 -m _rsibench_gate.counterfactual_gate "
                                    "--schema /app/pi-source-evidence/response.schema.json "
                                    "--events /logs/agent/pi-source-review-events.jsonl "
                                    "--output /logs/agent/pi-source-response.json"
                                ),
                                user="root",
                            )
                            if checked.return_code == 0:
                                break
                            detail = (
                                checked.stderr
                                or checked.stdout
                                or "post-review response did not satisfy schema"
                            ).strip()[-2000:]
                            deadline = self._rsibench_source_deadline_epoch_ms
                            if deadline and int(time.time() * 1000) >= deadline - 5000:
                                break
                            continuation += 1
                            current_instruction = (
                                "POST-REVIEW RESPONSE REJECTED BY THE CONTROLLER: "
                                + detail
                                + "\nContinue this same session. Re-read the staged "
                                "train-only evidence as needed and return ONLY corrected "
                                "post-review JSON. Do not edit candidate source."
                            )
                        return
                    if self._rsibench_source_stop_hook is not None:
                        extension = (
                            "--no-extensions --extension "
                            "/app/rsibench-meta-stop-hook.ts "
                        )
                    else:
                        extension = (
                            "--no-extensions --extension "
                            f"{_PI_SOURCE_TIME_BUDGET_EXTENSION} "
                        )
                    deadline = self._rsibench_source_deadline_epoch_ms
                    contract_path = (
                        "/app/pi-source-evidence/counterfactual-contract.json"
                    )
                    findings_path = "/logs/agent/counterfactual-findings.json"
                    required = await environment.exec(
                        command=(
                            "python3 -c "
                            + shlex.quote(
                                "import json,sys; "
                                f"value=json.load(open('{contract_path}')); "
                                "sys.exit(0 if value.get('required_tasks') else 3)"
                            )
                        ),
                        user="root",
                    )
                    diagnosis_continuation = 0
                    diagnosis_ran = False
                    findings_prevalidated = False
                    if (
                        self._rsibench_source_counterfactual_findings is not None
                        and self._rsibench_source_counterfactual_findings.is_file()
                    ):
                        prechecked = await environment.exec(
                            command=(
                                "PYTHONPATH=/app python3 -m _rsibench_gate.counterfactual_gate "
                                f"--contract {contract_path} "
                                f"--findings {findings_path} "
                                f"--output {findings_path}"
                            ),
                            user="root",
                        )
                        findings_prevalidated = prechecked.return_code == 0
                    if self._rsibench_source_resume_session:
                        session_check = await environment.exec(
                            command=(
                                "find /logs/agent/pi/sessions -maxdepth 1 -type f "
                                "-name '*.jsonl' -size +0c -print -quit | grep -q ."
                            ),
                            user="root",
                        )
                        if session_check.return_code != 0:
                            raise RuntimeError(
                                "Pi source Meta session resume requested but no "
                                "checkpointed session JSONL was restored"
                            )
                    elif required.return_code == 0 and not findings_prevalidated:
                        diagnosis_ran = True
                        diagnosis_instruction = _PI_SOURCE_COUNTERFACTUAL_PROMPT
                        while True:
                            resume = "--continue " if diagnosis_continuation else ""
                            append = "-a " if diagnosis_continuation else ""
                            await self.exec_as_agent(
                                environment,
                                command=(
                                    ". ~/.nvm/nvm.sh; "
                                    "pi --print --mode json --session-dir "
                                    "/logs/agent/pi/sessions "
                                    f"{resume}--offline --approve --no-skills "
                                    "--no-prompt-templates --no-context-files --tools "
                                    "read,edit,write,grep,find,ls,bash "
                                    "--no-extensions "
                                    f"--provider {shlex.quote(provider)} "
                                    f"--model {shlex.quote(model)} "
                                    f"{shlex.quote(diagnosis_instruction)} "
                                    "2>&1 </dev/null | grep -v "
                                    "'\"type\":\"message_update\"' | stdbuf -oL tee "
                                    f"{append}/logs/agent/{self._OUTPUT_FILENAME}"
                                ),
                            )
                            checked = await environment.exec(
                                command=(
                                    "PYTHONPATH=/app python3 -m _rsibench_gate.counterfactual_gate "
                                    f"--contract {contract_path} "
                                    f"--findings {findings_path} "
                                    f"--output {findings_path}"
                                ),
                                user="root",
                            )
                            if checked.return_code == 0:
                                break
                            detail = (
                                checked.stderr
                                or checked.stdout
                                or "counterfactual findings did not pass validation"
                            ).strip()[-2000:]
                            await environment.exec(
                                command=(
                                    "mkdir -p /logs/agent; printf '%s\\n' "
                                    f"{shlex.quote(detail)} >> "
                                    "/logs/agent/counterfactual-gate-errors.txt"
                                ),
                                user="root",
                            )
                            if deadline and int(time.time() * 1000) >= deadline - 5000:
                                return
                            diagnosis_continuation += 1
                            diagnosis_instruction = (
                                "COUNTERFACTUAL FINDINGS REJECTED BY THE CONTROLLER: "
                                + detail
                                + "\nContinue the same analysis. Preserve every carried "
                                "finding and use edit/write to correct "
                                f"{findings_path} so it covers every refresh task; "
                                "do not select or modify the candidate mechanism yet."
                            )
                        unchanged_source = await environment.exec(
                            command=f'cd {surface} && test -z "$(git status --porcelain)"',
                            user="root",
                        )
                        if unchanged_source.return_code != 0:
                            raise RuntimeError(
                                "causal findings session modified candidate source before "
                                "the fresh editing session"
                            )
                        await environment.exec(
                            command=(
                                "rm -rf /logs/agent/pi/findings-session; "
                                "mv /logs/agent/pi/sessions "
                                "/logs/agent/pi/findings-session; "
                                "mkdir -p /logs/agent/pi/sessions; "
                                "chown -R agent:agent /logs/agent/pi"
                            ),
                            user="root",
                        )
                    elif required.return_code == 0 and findings_prevalidated:
                        pass
                    elif required.return_code == 3:
                        await environment.exec(
                            command=(
                                f"test -f {findings_path} || printf '%s\\n' "
                                + shlex.quote('{"schema_version":1,"findings":[]}')
                                + f" > {findings_path}"
                            ),
                            user="root",
                        )
                    else:
                        raise RuntimeError(
                            "counterfactual contract is missing or invalid: "
                            + (required.stderr or required.stdout or "unknown error").strip()
                        )

                    base_instruction = self._rsibench_source_prompt or instruction
                    if self._rsibench_source_resume_session:
                        current_instruction = (
                            "CONTROLLER CHECKPOINT RESUME. Continue this exact Pi "
                            "Meta-agent session on the cumulative candidate worktree. "
                            "The controller has independently compiled and, when the "
                            "feedback says so, executed the candidate on the fixed "
                            "training task since your prior submission. Read the new "
                            "feedback and staged trajectory evidence, judge every prior "
                            "causal objective, then preserve, revise, or revert the "
                            "cumulative diff. Return the complete current submission "
                            "protocol. Do not restart the analysis as an unrelated "
                            "candidate.\n\n"
                            + base_instruction
                        )
                        continuation = 1
                    elif (
                        diagnosis_ran
                        or findings_prevalidated
                        or required.return_code == 0
                    ):
                        current_instruction = (
                            "COUNTERFACTUAL GATE PASSED. Read the controller-validated "
                            f"artifact at {findings_path}. Survey the current implementation "
                            "and evolution history, then select the strongest individually "
                            "supported causal objectives. Cluster findings only when they "
                            "genuinely share a mechanism; otherwise keep independent objectives "
                            "separate and modify every justified owned location needed for the "
                            "highest expected total gain. The contract's eligible_target_tasks "
                            "is the round's full frozen target pool: prioritize mixed tasks, then "
                            "take on zero-pass tasks in later candidate iterations. Only declare "
                            "tasks this candidate is intended to improve; the controller validates "
                            "those targets plus the cumulative regression anchors: one original "
                            "all-pass task and one sampled improved target from each earlier "
                            "accepted generation. Do not claim a "
                            "cross-task mechanism "
                            "unless at least two task findings support it.\n\n"
                            + base_instruction
                        )
                        continuation = 0
                    else:
                        current_instruction = base_instruction
                        continuation = 0
                    await environment.exec(
                        command=(
                            "mkdir -p /logs/agent; "
                            f"test -f /logs/agent/{self._OUTPUT_FILENAME} || "
                            f": > /logs/agent/{self._OUTPUT_FILENAME}; "
                            f"wc -c < /logs/agent/{self._OUTPUT_FILENAME} > "
                            "/logs/agent/pi-source-edit-events-start-byte"
                        ),
                        user="root",
                    )
                    attempt_state = await environment.exec(
                        command=(
                            "test -f /logs/agent/pi-source-protocol-attempts && "
                            "cat /logs/agent/pi-source-protocol-attempts || printf '0\\n'"
                        ),
                        user="root",
                    )
                    try:
                        protocol_attempt = max(0, int(attempt_state.stdout.strip()))
                    except (AttributeError, TypeError, ValueError):
                        protocol_attempt = 0
                    while protocol_attempt < self._rsibench_source_max_repair_attempts:
                        protocol_attempt += 1
                        await environment.exec(
                            command=(
                                "mkdir -p /logs/agent; printf '%s\\n' "
                                f"{protocol_attempt} > "
                                "/logs/agent/pi-source-protocol-attempts"
                            ),
                            user="root",
                        )
                        resume = "--continue " if continuation else ""
                        append = "-a " if continuation else ""
                        await self.exec_as_agent(
                            environment,
                            command=(
                                ". ~/.nvm/nvm.sh; "
                                "pi --print --mode json --session-dir "
                                "/logs/agent/pi/sessions "
                                f"{resume}--offline --approve --no-skills "
                                "--no-prompt-templates --no-context-files --tools "
                                "read,edit,write,grep,find,ls,bash "
                                f"{extension}--provider {shlex.quote(provider)} "
                                f"--model {shlex.quote(model)} "
                                f"{shlex.quote(current_instruction)} "
                                "2>&1 </dev/null | grep -v "
                                "'\"type\":\"message_update\"' | stdbuf -oL tee "
                                f"{append}/logs/agent/{self._OUTPUT_FILENAME}"
                            ),
                        )
                        await environment.exec(
                            command=(
                                "start=$(cat "
                                "/logs/agent/pi-source-edit-events-start-byte); "
                                f"tail -c +$((start + 1)) /logs/agent/{self._OUTPUT_FILENAME} "
                                "> /logs/agent/pi-source-edit-events.jsonl"
                            ),
                            user="root",
                        )
                        checked = await environment.exec(
                            command=(
                                "PYTHONPATH=/app python3 -m _rsibench_gate.counterfactual_gate "
                                "--schema /app/pi-source-evidence/response.schema.json "
                                "--events /logs/agent/pi-source-edit-events.jsonl "
                                "--output /logs/agent/pi-source-response.json"
                            ),
                            user="root",
                        )
                        if checked.return_code == 0:
                            changed = await environment.exec(
                                command=(
                                    f"cd {surface} && git add -A && "
                                    "if git diff --cached --quiet "
                                    f"{_SOURCE_BASELINE_TAG}; then exit 4; "
                                    "else status=$?; test \"$status\" -eq 1; fi"
                                ),
                                user="root",
                            )
                            if changed.return_code == 0:
                                self_checked = await environment.exec(
                                    command=(
                                        "python3 /app/rsibench-source-candidate-check.py "
                                        "--agent pi --source /app/pi-source-candidate "
                                        "--output /logs/agent/candidate-self-check.json "
                                        "--verify-attestation"
                                    ),
                                    user="root",
                                )
                                if self_checked.return_code == 0:
                                    break
                                detail = (
                                    self_checked.stderr
                                    or self_checked.stdout
                                    or "candidate self-check attestation is missing"
                                ).strip()[-2000:]
                            else:
                                detail = (
                                    "No candidate file change exists. The analysis phase "
                                    "completed, but the edit phase inspected files without "
                                    "calling edit/write. Make at least one evidence-backed "
                                    "change in an allowed path before decision=submit."
                                )
                        else:
                            detail = (
                                checked.stderr
                                or checked.stdout
                                or "final response did not satisfy response.schema.json"
                            ).strip()[-2000:]
                        await environment.exec(
                            command=(
                                "mkdir -p /logs/agent; printf '%s\\n' "
                                f"{shlex.quote(detail)} >> "
                                "/logs/agent/submission-gate-errors.txt"
                            ),
                            user="root",
                        )
                        if deadline and int(time.time() * 1000) >= deadline - 5000:
                            break
                        if protocol_attempt >= self._rsibench_source_max_repair_attempts:
                            break
                        continuation += 1
                        current_instruction = _PI_SOURCE_NO_FINAL_CONTINUATION.format(
                            error=detail
                        )
                finally:
                    if not self._rsibench_source_review_mode:
                        await environment.exec(
                            command=(
                                "mkdir -p /logs/agent; "
                                f"cd {surface} && git add -A && "
                                "git diff --cached --binary "
                                f"{_SOURCE_BASELINE_TAG} > "
                                "/logs/agent/pi-source.diff 2>/dev/null || true"
                            ),
                            user="root",
                        )
                return

            if self._rsibench_review_mode:
                review_instruction = (
                    "Read /app/meta-workbench/AGENT.md and the review.json file "
                    "under /app/meta_workspace/archive. Compare the read-only current "
                    "and candidate harness results on the same scheduled training "
                    "instances, including their trajectories and scores. Do not edit either "
                    "harness. Write a nonempty summary to "
                    "/app/review-output/summary.md and strict JSON with decision "
                    "accept/reject, rationale, evidence_task_ids, and "
                    "regression_risk to /app/review-output/selection.json.\n\n"
                )
                if self._rsibench_causal_mode:
                    review_instruction += (
                        "This is the causal ablation post-review. Read the proposal's "
                        "causal_findings and causal_manifest from review.json. Accept "
                        "only when the candidate diff implements the declared mechanism, "
                        "the candidate runtime was truly loaded, the predicted behavior "
                        "is visible at the declared target decision point, at least one "
                        "declared target strictly improves, the full paired TRAIN mean "
                        "strictly improves, and no all-pass anchor regresses. Reject a "
                        "score-only correlation or a mechanism that never triggered.\n\n"
                    )
                await super().run(review_instruction, environment, context)
                await environment.exec(
                    command=(
                        f"git -C {_REVIEW_CURRENT} diff --binary > "
                        "/logs/agent/review-harness.diff 2>/dev/null || true; "
                        f"git -C {_REVIEW_CANDIDATE} diff --binary >> "
                        "/logs/agent/review-harness.diff 2>/dev/null || true; "
                        f"cp {_REVIEW_OUTPUT}/summary.md /logs/agent/summary.md "
                        "2>/dev/null || true; "
                        f"cp {_REVIEW_OUTPUT}/selection.json "
                        "/logs/agent/selection.json 2>/dev/null || true"
                    ),
                    user="root",
                )
                return

            surface = shlex.quote(_EDIT_SURFACE)
            await environment.exec(
                command=(
                    f"cd {surface} 2>/dev/null && git init -q 2>/dev/null && "
                    "git add -A 2>/dev/null && "
                    "git -c user.email=r@r -c user.name=r commit -q "
                    "-m rsibench-meta-baseline 2>/dev/null; "
                    f"git tag -f {_PROPOSAL_BASELINE_TAG} 2>/dev/null || true"
                ),
                user="root",
            )
            skill_instruction = (
                "Read the complete trajectory-diagnosis and proposal-verification "
                "SKILL.md files under /app/meta-workbench/skills. Then read "
                "the harness-specific engineering skill and "
                "/app/meta-workbench/docs/<agent>/overview.md selected by "
                "harness-context.json. Read every plausible linked module guide; "
                "documentation for other harnesses is deliberately absent. Follow those frozen "
                "role instructions without installing or replacing Task skills."
            )
            proposal_instruction = (
                _TRAJECTORY_FIRST_PROMPT
                + "\n\nYou are running on the current task harness. Before editing, read "
                "/app/meta-workbench/AGENT.md and "
                "/app/meta_workspace/harness-context.json. Read "
                "/app/meta_workspace/shared-module-contract.json in full, including "
                "the target agent's registered paths, before choosing an edit surface. "
                + skill_instruction
                + "\n\n"
                + instruction
                + "\n\nBefore your final response, you MUST run the frozen "
                "candidate_check.py command from proposal-verification and leave a "
                "passing /logs/agent/candidate-self-check.json for the exact final "
                "candidate bytes. Fix every reported problem inside this same session."
            )
            try:
                if self._rsibench_causal_mode:
                    await super().run(
                        _SHARED_FINDINGS_PROMPT,
                        environment,
                        context,
                    )
                    unchanged = await environment.exec(
                        command=(
                            f"git -C {_EDIT_SURFACE} diff --quiet && "
                            f'test -z "$(git -C {_EDIT_SURFACE} status --porcelain)"'
                        ),
                        user="root",
                    )
                    if unchanged.return_code != 0:
                        raise RuntimeError(
                            "causal findings session modified the harness before "
                            "the fresh editing session"
                        )
                    checked = await environment.exec(
                        command=(
                            "PYTHONPATH=/app python3 -m _rsibench_gate.counterfactual_gate "
                            "--contract /app/meta_workspace/causal-contract.json "
                            "--findings /logs/agent/counterfactual-findings.json "
                            "--output /logs/agent/counterfactual-findings.json"
                        ),
                        user="root",
                    )
                    if checked.return_code != 0:
                        detail = (
                            checked.stderr
                            or checked.stdout
                            or "counterfactual findings did not pass validation"
                        ).strip()
                        raise RuntimeError(
                            "causal findings phase failed before editing: " + detail
                        )
                    proposal_instruction = (
                        _SHARED_CAUSAL_EDIT_PROMPT
                        + "\n\n"
                        + proposal_instruction
                    )
                await super().run(proposal_instruction, environment, context)
                if self._rsibench_meta_mechanism_gate:
                    await self._verify_claude_meta_reads(environment)
                await self._verify_proposal_checks(environment)
            finally:
                await environment.exec(
                    command=(
                        f"cd {surface} 2>/dev/null && git add -A 2>/dev/null && "
                        "git diff --cached "
                        f"$(git rev-parse -q --verify {_PROPOSAL_BASELINE_TAG} "
                        f">/dev/null && echo {_PROPOSAL_BASELINE_TAG}) "
                        "> /logs/agent/rsibench-diff.patch "
                        "2>/dev/null || true"
                    ),
                    user="root",
                )

    RSIBenchMetaAgent.__name__ = {
        "claude-code": "RSIBenchMetaClaudeCode",
        "codex": "RSIBenchMetaCodex",
        "pi": "RSIBenchMetaPi",
    }[agent]
    return RSIBenchMetaAgent


def _make_rsibench_meta_claude_code_cls() -> type:
    return _make_rsibench_meta_cls("claude-code")


def _make_rsibench_meta_codex_cls() -> type:
    return _make_rsibench_meta_cls("codex")


def _make_rsibench_meta_pi_cls() -> type:
    return _make_rsibench_meta_cls("pi")


try:  # pragma: no cover - depends on host having Harbor
    RSIBenchMetaClaudeCode = _make_rsibench_meta_claude_code_cls()
except ImportError:
    RSIBenchMetaClaudeCode = None  # type: ignore[assignment]

try:  # pragma: no cover - depends on host having Harbor
    RSIBenchMetaCodex = _make_rsibench_meta_codex_cls()
except ImportError:
    RSIBenchMetaCodex = None  # type: ignore[assignment]

try:  # pragma: no cover - depends on host having Harbor
    RSIBenchMetaPi = _make_rsibench_meta_pi_cls()
except ImportError:
    RSIBenchMetaPi = None  # type: ignore[assignment]


_META_IMPORT_PATH = "rsibench.integrations.harbor_meta_agent:RSIBenchMetaClaudeCode"
_CODEX_META_IMPORT_PATH = "rsibench.integrations.harbor_meta_agent:RSIBenchMetaCodex"
_PI_META_IMPORT_PATH = "rsibench.integrations.harbor_meta_agent:RSIBenchMetaPi"


def _meta_adapter(
    harness_dir: Path, cfg: RunConfig, common_kwargs: dict[str, Any]
) -> tuple[
    str, dict[str, str], dict[str, Any], list[dict[str, Any]], str | None
]:
    """Resolve Meta execution from the accepted task harness, never a fixed CLI."""
    runtime_agent = HarnessLayout.from_dir(harness_dir).agent
    protocol = str(cfg.model_protocol or "").strip()
    model_id = cfg.model_id
    kwargs = dict(common_kwargs)
    if runtime_agent == "pi":
        from .harbor_task_agent import (
            _pi_meta_provider_values,
            _pi_models_config,
            _pi_source_runtime_bundle,
            _pi_source_runtime_identity,
            select_harbor_adapter,
        )

        adapter = select_harbor_adapter(harness_dir, cfg)
        meta_key, meta_base_url, meta_model_id = _pi_meta_provider_values(cfg)
        meta_env = dict(adapter.env)
        meta_env["RSIBENCH_PI_API_KEY"] = meta_key
        kwargs["rsibench_pi_models_config"] = _pi_models_config(
            meta_base_url,
            meta_model_id,
            int(cfg.max_output_tokens or 65536),
            cost=cfg.price_details_for(meta_model_id),
        )
        version = str(cfg.pi_agent_version or "").strip()
        if not version:
            raise ValueError("Pi agent version must be pinned")
        kwargs["version"] = version
        source_runtime = bool(str(cfg.pi_source_commit or "").strip())
        if source_runtime:
            try:
                source_bundle = _pi_source_runtime_bundle(cfg)
                source_identity = _pi_source_runtime_identity(cfg, source_bundle)
            except (OSError, RuntimeError, ValueError) as exc:
                raise ValueError(
                    f"Pi source Meta runtime bundle failed: {exc}"
                ) from exc
            kwargs["rsibench_pi_source_identity"] = source_identity
            if _hb.uses_unmounted_sandbox(cfg):
                kwargs["rsibench_pi_source_bundle"] = str(source_bundle)
        if not _hb.uses_unmounted_sandbox(cfg):
            package_value = str(cfg.pi_package_root or "").strip()
            package_root = Path(package_value).resolve() if package_value else None
            if package_root is None or not (package_root / "dist" / "cli.js").is_file():
                raise ValueError(
                    f"shared Pi Meta runtime package is missing: {package_value}"
                )
            source_node = str(cfg.pi_source_node_executable or "").strip()
            try:
                node_executable = (
                    source_node
                    if source_node
                    else resolve_pi_node_executable(package_root)
                )
            except PiResourceInfrastructureError as exc:
                raise ValueError(f"shared Pi Meta runtime is unavailable: {exc}") from exc
            kwargs["rsibench_pi_package_root"] = str(package_root)
            kwargs["rsibench_pi_node_executable"] = node_executable
        return (
            _PI_META_IMPORT_PATH,
            meta_env,
            kwargs,
            [],
            f"rsibench/{meta_model_id}",
        )

    if runtime_agent == "codex":
        if protocol != "openai":
            raise ValueError(
                "Codex task harness requires an OpenAI-protocol Meta runtime"
            )
        version = str(cfg.codex_version or "").strip()
        if version:
            kwargs["version"] = version
        kwargs["rsibench_codex_executable"] = os.environ.get(
            "RSIBENCH_CODEX_EXECUTABLE", ""
        )
        kwargs["rsibench_codex_code_mode_host_executable"] = os.environ.get(
            "RSIBENCH_CODEX_CODE_MODE_HOST_EXECUTABLE", ""
        )
        kwargs["rsibench_node_executable"] = (
            str(cfg.pi_source_node_executable or "").strip()
            or os.environ.get("RSIBENCH_TOOLCHAIN_NODE_EXECUTABLE", "")
        )
        env = CodexAgent().env(cfg, model_id)
        if codex_uses_local_account():
            auth_path = resolve_codex_auth_json()
            env.pop("OPENAI_API_KEY", None)
            env.pop("OPENAI_BASE_URL", None)
            env["CODEX_AUTH_JSON_PATH"] = str(auth_path)
        return (
            _CODEX_META_IMPORT_PATH,
            env,
            kwargs,
            [],
            model_id,
        )

    if runtime_agent != "claude-code":
        raise ValueError(f"unsupported shared Meta runtime: {runtime_agent!r}")
    if protocol != "anthropic":
        raise ValueError(
            "Claude Code task harness requires Anthropic Meta runtime"
        )

    version = str(cfg.claude_code_version or "").strip()
    offline_dir = str(cfg.claude_offline_dir or "").strip()
    if not offline_dir:
        executable = str(
            os.environ.get("RSIBENCH_TOOLCHAIN_CLAUDE_CODE_EXECUTABLE", "")
        ).strip()
        if executable:
            offline_dir = str(Path(executable).resolve().parent.parent / "offline")
    offline_binary = (
        Path(offline_dir) / f"claude-{version}-linux-x64"
        if offline_dir and version
        else None
    )
    offline_available = bool(offline_binary and offline_binary.is_file())
    kwargs["rsibench_claude_offline_dir"] = offline_dir
    kwargs["rsibench_claude_require_offline"] = (
        offline_available or cfg.claude_require_offline
    )
    if version:
        kwargs["version"] = version
    env = ClaudeCodeAgent().env(cfg, model_id)
    if _hb.uses_unmounted_sandbox(cfg):
        return _META_IMPORT_PATH, env, kwargs, [], model_id
    return (
        _META_IMPORT_PATH,
        _hb.apply_offline_claude_env(env, cfg),
        kwargs,
        _hb.offline_claude_mounts(cfg),
        model_id,
    )


def _meta_gateway_hosts(env: dict[str, str]) -> list[str]:
    if codex_uses_local_account():
        return ["chatgpt.com", "api.openai.com", "auth.openai.com"]
    for name in ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL"):
        host = urlsplit(env.get(name, "")).hostname
        if host:
            return [host]
    return []


@dataclass
class MetaAgentResult:
    """What one Harbor meta-agent round produced."""

    proposals: list[Proposal] = field(default_factory=list)
    tokens: int = 0
    cost_usd: float | None = None
    error: str | None = None
    trial_dir: str | None = None
    abstained_reason: str | None = None
    proposal_index: int = 0
    retry_index: int = 0
    failure_disposition: str | None = None
    retry_exhausted: bool = False
    provider_events: list[dict[str, Any]] = field(default_factory=list)
    meta_runtime_mode: str | None = None
    meta_runtime_agent: str | None = None
    meta_runtime_harness_sha256: str | None = None
    causal_findings: dict[str, Any] | None = None
    causal_manifest: dict[str, Any] | None = None


@dataclass
class PiSourceHarborResult:
    """Raw source-edit artifacts returned by one backend-agnostic Harbor trial."""

    stdout: str = ""
    stderr: str = ""
    patch: str = ""
    tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None
    trial_dir: str | None = None
    session_dir: str | None = None
    counterfactual_findings_path: str | None = None
    session_resumed: bool = False
    self_check_passed: bool = False
    submission_json: dict[str, Any] | None = None
    provider_events: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class MetaReviewResult:
    summary: str = ""
    selection: MetaSelection | None = None
    tokens: int = 0
    cost_usd: float | None = None
    error: str | None = None
    trial_dir: str | None = None
    retry_index: int = 0
    failure_disposition: str | None = None
    retry_exhausted: bool = False
    provider_events: list[dict[str, Any]] = field(default_factory=list)
    meta_runtime_mode: str | None = None
    meta_runtime_agent: str | None = None
    meta_runtime_harness_sha256: str | None = None


def _source_self_check_attested(agent_dir: Path) -> bool:
    """Whether the sandbox attested a passing self-check of a changed candidate."""
    path = agent_dir / "candidate-self-check.json"
    try:
        value = extract_final_submission_json(
            path.read_text(encoding="utf-8"),
            required_keys=("passed", "mode", "candidate_sha256"),
        )
    except (OSError, ValueError):
        return False
    return (
        value.get("passed") is True
        and str(value.get("mode") or "") == "source"
        and bool(str(value.get("candidate_sha256") or ""))
    )


def _shared_runtime_evidence(
    trial_dir: Path, *, expected_agent: str, expected_sha256: str
) -> tuple[dict[str, str] | None, str | None]:
    path = trial_dir / "agent" / "shared-meta-runtime.json"
    try:
        value = extract_final_submission_json(
            path.read_text(encoding="utf-8"),
            required_keys=("mode", "runtime_agent", "runtime_harness_sha256"),
        )
    except (OSError, ValueError) as exc:
        return None, f"shared Meta runtime evidence is missing or invalid: {exc}"
    actual = {
        "mode": str(value.get("mode") or ""),
        "runtime_agent": str(value.get("runtime_agent") or ""),
        "runtime_harness_sha256": str(
            value.get("runtime_harness_sha256") or ""
        ),
    }
    if actual["mode"] != "shared":
        return None, "Meta runtime did not declare shared mode"
    if actual["runtime_agent"] != expected_agent:
        return None, (
            "Meta runtime agent mismatch: "
            f"expected {expected_agent}, got {actual['runtime_agent'] or 'missing'}"
        )
    if actual["runtime_harness_sha256"] != expected_sha256:
        return None, (
            "Meta runtime harness mismatch: expected "
            f"{expected_sha256}, got "
            f"{actual['runtime_harness_sha256'] or 'missing'}"
        )
    return actual, None


def _jsonl_objects(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return parse_jsonl_events(path.read_text(encoding="utf-8", errors="replace"))


def extract_meta_submission_from_trial(
    trial_dir: Path | str,
    *,
    required_keys: tuple[str, ...] = (),
    artifact_relpath: str = "agent/pi-source-response.json",
) -> dict[str, Any]:
    """Canonical submission JSON extraction from artifact or assistant events."""
    root = Path(trial_dir)
    artifact = root / artifact_relpath
    if artifact.is_file():
        return extract_final_submission_json(
            artifact.read_text(encoding="utf-8", errors="replace"),
            required_keys=required_keys,
        )
    for rel in (
        "agent/pi-source-edit-events.jsonl",
        "agent/pi-source-review-events.jsonl",
        "agent/pi.txt",
        "agent/claude-code.txt",
        "agent/codex.txt",
    ):
        event_path = root / rel
        if not event_path.is_file():
            continue
        events = _jsonl_objects(event_path)
        if not events:
            continue
        return extract_submission_from_events(events, required_keys=required_keys)
    raise ValueError(f"no submission artifact or event log found under {root}")


def _runtime_provider_retry_events(
    trial_dir: Path | str, *, completed: bool
) -> list[dict[str, Any]]:
    """Extract explicit recovered API retries from meta runtime trajectories."""
    agent_dir = Path(trial_dir) / "agent"
    claude_rows = _jsonl_objects(agent_dir / "claude-code.txt")
    claude_details = [
        str(row.get("error") or "unknown provider error")
        for row in claude_rows
        if row.get("type") == "system" and row.get("subtype") == "api_retry"
    ]
    if claude_details:
        return [
            {
                "kind": "agent_api_retry",
                "source": "claude-code.txt",
                "count": len(claude_details),
                "detail": (
                    "meta runtime provider API retry: "
                    + "; ".join(claude_details)
                ),
            }
        ]

    codex_rows = _jsonl_objects(agent_dir / "codex.txt")
    codex_completed = completed and any(
        row.get("type") == "turn.completed" for row in codex_rows
    )
    retry_markers = (
        "retry", "reconnect", "connection", "stream disconnected",
        "rate limit", "429", "500", "502", "503", "504",
    )
    codex_details = []
    for row in codex_rows:
        if not codex_completed or row.get("type") != "error":
            continue
        detail = str(row.get("message") or "unknown provider error")
        if classify_failure(detail) is FailureDisposition.AGENT:
            continue
        if any(marker in detail.lower() for marker in retry_markers):
            codex_details.append(detail)
    if not codex_details:
        return []
    return [
        {
            "kind": "agent_api_retry",
            "source": "codex.txt",
            "count": len(codex_details),
            "detail": (
                "meta runtime provider API retry: " + "; ".join(codex_details)
            ),
        }
    ]


def _changed_paths(patch_text: str) -> list[str]:
    """Harness-relative paths added/modified by a unified git diff."""
    paths: list[str] = []
    for line in patch_text.splitlines():
        if not line.startswith("+++ "):
            continue
        target = line[4:].strip()
        if target in ("/dev/null", ""):
            continue
        if target.startswith("b/"):
            target = target[2:]
        paths.append(target)
    return paths


def _deleted_paths(patch_text: str) -> list[str]:
    paths: list[str] = []
    old: str | None = None
    for line in patch_text.splitlines():
        if line.startswith("--- a/"):
            old = line[6:].strip()
        elif line.startswith("+++ /dev/null") and old:
            paths.append(old)
            old = None
    return paths


def _apply_patch_to_harness(
    harness_dir: Path, patch_text: str
) -> tuple[dict[str, str], str | None]:
    """Apply the meta-agent's diff onto a copy of ``harness_dir``."""
    if not patch_text.strip():
        return {}, "meta-agent produced an empty diff (no harness change)"

    tmp = Path(tempfile.mkdtemp(prefix="rsib_meta_apply_"))
    try:
        copy_dir = tmp / "harness"
        shutil.copytree(harness_dir, copy_dir)
        patch_file = tmp / "change.patch"
        patch_file.write_text(patch_text, encoding="utf-8")
        proc = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-p1", str(patch_file)],
            cwd=copy_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            return {}, (
                "meta-agent diff did not apply cleanly: "
                + (proc.stderr.strip() or "git apply failed")[:300]
            )
        files: dict[str, str] = {}
        for rel in _changed_paths(patch_text):
            fp = copy_dir / rel
            if fp.is_file():
                try:
                    files[rel] = fp.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
        if not files and not _deleted_paths(patch_text):
            return {}, "meta-agent diff applied but changed no readable text file"
        return files, None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _proposal_from_patch(
    harness_dir: Path, patch_text: str, round_no: int, index: int
) -> Proposal | None:
    """Reconstruct a ``Proposal`` from the captured diff."""
    if not patch_text.strip():
        return None
    files, err = _apply_patch_to_harness(harness_dir, patch_text)
    summary = (
        f"meta-agent edit: {', '.join(sorted(files))}"
        if files
        else "(no applicable change)"
    )
    proposal = Proposal(
        round=round_no,
        index=index,
        raw_text=patch_text[:8000],
        files=files,
        summary=summary,
        parse_error=err,
        deletes=_deleted_paths(patch_text),
    )
    proposal.mechanisms = classify_mechanisms(proposal)
    return proposal


def _load_shared_causal_artifacts(
    trial_dir: Path, contract_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate common TRAIN-only causal artifacts for any harness runtime."""

    from ..counterfactual_gate import validate_counterfactual_findings

    try:
        contract = extract_final_submission_json(
            contract_path.read_text(encoding="utf-8")
        )
        findings = extract_final_submission_json(
            (trial_dir / "agent" / "counterfactual-findings.json").read_text(
                encoding="utf-8"
            )
        )
        manifest = extract_final_submission_json(
            (trial_dir / "agent" / "causal-manifest.json").read_text(
                encoding="utf-8"
            ),
            required_keys=(
                "schema_version",
                "target_task_ids",
                "prediction",
                "failure_evidence",
            ),
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"causal artifact is missing or invalid JSON: {exc}") from exc
    findings = validate_counterfactual_findings(findings, contract)
    if set(manifest) != {
        "schema_version",
        "target_task_ids",
        "prediction",
        "failure_evidence",
    }:
        raise ValueError("causal manifest has unsupported fields")
    if manifest.get("schema_version") != 1:
        raise ValueError("causal manifest schema_version must be 1")
    targets = manifest.get("target_task_ids")
    if (
        not isinstance(targets, list)
        or not targets
        or not all(isinstance(item, str) and item.strip() for item in targets)
        or len(set(targets)) != len(targets)
    ):
        raise ValueError("causal manifest target_task_ids must be unique strings")
    eligible_rows = contract.get("eligible_target_tasks", [])
    eligible = {
        str(row.get("task_id"))
        for row in eligible_rows
        if isinstance(row, dict) and row.get("task_id")
    }
    unknown = set(targets) - eligible
    if unknown:
        raise ValueError(f"causal manifest names ineligible targets: {sorted(unknown)}")
    mixed = {
        str(row.get("task_id"))
        for row in eligible_rows
        if isinstance(row, dict) and row.get("successful_repeats")
    }
    if mixed and not (set(targets) & mixed):
        raise ValueError("causal manifest must prioritize at least one mixed task")
    prediction = str(manifest.get("prediction") or "").strip()
    citations = manifest.get("failure_evidence")
    if not prediction:
        raise ValueError("causal manifest prediction must be non-empty")
    if (
        not isinstance(citations, list)
        or not citations
        or not all(isinstance(item, str) and item.strip() for item in citations)
    ):
        raise ValueError("causal manifest failure_evidence must be non-empty strings")
    cited_tasks = {
        part.partition("=")[2].strip()
        for citation in citations
        for part in citation.split(";")
        if part.partition("=")[0].strip() == "task"
    }
    if not set(targets).issubset(cited_tasks):
        raise ValueError("every causal target must be cited in failure_evidence")
    normalized_manifest = {
        "schema_version": 1,
        "target_task_ids": list(targets),
        "prediction": prediction,
        "failure_evidence": [str(item).strip() for item in citations],
    }
    return findings, normalized_manifest


def _task_pkg_path(cfg: RunConfig) -> str:
    raw = str(cfg.harbor_harness_improving_task or _DEFAULT_TASK_PKG)
    if not Path(raw).exists() and raw == _DEFAULT_TASK_PKG:
        fallback = (
            Path(__file__).resolve().parents[1]
            / "runtime"
            / "harbor"
            / "harness-improving"
        )
        if fallback.is_dir():
            return str(fallback)
    return raw


def _workbench_arg(cfg: RunConfig) -> Path | str:
    raw = str(cfg.meta_workbench_dir or "").strip()
    return raw or DEFAULT_WORKBENCH_DIR


def _meta_retry_limit(cfg: RunConfig) -> int:
    try:
        return max(0, int(cfg.infra_retries or 0))
    except (TypeError, ValueError):
        return 0


def run_harbor_pi_source_meta_agent(
    task_agent_harness_dir: Path | str,
    candidate_source_dir: Path | str,
    evidence_dir: Path | str,
    prompt: str,
    cfg: RunConfig,
    *,
    accepted_package_root: Path | str,
    source_commit: str,
    generation: int,
    stop_hook_path: Path | str | None = None,
    deadline_epoch_ms: int | None = None,
    session_checkpoint_dir: Path | str | None = None,
    counterfactual_findings_path: Path | str | None = None,
    resume_session: bool = False,
    source_review_mode: bool = False,
    max_repair_attempts: int = 3,
) -> PiSourceHarborResult:
    """Run recursive Pi source editing in Harbor with bounded infra retries."""

    harness_dir = Path(task_agent_harness_dir).resolve()
    candidate = Path(candidate_source_dir).resolve()
    evidence = Path(evidence_dir).resolve()
    runtime_cfg = copy.copy(cfg)
    runtime_cfg.pi_package_root = str(Path(accepted_package_root).resolve())
    runtime_cfg.pi_source_commit = str(source_commit)
    runtime_cfg.pi_source_generation = int(generation)
    try:
        workbench = MetaWorkbench.load(_workbench_arg(runtime_cfg))
        declared_workbench_hash = str(
            runtime_cfg.meta_workbench_sha256 or ""
        )
        if declared_workbench_hash:
            workbench.assert_hash(declared_workbench_hash)
        else:
            runtime_cfg.meta_workbench_sha256 = workbench.sha256
    except (FileNotFoundError, OSError, ValueError) as exc:
        return PiSourceHarborResult(error=f"invalid frozen meta workbench: {exc}")
    min_version = runtime_cfg.harbor_min_version
    try:
        hb = _hb.require_harbor(min_version)
        environment_fields = _hb.environment_config_fields(hb, runtime_cfg)
    except _hb.HarborUnavailable as exc:
        return PiSourceHarborResult(error=str(exc))
    try:
        target_agent = HarnessLayout.from_dir(harness_dir).agent
    except ValueError as exc:
        return PiSourceHarborResult(error=f"invalid Pi source Meta harness: {exc}")
    if target_agent != "pi":
        return PiSourceHarborResult(
            error=f"Pi source Meta runtime requires a Pi harness, got {target_agent!r}"
        )

    kwargs: dict[str, Any] = {
        "rsibench_task_agent_dir": str(harness_dir),
        "rsibench_source_evidence_dir": str(evidence),
        "rsibench_source_prompt": str(prompt),
        "rsibench_workbench_dir": str(workbench.root),
        "rsibench_workbench_sha256": workbench.sha256,
    }
    if not source_review_mode:
        npm_cache_root = Path(
            str(os.environ.get("RSIBENCH_TOOLCHAIN_PI_NPM_CACHE_ROOT", ""))
        ).expanduser()
        cache_marker = npm_cache_root / "artifact-path.txt"
        if not npm_cache_root.is_dir() or not cache_marker.is_file():
            return PiSourceHarborResult(
                error="pinned Pi npm cache artifact is missing; prepare the Pi toolchain"
            )
        cache_artifact = Path(cache_marker.read_text(encoding="utf-8").strip())
        if not cache_artifact.is_file():
            return PiSourceHarborResult(
                error=f"pinned Pi npm cache archive is missing: {cache_artifact}"
            )
        kwargs["rsibench_pi_npm_cache_artifact"] = str(cache_artifact.resolve())
    kwargs["rsibench_source_candidate_dir"] = str(candidate)
    if stop_hook_path is not None:
        kwargs["rsibench_source_stop_hook"] = str(Path(stop_hook_path).resolve())
    if deadline_epoch_ms is not None:
        kwargs["rsibench_source_deadline_epoch_ms"] = int(deadline_epoch_ms)
    kwargs["rsibench_source_max_repair_attempts"] = max(1, max_repair_attempts)
    if session_checkpoint_dir is not None:
        kwargs["rsibench_source_session_dir"] = str(
            Path(session_checkpoint_dir).resolve()
        )
    if counterfactual_findings_path is not None:
        kwargs["rsibench_source_counterfactual_findings"] = str(
            Path(counterfactual_findings_path).resolve()
        )
    kwargs["rsibench_source_resume_session"] = bool(resume_session)
    kwargs["rsibench_source_review_mode"] = bool(source_review_mode)
    try:
        import_path, env, agent_kwargs, mounts, model_name = _meta_adapter(
            harness_dir, runtime_cfg, kwargs
        )
    except ValueError as exc:
        return PiSourceHarborResult(error=str(exc))
    pi_error = _mount_pi_toolchain_for_meta(runtime_cfg, env, mounts)
    if pi_error is not None:
        return PiSourceHarborResult(error=pi_error)
    if not source_review_mode:
        env["RSIBENCH_PI_NPM_CACHE_ROOT"] = "/opt/rsibench-pi-npm-cache"
    env["RSIBENCH_META_STOP_HOOK_EVENTS"] = (
        "/logs/agent/meta-stop-hook-events.jsonl"
    )
    timeout = runtime_cfg.meta_run_timeout
    meta_override = float(timeout) if timeout else None
    _apply_meta_time_budget_env(
        env,
        meta_override,
        deadline_epoch_ms=deadline_epoch_ms,
    )

    trials_dir = Path(runtime_cfg.harbor_trials_dir)
    trials_dir.mkdir(parents=True, exist_ok=True)
    setup_timeout = runtime_cfg.cli_setup_timeout
    verifier_timeout = runtime_cfg.verifier_timeout
    verifier_max_timeout = runtime_cfg.verifier_max_timeout

    def _run_once() -> PiSourceHarborResult:
        config = hb.TrialConfig(
            task=hb.TaskConfig(path=Path(_task_pkg_path(runtime_cfg))),
            trials_dir=trials_dir,
            agent=hb.AgentConfig(
                import_path=import_path,
                model_name=model_name,
                env=env,
                extra_allowed_hosts=_meta_gateway_hosts(env),
                kwargs=agent_kwargs,
                override_timeout_sec=meta_override,
                override_setup_timeout_sec=(
                    float(setup_timeout) if setup_timeout else None
                ),
            ),
            environment=hb.EnvironmentConfig(
                **environment_fields,
                delete=runtime_cfg.harbor_delete_environment,
                force_build=runtime_cfg.harbor_force_build,
                mounts_json=mounts or None,
            ),
            verifier=hb.VerifierConfig(
                override_timeout_sec=(
                    float(verifier_timeout) if verifier_timeout else None
                ),
                max_timeout_sec=(
                    float(verifier_max_timeout) if verifier_max_timeout else None
                ),
            ),
        )
        reservation = None
        try:
            reservation = _reserve_launch_resources(runtime_cfg)
        except (OSError, RuntimeError, TimeoutError) as exc:
            return PiSourceHarborResult(error=f"launch admission failed: {exc}")
        try:
            result = _run_trial_with_controller_timeout(
                hb, config, meta_override
            )
        except Exception as exc:
            return PiSourceHarborResult(
                error=f"harbor Pi source Meta trial failed: {type(exc).__name__}: {exc}"
            )
        finally:
            if reservation is not None:
                reservation.release()

        trial_dir = trials_dir / getattr(
            result, "trial_name", getattr(config, "trial_name", "")
        )
        agent_dir = trial_dir / "agent"
        stdout_path = agent_dir / "pi.txt"
        stdout = (
            stdout_path.read_text(encoding="utf-8", errors="replace")
            if stdout_path.is_file()
            else ""
        )
        patch_path = agent_dir / "pi-source.diff"
        patch = (
            patch_path.read_text(encoding="utf-8", errors="replace")
            if patch_path.is_file()
            else ""
        )
        stderr_parts: list[str] = []
        for name in ("setup", "stderr.txt", "error.txt"):
            path = agent_dir / name
            if path.is_file():
                stderr_parts.append(path.read_text(encoding="utf-8", errors="replace"))
        tokens, cost = _tokens_of(result)
        self_check_passed = _source_self_check_attested(agent_dir)
        exc_info = getattr(result, "exception_info", None)
        provider_events = _runtime_provider_retry_events(
            trial_dir, completed=exc_info is None
        )
        submission_json: dict[str, Any] | None = None
        try:
            submission_json = extract_meta_submission_from_trial(trial_dir)
        except ValueError:
            submission_json = None
        error = None
        if exc_info is not None:
            error = (
                "harbor Pi source Meta trial exception: "
                f"{getattr(exc_info, 'exception_type', 'Error')}: "
                f"{getattr(exc_info, 'exception_message', '')}"
            ).strip()
        elif not stdout.strip() and not patch.strip():
            error = "harbor Pi source Meta trial produced no Pi log and no source patch"
        elif not source_review_mode and self_check_passed and not patch.strip():
            error = (
                "harbor Pi source candidate diff was lost in transit: the in-sandbox "
                "candidate self-check attested a passing candidate build but no "
                "source patch reached the host"
            )
        return PiSourceHarborResult(
            stdout=stdout,
            stderr="\n".join(stderr_parts),
            patch=patch,
            tokens=tokens,
            cost_usd=float(cost or 0.0),
            error=error,
            trial_dir=str(trial_dir),
            session_dir=(
                str((agent_dir / "pi/sessions").resolve())
                if any((agent_dir / "pi/sessions").glob("*.jsonl"))
                else None
            ),
            counterfactual_findings_path=(
                str((agent_dir / "counterfactual-findings.json").resolve())
                if (agent_dir / "counterfactual-findings.json").is_file()
                else None
            ),
            session_resumed=bool(resume_session),
            self_check_passed=self_check_passed,
            submission_json=submission_json,
            provider_events=provider_events,
        )

    final, failures = run_with_infra_retries(
        _run_once,
        max_retries=_meta_retry_limit(runtime_cfg),
        error_of=lambda r: r.error,
    )
    prior_failures = [attempt for attempt in failures if attempt is not final]
    if prior_failures:
        final.tokens += sum(attempt.tokens for attempt in prior_failures)
        final.cost_usd += sum(attempt.cost_usd for attempt in prior_failures)
        for idx, attempt in enumerate(prior_failures):
            final.provider_events.append(
                {
                    "kind": "meta_infra_retry",
                    "attempt": idx,
                    "detail": attempt.error,
                    "trial_dir": attempt.trial_dir,
                }
            )
    return final


def run_harbor_meta_agent(
    task_agent_harness_dir: Path | str,
    cfg: RunConfig,
    round_no: int,
    *,
    index: int = 0,
) -> MetaAgentResult:
    """Run the meta-agent through the native Harbor ``harness-improving`` trial.

    Wraps Harbor execution in :func:`rsibench.infra_retry.run_with_infra_retries`
    so transient 429s / sandbox outages do not burn an evolution round.
    """
    harness_dir = Path(task_agent_harness_dir)
    min_version = cfg.harbor_min_version

    try:
        workbench = MetaWorkbench.load(_workbench_arg(cfg))
        declared_hash = str(cfg.meta_workbench_sha256 or "")
        if declared_hash:
            workbench.assert_hash(declared_hash)
        else:
            cfg.meta_workbench_sha256 = workbench.sha256
    except (FileNotFoundError, OSError, ValueError) as exc:
        return MetaAgentResult(error=f"invalid frozen meta workbench: {exc}")

    try:
        hb = _hb.require_harbor(min_version)
    except _hb.HarborUnavailable as exc:
        return MetaAgentResult(error=str(exc))
    try:
        environment_fields = _hb.environment_config_fields(hb, cfg)
    except _hb.HarborUnavailable as exc:
        return MetaAgentResult(error=str(exc))
    pkg = _task_pkg_path(cfg)
    try:
        target_agent = HarnessLayout.from_dir(harness_dir).agent
    except ValueError as exc:
        return MetaAgentResult(error=f"invalid shared Meta runtime harness: {exc}")
    runtime_sha256 = _harness_sha256(harness_dir)
    meta_workspace = harness_dir.parent / "meta_workspace"
    evidence_manifest_path = meta_workspace / "evidence-manifest.json"
    evidence_sha256 = ""
    if evidence_manifest_path.is_file():
        try:
            evidence_manifest = extract_final_submission_json(
                evidence_manifest_path.read_text(encoding="utf-8")
            )
            evidence_sha256 = str(evidence_manifest.get("manifest_sha256") or "")
        except (OSError, ValueError) as exc:
            return MetaAgentResult(
                error=f"invalid Meta workspace evidence manifest: {exc}"
            )
        if not evidence_sha256:
            return MetaAgentResult(error="Meta workspace evidence manifest has no digest")
    elif (meta_workspace / "archive").is_dir():
        return MetaAgentResult(error="Meta workspace evidence manifest is missing")

    edit_surface_spec = cfg.edit_surface
    restricted_edit_surface: frozenset[str] | None = None
    if edit_surface_spec:
        try:
            resolved_surface = resolve_edit_surface(edit_surface_spec, target_agent)
        except EditSurfaceError:
            restricted_edit_surface = None
        else:
            if not resolved_surface.is_full:
                restricted_edit_surface = resolved_surface.module_ids

    common_kwargs: dict[str, Any] = {
        "rsibench_task_agent_dir": str(harness_dir),
        "rsibench_meta_workspace_dir": str(harness_dir.parent / "meta_workspace"),
        "rsibench_workbench_dir": str(workbench.root),
        "rsibench_workbench_sha256": workbench.sha256,
        "rsibench_meta_mechanism_gate": bool(cfg.meta_mechanism_gate),
        "rsibench_shared_runtime_sha256": runtime_sha256,
        "rsibench_shared_runtime_manifest": _shared_runtime_manifest(harness_dir),
        "rsibench_meta_workspace_sha256": evidence_sha256,
        "rsibench_causal_mode": (
            str(cfg.meta_strategy or "direct") == "causal"
        ),
        "rsibench_edit_surface": restricted_edit_surface,
    }
    if _hb.uses_e2b(cfg) and (Path(pkg) / "environment" / "Dockerfile").is_file():
        common_kwargs["rsibench_e2b_runtime_baked"] = True
    try:
        import_path, env, agent_kwargs, mounts, meta_model_name = _meta_adapter(
            harness_dir, cfg, common_kwargs
        )
    except ValueError as exc:
        return MetaAgentResult(error=str(exc))

    trials_dir = Path(cfg.harbor_trials_dir)
    trials_dir.mkdir(parents=True, exist_ok=True)
    if target_agent == "pi":
        pi_error = _mount_pi_toolchain_for_meta(cfg, env, mounts)
        if pi_error is not None:
            return MetaAgentResult(error=pi_error)

    meta_timeout = cfg.meta_run_timeout
    meta_override = float(meta_timeout) if meta_timeout else None
    _apply_meta_time_budget_env(env, meta_override)
    setup_timeout = cfg.cli_setup_timeout
    verifier_timeout = cfg.verifier_timeout
    verifier_max_timeout = cfg.verifier_max_timeout

    def _run_once() -> MetaAgentResult:
        config = hb.TrialConfig(
            task=hb.TaskConfig(path=Path(pkg)),
            trials_dir=trials_dir,
            agent=hb.AgentConfig(
                import_path=import_path,
                model_name=meta_model_name,
                env=env,
                extra_allowed_hosts=_meta_gateway_hosts(env),
                kwargs=agent_kwargs,
                override_timeout_sec=meta_override,
                override_setup_timeout_sec=(
                    float(setup_timeout) if setup_timeout else None
                ),
            ),
            environment=hb.EnvironmentConfig(
                **environment_fields,
                delete=cfg.harbor_delete_environment,
                force_build=cfg.harbor_force_build,
                mounts_json=mounts or None,
            ),
            verifier=hb.VerifierConfig(
                override_timeout_sec=(
                    float(verifier_timeout) if verifier_timeout else None
                ),
                max_timeout_sec=(
                    float(verifier_max_timeout) if verifier_max_timeout else None
                ),
            ),
        )

        reservation = None
        try:
            reservation = _reserve_launch_resources(cfg)
        except (OSError, RuntimeError, TimeoutError) as exc:
            return MetaAgentResult(error=f"launch admission failed: {exc}")
        try:
            result = _run_trial_with_controller_timeout(hb, config, meta_override)
        except Exception as exc:
            return MetaAgentResult(
                error=f"harbor meta-agent trial failed: {type(exc).__name__}: {exc}"
            )
        finally:
            if reservation is not None:
                reservation.release()

        trial_dir = trials_dir / getattr(
            result, "trial_name", getattr(config, "trial_name", "")
        )
        tokens, cost_usd = _tokens_of(result)
        exc_info = getattr(result, "exception_info", None)
        provider_events = _runtime_provider_retry_events(
            trial_dir, completed=exc_info is None
        )
        if exc_info is not None:
            detail = (
                f"{getattr(exc_info, 'exception_type', 'Error')}: "
                f"{getattr(exc_info, 'exception_message', '')}"
            )
            return MetaAgentResult(
                error=f"harbor meta-agent trial exception: {detail}".strip(),
                tokens=tokens,
                cost_usd=cost_usd,
                trial_dir=str(trial_dir),
                provider_events=provider_events,
            )

        patch_text = _read_diff(trial_dir)
        if tokens <= 0 and not patch_text.strip() and not _has_agent_activity(trial_dir):
            return MetaAgentResult(
                error="harbor meta-agent produced zero tokens, no diff, and no agent activity",
                trial_dir=str(trial_dir),
                provider_events=provider_events,
            )
        verifier_reward = _verifier_reward(result)
        if verifier_reward is None:
            return MetaAgentResult(
                error="harbor meta-agent structural verifier produced no reward",
                tokens=tokens,
                cost_usd=cost_usd,
                trial_dir=str(trial_dir),
                provider_events=provider_events,
            )
        if verifier_reward <= 0:
            return MetaAgentResult(
                error="AgentCapabilityError: meta-agent structural verifier rejected proposal",
                tokens=tokens,
                cost_usd=cost_usd,
                trial_dir=str(trial_dir),
                provider_events=provider_events,
            )
        runtime_evidence, runtime_error = _shared_runtime_evidence(
            trial_dir,
            expected_agent=target_agent,
            expected_sha256=runtime_sha256,
        )
        if runtime_error is not None or runtime_evidence is None:
            return MetaAgentResult(
                error=runtime_error or "shared Meta runtime evidence is missing",
                tokens=tokens,
                cost_usd=cost_usd,
                trial_dir=str(trial_dir),
                provider_events=provider_events,
            )
        runtime_fields = {
            "meta_runtime_mode": runtime_evidence["mode"],
            "meta_runtime_agent": runtime_evidence["runtime_agent"],
            "meta_runtime_harness_sha256": runtime_evidence[
                "runtime_harness_sha256"
            ],
        }
        causal_findings = None
        causal_manifest = None
        if str(cfg.meta_strategy or "direct") == "causal":
            try:
                causal_findings, causal_manifest = _load_shared_causal_artifacts(
                    trial_dir, meta_workspace / "causal-contract.json"
                )
            except ValueError as exc:
                return MetaAgentResult(
                    error=f"AgentCapabilityError: causal gate rejected proposal: {exc}",
                    tokens=tokens,
                    cost_usd=cost_usd,
                    trial_dir=str(trial_dir),
                    provider_events=provider_events,
                    **runtime_fields,
                )
        proposal = _proposal_from_patch(harness_dir, patch_text, round_no, index)
        if proposal is None:
            return MetaAgentResult(
                error=(
                    "AgentCapabilityError: meta-agent violated the mandatory "
                    "proposal contract by producing no harness change"
                ),
                tokens=tokens,
                cost_usd=cost_usd,
                trial_dir=str(trial_dir),
                provider_events=provider_events,
                **runtime_fields,
            )
        proposal.causal_findings = causal_findings
        proposal.causal_manifest = causal_manifest
        return MetaAgentResult(
            proposals=[proposal], tokens=tokens, cost_usd=cost_usd,
            trial_dir=str(trial_dir),
            provider_events=provider_events,
            causal_findings=causal_findings,
            causal_manifest=causal_manifest,
            **runtime_fields,
        )

    max_retries = _meta_retry_limit(cfg)
    final, failures = run_with_infra_retries(
        _run_once,
        max_retries=max_retries,
        error_of=lambda r: r.error,
    )
    prior_failures = [attempt for attempt in failures if attempt is not final]
    final.proposal_index = index
    final.retry_index = len(prior_failures)
    if final.error:
        final.failure_disposition = classify_failure(final.error).value
        final.retry_exhausted = len(failures) >= max_retries + 1
    for idx, attempt in enumerate(prior_failures):
        final.tokens += attempt.tokens
        if attempt.cost_usd is not None:
            final.cost_usd = float(final.cost_usd or 0.0) + float(attempt.cost_usd)
        final.provider_events.append(
            {
                "kind": "meta_infra_retry",
                "attempt": idx,
                "detail": attempt.error,
                "trial_dir": attempt.trial_dir,
            }
        )
    return final


def run_harbor_meta_review(
    current_harness_dir: Path | str,
    candidate_harness_dir: Path | str,
    meta_workspace_dir: Path | str,
    review_path: Path | str,
    cfg: RunConfig,
    round_no: int,
    *,
    index: int = 0,
) -> MetaReviewResult:
    """Review current/candidate results from the same scheduled training batch."""
    del round_no, index
    current_dir = Path(current_harness_dir)
    candidate_dir = Path(candidate_harness_dir)
    try:
        workbench = MetaWorkbench.load(_workbench_arg(cfg))
        declared_hash = str(cfg.meta_workbench_sha256 or "")
        if declared_hash:
            workbench.assert_hash(declared_hash)
        else:
            cfg.meta_workbench_sha256 = workbench.sha256
    except (FileNotFoundError, OSError, ValueError) as exc:
        return MetaReviewResult(error=f"invalid frozen meta workbench: {exc}")

    try:
        hb = _hb.require_harbor(cfg.harbor_min_version)
    except _hb.HarborUnavailable as exc:
        return MetaReviewResult(error=str(exc))
    try:
        environment_fields = _hb.environment_config_fields(hb, cfg)
    except _hb.HarborUnavailable as exc:
        return MetaReviewResult(error=str(exc))
    try:
        target_agent = HarnessLayout.from_dir(current_dir).agent
    except ValueError as exc:
        return MetaReviewResult(error=f"invalid shared Meta runtime harness: {exc}")
    runtime_sha256 = _harness_sha256(current_dir)
    common_kwargs: dict[str, Any] = {
        "rsibench_task_agent_dir": str(current_dir),
        "rsibench_candidate_dir": str(candidate_dir),
        "rsibench_meta_workspace_dir": str(meta_workspace_dir),
        "rsibench_review_mode": True,
        "rsibench_workbench_dir": str(workbench.root),
        "rsibench_workbench_sha256": workbench.sha256,
        "rsibench_shared_runtime_sha256": runtime_sha256,
        "rsibench_shared_runtime_manifest": _shared_runtime_manifest(current_dir),
        "rsibench_causal_mode": (
            str(cfg.meta_strategy or "direct") == "causal"
        ),
    }
    try:
        import_path, env, agent_kwargs, mounts, meta_model_name = _meta_adapter(
            current_dir, cfg, common_kwargs
        )
    except ValueError as exc:
        return MetaReviewResult(error=str(exc))
    if target_agent == "pi":
        pi_error = _mount_pi_toolchain_for_meta(cfg, env, mounts)
        if pi_error is not None:
            return MetaReviewResult(error=pi_error)

    trials_dir = Path(cfg.harbor_trials_dir)
    trials_dir.mkdir(parents=True, exist_ok=True)
    meta_timeout = cfg.meta_run_timeout
    meta_override = float(meta_timeout) if meta_timeout else None
    if str(cfg.meta_strategy or "direct") == "causal":
        meta_override = min(300.0, meta_override) if meta_override else 300.0
    _apply_meta_time_budget_env(env, meta_override)
    setup_timeout = cfg.cli_setup_timeout
    verifier_timeout = cfg.verifier_timeout
    verifier_max_timeout = cfg.verifier_max_timeout

    def _run_once() -> MetaReviewResult:
        config = hb.TrialConfig(
            task=hb.TaskConfig(path=Path(_task_pkg_path(cfg))),
            trials_dir=trials_dir,
            agent=hb.AgentConfig(
                import_path=import_path,
                model_name=meta_model_name,
                env=env,
                extra_allowed_hosts=_meta_gateway_hosts(env),
                kwargs=agent_kwargs,
                override_timeout_sec=meta_override,
                override_setup_timeout_sec=(
                    float(setup_timeout) if setup_timeout else None
                ),
            ),
            environment=hb.EnvironmentConfig(
                **environment_fields,
                delete=cfg.harbor_delete_environment,
                force_build=cfg.harbor_force_build,
                mounts_json=mounts or None,
            ),
            verifier=hb.VerifierConfig(
                override_timeout_sec=(
                    float(verifier_timeout) if verifier_timeout else None
                ),
                max_timeout_sec=(
                    float(verifier_max_timeout) if verifier_max_timeout else None
                ),
            ),
        )

        reservation = None
        try:
            reservation = _reserve_launch_resources(cfg)
        except (OSError, RuntimeError, TimeoutError) as exc:
            return MetaReviewResult(error=f"launch admission failed: {exc}")
        try:
            result = _run_trial_with_controller_timeout(hb, config, meta_override)
        except Exception as exc:
            return MetaReviewResult(
                error=f"harbor meta review failed: {type(exc).__name__}: {exc}"
            )
        finally:
            if reservation is not None:
                reservation.release()
        trial_dir = trials_dir / getattr(
            result, "trial_name", getattr(config, "trial_name", "")
        )
        exc_info = getattr(result, "exception_info", None)
        provider_events = _runtime_provider_retry_events(
            trial_dir, completed=exc_info is None
        )
        if exc_info is not None:
            detail = (
                f"{getattr(exc_info, 'exception_type', 'Error')}: "
                f"{getattr(exc_info, 'exception_message', '')}"
            )
            return MetaReviewResult(
                error=f"harbor meta review exception: {detail}".strip(),
                trial_dir=str(trial_dir),
                provider_events=provider_events,
            )

        tokens, cost_usd = _tokens_of(result)
        verifier_reward = _verifier_reward(result)
        if verifier_reward is None:
            return MetaReviewResult(
                error="harbor meta review structural verifier produced no reward",
                tokens=tokens,
                cost_usd=cost_usd,
                trial_dir=str(trial_dir),
                provider_events=provider_events,
            )
        if verifier_reward <= 0:
            return MetaReviewResult(
                error="AgentCapabilityError: meta review structural verifier rejected output",
                tokens=tokens,
                cost_usd=cost_usd,
                trial_dir=str(trial_dir),
                provider_events=provider_events,
            )
        if tokens <= 0 and not _has_agent_activity(trial_dir):
            return MetaReviewResult(
                error="harbor meta review produced zero tokens and no agent activity",
                trial_dir=str(trial_dir),
                provider_events=provider_events,
            )
        runtime_evidence, runtime_error = _shared_runtime_evidence(
            trial_dir,
            expected_agent=target_agent,
            expected_sha256=runtime_sha256,
        )
        if runtime_error is not None or runtime_evidence is None:
            return MetaReviewResult(
                error=runtime_error or "shared Meta runtime evidence is missing",
                tokens=tokens,
                cost_usd=cost_usd,
                trial_dir=str(trial_dir),
                provider_events=provider_events,
            )
        try:
            summary = _read_required_review_text(trial_dir / "agent" / "summary.md")
            selection_path = trial_dir / "agent" / "selection.json"
            if selection_path.is_file():
                selection_value = extract_final_submission_json(
                    _read_required_review_text(selection_path),
                    required_keys=("decision", "rationale"),
                )
            else:
                selection_value = extract_meta_submission_from_trial(
                    trial_dir,
                    required_keys=("decision", "rationale"),
                    artifact_relpath="agent/selection.json",
                )
            selection = parse_meta_selection(selection_value)
            diff_path = trial_dir / "agent" / "review-harness.diff"
            if diff_path.is_file() and diff_path.read_text(
                encoding="utf-8", errors="replace"
            ).strip():
                raise ValueError("review trial attempted to edit a read-only harness")
            try:
                review_context = extract_final_submission_json(
                    Path(review_path).read_text(encoding="utf-8")
                )
                evidence_lists = [
                    review_context.get("current_task_ids"),
                    review_context.get("candidate_task_ids"),
                ]
                if all(value is None for value in evidence_lists):
                    evidence_lists = [review_context.get("task_ids", [])]
                if any(
                    not isinstance(value, list)
                    or not all(isinstance(task_id, str) for task_id in value)
                    for value in evidence_lists
                ):
                    raise ValueError("review context training task IDs must be string lists")
                allowed_ids = {
                    task_id for value in evidence_lists for task_id in value
                }
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid review evidence context: {exc}") from exc
            unknown_ids = set(selection.evidence_task_ids) - allowed_ids
            if unknown_ids:
                raise ValueError(
                    f"selection cites unknown training task IDs: {sorted(unknown_ids)}"
                )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return MetaReviewResult(
                error=f"AgentCapabilityError: meta review selection failed: {exc}",
                tokens=tokens,
                cost_usd=cost_usd,
                trial_dir=str(trial_dir),
                provider_events=provider_events,
            )
        return MetaReviewResult(
            summary=summary,
            selection=selection,
            tokens=tokens,
            cost_usd=cost_usd,
            trial_dir=str(trial_dir),
            provider_events=provider_events,
            meta_runtime_mode=runtime_evidence["mode"],
            meta_runtime_agent=runtime_evidence["runtime_agent"],
            meta_runtime_harness_sha256=runtime_evidence[
                "runtime_harness_sha256"
            ],
        )

    max_retries = _meta_retry_limit(cfg)
    final, failures = run_with_infra_retries(
        _run_once,
        max_retries=max_retries,
        error_of=lambda r: r.error,
    )
    prior_failures = [attempt for attempt in failures if attempt is not final]
    final.retry_index = len(prior_failures)
    if final.error:
        final.failure_disposition = classify_failure(final.error).value
        final.retry_exhausted = len(failures) >= max_retries + 1
    for idx, attempt in enumerate(prior_failures):
        final.tokens += attempt.tokens
        if attempt.cost_usd is not None:
            final.cost_usd = float(final.cost_usd or 0.0) + float(attempt.cost_usd)
        final.provider_events.append(
            {
                "kind": "meta_infra_retry",
                "attempt": idx,
                "detail": attempt.error,
                "trial_dir": attempt.trial_dir,
            }
        )
    return final


def _read_required_review_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"required review output is empty: {path.name}")
    return text


def _tokens_of(result: Any) -> tuple[int, float | None]:
    ar = getattr(result, "agent_result", None)
    if ar is None:
        return 0, None
    tokens = int(getattr(ar, "n_input_tokens", 0) or 0) + int(
        getattr(ar, "n_output_tokens", 0) or 0
    )
    return tokens, getattr(ar, "cost_usd", None)


def _verifier_reward(result: Any) -> float | None:
    verifier = getattr(result, "verifier_result", None)
    rewards = getattr(verifier, "rewards", None)
    if not isinstance(rewards, dict):
        return None
    value = rewards.get("reward")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _read_diff(trial_dir: Path) -> str:
    patch = trial_dir / "agent" / "rsibench-diff.patch"
    if patch.is_file():
        return patch.read_text(encoding="utf-8", errors="replace")
    return ""


def _has_agent_activity(trial_dir: Path) -> bool:
    """Whether Harbor persisted non-empty agent output besides our diff."""
    agent_dir = trial_dir / "agent"
    if not agent_dir.is_dir():
        return False
    for path in agent_dir.rglob("*"):
        if not path.is_file() or path.name == "rsibench-diff.patch":
            continue
        try:
            if path.stat().st_size > 0:
                return True
        except OSError:
            continue
    return False


def _run_trial_with_controller_timeout(
    hb: Any, config: Any, timeout: float | None
) -> Any:
    """Use the controller watchdog when the Harbor bridge supports it."""
    runner = _hb.run_trial_sync
    override = os.environ.get("RSIBENCH_HARBOR_CONTROLLER_TIMEOUT_SECONDS", "").strip()
    if override:
        try:
            cap = float(override)
            timeout = cap if timeout is None else min(float(timeout), cap)
        except ValueError:
            pass
    try:
        parameters = inspect.signature(runner).parameters.values()
    except (TypeError, ValueError):
        parameters = ()
    supports_keyword = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        or parameter.name == "controller_timeout_sec"
        for parameter in parameters
    )
    if supports_keyword:
        return runner(hb, config, controller_timeout_sec=timeout)
    return runner(hb, config)
