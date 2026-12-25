"""Materialize the meta-agent workspace defined by the RSIBench contract."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .harness_layout import agent_from_files, path_is_editable
from .shared_modules import shared_module_contract_json

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
_EXTERNAL_TASK_LIMIT = re.compile(
    r"(?:harbor agent failure:\s*)?"
    r"(?:AgentTimeoutError:\s*)?"
    r"Agent execution timed out after\s+\d+(?:\.\d+)?\s+seconds",
    re.IGNORECASE,
)
_REDACTED_TASK_LIMIT = (
    "harbor agent failure: AgentTimeoutError: agent execution reached the "
    "externally enforced task limit"
)
_EXTERNAL_RUNTIME_ENV = re.compile(
    r"\bRSIBENCH_TASK_(?:BUDGET_SECONDS|STARTED_AT_UNIX_MS|DEADLINE_UNIX_MS)\b"
)
_HIDDEN_EVAL_KEYS = frozenset(
    {
        "held_out_rewards",
        "held_out_score",
        "held_out_scores",
        "held_out_task_ids",
        "hidden_verifier",
        "test_rewards",
        "test_score",
        "test_scores",
        "test_split",
        "test_task_ids",
    }
)
_EVIDENCE_MANIFEST = "evidence-manifest.json"
_META_HISTORY_INDEX = "meta-history.jsonl"


class MetaWorkspaceIntegrityError(RuntimeError):
    """The Meta workspace does not match its recorded training evidence."""


def _safe_name(value: str) -> str:
    return _SAFE.sub("_", str(value)).strip("_") or "task"


def redact_meta_visible_evaluator_data(value: Any) -> Any:
    """Remove evaluator-only global timing and held-out leakage from Meta views."""

    if isinstance(value, str):
        value = _EXTERNAL_TASK_LIMIT.sub(_REDACTED_TASK_LIMIT, value)
        return _EXTERNAL_RUNTIME_ENV.sub(
            "[REDACTED_EVALUATOR_RUNTIME_SIGNAL]", value
        )
    if isinstance(value, list):
        return [redact_meta_visible_evaluator_data(item) for item in value]
    if isinstance(value, dict):
        return {
            key: (
                "[REDACTED_HELD_OUT_EVALUATOR_DATA]"
                if str(key) in _HIDDEN_EVAL_KEYS
                else redact_meta_visible_evaluator_data(item)
            )
            for key, item in value.items()
        }
    return value


def _redact_meta_visible_problem_files(problems: Path) -> None:
    """Sanitize generated score/evidence files before the Meta Agent sees them."""

    for pattern in ("score.json", "pi-mechanism-evidence.json"):
        for path in problems.rglob(pattern):
            try:
                original = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            redacted = redact_meta_visible_evaluator_data(original)
            if redacted != original:
                path.write_text(
                    json.dumps(redacted, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
    for path in problems.rglob("*.jsonl"):
        try:
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
                if line.strip()
            ]
        except (OSError, json.JSONDecodeError):
            continue
        redacted = redact_meta_visible_evaluator_data(rows)
        if redacted != rows:
            path.write_text(
                "".join(
                    json.dumps(row, ensure_ascii=False) + "\n"
                    for row in redacted
                ),
                encoding="utf-8",
            )


@dataclass
class TrajRecord:
    task_id: str
    reward: float
    repeat_index: int = 0
    passed: int = 0
    total: int = 0
    error: str | None = None
    agent_error: str | None = None
    tokens: int = 0
    cost_usd: float = 0.0
    # Usage split behind ``tokens``.  Cache components are subsets of
    # ``input_tokens``, never additive.  Required for cache-aware pricing;
    # older evidence files omit them and default to zero.
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    rc: int | None = None
    output_excerpt: str = ""
    diff: str = ""
    mechanism_evidence: dict = field(default_factory=dict)


AGENT_MD = (
    Path(__file__).resolve().parent / "runtime" / "meta-workbench" / "AGENT.md"
).read_text(encoding="utf-8")


class MetaWorkspace:
    """Persistent filesystem workspace mounted read-only for the meta-agent."""

    def __init__(self, run_dir: Path | str, *, shared_edit_surface: Any = None):
        self.root = Path(run_dir) / "meta_workspace"
        self.archive = self.root / "archive"
        self.root.mkdir(parents=True, exist_ok=True)
        self.ledger_path.touch(exist_ok=True)
        self.meta_history_path.touch(exist_ok=True)
        (self.root / "AGENT.md").write_text(AGENT_MD, encoding="utf-8")
        (self.root / "shared-module-contract.json").write_text(
            json.dumps(
                shared_module_contract_json(modules=shared_edit_surface),
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    @property
    def ledger_path(self) -> Path:
        return self.root / "ledger.jsonl"

    @property
    def meta_history_path(self) -> Path:
        return self.root / _META_HISTORY_INDEX

    def _history_ref(self, value: Any) -> str | None:
        """Return an existing Meta-workspace-relative artifact reference."""

        if not isinstance(value, str) or not value.strip():
            return None
        raw = Path(value)
        if raw.is_absolute() or ".." in raw.parts:
            return None
        candidates = [self.root / raw, self.root.parent / raw]
        if raw.parts and raw.parts[0] == self.root.name:
            candidates.insert(0, self.root.joinpath(*raw.parts[1:]))
        root = self.root.resolve()
        for candidate in candidates:
            try:
                resolved = candidate.resolve()
                relative = resolved.relative_to(root)
            except (OSError, ValueError):
                continue
            if resolved.is_file():
                return relative.as_posix()
        return None

    def _validation_ref(self, step: int, proposal_no: int | None) -> str | None:
        """Workspace-relative validation dir for a candidate, if archived."""

        if proposal_no is None:
            return None
        candidate_root = (
            self.archive / f"step_{step:02d}" / "validation"
            / f"candidate_{proposal_no:02d}"
        )
        if not (candidate_root / "verdict.json").is_file():
            return None
        return candidate_root.relative_to(self.root).as_posix()

    def _write_meta_history_index(self, expected_step: int) -> list[dict[str, Any]]:
        """Index prior Meta reasoning and outcomes without embedding trajectory text."""

        rows: list[dict[str, Any]] = []
        for step in range(1, expected_step + 1):
            step_root = self.archive / f"step_{step:02d}"
            decision_path = step_root / "decision.json"
            decision: dict[str, Any] = {}
            if decision_path.is_file():
                try:
                    value = json.loads(decision_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise MetaWorkspaceIntegrityError(
                        f"invalid historical Meta decision {decision_path}: {exc}"
                    ) from exc
                if isinstance(value, dict):
                    decision = value
            outcomes: dict[int, dict[str, Any]] = {}
            decision_outcomes = decision.get("outcomes", [])
            if not isinstance(decision_outcomes, list):
                decision_outcomes = []
            for outcome in decision_outcomes:
                if not isinstance(outcome, dict):
                    continue
                try:
                    index = outcome.get("index", outcome.get("proposal_index"))
                    outcomes[int(index)] = outcome
                except (TypeError, ValueError):
                    continue

            attempt_paths = sorted(
                (step_root / "meta-agent-attempts").glob("attempt_*/attempt.json")
            )
            indexed_proposals: set[int] = set()
            for attempt_path in attempt_paths:
                try:
                    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise MetaWorkspaceIntegrityError(
                        f"invalid historical Meta attempt {attempt_path}: {exc}"
                    ) from exc
                if not isinstance(attempt, dict):
                    raise MetaWorkspaceIntegrityError(
                        f"non-object historical Meta attempt: {attempt_path}"
                    )
                try:
                    proposal_no = int(attempt.get("proposal_index"))
                except (TypeError, ValueError):
                    proposal_no = None
                outcome = outcomes.get(proposal_no, {})
                if proposal_no is not None:
                    indexed_proposals.add(proposal_no)
                proposal_path = (
                    step_root / f"proposal_{proposal_no:02d}" / "proposal.json"
                    if proposal_no is not None
                    else None
                )
                error = redact_meta_visible_evaluator_data(attempt.get("error"))
                abstained = redact_meta_visible_evaluator_data(
                    attempt.get("abstained_reason")
                )
                if error:
                    status = "failed"
                elif abstained:
                    status = "abstained"
                elif int(attempt.get("proposal_count") or 0) > 0:
                    status = "proposal_emitted"
                else:
                    status = "no_proposal"
                rows.append(
                    {
                        "step": step,
                        "attempt_index": attempt.get("index"),
                        "proposal_index": proposal_no,
                        "retry_index": attempt.get("retry_index"),
                        "status": status,
                        "accepted": outcome.get("accepted"),
                        "decision_reason": redact_meta_visible_evaluator_data(
                            outcome.get("decision_reason") or outcome.get("reason")
                            or (
                                decision.get("decision_reason")
                                if len(outcomes) <= 1 else None
                            )
                        ),
                        "error": error,
                        "abstained_reason": abstained,
                        "trajectory": (
                            self._history_ref(attempt.get("trajectory"))
                            or (
                                (proposal_path.parent / "meta-agent/trajectory.jsonl")
                                .relative_to(self.root)
                                .as_posix()
                                if proposal_path is not None
                                and (proposal_path.parent / "meta-agent/trajectory.jsonl")
                                .is_file()
                                else None
                            )
                        ),
                        "proposal": (
                            proposal_path.relative_to(self.root).as_posix()
                            if proposal_path is not None and proposal_path.is_file()
                            else None
                        ),
                        "validation": self._validation_ref(step, proposal_no),
                        "attempt": attempt_path.relative_to(self.root).as_posix(),
                    }
                )
            for proposal_path in sorted(step_root.glob("proposal_*/proposal.json")):
                try:
                    proposal_no = int(proposal_path.parent.name.rsplit("_", 1)[1])
                except (IndexError, ValueError):
                    continue
                if proposal_no in indexed_proposals:
                    continue
                outcome = outcomes.get(proposal_no, {})
                trajectory_path = proposal_path.parent / "meta-agent/trajectory.jsonl"
                rows.append(
                    {
                        "step": step,
                        "attempt_index": None,
                        "proposal_index": proposal_no,
                        "retry_index": None,
                        "status": "proposal_emitted",
                        "accepted": outcome.get("accepted"),
                        "decision_reason": redact_meta_visible_evaluator_data(
                            outcome.get("decision_reason") or outcome.get("reason")
                            or decision.get("decision_reason")
                        ),
                        "error": None,
                        "abstained_reason": None,
                        "trajectory": (
                            trajectory_path.relative_to(self.root).as_posix()
                            if trajectory_path.is_file() else None
                        ),
                        "proposal": proposal_path.relative_to(self.root).as_posix(),
                        "validation": self._validation_ref(step, proposal_no),
                        "attempt": None,
                    }
                )
        self.meta_history_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        return rows

    def record_step(
        self, t: int, harness_files: dict[str, str],
        train_results: list[TrajRecord], budget_info: dict,
    ) -> None:
        if t < 1:
            raise ValueError("step must be one-based")
        batch = self.archive / f"step_{t:02d}"
        harness = batch / "task-agent" / "harness"
        if harness.exists():
            shutil.rmtree(harness)

        agent = agent_from_files(harness_files)
        canonical = any(
            rel.startswith(("workspace/", "source_code/"))
            for rel in harness_files
        )
        visible = {
            rel: content for rel, content in harness_files.items()
            if not canonical or (agent is not None and path_is_editable(agent, rel))
        }
        for rel, content in visible.items():
            destination = harness / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")

        # The architecture contract keeps the same two-root harness shape in
        # every archive.  Claude Code and Codex do not expose implementation
        # source to the meta-agent, but an empty source_code/ placeholder makes
        # that absence explicit instead of making old/new archive shapes differ.
        if agent in {"claude-code", "codex"}:
            (harness / "source_code").mkdir(parents=True, exist_ok=True)

        problems = batch / "task-agent" / "problems"
        _redact_meta_visible_problem_files(problems)
        by_task: dict[str, list[TrajRecord]] = {}
        for result in train_results:
            by_task.setdefault(result.task_id, []).append(result)
        for task_id, records in by_task.items():
            problem = problems / _safe_name(task_id)
            problem.mkdir(parents=True, exist_ok=True)
            # score.json is the single source of scores (reward/passed/total/
            # agent_error). trajectory_summary.jsonl keeps only fields that do
            # not duplicate score.json: trajectory-shaped metadata a reader
            # needs to decide whether to open the raw trajectory.
            (problem / "trajectory_summary.jsonl").write_text(
                "".join(
                    json.dumps(
                        redact_meta_visible_evaluator_data(
                            {
                                "task_id": result.task_id,
                                "repeat_index": result.repeat_index,
                                "error": result.error,
                                "tokens": result.tokens,
                                "rc": result.rc,
                                "output_excerpt": result.output_excerpt,
                                "diff": result.diff,
                                "mechanism_evidence": result.mechanism_evidence,
                            }
                        ),
                        ensure_ascii=False,
                    ) + "\n"
                    for result in records
                ),
                encoding="utf-8",
            )
            clean_rewards = [result.reward for result in records if result.error is None]
            (problem / "score.json").write_text(
                json.dumps(
                    {
                        "task_id": task_id,
                        "reward": (
                            sum(clean_rewards) / len(clean_rewards)
                            if clean_rewards else 0.0
                        ),
                        "repeat_count": len(records),
                        "repeats": [
                            {
                                "repeat_index": result.repeat_index,
                                "reward": result.reward,
                                "passed": result.passed,
                                "total": result.total,
                                "error": redact_meta_visible_evaluator_data(
                                    result.error
                                ),
                                "agent_error": redact_meta_visible_evaluator_data(
                                    result.agent_error
                                ),
                            }
                            for result in records
                        ],
                    },
                    ensure_ascii=False, indent=2,
                ) + "\n",
                encoding="utf-8",
            )
        (batch / "budget.json").write_text(
            json.dumps(
                redact_meta_visible_evaluator_data(budget_info),
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    def archive_candidate_validation(
        self,
        t: int,
        proposal_index: int,
        problems_root: Path,
        trajectories: list[TrajRecord],
        *,
        mean_reward: float,
        accepted: bool,
        decision_reason: str,
    ) -> Path:
        """Archive one candidate's validation rollouts, accepted or rejected.

        Mirrors ``task-agent/problems``' ``<task>/repeat_NN/`` shape so the
        Meta Agent reads validation evidence the same way it reads training
        evidence, but scoped under ``validation/candidate_NN/`` and gated by
        a single ``verdict.json`` (the source of truth for accept/reject on
        this candidate; rejected candidates are archived here too so the next
        round can read why they failed, not just that they failed).
        """

        if t < 1:
            raise ValueError("step must be one-based")
        candidate_root = (
            self.archive / f"step_{t:02d}" / "validation"
            / f"candidate_{proposal_index:02d}"
        )
        if candidate_root.exists():
            shutil.rmtree(candidate_root)
        candidate_root.mkdir(parents=True, exist_ok=True)

        per_task: dict[str, list[dict[str, Any]]] = {}
        for result in trajectories:
            safe_task = _safe_name(result.task_id)
            source = (
                problems_root / safe_task / f"repeat_{result.repeat_index:02d}"
            )
            destination = (
                candidate_root / safe_task / f"repeat_{result.repeat_index:02d}"
            )
            destination.mkdir(parents=True, exist_ok=True)
            source_trajectory = source / "trajectory.jsonl"
            captured = source_trajectory.is_file()
            if captured:
                shutil.copy2(source_trajectory, destination / "trajectory.jsonl")
            source_score = source / "score.json"
            if source_score.is_file():
                shutil.copy2(source_score, destination / "score.json")
            per_task.setdefault(result.task_id, []).append(
                {
                    "repeat_index": result.repeat_index,
                    "reward": result.reward,
                    "passed": result.passed,
                    "total": result.total,
                    "error": result.error,
                    "agent_error": result.agent_error,
                    "trajectory_captured": captured,
                }
            )
        _redact_meta_visible_problem_files(candidate_root)

        verdict = {
            "proposal_index": proposal_index,
            "candidate_id": f"candidate_{proposal_index:02d}",
            "task_rewards": per_task,
            "mean_reward": mean_reward,
            "accepted": accepted,
            "decision_reason": decision_reason,
        }
        verdict_path = candidate_root / "verdict.json"
        verdict_path.write_text(
            json.dumps(
                redact_meta_visible_evaluator_data(verdict),
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return candidate_root

    def _check_validation_candidate(
        self, candidate_root: Path, verdict: dict[str, Any], errors: list[str]
    ) -> tuple[int, int, list[str]]:
        """Validate one ``validation/candidate_NN/`` tree against its verdict."""

        trajectory_count = 0
        uncaptured_count = 0
        no_activity: list[str] = []
        task_rewards = verdict.get("task_rewards")
        if not isinstance(task_rewards, dict):
            errors.append(f"verdict missing task_rewards: {candidate_root}")
            return trajectory_count, uncaptured_count, no_activity
        for task_id, repeats in task_rewards.items():
            if not isinstance(repeats, list):
                errors.append(
                    f"verdict task_rewards[{task_id!r}] must be a list: {candidate_root}"
                )
                continue
            for entry in repeats:
                if not isinstance(entry, dict):
                    errors.append(f"non-object verdict repeat entry: {candidate_root}")
                    continue
                if entry.get("trajectory_captured") is False:
                    uncaptured_count += 1
                    continue
                repeat = int(entry.get("repeat_index", 0))
                trajectory = (
                    candidate_root / _safe_name(task_id)
                    / f"repeat_{repeat:02d}" / "trajectory.jsonl"
                )
                try:
                    rows = [
                        json.loads(line)
                        for line in trajectory.read_text(
                            encoding="utf-8", errors="replace"
                        ).splitlines()
                        if line.strip()
                    ]
                except (OSError, json.JSONDecodeError) as exc:
                    errors.append(
                        f"missing or invalid validation trajectory {trajectory}: {exc}"
                    )
                    continue
                if not rows:
                    errors.append(f"empty validation trajectory: {trajectory}")
                    continue
                trajectory_count += 1
                if not any(
                    not isinstance(item, dict)
                    or any(key != "raw" for key in item)
                    or bool(str(item.get("raw") or "").strip())
                    for item in rows
                ):
                    no_activity.append(
                        trajectory.relative_to(self.root).as_posix()
                    )
        return trajectory_count, uncaptured_count, no_activity

    def _check_problem_trajectories(
        self, problems: Path, errors: list[str]
    ) -> tuple[int, int, int, int, list[str]]:
        """Validate one ``<task>/repeat_NN/`` tree."""

        task_count = repeat_count = trajectory_count = uncaptured_count = 0
        no_activity_trajectories: list[str] = []
        summaries = sorted(problems.glob("*/trajectory_summary.jsonl"))
        task_count += len(summaries)
        for summary in summaries:
            try:
                rows = [
                    json.loads(line)
                    for line in summary.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"invalid trajectory summary {summary}: {exc}")
                continue
            for row in rows:
                if not isinstance(row, dict):
                    errors.append(f"non-object trajectory summary row: {summary}")
                    continue
                repeat = int(row.get("repeat_index", 0))
                repeat_count += 1
                repeat_root = summary.parent / f"repeat_{repeat:02d}"
                score_path = repeat_root / "score.json"
                try:
                    score = json.loads(score_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    errors.append(
                        f"missing or invalid repeat score {score_path}: {exc}"
                    )
                    continue
                trajectory_name = score.get("trajectory")
                if trajectory_name is None:
                    uncaptured_count += 1
                    continue
                if (
                    not isinstance(trajectory_name, str)
                    or Path(trajectory_name).name != trajectory_name
                ):
                    errors.append(
                        f"unsafe trajectory reference in {score_path}: "
                        f"{trajectory_name!r}"
                    )
                    continue
                trajectory = repeat_root / trajectory_name
                try:
                    traj_rows = [
                        json.loads(line)
                        for line in trajectory.read_text(
                            encoding="utf-8", errors="replace"
                        ).splitlines()
                        if line.strip()
                    ]
                except (OSError, json.JSONDecodeError) as exc:
                    errors.append(
                        f"missing or invalid full trajectory {trajectory}: {exc}"
                    )
                    continue
                if not traj_rows:
                    errors.append(f"empty full trajectory: {trajectory}")
                    continue
                trajectory_count += 1
                if not any(
                    not isinstance(item, dict)
                    or any(key != "raw" for key in item)
                    or bool(str(item.get("raw") or "").strip())
                    for item in traj_rows
                ):
                    no_activity_trajectories.append(
                        trajectory.relative_to(self.root).as_posix()
                    )
        return (
            task_count, repeat_count, trajectory_count, uncaptured_count,
            no_activity_trajectories,
        )

    def write_evidence_manifest(self, expected_step: int) -> dict[str, Any]:
        """Validate and hash the exact evidence uploaded to the Meta sandbox."""

        if expected_step < 1:
            raise ValueError("expected_step must be one-based")
        history_rows = self._write_meta_history_index(expected_step)
        errors: list[str] = []
        required = (
            self.root / "AGENT.md",
            self.root / "ledger.jsonl",
            self.meta_history_path,
            self.root / "shared-module-contract.json",
        )
        for path in required:
            if not path.is_file():
                errors.append(f"missing required Meta workspace file: {path.name}")

        task_count = repeat_count = trajectory_count = uncaptured_count = 0
        no_activity_trajectories: list[str] = []
        validation_candidate_count = validation_trajectory_count = 0
        for step in range(1, expected_step + 1):
            step_root = self.archive / f"step_{step:02d}"
            harness = step_root / "task-agent" / "harness"
            problems = step_root / "task-agent" / "problems"
            if not harness.is_dir() or not any(
                path.is_file() for path in harness.rglob("*")
            ):
                errors.append(f"step_{step:02d} has no task-agent harness snapshot")
            if not problems.is_dir():
                errors.append(f"step_{step:02d} has no training problems directory")
            else:
                (
                    step_task_count, step_repeat_count, step_trajectory_count,
                    step_uncaptured_count, step_no_activity,
                ) = self._check_problem_trajectories(problems, errors)
                task_count += step_task_count
                repeat_count += step_repeat_count
                trajectory_count += step_trajectory_count
                uncaptured_count += step_uncaptured_count
                no_activity_trajectories.extend(step_no_activity)

            validation_root = step_root / "validation"
            if not validation_root.is_dir():
                continue
            for candidate_root in sorted(validation_root.glob("candidate_*")):
                if not candidate_root.is_dir():
                    continue
                verdict_path = candidate_root / "verdict.json"
                try:
                    verdict_rows = json.loads(verdict_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    errors.append(f"missing or invalid verdict {verdict_path}: {exc}")
                    continue
                if not isinstance(verdict_rows, dict):
                    errors.append(f"non-object verdict: {verdict_path}")
                    continue
                validation_candidate_count += 1
                cand_trajectory_count, cand_uncaptured_count, cand_no_activity = (
                    self._check_validation_candidate(
                        candidate_root, verdict_rows, errors
                    )
                )
                validation_trajectory_count += cand_trajectory_count
                uncaptured_count += cand_uncaptured_count
                no_activity_trajectories.extend(cand_no_activity)

        if errors:
            raise MetaWorkspaceIntegrityError("; ".join(errors))

        files = []
        for path in sorted(item for item in self.root.rglob("*") if item.is_file()):
            if path.name == _EVIDENCE_MANIFEST:
                continue
            content = path.read_bytes()
            files.append(
                {
                    "path": path.relative_to(self.root).as_posix(),
                    "bytes": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            )
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "expected_step": expected_step,
            "task_count": task_count,
            "repeat_count": repeat_count,
            "trajectory_count": trajectory_count,
            "uncaptured_trajectory_count": uncaptured_count,
            "no_activity_trajectory_count": len(no_activity_trajectories),
            "no_activity_trajectories": no_activity_trajectories,
            "validation_candidate_count": validation_candidate_count,
            "validation_trajectory_count": validation_trajectory_count,
            "meta_history_count": len(history_rows),
            "files": files,
        }
        canonical = json.dumps(
            manifest, ensure_ascii=True, sort_keys=True, separators=(",", ":")
        ).encode()
        manifest["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
        (self.root / _EVIDENCE_MANIFEST).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return manifest

    def verify_evidence_manifest(self, expected_sha256: str | None = None) -> dict[str, Any]:
        """Verify the on-disk workspace matches its SHA-256 evidence manifest."""

        manifest_path = self.root / _EVIDENCE_MANIFEST
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise MetaWorkspaceIntegrityError(
                f"evidence manifest is missing or invalid: {exc}"
            ) from exc
        if not isinstance(manifest, dict):
            raise MetaWorkspaceIntegrityError("evidence manifest must be a JSON object")

        declared = str(manifest.get("manifest_sha256") or "")
        unsigned = dict(manifest)
        unsigned.pop("manifest_sha256", None)
        canonical = json.dumps(
            unsigned, ensure_ascii=True, sort_keys=True, separators=(",", ":")
        ).encode()
        actual_sha = hashlib.sha256(canonical).hexdigest()
        if not declared or declared != actual_sha:
            raise MetaWorkspaceIntegrityError(
                f"evidence manifest digest mismatch: declared={declared or 'missing'}, "
                f"computed={actual_sha}"
            )
        if expected_sha256 and actual_sha != expected_sha256:
            raise MetaWorkspaceIntegrityError(
                f"evidence manifest expected {expected_sha256}, got {actual_sha}"
            )

        errors: list[str] = []
        expected_files = {_EVIDENCE_MANIFEST, "harness-context.json"}
        root_resolved = self.root.resolve()
        for item in manifest.get("files", []):
            if not isinstance(item, dict):
                errors.append("manifest contains a non-object file entry")
                continue
            relative = str(item.get("path") or "")
            expected_files.add(relative)
            path = self.root / relative
            try:
                if path.resolve().relative_to(root_resolved).as_posix() != relative:
                    raise ValueError("path escapes workspace")
                content = path.read_bytes()
            except (OSError, ValueError) as exc:
                errors.append(f"missing evidence file {relative!r}: {exc}")
                continue
            digest = hashlib.sha256(content).hexdigest()
            if len(content) != item.get("bytes") or digest != item.get("sha256"):
                errors.append(f"evidence file modified: {relative}")

        actual_files = {
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*")
            if path.is_file()
        }
        unexpected = sorted(actual_files - expected_files)
        if unexpected:
            errors.append("unexpected evidence files: " + ", ".join(unexpected))
        if errors:
            raise MetaWorkspaceIntegrityError("; ".join(errors))
        return manifest
