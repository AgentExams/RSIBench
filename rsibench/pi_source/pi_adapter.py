"""Recursive Pi adapter for Pi source Meta-agent edits.

The Meta-agent is the currently accepted, locally-built Pi generation.  It
edits the next candidate worktree with Pi's native file tools and returns the
same controller protocol used by other adapters.  Git, builds, gates, rollback,
and acceptance remain controller-owned.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from ..config import RunConfig
from .evolution import PiSourceEvolution
from ..counterfactual_gate import build_counterfactual_contract
from .meta_protocol import (
    MetaSourceEditRequest,
    MetaSourceEditResponse,
    MetaSourcePostReviewRequest,
    MetaSourcePostReviewResponse,
    MetaSourceSubmissionError,
    post_review_response_json_schema,
    response_json_schema,
)
from .modules import SourceModuleRegistry
from ..causal_components import resolve_causal_components
from ..infra_retry import (
    is_retryable_infrastructure_error,
    retry_delay_seconds,
    run_with_infra_retries,
)
from ..submission_parser import (
    extract_final_submission_json,
    extract_submission_from_events,
    parse_jsonl_events,
)


if TYPE_CHECKING:
    from ..integrations.harbor_meta_agent import PiSourceHarborResult


_DEFAULT_POST_REVIEW_TIMEOUT_SECONDS = 300
# A retryable provider failure is only worth waiting out when the wall-clock
# budget still leaves the Meta-agent a usable working window afterwards.  A
# throttled route costs 30 minutes per wait (see ``retry_delay_seconds``), so
# without this floor the loop would sleep away the remainder of the round and
# then fail on a launch that never had time to think.
_MIN_RETRY_LAUNCH_SECONDS = 600


class PiSourceMetaAdapter:
    """Run the current accepted Pi generation as its own source Meta-agent."""

    def __init__(
        self,
        *,
        controller: PiSourceEvolution,
        registry: SourceModuleRegistry,
        node_executable: str | Path,
        api_key: str,
        base_url: str,
        model_id: str,
        timeout_seconds: int = 1200,
        run_config: RunConfig | None = None,
        harness_dir: str | Path | None = None,
        direct_mode: bool = False,
        causal_components: tuple[str, ...] = (),
    ) -> None:
        self.controller = controller
        self.registry = registry
        requested_node = str(node_executable)
        resolved_node = (
            requested_node
            if Path(requested_node).is_absolute()
            else (shutil.which(requested_node) or requested_node)
        )
        self.node_executable = Path(resolved_node).resolve()
        self.api_key = str(api_key).strip()
        self.base_url = str(base_url).strip()
        self.model_id = str(model_id).strip()
        self.timeout_seconds = int(timeout_seconds)
        self.run_config = run_config
        self.harness_dir = Path(harness_dir).resolve() if harness_dir else None
        self.direct_mode = bool(direct_mode)
        self.causal_components = frozenset(causal_components)
        # The same bounded fresh-sandbox budget the rollout side uses. Read off
        # the resolved run config so a cell's ``--infra-retries`` reaches the
        # Meta path too; workspace mode already spends it via
        # ``run_with_infra_retries``.
        self.infra_retries = run_config.infra_retries if run_config is not None else 0
        self.last_tokens = 0
        self.last_cost_usd = 0.0
        self.last_duration_seconds = 0.0
        self._candidate_deadline: float | None = None
        self._candidate_started_epoch_ms: int | None = None
        self._candidate_deadline_epoch_ms: int | None = None
        self._post_review_deadline: float | None = None
        self._post_review_started_epoch_ms: int | None = None
        self._post_review_deadline_epoch_ms: int | None = None
        self._session_checkpoint_dir: Path | None = None
        self._counterfactual_findings_checkpoint: Path | None = None
        if not self.node_executable.is_file():
            raise FileNotFoundError(
                f"Pi source Meta-agent Node is missing: {self.node_executable}"
            )
        if not self.api_key or self.api_key == "REPLACE_ME_API_KEY":
            raise ValueError("Pi source Meta-agent API credential is not configured")
        if not self.base_url or "example.invalid" in self.base_url:
            raise ValueError("Pi source Meta-agent base URL is not configured")
        if not self.model_id:
            raise ValueError("Pi source Meta-agent model id is not configured")
        if self.timeout_seconds < 1:
            raise ValueError("Pi source Meta-agent timeout must be positive")

    def begin_candidate(
        self,
        *,
        wall_clock_seconds: int | None = None,
        candidate_deadline: float | None = None,
        candidate_started_epoch_ms: int | None = None,
        candidate_deadline_epoch_ms: int | None = None,
    ) -> None:
        """Start the wall-clock budget shared by proposal and build repairs."""

        budget = int(wall_clock_seconds or self.timeout_seconds)
        now_epoch_ms = int(time.time() * 1000)
        self._candidate_deadline = candidate_deadline or (time.monotonic() + budget)
        self._candidate_started_epoch_ms = candidate_started_epoch_ms or now_epoch_ms
        self._candidate_deadline_epoch_ms = candidate_deadline_epoch_ms or (
            now_epoch_ms + budget * 1000
        )
        self._post_review_deadline = None
        self._post_review_started_epoch_ms = None
        self._post_review_deadline_epoch_ms = None
        self._session_checkpoint_dir = None
        self._counterfactual_findings_checkpoint = None

    def end_candidate(self) -> None:
        self._candidate_deadline = None
        self._candidate_started_epoch_ms = None
        self._candidate_deadline_epoch_ms = None
        self._post_review_deadline = None
        self._post_review_started_epoch_ms = None
        self._post_review_deadline_epoch_ms = None
        self._session_checkpoint_dir = None
        self._counterfactual_findings_checkpoint = None

    def seed_counterfactual_findings(self, path: Path | str) -> None:
        """Preload controller-carried findings before the first Harbor launch."""

        source = Path(path).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"counterfactual findings seed is missing: {source}")
        self._counterfactual_findings_checkpoint = source

    def renew_candidate_budget(self, *, wall_clock_seconds: int | None = None) -> None:
        """Give a revised proposal a fresh Meta budget without losing its session.

        Candidate training runs happen outside the Pi process.  Reset only the
        controller deadline/50%-70% steer clock; preserve the checkpointed Pi
        session and counterfactual findings so measured no-lift evidence returns
        to the same cumulative Meta-agent conversation.
        """

        budget = int(wall_clock_seconds or self.timeout_seconds)
        now_epoch_ms = int(time.time() * 1000)
        self._candidate_deadline = time.monotonic() + budget
        self._candidate_started_epoch_ms = now_epoch_ms
        self._candidate_deadline_epoch_ms = now_epoch_ms + budget * 1000

    def begin_post_review_budget(self) -> None:
        """Start the bounded, separately reported causal review gate.

        Direct and causal candidates share the same primary edit budget.  This
        non-editing review is evaluator overhead rather than a second source
        proposal, so it receives an independent fixed allowance (<= 300s)
        without resetting the shared B_edit candidate deadline.
        """

        budget = max(
            1,
            min(_DEFAULT_POST_REVIEW_TIMEOUT_SECONDS, int(self.timeout_seconds)),
        )
        now_epoch_ms = int(time.time() * 1000)
        self._post_review_deadline = time.monotonic() + budget
        self._post_review_started_epoch_ms = now_epoch_ms
        self._post_review_deadline_epoch_ms = now_epoch_ms + budget * 1000

    @classmethod
    def from_run_config(
        cls,
        cfg: RunConfig,
        *,
        controller: PiSourceEvolution,
        registry: SourceModuleRegistry | None = None,
        node_executable: str | Path | None = None,
        harness_dir: str | Path | None = None,
        meta_harness_dir: str | Path | None = None,
    ) -> "PiSourceMetaAdapter":
        # Pi still talks to an OpenAI-completions-compatible provider, but the
        # Meta role may use a different model, endpoint, and credential from
        # the task-agent. Missing role-specific variables preserve the legacy
        # shared route.
        from ..integrations.harbor_task_agent import _pi_meta_provider_values

        key, base_url, model_id = _pi_meta_provider_values(cfg)
        return cls(
            controller=controller,
            registry=registry or SourceModuleRegistry.pi_default(),
            node_executable=node_executable or cfg.pi_source_node_executable or "node",
            api_key=key,
            base_url=base_url,
            model_id=cfg.meta_model_id or model_id,
            timeout_seconds=int(cfg.meta_run_timeout or 1200),
            run_config=cfg,
            harness_dir=meta_harness_dir or harness_dir,
            # Findings/targets/review are controller treatments around one
            # stable Direct editor.  In particular, enabling findings must not
            # silently swap in the legacy monolithic causal editing prompt.
            direct_mode=True,
            causal_components=tuple(sorted(resolve_causal_components(cfg))),
        )

    @staticmethod
    def _response_from_events(stdout: str) -> Mapping[str, Any]:
        required = ("schema_version", "decision", "rationale", "manifest")
        value = PiSourceMetaAdapter._final_json_from_events(
            stdout, required_keys=required
        )
        if not set(required) <= set(value):
            raise RuntimeError("Pi source Meta-agent final message is not protocol JSON")
        return value

    @staticmethod
    def _final_json_from_events(
        stdout: str, *, required_keys: Iterable[str] = ()
    ) -> Mapping[str, Any]:
        """Extract the final submission object using the shared submission parser."""

        events = parse_jsonl_events(stdout)
        if events:
            try:
                return extract_submission_from_events(
                    events, required_keys=required_keys
                )
            except ValueError as exc:
                message = str(exc)
                is_bare_object = (
                    len(events) == 1
                    and not {"type", "message", "role"} & set(events[0])
                )
                if "no assistant text" in message and is_bare_object:
                    try:
                        return extract_final_submission_json(
                            stdout, required_keys=required_keys
                        )
                    except ValueError as raw_exc:
                        raise RuntimeError(
                            "Pi source Meta-agent final message is not protocol JSON"
                        ) from raw_exc
                if "no assistant text" in message:
                    raise RuntimeError(
                        "Pi source Meta-agent emitted no final assistant text"
                    ) from exc
                raise RuntimeError(
                    "Pi source Meta-agent final message is not protocol JSON"
                ) from exc
        try:
            return extract_final_submission_json(stdout, required_keys=required_keys)
        except ValueError as exc:
            if not str(stdout or "").strip():
                raise RuntimeError(
                    "Pi source Meta-agent emitted no final assistant text"
                ) from exc
            raise RuntimeError(
                "Pi source Meta-agent final message is not protocol JSON"
            ) from exc

    @staticmethod
    def _extract_validated_harbor_response(
        result: PiSourceHarborResult, *, review_mode: bool
    ) -> Mapping[str, Any] | None:
        """Accept either a sandbox-attested JSON artifact or assistant events."""

        submission_json = result.submission_json
        if isinstance(submission_json, Mapping):
            try:
                if review_mode:
                    MetaSourcePostReviewResponse.from_mapping(submission_json)
                else:
                    MetaSourceEditResponse.from_mapping(submission_json)
                return dict(submission_json)
            except (RuntimeError, ValueError):
                pass
        stdout = result.stdout
        if not stdout.strip():
            return None
        try:
            if review_mode:
                try:
                    candidate_response = PiSourceMetaAdapter._final_json_from_events(
                        stdout, required_keys=("schema_version", "decision", "rationale")
                    )
                except RuntimeError:
                    candidate_response = PiSourceMetaAdapter._final_json_from_events(
                        stdout
                    )
                MetaSourcePostReviewResponse.from_mapping(candidate_response)
            else:
                candidate_response = PiSourceMetaAdapter._response_from_events(stdout)
                MetaSourceEditResponse.from_mapping(candidate_response)
            return candidate_response
        except (RuntimeError, ValueError):
            return None

    @staticmethod
    def _usage_from_events(stdout: str) -> tuple[int, float]:
        """Sum per-turn Pi usage without double-counting agent_end history."""

        tokens = 0
        cost_usd = 0.0
        for event in parse_jsonl_events(stdout):
            if event.get("type") != "message_end":
                continue
            message = event.get("message")
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            usage = message.get("usage")
            if not isinstance(usage, dict):
                continue
            try:
                tokens += int(usage.get("totalTokens") or 0)
            except (TypeError, ValueError):
                pass
            cost = usage.get("cost")
            if isinstance(cost, dict):
                try:
                    cost_usd += float(cost.get("total") or 0.0)
                except (TypeError, ValueError):
                    pass
        return tokens, cost_usd

    def _write_stop_hook(
        self, path: Path, *, started_epoch_ms: int, deadline_epoch_ms: int
    ) -> None:
        """Install safe 50%/70%/90% reminders without stale settled callbacks."""

        reminder_50 = (
            "TIME BUDGET 50% USED. Finish surveying the frozen TRAIN evidence "
            "and current implementation now, then begin writing the real source "
            "change. Do not keep browsing without editing."
            if self.direct_mode
            else "TIME BUDGET 50% USED. Finish and persist the required "
            "counterfactual findings now, then begin writing the real source "
            "changes. The first half is the attribution budget; the remaining "
            "half is the implementation, submission, and repair budget."
        )
        path.write_text(
            f'''import {{ appendFileSync, existsSync, readFileSync }} from "node:fs";

const startedAt = {started_epoch_ms};
const deadlineAt = {deadline_epoch_ms};
const duration = Math.max(1, deadlineAt - startedAt);
const eventsPath = process.env.RSIBENCH_META_STOP_HOOK_EVENTS || "";
let protocolComplete = false;
const reminderTimers = new Set<ReturnType<typeof setTimeout>>();

function record(kind: string): void {{
  if (eventsPath) appendFileSync(eventsPath, JSON.stringify({{ kind, at: Date.now() }}) + "\\n");
}}

function wasRecorded(kind: string): boolean {{
  if (!eventsPath || !existsSync(eventsPath)) return false;
  try {{
    return readFileSync(eventsPath, "utf8").split("\\n").some((line) => {{
      if (!line.trim()) return false;
      try {{ return JSON.parse(line)?.kind === kind; }} catch {{ return false; }}
    }});
  }} catch {{
    return false;
  }}
}}

function hasProtocolJson(message: any): boolean {{
  if (!message || message.role !== "assistant" || !Array.isArray(message.content)) return false;
  // Assistant tool-call turns also emit message_end.  Never mistake schema
  // discussion or JSON-like text accompanying a tool call for final submit.
  if (message.content.some((part: any) => part?.type === "toolCall" || part?.type === "tool_call")) return false;
  const text = message.content.filter((part: any) => part?.type === "text")
    .map((part: any) => String(part.text || "")).join("").trim();
  let raw = text;
  if (raw.startsWith("```") && raw.endsWith("```")) {{
    raw = raw.slice(3, -3).trim();
    if (raw.startsWith("json")) raw = raw.slice(4).trimStart();
  }}
  try {{
    const value = JSON.parse(raw);
    const exactKeys = (value: any, expected: string[]): boolean =>
      value !== null && typeof value === "object" && !Array.isArray(value)
      && Object.keys(value).sort().join("\u0000") === [...expected].sort().join("\u0000");
    const nonempty = (item: any): boolean => typeof item === "string" && item.length > 0;
    const manifestKeys = ["schema_version", "change_id", "failure_evidence", "root_cause",
      "mechanism", "evidence_basis", "prior_attempt_disposition", "why_this_component",
      "predicted_fixes", "regression_risks", "targeted_checks", "analysis_tags"];
    const manifest = value?.manifest;
    return exactKeys(value, ["schema_version", "decision", "rationale", "manifest"])
      && value.schema_version === 1 && value.decision === "submit" && nonempty(value.rationale)
      && exactKeys(manifest, manifestKeys) && manifest.schema_version === 1
      && nonempty(manifest.change_id) && nonempty(manifest.root_cause)
      && nonempty(manifest.mechanism) && nonempty(manifest.evidence_basis)
      && nonempty(manifest.prior_attempt_disposition) && nonempty(manifest.why_this_component)
      && Array.isArray(manifest.failure_evidence) && manifest.failure_evidence.length > 0
      && manifest.failure_evidence.every(nonempty)
      && Array.isArray(manifest.predicted_fixes) && manifest.predicted_fixes.length > 0
      && manifest.predicted_fixes.every(nonempty)
      && Array.isArray(manifest.regression_risks)
      && Array.isArray(manifest.targeted_checks) && Array.isArray(manifest.analysis_tags);
  }} catch {{
    return false;
  }}
}}

function remaining(): number {{ return deadlineAt - Date.now(); }}

export default function metaStopHook(pi: any): void {{
  pi.on("message_end", (event: any) => {{
    if (hasProtocolJson(event.message)) {{ protocolComplete = true; record("protocol_complete"); }}
  }});

  const schedule = (fraction: number, kind: string, message: string) => {{
    if (wasRecorded(kind)) return;
    const delay = Math.max(0, startedAt + Math.floor(duration * fraction) - Date.now());
    const timer = setTimeout(() => {{
      reminderTimers.delete(timer);
      if (protocolComplete || remaining() <= 0 || wasRecorded(kind)) return;
      record(kind);
      pi.sendUserMessage(message, {{ deliverAs: "steer" }});
    }}, delay);
    reminderTimers.add(timer);
    timer.unref?.();
  }};

  // Action methods are unavailable while the extension factory is loading.
  // Install even already-due reminders only after Pi binds the runtime.
  pi.on("session_start", () => {{
    schedule(0.50, "reminder_50", {json.dumps(reminder_50)});
    schedule(0.70, "reminder_70", "TIME BUDGET 70% USED. Stop exploration and finish the evidence-backed cumulative source change now. Ensure the real edits are on disk, run the frozen in-sandbox candidate checker, repair every failure, and return ONLY submit protocol JSON. Do not switch to a smaller generic prompt or reminder. no_change and abstain are forbidden.");
    schedule(0.90, "reminder_90", "TIME BUDGET 90% USED. Submit NOW - return submit protocol JSON immediately. An unsubmitted candidate scores zero. Do not start a new check, edit, or investigation.");
  }});

  // Pi invalidates the ExtensionAPI object on reload/session replacement.  A
  // timer from the old extension instance must never call that stale object.
  pi.on("session_shutdown", () => {{
    for (const timer of reminderTimers) clearTimeout(timer);
    reminderTimers.clear();
  }});

}}
''',
            encoding="utf-8",
        )

    @staticmethod
    def _stage_harbor_input(
        request: MetaSourceEditRequest,
        attempt_root: Path,
        registry: SourceModuleRegistry,
    ) -> tuple[Mapping[str, Any], Path]:
        """Copy only declared training evidence into the Meta sandbox bundle."""

        root = attempt_root / "harbor-meta-input"
        root.mkdir(parents=True, exist_ok=False)
        references = root / "references"
        references.mkdir()
        copied: dict[str, str] = {}

        def stage_path(raw: str) -> str:
            if len(raw) > 4096:
                return raw
            source = Path(raw)
            if not (raw.startswith("/") or source.is_absolute()):
                return raw
            try:
                is_file = source.is_file()
            except OSError:
                return raw
            if not is_file:
                return raw
            key = str(source.resolve())
            if key in copied:
                return copied[key]
            digest = hashlib.sha256(key.encode()).hexdigest()[:16]
            target = references / f"{digest}-{source.name}"
            container = f"/app/pi-source-evidence/references/{target.name}"
            copied[key] = container
            if source.suffix == ".json":
                try:
                    value = json.loads(source.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    shutil.copy2(source, target)
                else:
                    target.write_text(
                        json.dumps(rewrite(value), ensure_ascii=False, indent=2)
                        + "\n",
                        encoding="utf-8",
                    )
            else:
                shutil.copy2(source, target)
            return container

        def rewrite(value: Any) -> Any:
            if isinstance(value, str):
                return stage_path(value)
            if isinstance(value, list):
                return [rewrite(item) for item in value]
            if isinstance(value, dict):
                return {str(key): rewrite(item) for key, item in value.items()}
            return value

        payload = dict(request.to_json())
        payload["candidate_worktree"] = "/app/pi-source-candidate"
        payload["failure_evidence"] = rewrite(payload.get("failure_evidence", []))
        (root / "request.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (root / "response.schema.json").write_text(
            json.dumps(response_json_schema(registry), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        staged_contract = attempt_root / "counterfactual-contract.json"
        try:
            contract = json.loads(staged_contract.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            contract = build_counterfactual_contract(request.failure_evidence)
        (root / "counterfactual-contract.json").write_text(
            json.dumps(contract, ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        return payload, root

    @staticmethod
    def _stage_post_review_input(
        request: MetaSourcePostReviewRequest, attempt_root: Path
    ) -> tuple[Mapping[str, Any], Path]:
        """Stage only archived train evidence for same-session self-review."""

        root = attempt_root / "harbor-meta-input"
        root.mkdir(parents=True, exist_ok=False)
        references = root / "references"
        references.mkdir()
        copied: dict[str, str] = {}

        def stage_path(raw: str) -> str:
            if len(raw) > 4096:
                return raw
            source = Path(raw)
            if not (raw.startswith("/") or source.is_absolute()):
                return raw
            try:
                is_file = source.is_file()
            except OSError:
                return raw
            if not is_file:
                return raw
            key = str(source.resolve())
            if key in copied:
                return copied[key]
            digest = hashlib.sha256(key.encode()).hexdigest()[:16]
            target = references / f"{digest}-{source.name}"
            container = f"/app/pi-source-evidence/references/{target.name}"
            copied[key] = container
            if source.suffix == ".json":
                try:
                    value = json.loads(source.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    shutil.copy2(source, target)
                else:
                    target.write_text(
                        json.dumps(rewrite(value), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
            else:
                shutil.copy2(source, target)
            return container

        def rewrite(value: Any) -> Any:
            if isinstance(value, str):
                return stage_path(value)
            if isinstance(value, list):
                return [rewrite(item) for item in value]
            if isinstance(value, dict):
                return {str(key): rewrite(item) for key, item in value.items()}
            return value

        payload = rewrite(request.to_json())
        payload["candidate_worktree"] = "/app/pi-source-candidate"
        candidate_source = (payload.get("archive_paths") or {}).get(
            "candidate_source"
        )
        if isinstance(candidate_source, dict):
            candidate_source["snapshot_root"] = "/app/pi-source-candidate"
        (root / "request.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (root / "response.schema.json").write_text(
            json.dumps(post_review_response_json_schema(), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        # The Harbor source runner expects this file even though review mode
        # bypasses the pre-edit findings gate.
        (root / "counterfactual-contract.json").write_text(
            '{"schema_version":1,"required_tasks":[]}\n', encoding="utf-8"
        )
        return payload, root

    def _run_harbor(
        self,
        *,
        request: MetaSourceEditRequest | MetaSourcePostReviewRequest,
        attempt_root: Path,
        candidate: Path,
        evidence_dir: Path,
        prompt: str,
        deadline: float,
        generation: int,
        source_commit: str,
        package_root: Path,
        review_mode: bool = False,
    ) -> Mapping[str, Any]:
        """Retry complete Harbor trials until Pi emits a valid submit protocol."""

        from ..integrations.harbor_meta_agent import run_harbor_pi_source_meta_agent

        started = time.monotonic()
        now_epoch_ms = int(time.time() * 1000)
        stop_hook = attempt_root / "meta-stop-hook.ts"
        if not review_mode:
            self._write_stop_hook(
                stop_hook,
                started_epoch_ms=self._candidate_started_epoch_ms or now_epoch_ms,
                deadline_epoch_ms=(
                    self._candidate_deadline_epoch_ms
                    or now_epoch_ms + max(1, int(deadline - time.monotonic())) * 1000
                ),
            )
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        launches: list[dict[str, Any]] = []
        response: Mapping[str, Any] | None = None
        terminal_error: str | None = None
        # A retryable provider failure (429, TPM ceiling, stream reset) is not
        # the Meta-agent failing to produce a candidate: the request never
        # reached the model.  Wait out the provider on the shared backoff via
        # ``run_with_infra_retries``, bounded by both the retry budget and the
        # round's own deadline.
        provider_retries_used = 0
        provider_retry_budget = max(0, int(self.infra_retries))
        if self._counterfactual_findings_checkpoint is not None:
            shutil.copy2(
                self._counterfactual_findings_checkpoint,
                attempt_root / "counterfactual-findings.json",
            )

        class _SkipInfraRetry(Exception):
            pass

        def _launch_once() -> tuple[PiSourceHarborResult, Mapping[str, Any] | None, str | None]:
            launch_cfg = copy.copy(self.run_config)
            # Source continuations can originate from older resolved configs
            # that did not serialize the Docker Node fields.  The adapter has
            # already resolved and validated the pinned executable, so carry
            # that authoritative path into every Harbor launch explicitly.
            launch_cfg.pi_source_node_executable = str(self.node_executable)
            launch_cfg.pi_source_node_explicit = True
            launch_cfg.meta_run_timeout = max(1, int(deadline - time.monotonic()))
            launch_cfg.infra_retries = 0
            launch_started = time.monotonic()
            resume_requested = self._session_checkpoint_dir is not None
            result = run_harbor_pi_source_meta_agent(
                self.harness_dir,
                candidate,
                evidence_dir,
                prompt,
                launch_cfg,
                accepted_package_root=package_root,
                source_commit=source_commit,
                generation=generation,
                stop_hook_path=stop_hook if not review_mode else None,
                deadline_epoch_ms=(
                    (
                        self._post_review_deadline_epoch_ms
                        if review_mode
                        else self._candidate_deadline_epoch_ms
                    )
                    or int(time.time() * 1000)
                    + max(1, int(deadline - time.monotonic())) * 1000
                ),
                session_checkpoint_dir=self._session_checkpoint_dir,
                counterfactual_findings_path=(
                    self._counterfactual_findings_checkpoint
                ),
                resume_session=resume_requested,
                source_review_mode=review_mode,
            )
            trial_agent = (
                Path(result.trial_dir) / "agent" if result.trial_dir else None
            )
            findings_saved = False
            if trial_agent is not None:
                findings = trial_agent / "counterfactual-findings.json"
                if findings.is_file():
                    shutil.copy2(findings, attempt_root / "counterfactual-findings.json")
                    findings_saved = True
                gate_errors = trial_agent / "counterfactual-gate-errors.txt"
                if gate_errors.is_file():
                    shutil.copy2(
                        gate_errors,
                        attempt_root / "counterfactual-gate-errors.txt",
                    )
            checkpoint_saved = False
            if result.session_dir:
                source_session = Path(result.session_dir)
                if source_session.is_dir() and any(source_session.glob("*.jsonl")):
                    checkpoint = (
                        attempt_root
                        / f"pi-session-checkpoint-{len(launches) + 1:02d}"
                    )
                    shutil.copytree(source_session, checkpoint)
                    self._session_checkpoint_dir = checkpoint
                    checkpoint_saved = True
            if result.counterfactual_findings_path:
                source_findings = Path(result.counterfactual_findings_path)
                if source_findings.is_file():
                    checkpoint_findings = (
                        attempt_root / "counterfactual-findings.json"
                    )
                    shutil.copy2(source_findings, checkpoint_findings)
                    self._counterfactual_findings_checkpoint = checkpoint_findings
                    findings_saved = True
            stdout_parts.append(result.stdout)
            stderr_parts.append(result.stderr)
            self.last_tokens += int(result.tokens)
            self.last_cost_usd += float(result.cost_usd)
            patch_applied = False
            patch_error = None
            if result.patch.strip() and not review_mode:
                applied = subprocess.run(
                    ["git", "-C", str(candidate), "apply", "--whitespace=nowarn", "-"],
                    input=result.patch,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    capture_output=True,
                    check=False,
                )
                patch_applied = applied.returncode == 0
                if not patch_applied:
                    patch_error = (
                        applied.stderr.strip() or "sandbox source patch did not apply"
                    )
            # A passing in-sandbox self-check is only reachable after the
            # submission gate proved the candidate tree differs from the
            # baseline. Pairing it with an empty patch means the capture lost
            # real candidate bytes: the controller would otherwise see a clean
            # worktree and publish `empty_submission_rejected`, a science
            # verdict, for a transport fault.
            patch_lost = bool(
                not review_mode
                and result.self_check_passed
                and not result.patch.strip()
            )
            if patch_lost and patch_error is None:
                patch_error = (
                    "Pi source candidate diff was lost in transit: the in-sandbox "
                    "candidate self-check attested a passing candidate build but "
                    "the controller received an empty source patch"
                )
            launches.append(
                {
                    "backend": launch_cfg.harbor_environment_type,
                    "trial_dir": result.trial_dir,
                    "duration_seconds": time.monotonic() - launch_started,
                    "tokens": result.tokens,
                    "cost_usd": result.cost_usd,
                    "patch_present": bool(result.patch.strip()),
                    "patch_applied": patch_applied,
                    "sandbox_self_check_passed": bool(result.self_check_passed),
                    "patch_lost_in_transit": patch_lost,
                    "counterfactual_findings_saved": findings_saved,
                    "session_resume_requested": resume_requested,
                    "session_resumed": bool(result.session_resumed),
                    "session_checkpoint_saved": checkpoint_saved,
                    "session_checkpoint_dir": (
                        str(self._session_checkpoint_dir)
                        if self._session_checkpoint_dir is not None
                        else None
                    ),
                    "error": result.error or patch_error,
                }
            )
            parsed_response = (
                self._extract_validated_harbor_response(
                    result, review_mode=review_mode
                )
                if patch_error is None
                else None
            )
            return result, parsed_response, patch_error

        while response is None:
            remaining = int(deadline - time.monotonic())
            if remaining < 1:
                break

            def _error_of(
                outcome: tuple[Any, Mapping[str, Any] | None, str | None],
            ) -> str | None:
                res, parsed_response, patch_err = outcome
                if patch_err is not None or parsed_response is not None:
                    return None
                return res.error

            def _sleep_with_budget(delay: float) -> None:
                nonlocal provider_retries_used
                usable = (deadline - time.monotonic()) - delay
                if usable < _MIN_RETRY_LAUNCH_SECONDS:
                    # Sleeping here would consume the round's remaining budget
                    # and leave the relaunch no time to produce a candidate.
                    # Surface the provider fault instead, so the round is
                    # attributed to infrastructure rather than published as a
                    # rejected candidate.
                    launches[-1]["provider_retry_skipped_no_budget"] = True
                    launches[-1]["provider_retry_delay_seconds"] = delay
                    raise _SkipInfraRetry()
                provider_retries_used += 1
                launches[-1]["provider_retry_scheduled"] = provider_retries_used
                launches[-1]["provider_retry_delay_seconds"] = delay
                time.sleep(delay)

            try:
                (result, candidate_response, patch_error), _failures = (
                    run_with_infra_retries(
                        _launch_once,
                        max_retries=max(0, provider_retry_budget - provider_retries_used),
                        error_of=_error_of,
                        sleep=_sleep_with_budget,
                    )
                )
            except _SkipInfraRetry:
                terminal_error = launches[-1]["error"]
                break

            if patch_error is not None:
                terminal_error = patch_error
                break
            if candidate_response is not None:
                response = candidate_response
                break
            if result.error is not None:
                if is_retryable_infrastructure_error(result.error):
                    launches[-1]["provider_retry_budget_exhausted"] = True
                terminal_error = result.error
                break
            # The Harbor wrapper normally resumes no-final turns inside the
            # same sandbox/session. A clean trial without a protocol reaches
            # this outer retry only as a final fail-safe.

        combined_stdout = "\n".join(stdout_parts)
        combined_stderr = "\n".join(stderr_parts)
        (attempt_root / "pi-meta-stdout.jsonl").write_text(
            combined_stdout, encoding="utf-8"
        )
        (attempt_root / "pi-meta-stderr.txt").write_text(
            combined_stderr, encoding="utf-8"
        )
        duration_seconds = time.monotonic() - started
        self.last_duration_seconds = duration_seconds
        (attempt_root / "pi-meta-process.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "meta_agent": "pi",
                    "recursive_self_improvement": True,
                    "execution": "harbor",
                    "environment_backend": self.run_config.harbor_environment_type,
                    "test_evidence_mounted": False,
                    "meta_source_commit": source_commit,
                    "meta_source_generation": generation,
                    "total_tokens": self.last_tokens,
                    "cost_usd": self.last_cost_usd,
                    "duration_seconds": duration_seconds,
                    "controller_no_final_retry": True,
                    "provider_retry_budget": provider_retry_budget,
                    "provider_retries_used": provider_retries_used,
                    "cross_harbor_session_checkpoint": True,
                    "latest_session_checkpoint": (
                        str(self._session_checkpoint_dir)
                        if self._session_checkpoint_dir is not None
                        else None
                    ),
                    "stop_hook": not review_mode,
                    "phase": (
                        "post_validation_self_review" if review_mode else "source_edit"
                    ),
                    "stop_hook_events": "<trial_dir>/agent/meta-stop-hook-events.jsonl",
                    "launches": launches,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if response is None:
            detail = terminal_error or (
                "Pi source Meta-agent exhausted its wall-clock budget without "
                "a valid submit protocol JSON"
            )
            raise MetaSourceSubmissionError(detail)
        return response

    def review_candidate(
        self, request: MetaSourcePostReviewRequest, attempt_root: Path
    ) -> Mapping[str, Any]:
        """Resume the same Pi session for a train-only causal self-review."""

        self.last_tokens = 0
        self.last_cost_usd = 0.0
        self.last_duration_seconds = 0.0
        if self.run_config is None or self.harness_dir is None:
            raise RuntimeError(
                "same-session Pi post-validation review requires the Harbor path"
            )
        if self._session_checkpoint_dir is None:
            raise RuntimeError(
                "post-validation review requires the checkpointed source Meta-agent session"
            )
        candidate = Path(request.candidate_worktree).resolve()
        generation = self.controller.generation()
        source_commit = self.controller.accepted_commit()
        package_root = self.controller.accepted_runtime_package_root()
        request_mapping, harbor_input = self._stage_post_review_input(
            request, attempt_root
        )
        schema = post_review_response_json_schema()
        archive_paths = request_mapping.get("archive_paths") or {}
        candidate_source = archive_paths.get("candidate_source") or {}
        authoritative_paths = {
            "target_validation_result": archive_paths.get(
                "target_validation_result"
            ),
            "source_patch": candidate_source.get("source_patch"),
            "baseline_rollouts": archive_paths.get("baseline_rollouts") or [],
            "candidate_rollouts": archive_paths.get("candidate_rollouts") or [],
        }
        authoritative_paths_json = json.dumps(
            authoritative_paths, ensure_ascii=True, separators=(",", ":")
        )
        manifest_mapping = request_mapping.get("manifest") or {}
        review_modules = {
            str(manifest_mapping.get("primary_module") or ""),
            *(
                str(item)
                for item in manifest_mapping.get("compound_modules", [])
                if isinstance(item, str)
            ),
        }
        shared_counter_gate = any(
            module.startswith("SHARED_") for module in review_modules
        )
        counter_admission_policy = (
            """This candidate changes at least one SHARED_* resource. Counter telemetry remains
an admission requirement for each changed shared mechanism: every accept must cite a
non-zero controller-owned runtime_trigger_evidence key that matches that shared mechanism."""
            if shared_counter_gate
            else """This candidate changes only PI_SRC_* physical source owners. The existing
shared-resource mechanism counters do not cover arbitrary source branches and are diagnostic
only in this condition. runtime_trigger_evidence may be empty and no counter key is required
for acceptance. Prove loading from pi_source_runtime.source_commit/verified, then determine
whether the intended mechanism manifested by comparing the exact before/candidate trajectory
actions and decisions at the declared failure point. A direct trajectory contradiction blocks
acceptance; absence of an unrelated generic counter does not."""
        )
        prompt = f"""POST-VALIDATION SELF-REVIEW. Continue the exact same recursive Pi
Meta-agent session that proposed and submitted this cumulative candidate. Do not edit
the candidate during this phase and do not inspect test data.

The staged review request is at /app/pi-source-evidence/request.json:
<post_review_request_json>
{json.dumps(request_mapping, ensure_ascii=True, separators=(',', ':'))}
</post_review_request_json>

The strict response schema is at /app/pi-source-evidence/response.schema.json:
<post_review_response_schema>
{json.dumps(schema, ensure_ascii=True, separators=(',', ':'))}
</post_review_response_schema>

Use only these locations:
- modified candidate source currently loaded for inspection: /app/pi-source-candidate
- frozen archive evidence: /app/pi-source-evidence/references
- exact path mapping for baseline rollouts, candidate rollouts, target scores,
  source patch/snapshot, and submission records: archive_paths in request.json
- no test trajectory or test score is mounted.

CURRENT ATTEMPT AUTHORITATIVE PATHS (absolute paths inside this Harbor sandbox):
<current_attempt_authoritative_paths>
{authoritative_paths_json}
</current_attempt_authoritative_paths>

This block is the only authoritative score/trajectory set for this review. Read the
exact target_validation_result path above first, then only the baseline_rollouts and
candidate_rollouts paths listed above. The continued Pi session may remember paths from
older performance attempts; every result, score, mechanism-evidence, or trajectory path
not listed in this block is stale and invalid for the current judgment. Do not search for
or open any other `*-result.json`, `*-score.json`, or trajectory file.

Read the target-validation result and, for every declared target, compare the archived
accepted baseline rollout(s) with the archived candidate rollout(s). Inspect the source
patch and the runtime path named by the causal manifest. Judge all three questions:
1. Was the modified code actually loaded, and did its intended runtime trigger occur?
2. Did the candidate rollout change at the predicted action/judgment in the expected way?
3. Is the pass@3 score lift supported by matching behavioral evidence, rather than only
   stochastic reward variation?

COUNTER ADMISSION POLICY FOR THIS CANDIDATE:
{counter_admission_policy}

decision=accept is valid only when the controller score gate passed and all three answers
are affirmative. Source-commit hashes and verified runtime metadata prove loading, while
the paired trajectories prove or falsify the predicted behavioral effect. Apply the
candidate-specific counter policy above. Otherwise decision=revise. For revise, classify the result as an
implementation_fault, hypothesis_ineffective, or measurement_inconclusive and give a
specific next direction. This reflection is archived verbatim and included in the next
Meta-agent ledger; it is not a request to produce a cosmetic rewrite. If the candidate
causally improved the targets, accept it and identify a distinct evidence-backed direction
for a later evolution round.

Return ONLY one JSON object matching the schema, without a markdown fence or extra text.
"""
        review_cap = max(
            1,
            min(_DEFAULT_POST_REVIEW_TIMEOUT_SECONDS, int(self.timeout_seconds)),
        )
        deadline = self._post_review_deadline or (time.monotonic() + review_cap)
        return self._run_harbor(
            request=request,
            attempt_root=attempt_root,
            candidate=candidate,
            evidence_dir=harbor_input,
            prompt=prompt,
            deadline=deadline,
            generation=generation,
            source_commit=source_commit,
            package_root=package_root,
            review_mode=True,
        )

    def __call__(
        self, request: MetaSourceEditRequest, attempt_root: Path
    ) -> Mapping[str, Any]:
        self.last_tokens = 0
        self.last_cost_usd = 0.0
        self.last_duration_seconds = 0.0
        candidate = Path(request.candidate_worktree).resolve()
        if not candidate.is_dir():
            raise FileNotFoundError(f"candidate worktree is missing: {candidate}")
        generation = self.controller.generation()
        source_commit = self.controller.accepted_commit()
        package_root = self.controller.accepted_runtime_package_root()
        cli = package_root / "dist/cli.js"
        if not cli.is_file():
            raise FileNotFoundError(f"accepted Pi Meta-agent CLI is missing: {cli}")

        from ..integrations.harbor_task_agent import _pi_models_config

        config_dir = attempt_root / "pi-meta-config"
        config_dir.mkdir(parents=True, exist_ok=False)
        models = _pi_models_config(
            self.base_url,
            self.model_id,
            65536,
            cost=(
                self.run_config.price_details_for(self.model_id)
                if self.run_config is not None
                else None
            ),
        )
        (config_dir / "models.json").write_text(
            json.dumps(models, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        # Pi 0.82.1 otherwise treats its stream-idle watchdog as an absolute
        # SDK deadline. The controller wall clock remains authoritative here.
        (config_dir / "settings.json").write_text(
            json.dumps(
                {
                    "httpIdleTimeoutMs": 0,
                    "retry": {
                        "enabled": True,
                        "maxRetries": 3,
                        "baseDelayMs": 1000,
                        "provider": {
                            "maxRetries": 3,
                            "maxRetryDelayMs": 60000,
                        },
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        harbor_input: Path | None = None
        request_mapping: Mapping[str, Any] = request.to_json()
        if self.run_config is not None and self.harness_dir is not None:
            request_mapping, harbor_input = self._stage_harbor_input(
                request, attempt_root, self.registry
            )
        request_payload = json.dumps(
            request_mapping, ensure_ascii=True, separators=(",", ":")
        )
        schema = json.dumps(
            response_json_schema(self.registry),
            ensure_ascii=True,
            separators=(",", ":"),
        )
        shared_enabled = any(
            module.module_id.startswith("SHARED_")
            for module in self.registry.modules
        )
        shared_resource_policy = (
            """Use SHARED_PROMPT, SHARED_RULES, or SHARED_SKILLS only when a within-task contrast,
cross-task pattern, or accepted-change follow-up demonstrates that missing guidance,
knowledge, or a reusable textual procedure is itself the binding cause. A timeout,
runtime exception, or aggregate failure count alone is not evidence for an advisory
edit. If correct guidance already reaches Pi but execution is limiting performance,
change the owned executable source mechanism instead."""
            if shared_enabled
            else """This is the source-12 condition. Shared prompt, rules, skills, hooks, MCP, and
workflow resources are intentionally outside the module catalog. Do not edit them.
Choose directly among the twelve registered PI_SRC_* physical source owners."""
        )
        prompt = f"""You are Pi recursively improving the source code of your own
currently accepted Pi generation.

The immutable controller request is:
<controller_request_json>
{request_payload}
</controller_request_json>

The required response JSON schema is:
<response_json_schema>
{schema}
</response_json_schema>

Read evidence in this mandatory order before editing:
1. the deterministic layered training analysis index and its overview;
2. evolution-history.json, including measured score deltas, task flips, and prompt policy;
3. detail reports for the highest-value partial-pass and recurring-failure tasks;
4. the training opportunity index;
5. for one partial-pass task, use the read tool on at least one raw failed trajectory
   and one raw successful trajectory named by the opportunity index. Detail reports
   and extracted action labels are navigation aids, not substitutes for these reads.

The controller's canonical train-only archive is described by archive-index.json in
the staged evidence bundle. Its host layout is
pi-source-evolution/archive/round-XX/baseline/{{training-evidence.json,analysis/,rollouts/}}
and pi-source-evolution/archive/round-XX/candidates/<candidate>/attempt-XX/
{{submission/,source/,target-validation/,post-review/}}. Inside Harbor, always use the
rewritten /app/pi-source-evidence paths found in the staged JSON files, never the host
paths. The editable cumulative candidate source is /app/pi-source-candidate. Test
artifacts are absent from both the archive contract and the sandbox.

candidate_id, change_id, run names, directory names, and diagnostic labels are opaque
audit identifiers. They contain no task evidence and must never influence the root
cause, component choice, or mechanism.

Controller errors about the Meta submission protocol, missing final text, missing
candidate diff, response schema, strategy validation, compilation, or smoke are
repair-only feedback. They are never downstream task evidence and must not be cited
as failure_evidence, root_cause, mechanism, why_this_component, or predicted_fixes.
Use them only to repair the existing candidate while preserving its valid
training-trajectory causal objective. A claimed source/shared change is not submitted
until edit/write has produced a real cumulative file diff.

Before editing, analyze the successful and failed training trajectories and establish
the root cause. When the same task has both passing and failing repeats, compare their
concrete actions, tool arguments, observations, decisions, and verifier outcomes. Do
not edit from aggregate scores or the final error alone; first identify the specific
behavioral divergence that the proposed change should correct.

The deterministic analysis covers every successful and failed trajectory. Its task
reports join the
real external verifier result to a chronological list of assistant judgments, tool
calls, and observations, then align each failure with the closest same-task success.
The reported first action-sequence divergence is a navigation aid, not an inferred
root cause. A failure category is a symptom, not a root cause. Agent narration
over-represents agent-loop explanations; actively check observation, context, tools,
verification, provider runtime, and shared resources. For a partial-pass task, locate
the causally critical divergence and make the successful behavior reliable.

Before proposing a candidate, follow these three evidence-discipline rules:
1. First identify which tasks failed, prioritize tasks with both passing and failing
   repeats, and produce one counterfactual finding per investigated task; do not jump
   directly from isolated examples or aggregate counts to a vague cross-task cause.
2. Survey the current implementation and evolution history before deciding whether to
   modify an existing mechanism, consolidate compatible prior work, or add a new one.
3. Do not force unrelated failures into one cross-task explanation. A candidate may
   implement multiple independent causal objectives in multiple owned locations when
   each objective is separately supported by trajectories and the combined set has the
   highest expected downstream gain. Keep every objective individually auditable:
   label it consistently in root_cause/mechanism, cite its own failure_evidence, and
   map it to predicted_fixes, regression_risks, and targeted_checks.
   Set evidence_basis=multiple_independent_objectives when more than one independent
   objective is included; do not mislabel that set as a cross_task_pattern.

CAUSAL ADMISSION GATE — before editing, every proposed causal objective must answer all six:
1. Which exact failed task/repeat and concrete assistant action or judgment was wrong,
   what did the external verifier show, and what did the same-task passing repeat do
   differently when one exists?
2. Which trajectory event proves that the proposed mechanism's runtime trigger
   actually occurred before the failure?
3. Where is the selected source or shared component reached by the default Pi
   task-agent execution path used in RSIBench?
4. If the diff adds an API, callback, hook, option, or branch, where is its actual
   default-path consumer in this same cumulative diff? An unused extension point is
   not a complete intervention.
5. At the cited moment, exactly what model-visible observation, retained context,
   tool behavior, decision, or recovery would differ, and why would that change the
   verifier outcome?
6. Which targeted check on the cited training task would falsify this causal claim?
   A clean build or Pi CLI smoke alone is not performance evidence.

For every objective, root_cause and mechanism must explain its cited wrong action and
same-task passing behavior. A generally useful runtime improvement is inadmissible
when no event in those raw trajectories shows that mechanism caused the cited failure.

Aggregate counts, the last exception, task names alone, or an imagined capability gap
do not pass this gate. If any partial-pass task exists, at least one primary citation must compare
one of its failed repeats with one of its successful repeats. Put the admission record
in the existing failure_evidence array using exactly this form (do not add fields):
task=<id>; failure_repeat=<n>; action=<action_NN plus the specific action or judgment>;
verifier=<observed consequence>; pass_repeat=<n|none>
Use root_cause for why that action occurred, mechanism for the intervention, and
why_this_component for the counterfactual component-level argument.

Every task=<id> citation is also an executable prediction: after the cumulative
source diff clean-builds, the controller runs that candidate exactly three times on
every cited frozen training task and compares it with the cached accepted baseline.
Cite only tasks on which this exact mechanism should improve reward. Any regression,
or no strict improvement on at least one cited task ends this evolution round. The
controller archives the measured per-task scores, candidate trajectories, and review
reflection for the next evolution round. Every round permits exactly one clean scored
source candidate. Build/schema/CLI repair does not consume that scientific opportunity;
infrastructure retry may only rerun the same compiled commit.

After every targeted train pass@3 attempt, this same Pi session receives a separate
post-validation self-review. It reads the archived accepted baseline rollouts,
candidate rollouts, score table, source patch, and submission records. It must verify
that the source was truly loaded and triggered, the predicted rollout behavior
occurred, and any score lift is causally supported rather than sampling noise. A
failed or inconclusive review is archived as reflection.json and returned through the
next evolution ledger. Distinguish implementation_fault from hypothesis_ineffective;
do not conceal either with a cosmetic resubmission.

Your objective is the largest expected downstream score gain that generalizes across
tasks. Patch size, familiarity, rebuild time, and implementation convenience are
secondary engineering costs; never select a prompt-only edit merely because it is
smaller, safer, or avoids compilation.

Before choosing the edit, investigate multiple plausible mechanisms when the evidence
supports them, then select the strongest causal intervention. For every candidate,
state the failure evidence, root cause, free-text causal mechanism, evidence basis, predicted
task fixes, regression risks, and why this component can execute the fix better than
the alternatives. These are falsifiable predictions for the next targeted-training gate, not
decorative manifest prose.

Follow the AHE-style measured attribution loop: use the previous score delta and task
flips to decide KEEP, IMPROVE, or ROLLBACK + PIVOT. Describe causal mechanisms in your
own words; the controller does not provide semantic mechanism categories. Treat every
prior targeted-training rejection as falsifying that concrete proposal, not as an invitation
to move or rephrase the same behavior in another file. A SHARED_PROMPT proposal gets at
most one unsuccessful performance attempt in the entire experiment: after it fails to
raise score, the controller requires a non-prompt physical module.
For every prior rejection, read attempts[].performance_feedback and any nested
performance_attempts in evolution-history.json. They contain measured targeted-training
scores returned to this same recursive Meta-agent; test trajectories remain withheld. State
which prediction was falsified before improving the mechanism or pivoting.

Pi source is an optimization surface, not merely a place to repair obvious bugs. A
current function can be correct yet still be the right place for a higher-performing,
generalizable mechanism. Prefer changes that deterministically alter what the agent can
observe, execute, retain, verify, or recover from over advisory prose that merely asks
the same model to behave better.

{shared_resource_policy}

Select the strongest evidence-backed set of causal objectives; a candidate is not
limited to one objective, one failure pattern, one file, or one physical module. Do
not invent a common mechanism merely to merge unrelated findings. If an objective
requires coordinated edits across multiple physical modules in the same layer, edit
every necessary module. Keep independent objectives explicitly distinguishable in
the causal contract so later score flips and module ablations remain attributable.
The controller derives changed files and physical module ownership from the cumulative
Git diff and module registry. Mixed source/shared-layer changes remain invalid and must
be split into separate candidates.

Use only the allowed file tools. You may use bash for focused inspection and tests,
and you MUST use it after your final edit to run this frozen validator exactly:
`python3 /app/rsibench-source-candidate-check.py --agent pi --source /app/pi-source-candidate --output /logs/agent/candidate-self-check.json`.
Fix every reported compile, loader, or CLI-smoke error and rerun it until it passes.
Do not install dependencies manually, mutate Git, edit through shell commands, or
modify the frozen validator. Edit only candidate_worktree files owned by the
module catalog or the explicitly allowed upstream test artifact paths under
`packages/*/test/**` or `packages/*/tests/**` may be edited as validation
artifacts, but they must be listed in the manifest and must never be used to
change evaluator/controller behavior. Never edit Git metadata, dependencies,
lockfiles, dist, provider registry/routing, entry/UI frozen source, evaluator,
hidden tests, or controller.

Make the evidence-backed cumulative changes with the highest expected total downstream
gain and finish with decision submit plus their causal manifest. no_change and
abstain are forbidden. Your FINAL
assistant message must contain ONLY one JSON object matching the schema, with
no markdown fence or explanatory text. The controller will independently
validate the exact submitted bytes, gate, accept, and ablate them. If that external
validation finds a candidate compile/load/smoke error, the candidate is rejected;
the error is not returned for another repair turn.

Never describe behavior that is absent from the cumulative diff. If you intentionally
change or revert source before submission, rewrite the causal contract to match the
new cumulative diff exactly.

If previous_validation_feedback reports a fixed-training-task candidate self-test,
start by reading the newly staged candidate-self-test JSON and its trajectory files.
Explicitly judge whether each causal objective produced its predicted behavior. If the
evidence supports the cumulative diff, preserve it and resubmit without cosmetic churn.
If it falsifies an objective, revise or revert that objective, update the complete
causal contract, and submit the corrected cumulative diff for another clean build.

Post-validation reflection is not an in-round repair request. A revise decision ends
the current evolution round; the next round reads it through evolution-history.json
and starts a fresh candidate from the still-accepted source. Do not expect a second
scored edit opportunity in this round.

This run is isolated inside Harbor. The only editable Pi source is
/app/pi-source-candidate. The only experiment evidence visible to you is the curated
training bundle under /app/pi-source-evidence; test trajectories are intentionally not
available. Do not attempt to access controller-host paths embedded in historical text.
"""
        if self.direct_mode and request.qualification_task is None:
            train_repeats = (
                self.run_config.train_rollouts_per_task if self.run_config is not None else 3
            )
            disabled_phases = [
                label
                for key, label in (
                    ("findings", "findings phase"),
                    ("targets", "target-selection phase or anchor gate"),
                    ("review", "post-review phase"),
                )
                if key not in self.causal_components
            ]
            phase_note = (
                "There is no separate " + ", ".join(disabled_phases) + "."
                if disabled_phases
                else (
                    "The findings, target-validation, and review treatments are "
                    "controller-owned around this unchanged Direct editor."
                )
            )
            enabled_notes = ""
            if "findings" in self.causal_components:
                enabled_notes += (
                    " Before this fresh editing session, a separate Pi analysis "
                    "session produced controller-validated TRAIN findings. Read "
                    "the exact artifact at "
                    "/app/pi-source-evidence/counterfactual-findings.json before "
                    "choosing or implementing the edit; do not redo the findings "
                    "phase or infer evidence from a prior conversation."
                )
            if "targets" in self.causal_components:
                enabled_notes += (
                    " The controller validates the candidate on your declared "
                    "target tasks inside the frozen validation surface plus "
                    "regression anchors, not the full training split, so "
                    "declare targets your mechanism actually improves."
                )
            if "review" in self.causal_components:
                enabled_notes += (
                    " After candidate validation you must judge the causal "
                    "lift yourself; acceptance requires both the score gate "
                    "and your post-review accept."
                )
            prompt = f"""You are Pi directly improving the source code of your own
currently accepted Pi generation. This is the simple Open-RSI-style search mode:
inspect the current implementation and the frozen TRAIN evidence, make one useful
source change, and submit it. {phase_note}{enabled_notes}

Editable source: /app/pi-source-candidate
Frozen TRAIN evidence: /app/pi-source-evidence
Test evidence is not mounted and must not be requested.

The controller request is:
<controller_request_json>
{request_payload}
</controller_request_json>

The required final response schema is:
<response_json_schema>
{schema}
</response_json_schema>

Do not edit any source file until you have inventoried the failed TRAIN tasks.
Whenever a task has both passing and failing repeats, prioritize one of those mixed
tasks and read at least one complete passing rollout and one complete failing rollout
for that same task, including tool arguments, observations, and external-verifier
outcomes. Cite their exact artifact paths and identify the specific action or judgment
where the outcomes diverged before choosing an edit. Only when no mixed task exists
may you begin from zero-pass tasks, grounded in their complete failed rollout and
verifier evidence. Aggregate scores, summaries, and final-error text alone are not
sufficient evidence. Then inspect the relevant current source and edit the real files
under /app/pi-source-candidate. Prefer a general
mechanism likely to raise the mean score across the full frozen training split;
do not optimize a task answer or evaluator detail. You may coordinate changes
across multiple allowed Source-12 owners when the implementation needs them, but
keep the proposal coherent and avoid unrelated cleanup.

The controller, not you, derives changed files and physical module ownership from
the Git diff. It will clean-build the source, run the Pi CLI smoke, then evaluate
the candidate on every frozen training task with pass@{train_repeats}. The candidate is accepted
only if its clean mean training reward is strictly higher than the cached incumbent.
The held-out test split is used only after search.

Before finishing, inspect the cumulative Git diff and run
`python3 /app/rsibench-source-candidate-check.py --agent pi --source /app/pi-source-candidate --output /logs/agent/candidate-self-check.json`.
Fix every failure in this same session and submit only after it passes. Return exactly
one JSON object matching the response schema. decision=submit
requires a real source diff. Keep the manifest factual and concise; failure_evidence
may cite the TRAIN task ids or evidence files that motivated the edit. Do not emit
markdown or additional prose around the JSON.
"""

        if request.qualification_task is not None:
            prompt += f"""

This is a non-scoring Meta-agent smoke qualification. Perform the exact small
edit below, submit it through the normal protocol, and stop. The controller
will locally build and smoke it, then discard it without accepting it:
<qualification_task_json>
{json.dumps(request.qualification_task, ensure_ascii=True, separators=(",", ":"))}
</qualification_task_json>
"""
        deadline = self._candidate_deadline or (
            time.monotonic() + self.timeout_seconds
        )
        if harbor_input is not None:
            return self._run_harbor(
                request=request,
                attempt_root=attempt_root,
                candidate=candidate,
                evidence_dir=harbor_input,
                prompt=prompt,
                deadline=deadline,
                generation=generation,
                source_commit=source_commit,
                package_root=package_root,
            )
        remaining_seconds = int(deadline - time.monotonic())
        if remaining_seconds < 1:
            raise RuntimeError("Pi source Meta-agent wall-clock budget exhausted")
        now_epoch_ms = int(time.time() * 1000)
        stop_hook = attempt_root / "meta-stop-hook.ts"
        stop_hook_events = attempt_root / "meta-stop-hook-events.jsonl"
        self._write_stop_hook(
            stop_hook,
            started_epoch_ms=self._candidate_started_epoch_ms or now_epoch_ms,
            deadline_epoch_ms=(
                self._candidate_deadline_epoch_ms
                or now_epoch_ms + remaining_seconds * 1000
            ),
        )
        command = [
            str(self.node_executable),
            str(cli),
            "--print",
            "--mode",
            "json",
            "--no-session",
            "--offline",
            "--approve",
            "--no-extensions",
            "--extension",
            str(stop_hook),
            "--no-skills",
            "--no-prompt-templates",
            "--no-context-files",
            "--tools",
            "read,edit,write,grep,find,ls,bash",
            "--provider",
            "rsibench",
            "--model",
            self.model_id,
            prompt,
        ]
        env = os.environ.copy()
        env.update(
            {
                "PI_CODING_AGENT_DIR": str(config_dir),
                "PI_OFFLINE": "1",
                "RSIBENCH_PI_API_KEY": self.api_key,
                "RSIBENCH_META_STOP_HOOK_EVENTS": str(stop_hook_events),
            }
        )
        started = time.monotonic()
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        launches: list[dict[str, Any]] = []
        response: Mapping[str, Any] | None = None
        completed = None
        while response is None:
            remaining_seconds = int(deadline - time.monotonic())
            if remaining_seconds < 1:
                break
            launch_started = time.monotonic()
            try:
                completed = subprocess.run(
                    command,
                    cwd=candidate,
                    env=env,
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=remaining_seconds,
                )
                stdout = completed.stdout or ""
                stderr = completed.stderr or ""
            except subprocess.TimeoutExpired as exc:
                raw_stdout = exc.stdout or ""
                raw_stderr = exc.stderr or ""
                stdout = (
                    raw_stdout.decode(errors="replace")
                    if isinstance(raw_stdout, bytes)
                    else str(raw_stdout)
                )
                stderr = (
                    raw_stderr.decode(errors="replace")
                    if isinstance(raw_stderr, bytes)
                    else str(raw_stderr)
                )
                stdout_parts.append(stdout)
                stderr_parts.append(stderr)
                launches.append(
                    {
                        "returncode": None,
                        "timed_out": True,
                        "duration_seconds": time.monotonic() - launch_started,
                    }
                )
                break
            stdout_parts.append(stdout)
            stderr_parts.append(stderr)
            launches.append(
                {
                    "returncode": completed.returncode,
                    "timed_out": False,
                    "duration_seconds": time.monotonic() - launch_started,
                }
            )
            if completed.returncode != 0:
                break
            try:
                candidate_response = self._response_from_events(stdout)
                # Reject syntactically valid no_change/abstain replies here so
                # a clean Pi exit relaunches against the same worktree until a
                # genuine submit protocol arrives or the deadline expires.
                MetaSourceEditResponse.from_mapping(candidate_response)
                response = candidate_response
            except (RuntimeError, ValueError):
                # The in-process stop hook normally queues the continuation.
                # If Pi exits cleanly anyway, restart against the same worktree
                # until the shared wall-clock budget expires.
                response = None
                continue
        combined_stdout = "\n".join(stdout_parts)
        combined_stderr = "\n".join(stderr_parts)
        (attempt_root / "pi-meta-stdout.jsonl").write_text(
            combined_stdout, encoding="utf-8"
        )
        (attempt_root / "pi-meta-stderr.txt").write_text(
            combined_stderr, encoding="utf-8"
        )
        self.last_tokens, self.last_cost_usd = self._usage_from_events(
            combined_stdout
        )
        duration_seconds = time.monotonic() - started
        self.last_duration_seconds = duration_seconds
        (attempt_root / "pi-meta-process.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "meta_agent": "pi",
                    "recursive_self_improvement": True,
                    "meta_source_commit": source_commit,
                    "meta_source_generation": generation,
                    "meta_cli_sha256": hashlib.sha256(cli.read_bytes()).hexdigest(),
                    "returncode": (
                        completed.returncode if completed is not None else None
                    ),
                    "duration_seconds": duration_seconds,
                    "model": self.model_id,
                    "total_tokens": self.last_tokens,
                    "cost_usd": self.last_cost_usd,
                    "enabled_tools": [
                        "read",
                        "edit",
                        "write",
                        "grep",
                        "find",
                        "ls",
                        "bash",
                    ],
                    "routing_configured": True,
                    "wall_clock_budget_seconds": self.timeout_seconds,
                    "stop_hook": True,
                    "stop_hook_launches": launches,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if completed is not None and completed.returncode != 0:
            raise RuntimeError(
                "Pi source Meta-agent failed "
                f"({completed.returncode}): {combined_stderr[-4000:]}"
            )
        if response is None:
            raise MetaSourceSubmissionError(
                "Pi source Meta-agent exhausted its wall-clock budget without "
                "a valid submit protocol JSON"
            )
        return response
