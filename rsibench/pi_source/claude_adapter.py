"""Claude Code adapter for Anthropic-compatible Pi source Meta-agents."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping

from ..config import RunConfig
from ..agents.claude_code import ClaudeCodeAgent
from .meta_protocol import MetaSourceEditRequest, response_json_schema
from .modules import SourceModuleRegistry


class ClaudeSourceMetaAdapter:
    """Let Claude Code edit one candidate and return protocol structured output."""

    def __init__(
        self,
        *,
        registry: SourceModuleRegistry,
        environment: Mapping[str, str],
        model: str,
        executable: str = "claude",
        timeout_seconds: int = 1200,
        max_budget_usd: float | None = None,
    ) -> None:
        self.registry = registry
        self.environment = {str(key): str(value) for key, value in environment.items()}
        self.model = str(model).strip()
        self.executable = executable
        self.timeout_seconds = timeout_seconds
        self.last_tokens = 0
        self.last_cost_usd = 0.0
        self.max_budget_usd = max_budget_usd
        if not self.model:
            raise ValueError("Claude source Meta adapter requires a model id")
        if timeout_seconds < 1:
            raise ValueError("Claude source Meta adapter timeout must be positive")
        if max_budget_usd is not None and max_budget_usd <= 0:
            raise ValueError("Claude source Meta adapter budget must be positive")

    @classmethod
    def from_run_config(
        cls,
        cfg: RunConfig,
        *,
        registry: SourceModuleRegistry | None = None,
        max_budget_usd: float | None = None,
    ) -> "ClaudeSourceMetaAdapter":
        if cfg.model_protocol != "anthropic":
            raise ValueError("Claude source Meta adapter requires anthropic protocol")
        model = cfg.meta_model_id or cfg.model_id or cfg.model
        environment = ClaudeCodeAgent().env(cfg, model)
        return cls(
            registry=registry or SourceModuleRegistry.pi_default(),
            environment=environment,
            model=model,
            timeout_seconds=int(cfg.meta_run_timeout or 1200),
            max_budget_usd=max_budget_usd,
        )

    def _validate_routing(self) -> None:
        base_url = self.environment.get("ANTHROPIC_BASE_URL", "").strip()
        token = (
            self.environment.get("ANTHROPIC_AUTH_TOKEN", "").strip()
            or self.environment.get("ANTHROPIC_API_KEY", "").strip()
        )
        if not base_url or "example.invalid" in base_url:
            raise RuntimeError("Anthropic-compatible Meta base URL is not configured")
        if not token or token == "REPLACE_ME_API_KEY":
            raise RuntimeError("Anthropic-compatible Meta API credential is not configured")

    def __call__(
        self, request: MetaSourceEditRequest, attempt_root: Path
    ) -> Mapping[str, Any]:
        self.last_tokens = 0
        self.last_cost_usd = 0.0
        self._validate_routing()
        candidate = Path(request.candidate_worktree).resolve()
        if not candidate.is_dir():
            raise FileNotFoundError(f"candidate worktree is missing: {candidate}")
        schema = json.dumps(
            response_json_schema(self.registry),
            ensure_ascii=True,
            separators=(",", ":"),
        )
        request_payload = json.dumps(
            request.to_json(),
            ensure_ascii=True,
            separators=(",", ":"),
        )
        prompt = f"""You are the Pi source Meta-agent for RSIBench.

The complete immutable controller request is embedded below:
<controller_request_json>
{request_payload}
</controller_request_json>

Read the layered training analysis first, then evolution-history.json and its
active rejection constraints, then relevant task details and within-task paired
trajectories. For a partial-pass task, use Read on at least one raw failed and one raw
successful trajectory; detail reports are not substitutes. Treat candidate_id,
change_id, run names, directory names, and diagnostic labels as opaque audit identifiers
with no causal meaning. Treat aggregate errors as symptoms. Identify the first divergence
between successful and failed repeats before choosing a root cause. Before editing,
every proposed causal objective must pass this six-part causal admission gate:
1. Name a real failed task/repeat, its concrete wrong action_NN or judgment, the
   external-verifier consequence, and a same-task passing contrast when available.
2. Cite the trajectory event proving the proposed mechanism's runtime trigger occurred.
3. Locate the selected component on the default Pi task-agent path used by RSIBench.
4. For any new API, callback, hook, option, or branch, include its actual default-path
   consumer in the same cumulative diff; an unused extension point is incomplete.
5. State the exact model-visible observation, context, tool behavior, decision, or
   recovery that would differ at the cited moment and why the verifier would change.
6. Name a targeted check on the cited training task that could falsify the claim;
   build and CLI smoke alone are not performance evidence.
For every objective, the root cause and mechanism must explain its cited wrong action
and same-task passing behavior; an unrelated generally useful runtime improvement is
inadmissible.
Encode the causal citation in failure_evidence as
task=<id>; failure_repeat=<n>; action=<action_NN plus action or judgment>;
verifier=<consequence>; pass_repeat=<n|none>. Aggregate counts or imagined capability
gaps are insufficient. Inspect the real Pi v0.82.1 source in your current working
directory, {candidate}.
You may use Read and Edit only. Edit only the candidate_worktree paths owned by
the declared module catalog. Never edit Git metadata, tests, dependencies,
lockfiles, dist, provider/entry/UI frozen source, evaluator, or controller files.

Choose the evidence-backed set of causal interventions with the highest expected total
downstream gain, preferring executable mechanisms over generic advisory prose. Do not
force unrelated failures into one cross-task mechanism. Multiple independent objectives
and edits across multiple owned files/modules are allowed when each objective has its
own trajectory citation, intervention, prediction, risk, and targeted check. Set
evidence_basis=multiple_independent_objectives for that case. A prior paired-gate rejection
falsifies that mechanism: after one rejection it requires rollback_and_pivot to
a different primary module; after two, choose a different mechanism family.
On later rounds, read attempts[].performance_feedback in evolution-history.json;
it returns the prior paired score and task flips to this same Meta-agent while
withholding test trajectories. Explain which prediction was falsified before pivoting.
Declare the evidence basis, predicted fixes, regression risks, and component
rationale in the manifest. After the final edit, run
`python3 /app/rsibench-source-candidate-check.py --agent pi --source /app/pi-source-candidate --output /logs/agent/candidate-self-check.json`, fix every
reported compile/load/smoke error, and submit only after it passes. Return decision
submit with a manifest exactly matching the files you actually edited. no_change and
abstain are forbidden. The controller independently validates the submitted bytes;
a candidate error found there is final and is not returned for another repair turn.

On repair attempts, the same candidate worktree retains all prior submitted
commits; it is not automatically reset. Read previous_validation_feedback and
make the new manifest cover the complete cumulative diff against
accepted_commit, or explicitly revert unwanted prior changes first.
If that feedback reports a fixed-training-task candidate self-test, read its staged
JSON and trajectory first. Judge every objective against the observed behavior; keep
supported edits without cosmetic churn, and revise or revert falsified objectives
before resubmitting for another clean build.
"""
        command = [
            self.executable,
            "--bare",
            "--safe-mode",
            "--no-session-persistence",
            "--permission-mode",
            "acceptEdits",
            "--tools",
            "Read,Edit,Bash",
            "--add-dir",
            str(candidate),
            "--model",
            self.model,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--json-schema",
            schema,
        ]
        if self.max_budget_usd is not None:
            command.extend(("--max-budget-usd", str(self.max_budget_usd)))
        env = os.environ.copy()
        env.update(self.environment)
        started = time.monotonic()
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
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Claude source Meta-agent timed out after {self.timeout_seconds}s"
            ) from exc
        (attempt_root / "claude-stdout.json").write_text(
            completed.stdout, encoding="utf-8"
        )
        (attempt_root / "claude-stderr.txt").write_text(
            completed.stderr, encoding="utf-8"
        )
        (attempt_root / "claude-process.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "argv": [*command[: command.index("-p") + 1], "<prompt>"],
                    "returncode": completed.returncode,
                    "duration_seconds": time.monotonic() - started,
                    "model": self.model,
                    "routing_configured": True,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "Claude source Meta-agent failed "
                f"({completed.returncode}): {completed.stderr[-4000:]}"
            )
        try:
            envelope = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Claude source Meta-agent returned invalid JSON") from exc
        usage = envelope.get("usage", {})
        self.last_tokens = sum(
            int(usage.get(key, 0))
            for key in (
                "input_tokens", "output_tokens",
                "cache_creation_input_tokens", "cache_read_input_tokens",
            )
        )
        self.last_cost_usd = float(envelope.get("total_cost_usd", 0.0))
        response = envelope.get("structured_output")
        if not isinstance(response, dict):
            raise RuntimeError(
                "Claude source Meta-agent response has no structured_output object"
            )
        return response
