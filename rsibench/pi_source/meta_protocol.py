"""Wire protocol between a Pi source controller and a Meta-agent.

The Meta-agent may edit only the candidate worktree.  Git state transitions,
clean builds, smoke tests, acceptance, rollback, and ablation remain controller
owned.  Requests and responses are persisted outside the editable Pi tree so
the source patch cannot rewrite its own evidence or policy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .modules import (
    PI_EVOLVABLE_MODULES,
    ChangeManifest,
    SourceModuleRegistry,
)
from .learning import (
    EVIDENCE_BASES,
    PRIOR_ATTEMPT_DISPOSITIONS,
)


PROTOCOL_VERSION = 1
# A source-evolution opportunity is an edit-and-submit contract.  Models may
# not terminate it by declaring no_change/abstain: failure to produce a real
# source diff is a Meta-agent submission failure, not a valid decision.
DECISIONS = ("submit",)
POST_REVIEW_DECISIONS = ("accept", "revise")
IMPLEMENTATION_JUDGMENTS = ("loaded_and_triggered", "not_triggered", "inconclusive")
BEHAVIOR_JUDGMENTS = ("matched_prediction", "mismatched_prediction", "inconclusive")
SCORE_JUDGMENTS = ("causal_improvement", "no_improvement", "likely_noise", "inconclusive")
FAILURE_DISPOSITIONS = (
    "none",
    "implementation_fault",
    "hypothesis_ineffective",
    "measurement_inconclusive",
)


class MetaSourceSubmissionError(RuntimeError):
    """The Meta-agent exhausted its budget without a valid source submit."""


@dataclass(frozen=True)
class MetaSourcePostReviewRequest:
    """Frozen train-only evidence returned to the same recursive Meta-agent."""

    candidate_id: str
    performance_attempt: int
    candidate_worktree: str
    accepted_commit: str
    candidate_commit: str
    gate_passed: bool
    gate_reason: str
    target_task_ids: tuple[str, ...]
    archive_paths: Mapping[str, Any]
    manifest: Mapping[str, Any]

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": PROTOCOL_VERSION,
            "phase": "post_validation_self_review",
            "candidate_id": self.candidate_id,
            "performance_attempt": self.performance_attempt,
            "candidate_worktree": self.candidate_worktree,
            "accepted_commit": self.accepted_commit,
            "candidate_commit": self.candidate_commit,
            "gate_passed": self.gate_passed,
            "gate_reason": self.gate_reason,
            "target_task_ids": list(self.target_task_ids),
            "archive_paths": dict(self.archive_paths),
            "manifest": dict(self.manifest),
            "test_evidence_available": False,
            "required_judgments": [
                "verify that the candidate source was actually compiled and loaded",
                "compare the archived before and candidate rollouts on every declared training target",
                "judge whether the predicted mechanism appeared at the cited action or decision, using trajectory behavior and counters when applicable",
                "separate a credible causal score lift from pass-at-3 sampling variation",
                "when there is no credible lift, distinguish implementation fault from an ineffective hypothesis",
                "record a concrete next direction for the next cumulative edit or evolution round",
            ],
        }


@dataclass(frozen=True)
class MetaSourcePostReviewResponse:
    decision: str
    implementation_judgment: str
    behavior_judgment: str
    score_judgment: str
    failure_disposition: str
    runtime_trigger_evidence: tuple[Mapping[str, Any], ...]
    rationale: str
    next_direction: str

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any]
    ) -> "MetaSourcePostReviewResponse":
        if value.get("schema_version") != PROTOCOL_VERSION:
            raise ValueError("unsupported Meta source post-review schema")
        decision = value.get("decision")
        implementation = value.get("implementation_judgment")
        behavior = value.get("behavior_judgment")
        score = value.get("score_judgment")
        disposition = value.get("failure_disposition")
        raw_trigger_evidence = value.get("runtime_trigger_evidence")
        if decision not in POST_REVIEW_DECISIONS:
            raise ValueError("invalid post-review decision")
        if implementation not in IMPLEMENTATION_JUDGMENTS:
            raise ValueError("invalid implementation_judgment")
        if behavior not in BEHAVIOR_JUDGMENTS:
            raise ValueError("invalid behavior_judgment")
        if score not in SCORE_JUDGMENTS:
            raise ValueError("invalid score_judgment")
        if disposition not in FAILURE_DISPOSITIONS:
            raise ValueError("invalid failure_disposition")
        if not isinstance(raw_trigger_evidence, list):
            raise ValueError("runtime_trigger_evidence must be a list")
        trigger_evidence: list[dict[str, Any]] = []
        required_trigger_fields = {
            "task_id",
            "repeat_index",
            "mechanism_evidence_key",
            "rationale",
        }
        for index, item in enumerate(raw_trigger_evidence):
            if not isinstance(item, Mapping):
                raise ValueError(
                    f"runtime_trigger_evidence[{index}] must be an object"
                )
            if set(item) != required_trigger_fields:
                raise ValueError(
                    f"runtime_trigger_evidence[{index}] has invalid fields"
                )
            task_id = item.get("task_id")
            repeat_index = item.get("repeat_index")
            evidence_key = item.get("mechanism_evidence_key")
            trigger_rationale = item.get("rationale")
            if not isinstance(task_id, str) or not task_id.strip():
                raise ValueError(
                    f"runtime_trigger_evidence[{index}].task_id must be non-empty"
                )
            if not isinstance(repeat_index, int) or repeat_index < 0:
                raise ValueError(
                    f"runtime_trigger_evidence[{index}].repeat_index must be non-negative"
                )
            if not isinstance(evidence_key, str) or not evidence_key.strip():
                raise ValueError(
                    "runtime_trigger_evidence"
                    f"[{index}].mechanism_evidence_key must be non-empty"
                )
            if not isinstance(trigger_rationale, str) or not trigger_rationale.strip():
                raise ValueError(
                    f"runtime_trigger_evidence[{index}].rationale must be non-empty"
                )
            trigger_evidence.append(
                {
                    "task_id": task_id.strip(),
                    "repeat_index": repeat_index,
                    "mechanism_evidence_key": evidence_key.strip(),
                    "rationale": trigger_rationale.strip(),
                }
            )
        rationale = value.get("rationale")
        next_direction = value.get("next_direction")
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("post-review rationale must be non-empty")
        if not isinstance(next_direction, str) or not next_direction.strip():
            raise ValueError("post-review next_direction must be non-empty")
        if decision == "accept":
            if (
                implementation != "loaded_and_triggered"
                or behavior != "matched_prediction"
                or score != "causal_improvement"
                or disposition != "none"
            ):
                raise ValueError(
                    "accept requires loaded_and_triggered, matched_prediction, "
                    "causal_improvement, and failure_disposition=none"
                )
        elif disposition == "none":
            raise ValueError("revise requires a non-none failure_disposition")
        return cls(
            decision=str(decision),
            implementation_judgment=str(implementation),
            behavior_judgment=str(behavior),
            score_judgment=str(score),
            failure_disposition=str(disposition),
            runtime_trigger_evidence=tuple(trigger_evidence),
            rationale=rationale.strip(),
            next_direction=next_direction.strip(),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": PROTOCOL_VERSION,
            "decision": self.decision,
            "implementation_judgment": self.implementation_judgment,
            "behavior_judgment": self.behavior_judgment,
            "score_judgment": self.score_judgment,
            "failure_disposition": self.failure_disposition,
            "runtime_trigger_evidence": [
                dict(item) for item in self.runtime_trigger_evidence
            ],
            "rationale": self.rationale,
            "next_direction": self.next_direction,
        }


@dataclass(frozen=True)
class MetaSourceEditRequest:
    candidate_id: str
    attempt: int
    candidate_worktree: str
    accepted_commit: str
    baseline_ref: str
    baseline_upstream_commit: str
    failure_evidence: tuple[str, ...]
    previous_validation_feedback: str | None
    previous_submission: Mapping[str, Any] | None
    module_catalog: Mapping[str, Any]
    qualification_task: Mapping[str, Any] | None = None
    edit_surface: tuple[str, ...] | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": PROTOCOL_VERSION,
            "candidate_id": self.candidate_id,
            "attempt": self.attempt,
            "candidate_worktree": self.candidate_worktree,
            "accepted_commit": self.accepted_commit,
            "baseline": {
                "upstream_ref": self.baseline_ref,
                "upstream_commit": self.baseline_upstream_commit,
            },
            "failure_evidence": list(self.failure_evidence),
            "previous_validation_feedback": self.previous_validation_feedback,
            "previous_submission": (
                dict(self.previous_submission)
                if self.previous_submission is not None
                else None
            ),
            "module_catalog": dict(self.module_catalog),
            "qualification_task": (
                dict(self.qualification_task)
                if self.qualification_task is not None
                else None
            ),
            "edit_surface": (
                list(self.edit_surface) if self.edit_surface is not None else None
            ),
            "controller_owned": [
                "git_commit_and_refs",
                "clean_build_and_smoke",
                "performance_gate",
                "accept_reject_and_rollback",
                "training_cache",
                "ablation_materialization",
            ],
            "required_behavior": self._required_behavior(),
        }

    def _required_behavior(self) -> list[str]:
        behavior = [
                "inspect failure evidence before editing",
                "read /app/meta-workbench/docs/pi/overview.md and every plausible linked Pi module guide before selecting the physical edit owner",
                "read the full training opportunity index, including successful and failed trajectories and within-task contrasts, when one is provided",
                "read the layered training analysis and evolution history before raw trajectories or source files",
                "before implementing any edit, use the read tool on every raw trajectory of every task that has at least one failing rollout; for a partial-pass task read all of its repeats, passing and failing alike, and generalize the contrasted causes into failure categories before choosing the harness change; detail reports are not substitutes",
                "treat candidate_id, change_id, run names, directory names, and diagnostic labels as opaque audit identifiers with no causal meaning",
                "for Pi source evolution, use the same Meta-agent session to analyze deterministic action/verifier evidence before editing; no separate LLM Debugger selects the root cause",
                "complete causal check 1/6: identify one exact failed task repeat, one concrete wrong assistant action or judgment, its external-verifier consequence, and the same-task passing contrast when available",
                "complete causal check 2/6: cite trajectory evidence that the proposed mechanism's runtime trigger actually occurred before the failure",
                "complete causal check 3/6: verify that the selected source or shared component is reached by the default Pi task-agent execution path used in RSIBench",
                "complete causal check 4/6: if the diff adds an API, callback, hook, option, or branch, include and identify its actual default-path consumer in the same cumulative diff",
                "complete causal check 5/6: state exactly what model-visible observation, retained context, tool behavior, decision, or recovery would differ at the cited moment and why the verifier outcome would change",
                "complete causal check 6/6: name a targeted check on the cited training task that would falsify the causal claim; a build or CLI smoke alone is not performance evidence",
                "require root_cause and mechanism to explain the cited wrong action and same-task passing behavior; reject unrelated generally useful runtime improvements",
                "encode the causal admission citation in failure_evidence as task=<id>; failure_repeat=<n>; action=<action_NN plus the specific action or judgment>; verifier=<observed consequence>; pass_repeat=<n|none>",
                "treat a targeted-training gate rejection as a falsified mechanism, not an invitation to move or rephrase it in another file",
                "on later rounds, read attempts[].performance_feedback and nested performance_attempts in evolution-history.json; these are prior candidate-only train x3 scores returned to the same recursive Meta-agent, while test trajectories remain withheld",
                "use archive-index.json as the canonical path map for baseline training rollouts, candidate source snapshots, candidate target rollouts, and post-validation reflections",
                "after each candidate-only targeted train pass@3 run, the same Meta-agent session must judge source loading/triggering, predicted rollout behavior, and causal score lift versus sampling noise",
                "when a candidate does not causally improve its targets, archive a reflection that distinguishes implementation fault, ineffective hypothesis, and inconclusive measurement; the next round reads it through evolution-history",
                "before proposing the next edit, for a prior rejected candidate open its raw target-validation rollout trajectories under candidates/<candidate_id>/attempt-XX/target-validation/rollouts/ per archive-index.json's candidate_target_validation layout; performance_feedback and reflection text are not substitutes for the rollout itself",
                "describe the causal mechanism in free text; do not route edits through a controller-defined semantic taxonomy",
                "after one SHARED_PROMPT performance rejection, do not submit another SHARED_PROMPT edit in this experiment",
                "read module_catalog.developer_guide and the developer_guidance for every plausible source module before choosing a module",
                "optimize for the largest expected downstream score gain supported by trajectories; patch size and rebuild cost are secondary",
                "compare the strongest source-level candidate with the corresponding shared-resource mechanism and choose the highest-leverage causal intervention supported by evidence",
                "for Pi, source edits may add new generalizable capabilities and runtime mechanisms; they are not limited to repairing demonstrably broken code",
                "use prompt, rules, or skills when the evidence shows genuinely missing guidance, policy, knowledge, or a reusable textual procedure",
                "do not choose prompt, rules, or skills merely because they avoid a source rebuild",
                "use prompt, rules, or skills only when a within-task contrast, cross-task pattern, or accepted-change follow-up demonstrates missing guidance",
                "state predicted fixes and regression risks so the next round can falsify the change using task-level flips",
                "edit only files owned by declared modules in candidate_worktree",
                "do not edit dist, dependencies, lockfiles, frozen source, tests, or evaluator",
                "return submit only when the worktree has a real candidate Git diff",
                "no_change and abstain are not valid responses",
                "when previous_validation_feedback reports a fixed training-task candidate self-test, read its staged evidence and trajectory, judge each causal objective against the observed behavior, and either preserve the supported cumulative diff or revise falsified objectives before resubmitting",
                "read previous_submission on repair attempts and preserve its causal contract unless the cumulative source diff itself changes",
                "submit only the causal contract; the controller derives all changed files and physical module ownership from the cumulative Git diff",
                "repair attempts continue in the same cumulative candidate worktree and are not automatically reset",
                "the submit manifest must cover the complete cumulative Git diff against accepted_commit, not only files edited in the latest attempt",
                "run the frozen in-sandbox candidate checker after the final edit and fix every compile, load, or smoke failure before submitting",
                "external candidate validation is a final independent verdict and is not returned for another repair turn",
                "a candidate may contain multiple independent causal objectives when each is separately grounded in training trajectories and the combined change has the highest expected downstream gain",
                "do not force unrelated task failures into one cross-task mechanism; enumerate each objective and map its evidence, intervention, predicted fixes, risks, and targeted checks in the causal contract",
                "set evidence_basis=multiple_independent_objectives when the candidate contains more than one independently supported causal objective",
                "each causal objective may modify multiple physical modules in the same layer when its runtime mechanism requires coordinated edits",
                "the controller derives the authoritative files, layer, rebuild requirement, and physical modules from the cumulative Git diff",
        ]
        if self.edit_surface is not None:
            behavior.append(
                "the editable surface for this experiment is restricted to "
                + ", ".join(self.edit_surface)
                + "; every round's edit must stay within it"
            )
        return behavior


@dataclass(frozen=True)
class MetaSourceEditResponse:
    decision: str
    rationale: str
    manifest: ChangeManifest | None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MetaSourceEditResponse":
        if value.get("schema_version") != PROTOCOL_VERSION:
            raise ValueError(
                f"unsupported Meta source response schema: {value.get('schema_version')!r}"
            )
        decision = value.get("decision")
        if decision not in DECISIONS:
            raise ValueError(f"response decision must be one of {DECISIONS}")
        rationale = value.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("response rationale must be a non-empty string")
        raw_manifest = value.get("manifest")
        if not isinstance(raw_manifest, Mapping):
            raise ValueError("submit response requires a change manifest")
        controller_owned = {
            "files",
            "layer",
            "requires_rebuild",
            "primary_module",
            "compound_modules",
        }.intersection(raw_manifest)
        if controller_owned:
            raise ValueError(
                "submit manifest contains controller-owned fields: "
                + ", ".join(sorted(controller_owned))
            )
        manifest = ChangeManifest.from_mapping(raw_manifest)
        for key, field_value in (
            ("root_cause", manifest.root_cause),
            ("mechanism", manifest.mechanism),
            ("why_this_component", manifest.why_this_component),
        ):
            if not field_value.strip():
                raise ValueError(f"submit manifest requires non-empty {key}")
        if not manifest.failure_evidence:
            raise ValueError("submit manifest requires failure_evidence")
        if not manifest.predicted_fixes:
            raise ValueError("submit manifest requires predicted_fixes")
        if manifest.evidence_basis not in EVIDENCE_BASES:
            raise ValueError("submit manifest has invalid evidence_basis")
        if manifest.prior_attempt_disposition not in PRIOR_ATTEMPT_DISPOSITIONS:
            raise ValueError(
                "submit manifest has invalid prior_attempt_disposition"
            )
        return cls(decision=decision, rationale=rationale, manifest=manifest)

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": PROTOCOL_VERSION,
            "decision": self.decision,
            "rationale": self.rationale,
            "manifest": (
                self.manifest.to_meta_submission_json() if self.manifest else None
            ),
        }


def response_json_schema(registry: SourceModuleRegistry) -> dict[str, Any]:
    """Strict JSON Schema suitable for structured-output model adapters."""

    manifest = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "schema_version": {"type": "integer", "const": 1},
            "change_id": {"type": "string", "minLength": 1},
            "failure_evidence": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "minItems": 1,
            },
            "root_cause": {"type": "string", "minLength": 1},
            "mechanism": {"type": "string", "minLength": 1},
            "evidence_basis": {
                "type": "string",
                "enum": list(EVIDENCE_BASES),
            },
            "prior_attempt_disposition": {
                "type": "string",
                "enum": list(PRIOR_ATTEMPT_DISPOSITIONS),
            },
            "why_this_component": {"type": "string", "minLength": 1},
            "predicted_fixes": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "minItems": 1,
            },
            "regression_risks": {"type": "array", "items": {"type": "string"}},
            "targeted_checks": {"type": "array", "items": {"type": "string"}},
            "analysis_tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "schema_version",
            "change_id",
            "failure_evidence",
            "root_cause",
            "mechanism",
            "evidence_basis",
            "prior_attempt_disposition",
            "why_this_component",
            "predicted_fixes",
            "regression_risks",
            "targeted_checks",
            "analysis_tags",
        ],
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "schema_version": {"type": "integer", "const": PROTOCOL_VERSION},
            "decision": {"type": "string", "enum": list(DECISIONS)},
            "rationale": {"type": "string", "minLength": 1},
            "manifest": manifest,
        },
        "required": ["schema_version", "decision", "rationale", "manifest"],
    }


def post_review_response_json_schema() -> dict[str, Any]:
    """Strict final-response schema for the train-only causal self-review."""

    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "schema_version": {"type": "integer", "const": PROTOCOL_VERSION},
            "decision": {"type": "string", "enum": list(POST_REVIEW_DECISIONS)},
            "implementation_judgment": {
                "type": "string",
                "enum": list(IMPLEMENTATION_JUDGMENTS),
            },
            "behavior_judgment": {
                "type": "string",
                "enum": list(BEHAVIOR_JUDGMENTS),
            },
            "score_judgment": {
                "type": "string",
                "enum": list(SCORE_JUDGMENTS),
            },
            "failure_disposition": {
                "type": "string",
                "enum": list(FAILURE_DISPOSITIONS),
            },
            "runtime_trigger_evidence": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "task_id": {"type": "string", "minLength": 1},
                        "repeat_index": {"type": "integer", "minimum": 0},
                        "mechanism_evidence_key": {
                            "type": "string",
                            "minLength": 1,
                        },
                        "rationale": {"type": "string", "minLength": 1},
                    },
                    "required": [
                        "task_id",
                        "repeat_index",
                        "mechanism_evidence_key",
                        "rationale",
                    ],
                },
            },
            "rationale": {"type": "string", "minLength": 1},
            "next_direction": {"type": "string", "minLength": 1},
        },
        "required": [
            "schema_version",
            "decision",
            "implementation_judgment",
            "behavior_judgment",
            "score_judgment",
            "failure_disposition",
            "runtime_trigger_evidence",
            "rationale",
            "next_direction",
        ],
    }


def build_post_review_request(
    *,
    candidate_id: str,
    performance_attempt: int,
    candidate_worktree: Path,
    accepted_commit: str,
    candidate_commit: str,
    gate_passed: bool,
    gate_reason: str,
    target_task_ids: Sequence[str],
    archive_paths: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> MetaSourcePostReviewRequest:
    if performance_attempt < 1:
        raise ValueError("performance_attempt must be positive")
    return MetaSourcePostReviewRequest(
        candidate_id=candidate_id,
        performance_attempt=performance_attempt,
        candidate_worktree=str(candidate_worktree.resolve()),
        accepted_commit=accepted_commit,
        candidate_commit=candidate_commit,
        gate_passed=bool(gate_passed),
        gate_reason=str(gate_reason),
        target_task_ids=tuple(str(item) for item in target_task_ids),
        archive_paths=dict(archive_paths),
        manifest=dict(manifest),
    )


def build_request(
    *,
    candidate_id: str,
    attempt: int,
    candidate_worktree: Path,
    accepted_commit: str,
    baseline: Mapping[str, Any],
    registry: SourceModuleRegistry,
    failure_evidence: Sequence[str] = (),
    feedback_path: Path | None = None,
    previous_submission_path: Path | None = None,
    qualification_task: Mapping[str, Any] | None = None,
) -> MetaSourceEditRequest:
    if attempt < 1:
        raise ValueError("attempt must be positive")
    feedback = None
    if feedback_path is not None:
        feedback = feedback_path.read_text(encoding="utf-8")
    previous_submission = None
    if previous_submission_path is not None and previous_submission_path.is_file():
        loaded = json.loads(previous_submission_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            raise ValueError("previous Meta-agent submission must be a JSON mapping")
        previous_submission = dict(loaded)
    edit_surface = None
    if frozenset(registry.by_id) != frozenset(
        item.module_id for item in PI_EVOLVABLE_MODULES
    ):
        edit_surface = tuple(sorted(registry.by_id))
    return MetaSourceEditRequest(
        candidate_id=candidate_id,
        attempt=attempt,
        candidate_worktree=str(candidate_worktree.resolve()),
        accepted_commit=accepted_commit,
        baseline_ref=str(baseline.get("upstream_ref") or ""),
        baseline_upstream_commit=str(baseline.get("upstream_commit") or ""),
        failure_evidence=tuple(str(item) for item in failure_evidence),
        previous_validation_feedback=feedback,
        previous_submission=previous_submission,
        module_catalog=registry.catalog(),
        qualification_task=(
            dict(qualification_task) if qualification_task is not None else None
        ),
        edit_surface=edit_surface,
    )


def write_protocol_bundle(
    destination: Path | str,
    *,
    request: MetaSourceEditRequest,
    registry: SourceModuleRegistry,
) -> Path:
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=False)
    (root / "request.json").write_text(
        json.dumps(request.to_json(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (root / "response.schema.json").write_text(
        json.dumps(response_json_schema(registry), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return root
