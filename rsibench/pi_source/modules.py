"""Source-level Pi module ownership and shared resource categories.

This registry describes physical ownership in the pinned Pi source tree. It
is intentionally allowlist based: source files outside the declared surface
remain frozen until a targeted validation contract is added for them.
"""

from __future__ import annotations

import fnmatch
import json
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence


CORE_SOURCE_LAYER = "agent_core_source"
SHARED_RESOURCE_LAYER = "shared_resource"


@dataclass(frozen=True)
class ModuleSpec:
    module_id: str
    label: str
    layer: str
    paths: tuple[str, ...]
    targeted_checks: tuple[str, ...]
    requires_core_rebuild: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "module_id": self.module_id,
            "label": self.label,
            "layer": self.layer,
            "paths": list(self.paths),
            "targeted_checks": list(self.targeted_checks),
            "requires_core_rebuild": self.requires_core_rebuild,
        }


@dataclass(frozen=True)
class ChangeManifest:
    schema_version: int
    change_id: str
    layer: str
    primary_module: str
    compound_modules: tuple[str, ...]
    files: tuple[str, ...]
    requires_rebuild: bool
    failure_evidence: tuple[str, ...] = ()
    root_cause: str = ""
    mechanism: str = ""
    evidence_basis: str = "cross_task_pattern"
    prior_attempt_disposition: str = "new_direction"
    why_this_component: str = ""
    predicted_fixes: tuple[str, ...] = ()
    regression_risks: tuple[str, ...] = ()
    targeted_checks: tuple[str, ...] = ()
    analysis_tags: tuple[str, ...] = ()

    @property
    def modules(self) -> tuple[str, ...]:
        return (self.primary_module, *self.compound_modules)

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "change_id": self.change_id,
            "layer": self.layer,
            "primary_module": self.primary_module,
            "compound_modules": list(self.compound_modules),
            "files": list(self.files),
            "requires_rebuild": self.requires_rebuild,
            "failure_evidence": list(self.failure_evidence),
            "root_cause": self.root_cause,
            "mechanism": self.mechanism,
            "evidence_basis": self.evidence_basis,
            "prior_attempt_disposition": self.prior_attempt_disposition,
            "why_this_component": self.why_this_component,
            "predicted_fixes": list(self.predicted_fixes),
            "regression_risks": list(self.regression_risks),
            "targeted_checks": list(self.targeted_checks),
            "analysis_tags": list(self.analysis_tags),
        }

    def to_meta_submission_json(self) -> dict[str, Any]:
        """Return only the causal contract authored by the Meta-agent."""

        return {
            "schema_version": self.schema_version,
            "change_id": self.change_id,
            "failure_evidence": list(self.failure_evidence),
            "root_cause": self.root_cause,
            "mechanism": self.mechanism,
            "evidence_basis": self.evidence_basis,
            "prior_attempt_disposition": self.prior_attempt_disposition,
            "why_this_component": self.why_this_component,
            "predicted_fixes": list(self.predicted_fixes),
            "regression_risks": list(self.regression_risks),
            "targeted_checks": list(self.targeted_checks),
            "analysis_tags": list(self.analysis_tags),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ChangeManifest":
        def strings(key: str) -> tuple[str, ...]:
            raw = value.get(key, ())
            if not isinstance(raw, (list, tuple)) or not all(
                isinstance(item, str) and item for item in raw
            ):
                raise ValueError(f"manifest {key} must be a list of non-empty strings")
            return tuple(raw)

        schema = value.get("schema_version")
        if schema != 1:
            raise ValueError(f"unsupported change manifest schema: {schema!r}")
        for key in ("change_id",):
            if not isinstance(value.get(key), str) or not str(value[key]).strip():
                raise ValueError(f"manifest {key} must be a non-empty string")
        for key in ("layer", "primary_module"):
            if key in value and (
                not isinstance(value.get(key), str) or not str(value[key]).strip()
            ):
                raise ValueError(f"manifest {key} must be a non-empty string when set")
        requires_rebuild = value.get("requires_rebuild", False)
        if not isinstance(requires_rebuild, bool):
            raise ValueError("manifest requires_rebuild must be boolean")
        return cls(
            schema_version=1,
            change_id=str(value["change_id"]),
            layer=str(value.get("layer") or CORE_SOURCE_LAYER),
            primary_module=str(value.get("primary_module") or ""),
            compound_modules=strings("compound_modules"),
            files=tuple(_safe_relative_path(item) for item in strings("files")),
            requires_rebuild=requires_rebuild,
            failure_evidence=strings("failure_evidence"),
            root_cause=str(value.get("root_cause") or ""),
            mechanism=str(value.get("mechanism") or ""),
            evidence_basis=str(value.get("evidence_basis") or "cross_task_pattern"),
            prior_attempt_disposition=str(
                value.get("prior_attempt_disposition") or "new_direction"
            ),
            why_this_component=str(value.get("why_this_component") or ""),
            predicted_fixes=strings("predicted_fixes"),
            regression_risks=strings("regression_risks"),
            targeted_checks=strings("targeted_checks"),
            analysis_tags=strings("analysis_tags"),
        )


@dataclass(frozen=True)
class ManifestValidation:
    ok: bool
    diagnostics: tuple[str, ...]
    actual_files: tuple[str, ...]
    actual_modules: tuple[str, ...]


@dataclass(frozen=True)
class SourceTreeAudit:
    source_root: str
    owned_files: dict[str, tuple[str, ...]]
    frozen_source_files: tuple[str, ...]
    ambiguous_files: dict[str, tuple[str, ...]]
    missing_module_surfaces: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.ambiguous_files and not self.missing_module_surfaces

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "source_root": self.source_root,
            "ok": self.ok,
            "owned_files": {key: list(value) for key, value in self.owned_files.items()},
            "frozen_source_files": list(self.frozen_source_files),
            "ambiguous_files": {
                key: list(value) for key, value in self.ambiguous_files.items()
            },
            "missing_module_surfaces": list(self.missing_module_surfaces),
        }


def _safe_relative_path(value: str | Path) -> str:
    raw = str(value).replace("\\", "/")
    path = PurePosixPath(raw)
    if (
        path.is_absolute()
        or not path.parts
        or ".." in path.parts
        or Path(raw).drive != ""
        or raw.startswith("~")
    ):
        raise ValueError(f"unsafe manifest path: {value!r}")
    return path.as_posix()


def _spec(
    module_id: str,
    label: str,
    layer: str,
    paths: Sequence[str],
    checks: Sequence[str],
    *,
    rebuild: bool,
) -> ModuleSpec:
    return ModuleSpec(
        module_id,
        label,
        layer,
        tuple(paths),
        tuple(checks),
        rebuild,
    )


# Module protocol v2: PI_SRC_RESOURCE_LOADER split out of the skill loader,
# sdk.ts frozen as a composition root, PI_SRC_SESSION_STORAGE retired (history
# storage and branch resume are not on the non-interactive downstream execution
# chain). Runs record this version so module-level attribution is never
# compared across protocol versions.
MODULE_PROTOCOL_VERSION = 2

PI_SOURCE_MODULES = (
    _spec(
        "PI_SRC_AGENT_LOOP",
        "Agent Loop",
        CORE_SOURCE_LAYER,
        (
            "packages/agent/src/agent-loop.ts",
            "packages/agent/src/agent.ts",
            "packages/agent/src/stream-fn.ts",
        ),
        ("agent-loop", "cancel-error-smoke"),
        rebuild=True,
    ),
    _spec(
        "PI_SRC_HARNESS_RUNTIME",
        "Agent Harness Runtime",
        CORE_SOURCE_LAYER,
        (
            "packages/agent/src/harness/agent-harness.ts",
            "packages/agent/src/harness/env/**",
            "packages/agent/src/harness/types.ts",
            "packages/agent/src/index.ts",
            "packages/agent/src/node.ts",
            "packages/agent/src/proxy.ts",
            "packages/agent/src/types.ts",
        ),
        ("agent-harness",),
        rebuild=True,
    ),
    _spec(
        "PI_SRC_CODING_SESSION",
        "Coding Session Runtime",
        CORE_SOURCE_LAYER,
        (
            # sdk.ts is the composition root (model/loader/tool assembly);
            # module protocol v2 freezes it because edits there have severe
            # attribution overlap with every module it wires together.
            "packages/coding-agent/src/core/agent-session.ts",
            "packages/coding-agent/src/core/agent-session-*.ts",
        ),
        ("agent-session", "cli-smoke"),
        rebuild=True,
    ),
    _spec(
        "PI_SRC_OBSERVATION",
        "Observation and Tool-result Processing",
        CORE_SOURCE_LAYER,
        (
            "packages/agent/src/harness/messages.ts",
            "packages/agent/src/harness/utils/shell-output.ts",
            "packages/agent/src/harness/utils/truncate.ts",
            "packages/coding-agent/src/core/messages.ts",
            "packages/coding-agent/src/core/tools/output-accumulator.ts",
            "packages/coding-agent/src/core/tools/truncate.ts",
        ),
        ("messages", "tool-output", "truncate"),
        rebuild=True,
    ),
    _spec(
        "PI_SRC_CONTEXT",
        "Context Construction and Provider Handoff",
        CORE_SOURCE_LAYER,
        (
            "packages/coding-agent/src/core/model-runtime.ts",
            "packages/coding-agent/src/core/provider-composer.ts",
        ),
        ("context", "provider-context"),
        rebuild=True,
    ),
    _spec(
        "PI_SRC_COMPACTION",
        "Compaction",
        CORE_SOURCE_LAYER,
        (
            "packages/agent/src/harness/compaction/**",
            "packages/coding-agent/src/core/compaction/**",
        ),
        ("compaction",),
        rebuild=True,
    ),
    _spec(
        "PI_SRC_PROMPT_LOADER",
        "Prompt Loader",
        CORE_SOURCE_LAYER,
        (
            "packages/agent/src/harness/system-prompt.ts",
            "packages/agent/src/harness/prompt-templates.ts",
            "packages/coding-agent/src/core/system-prompt.ts",
            "packages/coding-agent/src/core/prompt-templates.ts",
            "packages/coding-agent/src/cli/initial-message.ts",
        ),
        ("prompt-loader",),
        rebuild=True,
    ),
    _spec(
        "PI_SRC_SKILL_LOADER",
        "Skill Loader",
        CORE_SOURCE_LAYER,
        (
            "packages/agent/src/harness/skills.ts",
            "packages/coding-agent/src/core/skills.ts",
        ),
        ("skills",),
        rebuild=True,
    ),
    _spec(
        "PI_SRC_RESOURCE_LOADER",
        "Resource Loader",
        CORE_SOURCE_LAYER,
        (
            # Pi's DefaultResourceLoader: discovers and loads prompts, skills,
            # extensions, context files, and APPEND_SYSTEM. Split from the
            # skill loader in module protocol v2 for precise attribution.
            "packages/coding-agent/src/core/resource-loader.ts",
        ),
        ("resource-loader",),
        rebuild=True,
    ),
    _spec(
        "PI_SRC_TOOL_RUNTIME",
        "Tool Runtime",
        CORE_SOURCE_LAYER,
        (
            "packages/agent/src/harness/tools/**",
            "packages/coding-agent/src/core/tools/bash.ts",
            "packages/coding-agent/src/core/tools/edit-diff.ts",
            "packages/coding-agent/src/core/tools/edit-args.ts",
            "packages/coding-agent/test/edit-tool-*.test.ts",
            "packages/coding-agent/src/core/tools/edit.ts",
            "packages/coding-agent/src/core/tools/file-mutation-queue.ts",
            "packages/coding-agent/src/core/tools/find.ts",
            "packages/coding-agent/src/core/tools/grep.ts",
            "packages/coding-agent/src/core/tools/index.ts",
            "packages/coding-agent/src/core/tools/ls.ts",
            "packages/coding-agent/src/core/tools/path-utils.ts",
            "packages/coding-agent/src/core/tools/read.ts",
            "packages/coding-agent/src/core/tools/render-utils.ts",
            "packages/coding-agent/src/core/tools/tool-definition-wrapper.ts",
            "packages/coding-agent/src/core/tools/write.ts",
            "packages/coding-agent/src/core/bash-executor.ts",
            "packages/coding-agent/src/core/exec.ts",
        ),
        ("tools", "mutation-queue"),
        rebuild=True,
    ),
    _spec(
        "PI_SRC_EXTENSION_RUNTIME",
        "Extension and Event Runtime",
        CORE_SOURCE_LAYER,
        (
            "packages/coding-agent/src/core/extensions/**",
            "packages/coding-agent/src/core/event-bus.ts",
            "packages/coding-agent/src/extensions/**",
        ),
        ("extension-loader", "extension-runner"),
        rebuild=True,
    ),
    _spec(
        "PI_SRC_PROVIDER_RUNTIME",
        "Provider Request and Stream Runtime",
        CORE_SOURCE_LAYER,
        (
            "packages/ai/src/api/anthropic-messages.ts",
            "packages/ai/src/api/constrained-sampling.ts",
            "packages/ai/src/api/openai-completions.ts",
            "packages/ai/src/api/openai-responses.ts",
            "packages/ai/src/api/openai-responses-shared.ts",
            "packages/ai/src/api/simple-options.ts",
            "packages/ai/src/api/transform-messages.ts",
            "packages/ai/src/utils/error-body.ts",
            "packages/ai/src/utils/event-stream.ts",
            "packages/ai/src/utils/json-parse.ts",
            "packages/ai/src/utils/provider-retry.ts",
        ),
        (
            "provider-request",
            "provider-stream",
            "tool-call-parsing",
            "reasoning-budget",
        ),
        rebuild=True,
    ),
)


# This guidance is part of the controller request, not merely human-facing
# documentation. It gives the Meta-agent enough information to choose a
# causal source module instead of defaulting to the cheapest shared text edit.
PI_SOURCE_MODULE_GUIDANCE: dict[str, dict[str, Any]] = {
    "PI_SRC_AGENT_LOOP": {
        "choose_when": [
            "turn progression, tool-call cycling, stopping, cancellation, or retry state is wrong",
            "the agent stops before acting or continues after a terminal state",
        ],
        "inspect_first": ["packages/agent/README.md", "packages/agent/src/agent-loop.ts"],
        "boundary": "Do not change provider request serialization or task policy here.",
    },
    "PI_SRC_HARNESS_RUNTIME": {
        "choose_when": [
            "the reusable agent harness wires environment, lifecycle, or runtime dependencies incorrectly",
        ],
        "inspect_first": ["packages/agent/README.md", "packages/agent/src/harness/agent-harness.ts"],
        "boundary": "Task-specific instructions belong to shared resources, not harness wiring.",
    },
    "PI_SRC_CODING_SESSION": {
        "choose_when": [
            "coding-session orchestration, event propagation, resume behavior, or SDK turn entry is wrong",
        ],
        "inspect_first": ["packages/coding-agent/docs/sdk.md", "packages/coding-agent/src/core/agent-session.ts"],
        "boundary": "Low-level agent-loop state has a separate owner; sdk.ts assembly is frozen.",
    },
    "PI_SRC_OBSERVATION": {
        "choose_when": [
            "tool results, errors, shell output, truncation metadata, or message fidelity loses actionable evidence",
        ],
        "inspect_first": ["packages/coding-agent/src/core/messages.ts", "packages/coding-agent/src/core/tools/truncate.ts"],
        "boundary": "Tool execution belongs to tool runtime; this module owns what the model observes.",
    },
    "PI_SRC_CONTEXT": {
        "choose_when": [
            "valid history is assembled incorrectly before the provider handoff",
            "model context omits, duplicates, or orders messages incorrectly before serialization",
        ],
        "inspect_first": ["packages/coding-agent/src/core/model-runtime.ts", "packages/coding-agent/src/core/provider-composer.ts"],
        "boundary": "Wire-format parameters and streamed response parsing belong to provider runtime.",
    },
    "PI_SRC_COMPACTION": {
        "choose_when": [
            "overflow, summary, branch recovery, or compacted context destroys task-critical state",
        ],
        "inspect_first": ["packages/coding-agent/docs/compaction.md", "packages/coding-agent/src/core/compaction"],
        "boundary": "Ordinary message handoff without compaction belongs to context or observation.",
    },
    "PI_SRC_PROMPT_LOADER": {
        "choose_when": [
            "correct prompt resources exist but discovery, ordering, escaping, or injection is wrong",
        ],
        "inspect_first": ["packages/coding-agent/src/core/system-prompt.ts", "packages/coding-agent/src/core/prompt-templates.ts"],
        "boundary": "Changing task guidance itself belongs to SHARED_PROMPT or SHARED_RULES.",
    },
    "PI_SRC_SKILL_LOADER": {
        "choose_when": [
            "correct skills exist but discovery, filtering, precedence, or conditional activation fails",
        ],
        "inspect_first": ["packages/coding-agent/src/core/skills.ts", "packages/agent/src/harness/skills.ts"],
        "boundary": "Skill content belongs to SHARED_SKILLS; generic resource discovery belongs to PI_SRC_RESOURCE_LOADER.",
    },
    "PI_SRC_RESOURCE_LOADER": {
        "choose_when": [
            "prompts, skills, extensions, context files, or APPEND_SYSTEM exist but are not discovered, ordered, or loaded correctly",
        ],
        "inspect_first": ["packages/coding-agent/src/core/resource-loader.ts", "packages/coding-agent/docs/sdk.md"],
        "boundary": "Skill selection semantics belong to PI_SRC_SKILL_LOADER; resource content belongs to the shared modules.",
    },
    "PI_SRC_TOOL_RUNTIME": {
        "choose_when": [
            "tool schema, invocation, filesystem mutation, bash execution, timeout, or execution error is wrong",
        ],
        "inspect_first": ["packages/coding-agent/README.md", "packages/coding-agent/src/core/tools"],
        "boundary": "Lossy presentation of an otherwise correct result belongs to observation.",
    },
    "PI_SRC_EXTENSION_RUNTIME": {
        "choose_when": [
            "extension loading, event dispatch, in-process hooks, isolation, or extension failure handling is wrong",
        ],
        "inspect_first": ["packages/coding-agent/docs/extensions.md", "packages/coding-agent/src/core/extensions"],
        "boundary": "A new task-level hook script belongs to SHARED_HOOKS.",
    },
    "PI_SRC_PROVIDER_RUNTIME": {
        "choose_when": [
            "request parameters such as reasoning budget are not serialized or honored",
            "stream events, tool calls, usage, finish reasons, retries, or provider errors are parsed incorrectly",
            "a correct context reaches the provider boundary but is transformed incorrectly on the wire",
        ],
        "inspect_first": [
            "packages/ai/src/api/openai-completions.ts",
            "packages/ai/src/api/anthropic-messages.ts",
            "packages/ai/src/api/simple-options.ts",
            "packages/ai/src/api/transform-messages.ts",
        ],
        "boundary": "Model catalogs, provider registration, credentials, endpoint routing, lazy entry wrappers, and experiment model choice remain frozen.",
    },
    "SHARED_PROMPT": {
        "choose_when": [
            "the task agent lacks concise global guidance that applies across most downstream tasks",
            "the failure is caused by an absent general strategy rather than broken runtime execution",
        ],
        "inspect_first": [".pi/APPEND_SYSTEM.md"],
        "boundary": "Do not encode task answers, hidden-test details, model routing, budgets, or behavior that belongs in a narrower rule or skill.",
    },
    "SHARED_RULES": {
        "choose_when": [
            "a conditional policy or safety constraint should apply only when its stated trigger is present",
        ],
        "inspect_first": ["AGENTS.md"],
        "boundary": "Rules express policy, not executable lifecycle actions, provider configuration, or benchmark-specific answers.",
    },
    "SHARED_SKILLS": {
        "choose_when": [
            "failures share a specialized, reusable procedure that the agent should invoke only for matching tasks",
        ],
        "inspect_first": [".pi/skills"],
        "boundary": "Use prompt or rules for universal policy; do not use a skill to replace broken skill loading or tool execution.",
    },
    "SHARED_HOOKS": {
        "choose_when": [
            "a deterministic lifecycle action is needed before, during, or after an agent event",
        ],
        "inspect_first": [
            ".pi/extensions/hooks",
        ],
        "boundary": "Hooks may not access hidden tests, evaluators, credentials, model routing, budgets, or acceptance state.",
    },
    "SHARED_MCP": {
        "choose_when": [
            "the agent needs a bounded external tool or service capability unavailable through native tools",
        ],
        "inspect_first": [
            ".pi/extensions/mcp",
        ],
        "boundary": "MCP may not change the experiment model endpoint, expose evaluator state, or bypass sandbox and tool policy.",
    },
    "SHARED_WORKFLOW": {
        "choose_when": [
            "a repeatable multi-step plan, command workflow, or delegated role would coordinate existing capabilities better",
        ],
        "inspect_first": [".pi/prompts"],
        "boundary": "Workflow coordinates existing capabilities; it does not create a new provider, hidden-test channel, or uncontrolled recursive process.",
    },
}

PI_SOURCE_DEVELOPER_GUIDE = {
    "schema_version": 1,
    "required_before_editing": [
        "Read the guidance for every plausible source or shared module and inspect its inspect_first files in the candidate worktree.",
        "Optimize for the largest expected downstream score gain supported by the trajectories; patch size and rebuild cost are secondary engineering costs, not selection objectives.",
        "For Pi, actively seek durable generalizable behavioral habits, decision habits, and runtime mechanisms in the appropriate real source module instead of treating source files as bug-fix-only surfaces.",
        "Use SHARED_PROMPT, SHARED_RULES, or SHARED_SKILLS when the causal defect is genuinely missing task guidance, policy, knowledge, or a reusable textual procedure; source preference must not override contrary failure evidence.",
        "Choose the earliest causal break supported by failure evidence; do not choose prompt/rules merely to avoid a rebuild.",
        "A candidate may implement multiple independent causal objectives when each is separately grounded and the combined set maximizes expected downstream gain. Do not invent a shared root cause for unrelated findings; keep objective-to-evidence and objective-to-check mappings explicit.",
        "When one objective requires coordinated edits across multiple physical modules in the same layer, edit all necessary files; the controller will attribute their physical owners.",
    ],
    "source_vs_shared_examples": [
        "Missing task strategy -> SHARED_PROMPT/RULES/SKILLS; correct strategy not loaded -> PI_SRC_PROMPT_LOADER or PI_SRC_SKILL_LOADER.",
        "Bad tool policy -> shared resource; incorrect tool execution -> PI_SRC_TOOL_RUNTIME; lossy tool result -> PI_SRC_OBSERVATION.",
        "Bad context assembly -> PI_SRC_CONTEXT; bad request serialization or stream parsing -> PI_SRC_PROVIDER_RUNTIME.",
        "New lifecycle script -> SHARED_HOOKS; broken extension/event machinery -> PI_SRC_EXTENSION_RUNTIME.",
        "Source capability additions may include deadline-aware turn control, adaptive stopping, completion-state detection, observation prioritization, context deduplication, tool recovery, and phase-aware execution; a pre-existing source bug is not required.",
    ],
    "upstream_reference_docs": [
        "AGENTS.md",
        "packages/agent/README.md",
        "packages/coding-agent/README.md",
        "packages/coding-agent/docs/sdk.md",
        "packages/coding-agent/docs/extensions.md",
        "packages/coding-agent/docs/compaction.md",
    ],
}


SHARED_RESOURCE_MODULES = (
    _spec(
        "SHARED_PROMPT",
        "Prompt and Project Instructions",
        SHARED_RESOURCE_LAYER,
        (".pi/APPEND_SYSTEM.md",),
        ("resource-preflight", "prompt-load-smoke"),
        rebuild=False,
    ),
    _spec(
        "SHARED_RULES",
        "Rules and Policies",
        SHARED_RESOURCE_LAYER,
        ("AGENTS.md",),
        ("resource-preflight", "rule-load-smoke"),
        rebuild=False,
    ),
    _spec(
        "SHARED_SKILLS",
        "Skills",
        SHARED_RESOURCE_LAYER,
        (".pi/skills/**",),
        ("resource-preflight", "skill-load-smoke"),
        rebuild=False,
    ),
    _spec(
        "SHARED_HOOKS",
        "Lifecycle Hooks",
        SHARED_RESOURCE_LAYER,
        (
            ".pi/extensions/hooks/**",
        ),
        ("hook-schema", "hook-smoke"),
        rebuild=False,
    ),
    _spec(
        "SHARED_MCP",
        "MCP and External Adapters",
        SHARED_RESOURCE_LAYER,
        (
            ".pi/extensions/mcp/**",
        ),
        ("mcp-schema", "mcp-handshake-smoke"),
        rebuild=False,
    ),
    _spec(
        "SHARED_WORKFLOW",
        "Subagents and Command Workflows",
        SHARED_RESOURCE_LAYER,
        (".pi/prompts/**",),
        ("resource-preflight", "workflow-load-smoke"),
        rebuild=False,
    ),
)


PI_EVOLVABLE_MODULES = PI_SOURCE_MODULES + SHARED_RESOURCE_MODULES

PI_FIXED_OR_GENERATED_PATTERNS = (
    "package.json",
    "package-lock.json",
    "npm-shrinkwrap.json",
    "**/package.json",
    "**/package-lock.json",
    "**/npm-shrinkwrap.json",
    "**/dist/**",
    "**/node_modules/**",
    ".git/**",
    "settings/build/**",
)

# Upstream package tests/fixtures may accompany an owned source edit. They
# are validation artifacts, not runtime modules; evaluator/controller tests
# remain outside these package test trees.
PI_VALIDATION_ARTIFACT_PATTERNS = (
    "packages/*/test/**",
    "packages/*/tests/**",
    "test/**",
    "tests/**",
)

PI_FROZEN_SOURCE_PATTERNS = (
    # sdk.ts is the composition root (model/loader/tool assembly); module
    # protocol v2 freezes it to avoid attribution overlap across modules.
    "packages/coding-agent/src/core/sdk.ts",
    # Model/provider selection is an experiment control variable, not an
    # evolvable agent capability in the default Pi source benchmark.
    "packages/coding-agent/src/core/model-config.ts",
    "packages/coding-agent/src/core/model-registry.ts",
    "packages/coding-agent/src/core/model-resolver.ts",
    "packages/coding-agent/src/core/models-store.ts",
    "packages/coding-agent/src/core/provider-attribution.ts",
    "packages/coding-agent/src/core/http-dispatcher.ts",
    "packages/coding-agent/src/core/remote-catalog-provider.ts",
    # CLI/RPC entry and UI behavior are outside downstream task capability.
    # Keep initial-message.ts evolvable under PI_SRC_PROMPT_LOADER.
    "packages/coding-agent/src/cli.ts",
    "packages/coding-agent/src/cli/args.ts",
    "packages/coding-agent/src/cli/config-selector.ts",
    "packages/coding-agent/src/cli/file-processor.ts",
    "packages/coding-agent/src/cli/list-models.ts",
    "packages/coding-agent/src/cli/project-trust.ts",
    "packages/coding-agent/src/cli/session-picker.ts",
    "packages/coding-agent/src/cli/startup-ui.ts",
    "packages/coding-agent/src/main.ts",
    "packages/coding-agent/src/rpc-entry.ts",
    "packages/coding-agent/src/modes/print-mode.ts",
    "packages/coding-agent/src/modes/rpc/**",
    "packages/coding-agent/src/modes/interactive/**",
    "packages/coding-agent/src/core/output-guard.ts",
    # packages/ai provider implementations below are evolvable, but the
    # catalog, credentials, registration, generated data and API entry wrappers
    # remain fixed experiment/runtime infrastructure.
    "packages/ai/src/index.ts",
    "packages/ai/src/models.ts",
    "packages/ai/src/models.generated.ts",
    "packages/ai/src/models-store.ts",
    "packages/ai/src/providers/**",
    "packages/ai/src/api/*.lazy.ts",
    "packages/ai/src/api/lazy.ts",
)

PI_SOURCE_AUDIT_PREFIXES = (
    "packages/agent/src/",
    "packages/ai/src/",
    "packages/coding-agent/src/",
)


class SourceModuleRegistry:
    def __init__(
        self,
        modules: Iterable[ModuleSpec],
        *,
        fixed_patterns: Sequence[str] = (),
        frozen_patterns: Sequence[str] = (),
    ) -> None:
        self.modules = tuple(modules)
        self.by_id = {item.module_id: item for item in self.modules}
        if len(self.by_id) != len(self.modules):
            raise ValueError("duplicate source module id")
        self.fixed_patterns = tuple(fixed_patterns)
        self.frozen_patterns = tuple(frozen_patterns)

    @classmethod
    def pi_default(cls) -> "SourceModuleRegistry":
        return cls(
            PI_EVOLVABLE_MODULES,
            fixed_patterns=PI_FIXED_OR_GENERATED_PATTERNS,
            frozen_patterns=PI_FROZEN_SOURCE_PATTERNS,
        )

    @classmethod
    def pi_source_only(cls) -> "SourceModuleRegistry":
        """Expose exactly the twelve physical Pi source owners."""

        return cls(
            PI_SOURCE_MODULES,
            fixed_patterns=PI_FIXED_OR_GENERATED_PATTERNS,
            frozen_patterns=PI_FROZEN_SOURCE_PATTERNS,
        )

    @classmethod
    def pi_for_edit_surface(
        cls, surface: "str | Iterable[str]"
    ) -> "SourceModuleRegistry":
        """Resolve the formal source-search condition without semantic wrappers.

        Accepts the legacy literals ``"source-12"``/``"full-18"`` for
        backward compatibility, or an arbitrary iterable of module ids
        (e.g. resolved from :mod:`rsibench.edit_surface`) to expose exactly
        that subset of :data:`PI_EVOLVABLE_MODULES`.
        """

        if surface == "source-12":
            return cls.pi_source_only()
        if surface == "full-18":
            return cls.pi_default()
        if isinstance(surface, str):
            raise ValueError(
                "Pi source edit surface must be 'source-12' or 'full-18', "
                f"got {surface!r}"
            )
        module_ids = set(surface)
        unknown = module_ids - {item.module_id for item in PI_EVOLVABLE_MODULES}
        if unknown:
            raise ValueError(
                "Pi source edit surface references unknown module ids: "
                + ", ".join(sorted(unknown))
            )
        modules = tuple(
            item for item in PI_EVOLVABLE_MODULES if item.module_id in module_ids
        )
        return cls(
            modules,
            fixed_patterns=PI_FIXED_OR_GENERATED_PATTERNS,
            frozen_patterns=PI_FROZEN_SOURCE_PATTERNS,
        )

    @staticmethod
    def _matches(path: str, pattern: str) -> bool:
        return fnmatch.fnmatchcase(path, pattern)

    def owners_for_path(self, path: str | Path) -> tuple[ModuleSpec, ...]:
        rel = _safe_relative_path(path)
        return tuple(
            module
            for module in self.modules
            if any(self._matches(rel, pattern) for pattern in module.paths)
        )

    def owner_for_path(self, path: str | Path) -> ModuleSpec | None:
        owners = self.owners_for_path(path)
        if len(owners) > 1:
            ids = ", ".join(item.module_id for item in owners)
            raise ValueError(f"ambiguous module ownership for {path}: {ids}")
        return owners[0] if owners else None

    @staticmethod
    def _full_catalog_owner_for_path(path: str | Path) -> ModuleSpec | None:
        """Owner of ``path`` in the unrestricted 18-module catalog.

        Used only to name the excluded module in edit-surface rejection
        diagnostics; this registry's own :attr:`modules` may be a subset.
        """

        rel = _safe_relative_path(path)
        owners = tuple(
            module
            for module in PI_EVOLVABLE_MODULES
            if any(
                SourceModuleRegistry._matches(rel, pattern)
                for pattern in module.paths
            )
        )
        return owners[0] if len(owners) == 1 else None

    def is_fixed_or_generated(self, path: str | Path) -> bool:
        rel = _safe_relative_path(path)
        return any(self._matches(rel, pattern) for pattern in self.fixed_patterns)

    def is_validation_artifact(self, path: str | Path) -> bool:
        rel = _safe_relative_path(path)
        return any(self._matches(rel, pattern) for pattern in PI_VALIDATION_ARTIFACT_PATTERNS)

    def is_frozen(self, path: str | Path) -> bool:
        rel = _safe_relative_path(path)
        return any(self._matches(rel, pattern) for pattern in self.frozen_patterns)

    def catalog(self) -> dict[str, Any]:
        """Return the exact machine-readable Meta-agent edit contract."""

        modules = []
        for module in self.modules:
            value = module.to_json()
            guidance = PI_SOURCE_MODULE_GUIDANCE.get(module.module_id)
            if guidance is not None:
                value["developer_guidance"] = guidance
            modules.append(value)
        return {
            "schema_version": 1,
            "module_protocol_version": MODULE_PROTOCOL_VERSION,
            "developer_guide": PI_SOURCE_DEVELOPER_GUIDE,
            "modules": modules,
            "fixed_or_generated_patterns": list(self.fixed_patterns),
            "validation_artifact_patterns": list(PI_VALIDATION_ARTIFACT_PATTERNS),
            "frozen_source_patterns": list(self.frozen_patterns),
        }

    def validate_manifest(
        self,
        manifest: ChangeManifest,
        actual_files: Iterable[str],
    ) -> ManifestValidation:
        files = tuple(sorted({_safe_relative_path(item) for item in actual_files}))
        declared = tuple(sorted(set(manifest.files)))
        diagnostics: list[str] = []
        if len(set(manifest.files)) != len(manifest.files):
            diagnostics.append("manifest contains duplicate files")
        if not files:
            diagnostics.append("candidate diff is empty")
        if declared != files:
            undeclared = sorted(set(files) - set(declared))
            absent = sorted(set(declared) - set(files))
            if undeclared:
                diagnostics.append("manifest omits changed files: " + ", ".join(undeclared))
            if absent:
                diagnostics.append("manifest declares unchanged files: " + ", ".join(absent))
        if len(set(manifest.modules)) != len(manifest.modules):
            diagnostics.append("manifest contains duplicate primary/compound modules")
        unknown = [item for item in manifest.modules if item not in self.by_id]
        if unknown:
            diagnostics.append("manifest references unknown modules: " + ", ".join(unknown))

        actual_modules: set[str] = set()
        actual_layers: set[str] = set()
        for rel in files:
            if self.is_validation_artifact(rel):
                continue
            if self.is_fixed_or_generated(rel):
                diagnostics.append(f"fixed or generated path is not evolvable: {rel}")
                continue
            if self.is_frozen(rel):
                diagnostics.append(f"frozen source path is not evolvable: {rel}")
                continue
            try:
                owner = self.owner_for_path(rel)
            except ValueError as exc:
                diagnostics.append(str(exc))
                continue
            if owner is None:
                excluded = self._full_catalog_owner_for_path(rel)
                if excluded is not None and excluded.module_id not in self.by_id:
                    surface_desc = ", ".join(sorted(self.by_id)) or "no modules"
                    diagnostics.append(
                        f"edit surface restricted to {surface_desc}; "
                        f"diff touches {excluded.module_id}"
                    )
                else:
                    diagnostics.append(f"unowned evolvable path: {rel}")
                continue
            actual_modules.add(owner.module_id)
            actual_layers.add(owner.layer)

        if files and not actual_modules:
            diagnostics.append(
                "candidate diff has no owned evolvable source or shared-resource files"
            )

        if len(actual_layers) > 1:
            diagnostics.append(
                "MVP forbids mixed core-source and shared-resource changes in one change set"
            )
        if actual_layers and manifest.layer not in actual_layers:
            diagnostics.append(
                f"manifest layer {manifest.layer!r} does not match actual layer "
                f"{sorted(actual_layers)!r}"
            )
        declared_modules = set(manifest.modules)
        if declared_modules != actual_modules:
            missing = sorted(actual_modules - declared_modules)
            extra = sorted(declared_modules - actual_modules)
            if missing:
                diagnostics.append("manifest omits physical owners: " + ", ".join(missing))
            if extra:
                diagnostics.append("manifest declares untouched modules: " + ", ".join(extra))
        if manifest.primary_module not in actual_modules and actual_modules:
            diagnostics.append("primary module is not a physical owner of the diff")
        if any(self.by_id[item].requires_core_rebuild for item in actual_modules):
            if not manifest.requires_rebuild:
                diagnostics.append("core source changes require a clean rebuild")

        return ManifestValidation(
            ok=not diagnostics,
            diagnostics=tuple(diagnostics),
            actual_files=files,
            actual_modules=tuple(sorted(actual_modules)),
        )

    def resolve_physical_manifest(
        self,
        manifest: ChangeManifest,
        actual_files: Iterable[str],
    ) -> ChangeManifest:
        """Make Git diff + registry, not model labels, authoritative.

        Semantic hypothesis fields remain Meta-agent-authored. Physical files,
        layer, rebuild requirement, and module ownership are controller facts.
        Invalid frozen/unowned/mixed-layer diffs are still rejected later by
        :meth:`validate_manifest`.
        """

        files = tuple(sorted({_safe_relative_path(item) for item in actual_files}))
        counts: dict[str, int] = {}
        layers: set[str] = set()
        requires_rebuild = False
        for rel in files:
            if self.is_fixed_or_generated(rel) or self.is_frozen(rel):
                continue
            try:
                owner = self.owner_for_path(rel)
            except ValueError:
                continue
            if owner is None:
                continue
            counts[owner.module_id] = counts.get(owner.module_id, 0) + 1
            layers.add(owner.layer)
            requires_rebuild = requires_rebuild or owner.requires_core_rebuild
        ordered = tuple(sorted(counts, key=lambda item: (-counts[item], item)))
        return replace(
            manifest,
            files=files,
            primary_module=ordered[0] if ordered else manifest.primary_module,
            compound_modules=ordered[1:] if ordered else manifest.compound_modules,
            layer=next(iter(layers)) if len(layers) == 1 else manifest.layer,
            requires_rebuild=(requires_rebuild if ordered else manifest.requires_rebuild),
        )

    def audit_pi_source_tree(self, source_root: Path | str) -> SourceTreeAudit:
        root = Path(source_root).resolve()
        owned: dict[str, list[str]] = {item.module_id: [] for item in self.modules}
        frozen: list[str] = []
        ambiguous: dict[str, tuple[str, ...]] = {}
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if not rel.startswith(PI_SOURCE_AUDIT_PREFIXES):
                continue
            owners = self.owners_for_path(rel)
            if len(owners) > 1:
                ambiguous[rel] = tuple(item.module_id for item in owners)
            elif owners:
                owned[owners[0].module_id].append(rel)
            else:
                frozen.append(rel)
        missing = tuple(
            module.module_id
            for module in self.modules
            if module.layer == CORE_SOURCE_LAYER and not owned[module.module_id]
        )
        return SourceTreeAudit(
            source_root=str(root),
            owned_files={key: tuple(value) for key, value in owned.items()},
            frozen_source_files=tuple(frozen),
            ambiguous_files=ambiguous,
            missing_module_surfaces=missing,
        )


def write_pi_source_audit(source_root: Path | str, destination: Path | str) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = SourceModuleRegistry.pi_default().audit_pi_source_tree(source_root)
    path.write_text(
        json.dumps(report.to_json(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path
