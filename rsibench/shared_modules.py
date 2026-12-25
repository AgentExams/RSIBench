"""Cross-agent shared harness modules and native runtime materialization.

The six module identifiers are experiment-level semantics.  Their physical
files deliberately differ between Claude Code, Codex, and Pi so each task
agent consumes its own native project resources.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from .harness_layout import HarnessLayout, normalize_agent_name


SHARED_PROMPT = "SHARED_PROMPT"
SHARED_RULES = "SHARED_RULES"
SHARED_SKILLS = "SHARED_SKILLS"
SHARED_HOOKS = "SHARED_HOOKS"
SHARED_MCP = "SHARED_MCP"
SHARED_WORKFLOW = "SHARED_WORKFLOW"

SHARED_MODULE_IDS = (
    SHARED_PROMPT,
    SHARED_RULES,
    SHARED_SKILLS,
    SHARED_HOOKS,
    SHARED_MCP,
    SHARED_WORKFLOW,
)

SHARED_DEVELOPER_GUIDE: dict[str, Any] = {
    "required_before_editing": [
        "Inventory TRAIN failures before editing and prefer a same-task passing/failing contrast when available.",
        "Choose the narrowest native module whose runtime behavior can change the cited failure; do not edit a convenient file that the task agent does not load.",
        "Keep every mechanism task-general: never encode task ids, answers, hidden-test details, evaluator state, model routing, credentials, budgets, or acceptance controls.",
        "Run the module-specific schema/load/activation smoke and the frozen candidate checker before submission.",
    ],
    "source_boundary": (
        "Shared-6 owns project resources only. A correct resource that is not "
        "loaded belongs to the relevant Pi source loader/runtime module; Claude "
        "Code and Codex expose no source module in this benchmark."
    ),
}

SHARED_MODULE_GUIDANCE: dict[str, dict[str, Any]] = {
    SHARED_PROMPT: {
        "choose_when": [
            "a concise strategy or completion discipline is missing across multiple TRAIN tasks",
            "the task instruction is correct but the agent lacks an always-relevant execution loop",
        ],
        "implementation": [
            "Append project-level guidance without rewriting or shadowing the original task instruction.",
            "Use observable actions and stopping criteria; avoid long generic exhortations or task-specific solutions.",
            "Preserve braces and other task text literally when wrapping an instruction.",
        ],
        "example": {
            "name": "Open-RSI evidence-driven five-step scaffold",
            "steps": [
                "PLAN: restate the goal and concrete acceptance criteria, edge cases, and error paths.",
                "IMPLEMENT: make the smallest change that satisfies the next unmet criterion.",
                "VERIFY: run the result and inspect real outputs, edge cases, and failure paths.",
                "LEARN & FIX: use verification evidence to revise the implementation and repeat.",
                "ADVERSARIAL REVIEW: ask what a strict grader would reject and close those gaps before finishing.",
            ],
            "usage": (
                "This is an optional seed example, not a mandatory universal prompt. "
                "Adopt or adapt it only when TRAIN contrasts support missing execution discipline."
            ),
        },
        "validation": ["resource schema", "native prompt load", "instruction preservation"],
        "boundary": "Use rules or skills for conditional/narrow procedures; do not place executable lifecycle logic here.",
    },
    SHARED_RULES: {
        "choose_when": [
            "a policy should apply only under a recognizable file, language, tool, or failure condition",
        ],
        "implementation": [
            "Write one scoped, testable policy per rule file and state its trigger before its required behavior.",
            "Keep unconditional project strategy in SHARED_PROMPT and reusable procedures in SHARED_SKILLS.",
        ],
        "validation": ["rule syntax", "native discovery", "triggered and non-triggered smoke"],
        "boundary": "Rules are policy, not provider settings, hidden evaluator access, or lifecycle executors.",
    },
    SHARED_SKILLS: {
        "choose_when": [
            "several failures need the same specialized procedure but unrelated tasks should not pay its context cost",
        ],
        "implementation": [
            "Create a focused skill directory with a complete SKILL.md name/description and only necessary references or scripts.",
            "Put selection cues in the description and detailed conditional procedure in the body; keep scripts deterministic and bounded.",
        ],
        "validation": ["skill schema", "native discovery", "trigger selection", "referenced script smoke"],
        "boundary": "A skill cannot repair broken skill loading or native tool execution.",
    },
    SHARED_HOOKS: {
        "choose_when": [
            "a deterministic action must run at a documented lifecycle event independently of model compliance",
        ],
        "implementation": [
            "Use the agent's native hook declaration and keep scripts inside the owned hook directory.",
            "Make hooks idempotent, bounded, noninteractive, explicit about exit status, and silent on credentials.",
        ],
        "validation": ["hook declaration schema", "executable permission", "event trigger", "failure/timeout behavior"],
        "boundary": "Hooks may not read hidden tests, evaluator state, credentials, or change experiment routing and budgets.",
    },
    SHARED_MCP: {
        "choose_when": [
            "a bounded external capability with a stable tool schema is absent from native tools",
        ],
        "implementation": [
            "Declare a minimal server and stable tool schemas at the agent's native MCP path.",
            "Keep startup deterministic, requests bounded, errors actionable, and sandbox/network assumptions explicit.",
        ],
        "validation": ["configuration parse", "server startup", "MCP handshake", "one representative tool call", "shutdown"],
        "boundary": "MCP may not proxy the evaluator, hidden data, model endpoint, or unrestricted host access.",
    },
    SHARED_WORKFLOW: {
        "choose_when": [
            "existing capabilities need a repeatable sequence, handoff contract, or delegated specialist role",
        ],
        "implementation": [
            "Define the trigger, inputs, ordered stages, deliverable, verification, and handback condition.",
            "Bound recursion and parallelism; a workflow coordinates existing tools instead of silently creating new authority.",
        ],
        "validation": ["native discovery", "invocation", "artifact handoff", "bounded completion"],
        "boundary": "Use SHARED_PROMPT for an always-on short loop and SHARED_SKILLS for a conditional knowledge procedure.",
    },
}

SHARED_CONTRACT_MARKER = "workspace/.rsibench/shared-modules.json"

# All paths are canonical harness-relative paths.  Exact files and directory
# surfaces may coexist in one module; ownership always resolves to one ID.
SHARED_MODULE_PATHS: dict[str, dict[str, tuple[str, ...]]] = {
    "claude-code": {
        SHARED_PROMPT: ("workspace/CLAUDE.md",),
        SHARED_RULES: ("workspace/.claude/rules/**",),
        SHARED_SKILLS: ("workspace/.claude/skills/**",),
        SHARED_HOOKS: (
            "workspace/.claude/settings.json",
            "workspace/.claude/hooks/**",
        ),
        SHARED_MCP: ("workspace/.mcp.json",),
        SHARED_WORKFLOW: ("workspace/.claude/agents/**",),
    },
    "codex": {
        SHARED_PROMPT: ("workspace/AGENTS.md",),
        SHARED_RULES: ("workspace/.codex/rules/**",),
        SHARED_SKILLS: ("workspace/.agents/skills/**",),
        SHARED_HOOKS: (
            "workspace/.codex/hooks.json",
            "workspace/.codex/hooks/**",
        ),
        SHARED_MCP: ("workspace/.codex/config.toml",),
        SHARED_WORKFLOW: ("workspace/.codex/agents/**",),
    },
    "pi": {
        SHARED_PROMPT: ("workspace/.pi/APPEND_SYSTEM.md",),
        SHARED_RULES: ("workspace/AGENTS.md",),
        SHARED_SKILLS: ("workspace/.pi/skills/**",),
        SHARED_HOOKS: ("workspace/.pi/extensions/hooks/**",),
        SHARED_MCP: ("workspace/.pi/extensions/mcp/**",),
        SHARED_WORKFLOW: ("workspace/.pi/prompts/**",),
    },
}

SHARED_FIXED_PATHS: dict[str, tuple[str, ...]] = {
    "claude-code": (
        SHARED_CONTRACT_MARKER,
    ),
    "codex": (
        SHARED_CONTRACT_MARKER,
    ),
    "pi": (
        SHARED_CONTRACT_MARKER,
        "workspace/.pi/settings.json",
    ),
}


def _matches(rel: str, pattern: str) -> bool:
    if pattern.endswith("/**"):
        return rel.startswith(pattern[:-3] + "/")
    return rel == pattern


def shared_module_for_path(agent: str, rel: str) -> str | None:
    """Return the shared module that physically owns ``rel`` for ``agent``."""
    normalized = normalize_agent_name(agent)
    value = PurePosixPath(rel.replace("\\", "/")).as_posix()
    owners = [
        module
        for module, patterns in SHARED_MODULE_PATHS[normalized].items()
        if any(_matches(value, pattern) for pattern in patterns)
    ]
    if len(owners) > 1:
        raise ValueError(f"ambiguous shared module ownership for {rel}: {owners}")
    return owners[0] if owners else None


def shared_module_contract_json(
    agent: str | None = None,
    modules: Iterable[str] | None = None,
) -> dict[str, Any]:
    agents = (
        [normalize_agent_name(agent)]
        if agent is not None
        else list(SHARED_MODULE_PATHS)
    )
    selected = (
        tuple(SHARED_MODULE_IDS)
        if modules is None
        else tuple(item for item in SHARED_MODULE_IDS if item in set(modules))
    )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "module_ids": list(selected),
        "developer_guide": SHARED_DEVELOPER_GUIDE,
        "agents": {
            name: {
                "modules": {
                    module: list(SHARED_MODULE_PATHS[name][module])
                    for module in selected
                },
                "developer_guidance": {
                    module: SHARED_MODULE_GUIDANCE[module] for module in selected
                },
                "fixed_paths": list(SHARED_FIXED_PATHS[name]),
            }
            for name in agents
        },
        "ablation_policy": "materialize_and_run_only_net_changed_modules",
    }
    if modules is not None:
        payload["edit_surface_restricted_to"] = list(selected)
    return payload


def _iter_owned_files(root: Path, agent: str) -> dict[str, list[tuple[str, Path]]]:
    owned: dict[str, list[tuple[str, Path]]] = {module: [] for module in SHARED_MODULE_IDS}
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        rel = path.relative_to(root).as_posix()
        module = shared_module_for_path(agent, rel)
        if module is not None:
            owned[module].append((rel, path))
    return owned


def _content_hash(files: Iterable[tuple[str, Path]]) -> str:
    digest = hashlib.sha256()
    for rel, path in files:
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


@dataclass(frozen=True)
class SharedModuleReport:
    agent: str
    ok: bool
    harness_sha256: str
    module_sha256: dict[str, str]
    module_files: dict[str, tuple[str, ...]]
    fixed_sha256: str
    diagnostics: tuple[str, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "agent": self.agent,
            "ok": self.ok,
            "harness_sha256": self.harness_sha256,
            "module_sha256": dict(self.module_sha256),
            "module_files": {
                key: list(value) for key, value in self.module_files.items()
            },
            "fixed_sha256": self.fixed_sha256,
            "diagnostics": list(self.diagnostics),
        }


def inspect_shared_modules(harness_dir: Path | str) -> SharedModuleReport:
    """Validate and fingerprint the six native shared module surfaces."""
    root = Path(harness_dir)
    layout = HarnessLayout.from_dir(root)
    agent = layout.agent
    diagnostics: list[str] = []
    marker = root / SHARED_CONTRACT_MARKER
    if not marker.is_file():
        diagnostics.append(
            f"missing shared module contract marker: {SHARED_CONTRACT_MARKER}"
        )
    else:
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
            if payload.get("schema_version") != 1:
                diagnostics.append("shared module marker has unsupported schema")
            if payload.get("agent") != agent:
                diagnostics.append("shared module marker agent does not match manifest")
            if payload.get("modules") != list(SHARED_MODULE_IDS):
                diagnostics.append(
                    "shared module marker does not declare exactly six modules"
                )
        except (OSError, ValueError, AttributeError):
            diagnostics.append("shared module marker is invalid JSON")

    owned = _iter_owned_files(root, agent)
    for module, files in owned.items():
        if not files:
            diagnostics.append(f"missing shared module surface: {module}")

    # Parse the native machine-readable entry points before task execution.
    json_paths = []
    if agent == "claude-code":
        json_paths.extend(["workspace/.claude/settings.json", "workspace/.mcp.json"])
    elif agent == "codex":
        json_paths.append("workspace/.codex/hooks.json")
        mcp = root / "workspace/.codex/config.toml"
        if mcp.is_file():
            try:
                value = tomllib.loads(mcp.read_text(encoding="utf-8"))
                unexpected = set(value) - {"mcp_servers"}
                if unexpected:
                    diagnostics.append(
                        "Codex SHARED_MCP config may contain only mcp_servers; "
                        f"found: {', '.join(sorted(unexpected))}"
                    )
            except (OSError, tomllib.TOMLDecodeError) as exc:
                diagnostics.append(f"invalid Codex MCP TOML: {exc}")
    for rel in json_paths:
        path = root / rel
        if path.is_file():
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(value, dict):
                    raise ValueError("top-level value must be an object")
                if rel == "workspace/.claude/settings.json":
                    unexpected = set(value) - {"hooks"}
                    if unexpected:
                        raise ValueError(
                            "SHARED_HOOKS settings may contain only hooks; "
                            f"found: {', '.join(sorted(unexpected))}"
                        )
                    if not isinstance(value.get("hooks"), dict):
                        raise ValueError("hooks must be an object")
            except (OSError, ValueError) as exc:
                diagnostics.append(f"invalid shared JSON {rel}: {exc}")

    module_hashes = {module: _content_hash(files) for module, files in owned.items()}
    fixed_files = [
        (rel, root / rel) for rel in SHARED_FIXED_PATHS[agent] if (root / rel).is_file()
    ]
    for rel in SHARED_FIXED_PATHS[agent]:
        if not (root / rel).is_file():
            diagnostics.append(f"missing fixed shared loader resource: {rel}")
    fixed_hash = _content_hash(fixed_files)
    combined = hashlib.sha256()
    for module in SHARED_MODULE_IDS:
        combined.update(module.encode("utf-8"))
        combined.update(b"\0")
        combined.update(module_hashes[module].encode("utf-8"))
        combined.update(b"\0")
    combined.update(b"fixed\0")
    combined.update(fixed_hash.encode("utf-8"))
    return SharedModuleReport(
        agent=agent,
        ok=not diagnostics,
        harness_sha256=combined.hexdigest(),
        module_sha256=module_hashes,
        module_files={
            module: tuple(rel for rel, _path in files)
            for module, files in owned.items()
        },
        fixed_sha256=fixed_hash,
        diagnostics=tuple(diagnostics),
    )


def changed_shared_modules(
    baseline_harness: Path | str, full_harness: Path | str
) -> tuple[str, ...]:
    baseline = inspect_shared_modules(baseline_harness)
    full = inspect_shared_modules(full_harness)
    if not baseline.ok or not full.ok:
        raise ValueError("shared module comparison requires two valid harnesses")
    if baseline.agent != full.agent:
        raise ValueError("cannot compare shared modules across different agents")
    if baseline.fixed_sha256 != full.fixed_sha256:
        raise ValueError("baseline and Full use different fixed shared loaders")
    return tuple(
        module
        for module in SHARED_MODULE_IDS
        if baseline.module_sha256[module] != full.module_sha256[module]
    )
