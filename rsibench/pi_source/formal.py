"""Construction and qualification of the formal local Pi source controller."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import RunConfig
from ..edit_surface import resolve as resolve_edit_surface
from .evolution import CommandSpec, PiSourceEvolution
from .meta_runner import (
    PerformanceGateDecision,
    PiSourceMetaRunner,
    SourceEvolutionRoundResult,
)
from .modules import SourceModuleRegistry
from .pi_adapter import PiSourceMetaAdapter
from .shared import pi_shared_baseline_overlays


PINNED_PI_COMMIT = "b4f293684bba718d59cc1157679bcf6157b3a7f5"
PINNED_PI_BASELINE_PATCHES = (
    "rsibench/runtime/pi-baseline/0001-provider-stream-idle-timeout.patch",
)
DEFAULT_PI_SOURCE_ROOT = "runs/_pi_source/pi-v0.82.1"


def _toolchain_cache_root() -> Path:
    from ..toolchain import _cache_root

    explicit = (
        os.environ.get("RSIBENCH_TOOLCHAIN_CACHE", "").strip()
        or os.environ.get("RSIBENCH_TOOLCHAIN_CACHE_ROOT", "").strip()
    )
    if explicit:
        return _cache_root(explicit)
    return _cache_root()


def installed_pi_toolchain_paths(
    repo_root: Path | str | None = None,
    *,
    components: tuple[str, ...] = (
        "node",
        "pi_source",
        "pi_npm_cache",
        "pi_model_data",
    ),
) -> dict[str, str]:
    """Return verified installed Pi toolchain paths from the local cache.

    Inspects the toolchain cache read-only without downloading artifacts or
    creating lock files, returning only components whose manifest and expected
    directories/executables are verified against ``toolchain.lock.json``.
    """
    from ..toolchain import (
        DEFAULT_LOCK_PATH,
        ToolchainError,
        _component_paths,
        _verify_installed_manifest,
        load_lock,
        lock_digest,
        resolve_lock_path,
    )

    try:
        lock_path = resolve_lock_path(repo_root)
        if not lock_path.is_file():
            lock_path = DEFAULT_LOCK_PATH
        lock = load_lock(lock_path=lock_path)
    except (OSError, ToolchainError):
        return {}

    cache = _toolchain_cache_root()
    lock_components = lock.get("components")
    if not isinstance(lock_components, dict):
        return {}

    resolved: dict[str, str] = {}
    for name in components:
        spec = lock_components.get(name)
        if not isinstance(spec, dict) or not spec.get("version"):
            continue
        installed = cache / "installs" / name / str(spec["version"])
        if not installed.is_dir():
            continue
        if _verify_installed_manifest(name, spec, installed) is None:
            continue
        try:
            paths = _component_paths(name, spec, installed)
        except (OSError, ToolchainError):
            continue
        if name == "pi_source":
            source_dir = Path(paths.get("pi_source_root", ""))
            if not (source_dir / ".git").is_dir():
                continue
        elif name == "pi_model_data":
            data_dir = (
                Path(paths.get("pi_model_data_root", ""))
                / "packages/ai/src/providers/data"
            )
            if not data_dir.is_dir():
                continue
        elif name == "pi_npm_cache":
            cache_dir = Path(paths.get("pi_npm_cache_root", ""))
            if not cache_dir.is_dir():
                continue
        elif name == "node":
            node_exe = Path(paths.get("node_executable", ""))
            if not node_exe.is_file():
                continue
            artifact_value = str(paths.get("node_artifact", "")).strip()
            if artifact_value and not Path(artifact_value).is_file():
                paths.pop("node_artifact", None)
        resolved.update(paths)

    if resolved:
        try:
            resolved["toolchain_lock_sha256"] = lock_digest(lock_path=lock_path)
        except (OSError, ToolchainError):
            pass
    return resolved


def resolve_pi_source_root(
    source_root: Path | str | None, *, repo_root: Path | str
) -> Path:
    """Resolve the Pi source checkout, falling back to verified toolchain cache for the default path."""
    root = Path(repo_root).resolve()
    raw = str(source_root or "").strip()
    is_default = (not raw) or (raw.replace("\\", "/") == DEFAULT_PI_SOURCE_ROOT)
    candidate = Path(raw or DEFAULT_PI_SOURCE_ROOT).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    if (candidate / ".git").is_dir():
        return candidate.resolve()
    if not is_default:
        return candidate.resolve()
    env_root = str(os.environ.get("RSIBENCH_TOOLCHAIN_PI_SOURCE_ROOT", "")).strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    cached = installed_pi_toolchain_paths(
        root, components=("pi_source",)
    ).get("pi_source_root", "")
    if cached and (Path(cached) / ".git").is_dir():
        return Path(cached).resolve()
    return candidate.resolve()


def resolve_pi_source_node_executable(
    requested_node: str | Path | None, *, repo_root: Path | str
) -> tuple[str, bool]:
    """Resolve the Pi source Node executable and whether it is a stable explicit path.

    An explicit CLI path, ``RSIBENCH_TOOLCHAIN_NODE_EXECUTABLE``, or a verified
    installed toolchain ``node`` executable is treated as explicit/stable so
    physical Docker Pi source runs accept it without rejecting it as an ambient
    nvm symlink.
    """
    raw = str(requested_node or "").strip()
    if raw:
        return raw, True
    env_node = str(os.environ.get("RSIBENCH_TOOLCHAIN_NODE_EXECUTABLE", "")).strip()
    if env_node:
        env_path = Path(env_node).expanduser()
        if env_path.is_file():
            return str(env_path.resolve()), True
        return str(env_path), True
    cached_node = installed_pi_toolchain_paths(
        repo_root, components=("node",)
    ).get("node_executable", "")
    if cached_node:
        cached_path = Path(cached_node)
        if cached_path.is_file():
            return str(cached_path.resolve()), True
    return shutil.which("node") or "node", False


def _resolve_baseline_patch(repo_root: Path | str, relative: str) -> Path:
    explicit = Path(repo_root).resolve() / relative
    if explicit.is_file():
        return explicit
    package_relative = relative.removeprefix("rsibench/")
    packaged = Path(__file__).resolve().parents[1] / package_relative
    if packaged.is_file():
        return packaged
    return explicit


@dataclass(frozen=True)
class FormalPiSourceContext:
    controller: PiSourceEvolution
    meta_runner: PiSourceMetaRunner
    baseline_package_root: Path
    source_root: Path


class MetaAgentSmokeGateError(RuntimeError):
    def __init__(self, message: str, *, tokens: int = 0, cost_usd: float = 0.0):
        super().__init__(message)
        self.tokens = int(tokens)
        self.cost_usd = float(cost_usd)


_SOURCE_SMOKE_FILES = {
    "PI_SRC_AGENT_LOOP": "packages/agent/src/stream-fn.ts",
    "PI_SRC_HARNESS_RUNTIME": "packages/agent/src/harness/agent-harness.ts",
    "PI_SRC_CODING_SESSION": "packages/coding-agent/src/core/agent-session.ts",
    "PI_SRC_OBSERVATION": "packages/agent/src/harness/messages.ts",
    "PI_SRC_CONTEXT": "packages/coding-agent/src/core/model-runtime.ts",
    "PI_SRC_COMPACTION": "packages/coding-agent/src/core/compaction/index.ts",
    "PI_SRC_PROMPT_LOADER": "packages/coding-agent/src/core/system-prompt.ts",
    "PI_SRC_SKILL_LOADER": "packages/coding-agent/src/core/skills.ts",
    "PI_SRC_RESOURCE_LOADER": "packages/coding-agent/src/core/resource-loader.ts",
    "PI_SRC_TOOL_RUNTIME": "packages/coding-agent/src/core/tools/bash.ts",
    "PI_SRC_EXTENSION_RUNTIME": "packages/coding-agent/src/core/event-bus.ts",
    "PI_SRC_PROVIDER_RUNTIME": "packages/ai/src/api/openai-completions.ts",
}

_SHARED_SMOKE_FILES = {
    "SHARED_PROMPT": ".pi/APPEND_SYSTEM.md",
    "SHARED_RULES": "AGENTS.md",
    "SHARED_SKILLS": ".pi/skills/rsibench-smoke/SKILL.md",
    "SHARED_HOOKS": ".pi/extensions/hooks/RSIBENCH_SMOKE.md",
    "SHARED_MCP": ".pi/extensions/mcp/RSIBENCH_SMOKE.md",
    "SHARED_WORKFLOW": ".pi/prompts/RSIBENCH_SMOKE.md",
}


def _meta_agent_smoke_qualification_task(
    context: FormalPiSourceContext,
) -> dict[str, Any]:
    """Choose a harmless qualification edit inside the selected surface."""

    module_ids = tuple(
        item.module_id for item in context.controller.module_registry.modules
    )
    source_module = next(
        (item for item in module_ids if item in _SOURCE_SMOKE_FILES), None
    )
    module_id = source_module or next(
        (item for item in module_ids if item in _SHARED_SMOKE_FILES), None
    )
    if module_id is None:
        raise MetaAgentSmokeGateError(
            "Meta-agent smoke has no editable module in the selected surface"
        )
    if module_id in _SOURCE_SMOKE_FILES:
        file_path = _SOURCE_SMOKE_FILES[module_id]
        required_edit = (
            "Insert exactly one harmless source comment as the first line of "
            f"{file_path}: // RSIBench meta-agent smoke qualification edit. "
            "Do not change runtime behavior."
        )
    else:
        file_path = _SHARED_SMOKE_FILES[module_id]
        required_edit = (
            f"Create or edit {file_path} so it contains exactly one harmless "
            "Markdown comment: <!-- RSIBench meta-agent smoke qualification edit -->. "
            "Do not change any other behavior or resource."
        )
    return {
        "purpose": "prove the complete recursive edit and validation path",
        "file": file_path,
        "primary_module": module_id,
        "required_edit": required_edit,
        "required_decision": "submit",
        "discard_after_validation": True,
    }


def qualify_formal_pi_source_meta_agent(
    context: FormalPiSourceContext,
    *,
    max_repair_attempts: int,
    wall_clock_seconds: int,
) -> SourceEvolutionRoundResult:
    """Require one real edit -> protocol -> local build/smoke before training."""

    controller = context.controller
    accepted_before = controller.accepted_commit()
    generation_before = controller.generation()
    result = context.meta_runner.run_candidate(
        "meta-agent-smoke",
        failure_evidence=(
            "controller qualification: prove edit, protocol, build, and smoke",
        ),
        performance_gate=lambda outcome, package: PerformanceGateDecision(
            bool(outcome.validation and outcome.validation.passed)
            and (package / "dist/cli.js").is_file(),
            str(outcome.validation.report_path) if outcome.validation else "",
            "meta_agent_smoke_build_and_cli_smoke_passed",
        ),
        max_repair_attempts=max_repair_attempts,
        qualification_task=_meta_agent_smoke_qualification_task(context),
        accept_on_gate_pass=False,
        wall_clock_seconds=wall_clock_seconds,
    )
    if controller.accepted_commit() != accepted_before:
        raise RuntimeError("Meta-agent smoke changed the accepted Pi commit")
    if controller.generation() != generation_before:
        raise RuntimeError("Meta-agent smoke changed the accepted Pi generation")
    if result.status != "qualified":
        raise MetaAgentSmokeGateError(
            "Meta-agent smoke gate failed before training: "
            f"status={result.status} reason={result.reason}",
            tokens=context.meta_runner.meta_tokens_spent,
            cost_usd=context.meta_runner.meta_usd_spent,
        )
    return result


def _clean_pinned_source(source: Path) -> None:
    if not (source / ".git").is_dir():
        raise ValueError(
            f"Pi source is not a Git checkout: {source} "
            "(run 'rsibench toolchain install --agent pi' or pass --pi-source-root)"
        )
    head = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    ).stdout.strip()
    if head != PINNED_PI_COMMIT:
        raise ValueError(
            f"Pi source HEAD is {head}, expected pinned {PINNED_PI_COMMIT}"
        )
    dirty = subprocess.run(
        ["git", "-C", str(source), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    ).stdout.strip()
    if dirty:
        raise ValueError("Pi source baseline is dirty")


def _formal_controller(
    *,
    repo_root: Path | str,
    run_dir: Path | str,
    source_root: Path | str,
    cfg: RunConfig,
) -> tuple[Path, SourceModuleRegistry, str, PiSourceEvolution]:
    """Construct the formal controller contract without mutating its store."""

    root = Path(repo_root).resolve()
    run = Path(run_dir).resolve()
    source = resolve_pi_source_root(source_root, repo_root=root)
    _clean_pinned_source(source)
    requested_node = str(cfg.pi_source_node_executable or "").strip()
    node_explicit = bool(cfg.pi_source_node_explicit)
    if not node_explicit and not requested_node:
        resolved_node, resolved_explicit = resolve_pi_source_node_executable(
            "", repo_root=root
        )
        if resolved_explicit:
            requested_node = resolved_node
            node_explicit = True
    if cfg.harbor_environment_type == "docker":
        node = Path(requested_node).resolve() if requested_node else None
        if (
            not node_explicit
            or node is None
            or not node.is_file()
        ):
            raise ValueError(
                "physical Docker Pi source runs require an explicit absolute "
                "--pi-source-node-executable from a stable toolchain root "
                "(or run 'rsibench toolchain install --agent pi'); "
                "ambient nvm symlinks cannot be mounted safely"
            )
    edit_surface_spec = str(cfg.edit_surface or "full")
    resolved_surface = resolve_edit_surface(edit_surface_spec, "pi")
    registry = SourceModuleRegistry.pi_for_edit_surface(resolved_surface.module_ids)
    audit = registry.audit_pi_source_tree(source)
    if not audit.ok:
        raise ValueError(
            "Pi source ownership audit failed: "
            f"ambiguous={sorted(audit.ambiguous_files)} "
            f"missing={list(audit.missing_module_surfaces)}"
        )
    build_node = str(
        requested_node or shutil.which("node") or "node"
    )
    node_bin = Path(build_node).resolve().parent
    npm_executable = node_bin / "npm"
    if not npm_executable.exists() and os.name == "nt":
        npm_executable = node_bin / "npm.cmd"
    if not npm_executable.exists():
        raise FileNotFoundError(
            f"pinned Node distribution does not contain npm: {npm_executable}"
        )
    npm_cache = str(os.environ.get("RSIBENCH_TOOLCHAIN_PI_NPM_CACHE_ROOT", "")).strip()
    if not npm_cache:
        npm_cache = installed_pi_toolchain_paths(
            root, components=("pi_npm_cache",)
        ).get("pi_npm_cache_root", "")
    if not npm_cache or not Path(npm_cache).is_dir():
        raise FileNotFoundError(
            "pinned Pi npm cache is missing; run 'rsibench toolchain install --agent pi' "
            "to prepare the Pi toolchain before source evolution"
        )
    model_data_root = str(
        os.environ.get("RSIBENCH_TOOLCHAIN_PI_MODEL_DATA_ROOT", "")
    ).strip()
    if not model_data_root:
        model_data_root = installed_pi_toolchain_paths(
            root, components=("pi_model_data",)
        ).get("pi_model_data_root", "")
    model_data = (
        Path(model_data_root) / "packages/ai/src/providers/data"
        if model_data_root
        else None
    )
    if model_data is None or not model_data.is_dir():
        raise FileNotFoundError(
            "pinned Pi model data is missing; run 'rsibench toolchain install --agent pi' "
            "to prepare the Pi toolchain before source evolution"
        )
    source_model_data = source / "packages/ai/src/providers/data"
    if not source_model_data.exists():
        source_model_data.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(model_data, source_model_data)
    environment = {
        "PATH": (
            str(node_bin)
            + os.pathsep
            + os.environ.get("PATH", "")
        ),
        "PI_OFFLINE": "1",
        "npm_config_cache": npm_cache,
    }
    controller = PiSourceEvolution(
        run / "pi-source-evolution" / "controller",
        build_commands=(
            CommandSpec(
                "install", ("npm", "ci", "--ignore-scripts", "--offline"), 1200
            ),
            CommandSpec("build-offline", ("npm", "run", "build:offline"), 1800),
        ),
        smoke_commands=(
            CommandSpec(
                "pi-version",
                (build_node, "packages/coding-agent/dist/cli.js", "--version"),
                60,
            ),
        ),
        artifact_paths=("packages/coding-agent/dist/cli.js",),
        environment=environment,
        module_registry=registry,
    )
    return source, registry, build_node, controller


def create_formal_pi_source_context(
    *,
    repo_root: Path | str,
    run_dir: Path | str,
    source_root: Path | str,
    harness_dir: Path | str,
    cfg: RunConfig,
    meta_harness_dir: Path | str | None = None,
) -> FormalPiSourceContext:
    """Initialize A0, locally build it, and create the real Meta adapter."""

    source, registry, build_node, controller = _formal_controller(
        repo_root=repo_root,
        run_dir=run_dir,
        source_root=source_root,
        cfg=cfg,
    )
    controller.initialize(
        source,
        upstream_commit=PINNED_PI_COMMIT,
        baseline_support_paths=("packages/ai/src/providers/data",),
        baseline_overlays=pi_shared_baseline_overlays(harness_dir),
        baseline_patches=tuple(
            _resolve_baseline_patch(repo_root, value)
            for value in PINNED_PI_BASELINE_PATCHES
        ),
    )
    baseline_package = controller.accepted_runtime_package_root()
    adapter = PiSourceMetaAdapter.from_run_config(
        cfg,
        controller=controller,
        registry=registry,
        node_executable=build_node,
        harness_dir=harness_dir,
        meta_harness_dir=meta_harness_dir,
    )
    return FormalPiSourceContext(
        controller=controller,
        meta_runner=PiSourceMetaRunner(controller, adapter),
        baseline_package_root=baseline_package,
        source_root=source,
    )


def resume_formal_pi_source_context(
    *,
    repo_root: Path | str,
    run_dir: Path | str,
    source_root: Path | str,
    harness_dir: Path | str,
    cfg: RunConfig,
    meta_harness_dir: Path | str | None = None,
) -> FormalPiSourceContext:
    """Attach to an existing accepted Pi history without rebuilding A0."""

    source, registry, build_node, controller = _formal_controller(
        repo_root=repo_root,
        run_dir=run_dir,
        source_root=source_root,
        cfg=cfg,
    )
    if not controller.git_dir.is_dir() or not (controller.root / "state.json").is_file():
        raise FileNotFoundError(
            f"formal Pi source controller is not resumable: {controller.root}"
        )
    controller.verify_local_generation(controller.generation())
    accepted_package = controller.accepted_runtime_package_root()
    adapter = PiSourceMetaAdapter.from_run_config(
        cfg,
        controller=controller,
        registry=registry,
        node_executable=build_node,
        harness_dir=harness_dir,
        meta_harness_dir=meta_harness_dir,
    )
    return FormalPiSourceContext(
        controller=controller,
        meta_runner=PiSourceMetaRunner(controller, adapter),
        baseline_package_root=accepted_package,
        source_root=source,
    )
