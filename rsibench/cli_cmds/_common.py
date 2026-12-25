"""Shared helpers for formal CLI subcommands (lazy-import friendly)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..catalog import BackendConfig, BenchConfig, ConfigCatalog, EndpointConfig
    from ..config import RunConfig


RULE_WIDTH = 78


def ensure_parser_defaults(
    args: Any, register_fn: Callable[[argparse.ArgumentParser], Any]
) -> Any:
    """Fill missing arguments from the command's own parser defaults."""
    parser = argparse.ArgumentParser(add_help=False)
    register_fn(parser)
    for action in parser._actions:
        if action.dest == argparse.SUPPRESS or action.default == argparse.SUPPRESS:
            continue
        if not hasattr(args, action.dest):
            setattr(args, action.dest, action.default)
    for key, val in parser._defaults.items():
        if not hasattr(args, key):
            setattr(args, key, val)
    return args


def rule(char: str = "=") -> str:
    return char * RULE_WIDTH


def fmt_metric(value: Any, nd: int = 4) -> str:
    if value is None:
        return "  -   "
    return f"{value:+.{nd}f}" if isinstance(value, float) else str(value)


def catalog_root(root: Path) -> Path:
    return root / "configs"


def load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"invalid {label} at {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"{label} must be a JSON object: {path}")
    return value


def load_json_list(path: Path, label: str) -> list[Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"invalid {label} at {path}: {exc}") from exc
    if not isinstance(value, list):
        raise SystemExit(f"{label} must be a JSON list: {path}")
    return value


def runtime_environment_name(backend: BackendConfig | str) -> str:
    environment = backend if isinstance(backend, str) else backend.environment_type
    name = environment.strip().lower()
    if name not in {"docker", "e2b"}:
        raise SystemExit(
            f"unsupported backend environment {name!r}; only 'docker' and 'e2b' are supported"
        )
    return name


def resolve_backend(catalog: ConfigCatalog, requested: str | None) -> BackendConfig:
    name = requested or os.environ.get("RSIBENCH_BACKEND") or catalog.default_backend
    try:
        return catalog.backends[name]
    except KeyError as exc:
        choices = ", ".join(sorted(catalog.backends))
        raise SystemExit(
            f"unknown backend {name!r}; configured backends: {choices}"
        ) from exc


def resolve_suite_backends(
    catalog: ConfigCatalog,
    requested: str | None,
    bench_names: set[str],
) -> tuple[str, dict[str, BackendConfig]]:
    """Resolve one explicit backend (docker|e2b) or 'auto' (e2b across benches)."""
    name = requested or os.environ.get("RSIBENCH_BACKEND") or catalog.default_backend
    if name != "auto":
        backend = resolve_backend(catalog, name)
        return backend.name, {bench: backend for bench in bench_names}

    if "e2b" not in catalog.backends:
        raise SystemExit("--backend auto requires configured backend: e2b")
    return "auto", {bench: catalog.backends["e2b"] for bench in bench_names}


def resolve_run_split_path(
    root: Path,
    bench_cfg: BenchConfig,
    args: argparse.Namespace,
    *,
    readiness_mode: str,
) -> Path:
    override = args.split_file
    if override is None:
        path = root / bench_cfg.split
    else:
        if readiness_mode != "smoke":
            raise SystemExit(
                "--split-file is only allowed with --readiness smoke; formal runs "
                "must use the benchmark's canonical split"
            )
        path = Path(override).expanduser()
        if not path.is_absolute():
            path = root / path
    path = path.resolve()
    if not path.is_file():
        raise SystemExit(f"benchmark split manifest is missing: {path}")
    return path


def split_tasks(tasks: dict[str, Any], split_path: Path) -> tuple[list[str], list[str]]:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if {"train", "test"} <= split.keys() and "val" not in split:
        train = [i for i in split["train"] if i in tasks]
        test = [i for i in split["test"] if i in tasks]
    elif {"held_in", "held_out"} <= split.keys():
        held_in = [i for i in split.get("held_in", []) if i in tasks]
        held_out = [i for i in split.get("held_out", []) if i in tasks]
        train, test = sorted(held_in), list(held_out)
    else:
        raise SystemExit(f"split must contain exactly train/test buckets: {split_path}")
    return train, test


def train_batch_size_for_bench(
    args: argparse.Namespace, bench_cfg: BenchConfig, root: Path
) -> int | None:
    value = args.train_batch_size
    if value != "all":
        return value
    split_path = resolve_run_split_path(
        root,
        bench_cfg,
        args,
        readiness_mode=args.readiness or "formal",
    )
    try:
        split = json.loads(split_path.read_text(encoding="utf-8"))
        train = split["train"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(
            f"--train-batch-size all requires an explicit train split: {exc}"
        ) from exc
    if not isinstance(train, list) or not train:
        raise SystemExit("--train-batch-size all requires a non-empty train split")
    configured_train_size = bench_cfg.values.get("train-size")
    if configured_train_size is not None:
        return min(len(train), int(configured_train_size))
    return len(train)


def apply_reduced_timeout_overrides(cfg: RunConfig, args: argparse.Namespace) -> None:
    overrides = (
        (args.task_timeout, "cli_run_timeout", "--task-timeout"),
        (args.verifier_timeout, "verifier_timeout", "--verifier-timeout"),
        (args.meta_timeout, "meta_run_timeout", "--meta-timeout"),
        (args.memory_mb, "harbor_override_memory_mb", "--memory-mb"),
    )
    for value, attribute, flag in overrides:
        if value is None:
            continue
        if int(value) < 1:
            raise SystemExit(f"{flag} must be a positive integer")
        setattr(cfg, attribute, int(value))


def resolve_edit_surface(args: argparse.Namespace, agent: str) -> tuple[str, str | None]:
    from ..edit_surface import (
        EditSurfaceError,
        resolve as resolve_edit_surface_spec,
        to_legacy_pi_source_edit_surface,
    )

    spec = args.edit_surface or "full"
    try:
        resolved = resolve_edit_surface_spec(spec, agent)
    except EditSurfaceError as exc:
        raise SystemExit(f"invalid edit surface: {exc}") from exc
    legacy_value = to_legacy_pi_source_edit_surface(resolved) if agent == "pi" else None
    return resolved.spec, legacy_value


def pi_source_surface_key(spec: str | None) -> str:
    value = str(spec or "full").strip().lower()
    if value in ("full", "full-18"):
        return "full-18"
    if value in ("source", "source-12"):
        return "source-12"
    return value


def validate_agent_runtime(agent: str, cfg: RunConfig) -> None:
    runtime_environment = runtime_environment_name(cfg.harbor_environment_type)
    uses_e2b = runtime_environment == "e2b"
    if uses_e2b and not os.environ.get("E2B_API_KEY", "").strip():
        raise SystemExit("E2B runs require E2B_API_KEY in the controller environment")
    if (
        agent == "pi"
        and not uses_e2b
        and not cfg.pi_source_mode
    ):
        package_root = cfg.pi_package_root.strip()
        if not package_root:
            raise SystemExit(
                "Pi runs require RSIBENCH_PI_PACKAGE_ROOT (or config pi_package_root) "
                "to point at the pinned official Pi package"
            )
        if not Path(package_root).is_dir():
            raise SystemExit(
                f"configured official Pi package root does not exist: {package_root}"
            )

    if agent != "claude-code" or not cfg.claude_require_offline or uses_e2b:
        return
    offline_dir = Path(str(cfg.claude_offline_dir or "")).expanduser()
    binary = offline_dir / f"claude-{cfg.claude_code_version}-linux-x64"
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise SystemExit(
            "RSI runs require RSIBENCH_CLAUDE_OFFLINE_DIR (or config "
            f"claude_offline_dir) containing executable {binary.name}: {offline_dir}"
        )


def setup_meta_agent_endpoint(
    cfg: RunConfig,
    endpoint: EndpointConfig | None = None,
    meta_endpoint: EndpointConfig | None = None,
) -> None:
    configured_base = endpoint.agent_base_url if endpoint else ""
    configured_key = endpoint.api_key if endpoint else ""
    configured_model = endpoint.model_id if endpoint else ""
    agent_base = (
        os.environ.get("RSIBENCH_AGENT_BASE_URL")
        or configured_base
        or os.environ.get("RSIBENCH_BASE_URL")
        or os.environ.get("BASE_URL", "")
        or cfg.base_url
        or ""
    )
    agent_key = (
        os.environ.get("RSIBENCH_AGENT_API_KEY")
        or configured_key
        or os.environ.get("RSIBENCH_API_KEY")
        or os.environ.get("API_KEY", "")
    )
    agent_model = (
        os.environ.get("RSIBENCH_AGENT_MODEL_ID")
        or configured_model
        or os.environ.get("RSIBENCH_MODEL_ID")
        or os.environ.get("MODEL_NAME")
        or cfg.model_id
        or cfg.model
    )
    if agent_base:
        os.environ["RSIBENCH_AGENT_BASE_URL"] = agent_base
    if agent_key:
        os.environ["RSIBENCH_AGENT_API_KEY"] = agent_key
    os.environ["RSIBENCH_AGENT_MODEL_ID"] = agent_model

    if not cfg.base_url:
        cfg.base_url = agent_base
    if not cfg.model_id:
        cfg.model_id = agent_model
    if endpoint is not None:
        cfg.model_protocol = endpoint.protocol
    cfg.task_model_id = agent_model
    if cfg.condition == "no_update":
        cfg.meta_model_id = None
        cfg.meta_base_url = None
        cfg.same_model_roles = True
        return

    meta_endpoint = meta_endpoint or endpoint
    configured_meta_base = meta_endpoint.agent_base_url if meta_endpoint else ""
    configured_meta_key = meta_endpoint.api_key if meta_endpoint else ""
    configured_meta_model = meta_endpoint.model_id if meta_endpoint else ""
    meta_base = (
        os.environ.get("RSIBENCH_META_AGENT_BASE_URL")
        or configured_meta_base
        or agent_base
    )
    meta_key = (
        os.environ.get("RSIBENCH_META_AGENT_API_KEY")
        or configured_meta_key
        or agent_key
    )
    meta_model = (
        os.environ.get("RSIBENCH_META_AGENT_MODEL_ID")
        or configured_meta_model
        or agent_model
    )
    if meta_base:
        os.environ["RSIBENCH_META_AGENT_BASE_URL"] = meta_base
    if meta_key:
        os.environ["RSIBENCH_META_AGENT_API_KEY"] = meta_key
    os.environ["RSIBENCH_META_AGENT_MODEL_ID"] = meta_model
    cfg.meta_base_url = meta_base
    cfg.meta_model_id = meta_model
    cfg.same_model_roles = (
        agent_model == meta_model
        and str(agent_base).rstrip("/") == str(meta_base).rstrip("/")
    )


def _anthropic_route_requires_bearer(agent_base_url: str) -> bool:
    base = str(agent_base_url or "").strip().lower()
    if not base:
        return False
    extra = os.environ.get("RSIBENCH_PI_AUTH_BEARER_HOSTS", "")
    markers = [part.strip().lower() for part in extra.split(",") if part.strip()]
    return any(marker in base for marker in markers)


def suite_cell_environment(
    endpoint: EndpointConfig, *, meta_endpoint: EndpointConfig | None = None
) -> dict[str, str]:
    env = os.environ.copy()
    node_artifact = str(
        env.get("RSIBENCH_PI_SOURCE_NODE_ARCHIVE")
        or env.get("RSIBENCH_TOOLCHAIN_NODE_ARTIFACT")
        or ""
    ).strip()
    if node_artifact:
        env["RSIBENCH_PI_SOURCE_NODE_ARCHIVE"] = node_artifact
    env.pop("RSIBENCH_EVAL_WORKERS", None)
    env.pop("RSIBENCH_EVAL_WORKERS_CAP", None)
    env.pop("RSIBENCH_CPU_MAX_ACTIVE", None)
    env.update(
        {
            "RSIBENCH_AGENT_API_KEY": endpoint.api_key,
            "RSIBENCH_AGENT_BASE_URL": endpoint.agent_base_url,
            "RSIBENCH_AGENT_MODEL_ID": endpoint.model_id,
            "RSIBENCH_API_KEY": endpoint.api_key,
            "RSIBENCH_BASE_URL": endpoint.base_url,
            "RSIBENCH_MODEL_ID": endpoint.model_id,
            "RSIBENCH_MODEL_PROTOCOL": endpoint.protocol,
        }
    )
    endpoint_protocol = endpoint.protocol.strip().lower()
    endpoint_agent_base = endpoint.agent_base_url.strip()
    if endpoint_protocol == "anthropic":
        env["RSIBENCH_PI_API_PROTOCOL"] = "anthropic-messages"
        if _anthropic_route_requires_bearer(endpoint_agent_base):
            env["RSIBENCH_PI_AUTH_BEARER"] = "1"
    if meta_endpoint is not None:
        env.update(
            {
                "RSIBENCH_META_AGENT_API_KEY": meta_endpoint.api_key,
                "RSIBENCH_META_AGENT_BASE_URL": meta_endpoint.agent_base_url,
                "RSIBENCH_META_AGENT_MODEL_ID": meta_endpoint.model_id,
                "RSIBENCH_META_AGENT_MODEL_PROTOCOL": meta_endpoint.protocol,
            }
        )
        meta_protocol = meta_endpoint.protocol.strip().lower()
        meta_base = meta_endpoint.agent_base_url.strip()
        if meta_protocol == "anthropic":
            env["RSIBENCH_PI_META_API_PROTOCOL"] = "anthropic-messages"
            if _anthropic_route_requires_bearer(meta_base):
                env["RSIBENCH_PI_META_AUTH_BEARER"] = "1"
    return env


def codex_transport_provenance(args: argparse.Namespace, cfg: RunConfig) -> dict[str, Any] | None:
    from ..integrations.codex_transport import codex_uses_local_account

    if args.agent != "codex" or not codex_uses_local_account():
        return None
    return {
        "schema_version": 1,
        "provider": "codex-local",
        "transport": "local_account",
        "auth_mode": os.environ.get("RSIBENCH_CODEX_AUTH_MODE", "chatgpt").strip() or "chatgpt",
        "logical_model_id": cfg.model_id or "",
        "resolved_model_id": (
            os.environ.get("RSIBENCH_CODEX_LOCAL_MODEL_ID", "").strip()
            or cfg.model_id or ""
        ),
        "credential_source": "CODEX_HOME/auth.json",
        "login_logout_forbidden": True,
    }


def check_fixed_meta_agent_symmetry(
    stored_config: dict[str, Any] | None,
    current_cfg: Any,
    *,
    stored_provenance: dict[str, Any] | None = None,
    current_provenance: dict[str, Any] | None = None,
) -> bool:
    from ..round_resume import (
        RoundResumeValidationError,
        verify_fixed_meta_agent_symmetry,
    )

    try:
        return verify_fixed_meta_agent_symmetry(
            stored_config,
            current_cfg,
            stored_provenance=stored_provenance,
            current_provenance=current_provenance,
        )
    except RoundResumeValidationError as exc:
        raise SystemExit(str(exc)) from exc


def alias_run_args(args: argparse.Namespace, **defaults: Any) -> argparse.Namespace:
    values: dict[str, Any] = {
        "_cell": False,
        "bench": None,
        "model": None,
        "meta_model": None,
        "agent": None,
        "backend": None,
        "select": "train",
        "condition": None,
        "num_steps": None,
        "formal_evolution_steps": 5,
        "train_batch_size": None,
        "train_size": None,
        "test_size": None,
        "split_file": None,
        "test_rollouts_per_task": None,
        "train_rollouts_per_task": None,
        "proposals_per_step": None,
        "without_replacement_until_exhausted": None,
        "readiness": "formal",
        "load_harness": None,
        "task_timeout": None,
        "verifier_timeout": None,
        "meta_timeout": None,
        "memory_mb": None,
        "module_ablation": "off",
        "test_state_policy": "endpoints",
        "eval_workers": None,
        "pi_evolution_mode": "workspace",
        "pi_source_root": "runs/_pi_source/pi-v0.82.1",
        "pi_source_node_executable": "",
        "pi_source_node_archive": "",
        "pi_source_max_repair_attempts": 3,
        "pi_source_meta_strategy": None,
        "edit_surface": None,
        "meta_strategy": "direct",
        "causal_components": "",
        "fixed_meta_agent": False,
        "shuffle_seed": 42,
        "max_parallel": "1",
        "max_model_parallel": "all",
        "yes": False,
        "preflight_only": False,
        "stop_after_search": False,
        "allow_infra_patch_resume": False,
        "retry_finalization": False,
        "retry_training_infrastructure": False,
        "retry_target_validation_infrastructure": False,
        "retry_pass1_policy": False,
        "dry_run": False,
        "dry_run_label": None,
        "run_id": None,
        "run_dir": None,
        "repo_root": ".",
    }
    values.update(vars(args))
    for key, value in defaults.items():
        if key not in values or values[key] is None or key == "preflight_only":
            values[key] = value
    return argparse.Namespace(**values)


def task_definitions_sha256(root: Path) -> str:
    if not root.is_dir():
        raise SystemExit(f"benchmark task definition root is missing: {root}")
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise SystemExit(f"benchmark task definition root is empty: {root}")
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()
