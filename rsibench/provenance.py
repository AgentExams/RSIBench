"""Deterministic, redacted provenance for formal RSI runs."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


_CONFIG_EXCLUDED = {
    "base_url",
    "meta_base_url",
    "pi_package_root",
    "meta_workbench_dir",
    "harbor_trials_dir",
    "sforge_trials_dir",
    "claude_offline_dir",
    "harbor_harness_improving_task",
    "sforge_judge_url",
    "api_key",
}

_SECRET_KEYS = {
    "api_key",
    "apikey",
    "auth_token",
    "authorization",
    "bearer",
    "bearer_token",
    "credential",
    "credentials",
    "key",
    "passwd",
    "password",
    "secret",
    "secrets",
    "token",
}

_NON_SECRET_KEYS = {
    "budget_tokens",
    "cache_key",
    "harbor_reward_key",
    "input_tokens",
    "llm_max_tokens",
    "max_output_tokens",
    "max_tokens",
    "output_tokens",
    "pool_key",
    "primary_key",
    "proposal_max_tokens",
    "reward_key",
    "sort_key",
    "task_token_budget",
    "token_budget",
    "token_cap",
    "token_count",
    "token_limit",
    "token_usage",
    "tokens_per_task",
    "tokens_spent",
    "total_tokens",
}

_SECRET_PART_WORDS = {
    "authorization",
    "bearer",
    "credential",
    "credentials",
    "passwd",
    "password",
    "secret",
    "secrets",
}

_SECRET_PART_SUFFIXES = (
    "apikey",
    "authorization",
    "bearer",
    "credential",
    "credentials",
    "passwd",
    "password",
    "secret",
    "secrets",
)

_URL_CREDENTIALS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^\s/@?#]+)@")
_BEARER_VALUE_RE = re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._\-+/=]+")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")

_SOURCE_IGNORED_DIRECTORIES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "artifacts",
    "node_modules",
    "output",
    "outputs",
    "runs",
    "temp",
    "tmp",
    "venv",
}

_SOURCE_IGNORED_SUFFIXES = {
    ".key",
    ".log",
    ".pem",
    ".pyc",
    ".pyo",
    ".swo",
    ".swp",
    ".temp",
    ".tmp",
}

_SOURCE_SECRET_FILENAMES = {
    "credentials",
    "credentials.json",
    "id_ed25519",
    "id_rsa",
    "secret.json",
    "secrets.json",
}


def _hash_tree(root: Path | str) -> str:
    resolved_root = Path(root).resolve(strict=True)
    if not resolved_root.is_dir():
        raise ValueError(f"tree root must be a directory: {resolved_root}")
    digest = hashlib.sha256()
    paths = sorted(
        resolved_root.rglob("*"),
        key=lambda p: p.relative_to(resolved_root).as_posix(),
    )
    for path in paths:
        if path.is_symlink():
            target = path.resolve(strict=True)
            try:
                target.relative_to(resolved_root)
            except ValueError as exc:
                raise ValueError(f"symlink escapes hashed tree: {path}") from exc
            if target.is_dir():
                raise ValueError(
                    f"directory symlink is ambiguous in hashed tree: {path}"
                )
        if not path.is_file():
            continue
        relative = path.relative_to(resolved_root).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _is_secret_key(key: str) -> bool:
    snake = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", key.strip())
    parts = [part for part in re.split(r"[^a-z0-9]+", snake.lower()) if part]
    if not parts:
        return False
    joined = "_".join(parts)
    if joined in _NON_SECRET_KEYS:
        return False
    if joined in _SECRET_KEYS:
        return True
    part_set = set(parts)
    if part_set & _SECRET_PART_WORDS:
        return True
    if "key" in part_set or "apikey" in part_set or "token" in part_set or "authtoken" in part_set:
        return True
    return any(part.endswith(_SECRET_PART_SUFFIXES) for part in parts)


def _redact_string(value: str) -> str:
    redacted = _URL_CREDENTIALS_RE.sub(r"\1[REDACTED]@", value)
    redacted = _BEARER_VALUE_RE.sub(r"\1 [REDACTED]", redacted)
    return redacted


def _redact_mapping(value: Mapping[str, Any], *, config: bool = False) -> dict[str, Any]:
    redacted: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError("provenance mapping keys must be non-empty strings")
        if key.startswith("_") or _is_secret_key(key):
            continue
        if config and key in _CONFIG_EXCLUDED:
            continue
        redacted[key] = _redact_value(item)
    return redacted


def _redact_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _redact_mapping(value)
    if isinstance(value, (list, tuple)):
        return [_redact_value(item) for item in value]
    if isinstance(value, str):
        return _redact_string(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise ValueError(
        f"provenance values must be JSON-compatible, got {type(value).__name__}"
    )


def _canonical_mapping(value: Mapping[str, Any], *, config: bool = False) -> bytes:
    return json.dumps(
        _redact_mapping(value, config=config),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _canonical_effective_config(value: Mapping[str, Any]) -> bytes:
    return _canonical_mapping(value, config=True)


def _canonical_task_ids(value: Iterable[str], *, split_name: str) -> bytes:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{split_name} task IDs must be an iterable of strings")
    task_ids = list(value)
    for task_id in task_ids:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"{split_name} task IDs must be non-empty strings")
        if task_id != task_id.strip():
            raise ValueError(f"{split_name} task IDs must not contain outer whitespace")
    if len(task_ids) != len(set(task_ids)):
        raise ValueError(f"{split_name} task IDs must be unique")
    return json.dumps(
        sorted(task_ids),
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _ignore_source_path(relative: Path) -> bool:
    if any(part in _SOURCE_IGNORED_DIRECTORIES for part in relative.parts[:-1]):
        return True
    name = relative.name
    lowered = name.lower()
    return (
        name in _SOURCE_IGNORED_DIRECTORIES
        or lowered == ".env"
        or lowered.startswith(".env.")
        or lowered in _SOURCE_SECRET_FILENAMES
        or name.endswith("~")
        or Path(lowered).suffix in _SOURCE_IGNORED_SUFFIXES
    )


def _source_manifest(root: Path | str) -> bytes:
    resolved_root = Path(root).resolve(strict=True)
    if not resolved_root.is_dir():
        raise ValueError(f"source root must be a directory: {resolved_root}")
    entries: list[bytes] = []
    for current, directories, filenames in os.walk(
        resolved_root, topdown=True, followlinks=False
    ):
        current_path = Path(current)
        kept_directories: list[str] = []
        for directory in sorted(directories):
            path = current_path / directory
            relative_path = path.relative_to(resolved_root)
            if _ignore_source_path(relative_path):
                continue
            if path.is_symlink():
                raise ValueError(
                    f"directory symlink is ambiguous in hashed source tree: {path}"
                )
            kept_directories.append(directory)
        directories[:] = kept_directories

        for filename in sorted(filenames):
            path = current_path / filename
            relative_path = path.relative_to(resolved_root)
            if _ignore_source_path(relative_path):
                continue
            if path.is_symlink():
                target = path.resolve(strict=True)
                try:
                    target.relative_to(resolved_root)
                except ValueError as exc:
                    raise ValueError(
                        f"symlink escapes hashed source tree: {path}"
                    ) from exc
            if not path.is_file():
                continue
            relative = relative_path.as_posix().encode("utf-8")
            entries.append(relative + b"\0" + path.read_bytes() + b"\0")
    return b"".join(entries)


def _hash_source_roots(source_roots: Sequence[Path | str]) -> str:
    if isinstance(source_roots, (str, bytes)) or not source_roots:
        raise ValueError("source_roots must contain at least one directory")
    manifests = sorted(_source_manifest(root) for root in source_roots)
    digest = hashlib.sha256()
    for manifest in manifests:
        digest.update(len(manifest).to_bytes(8, "big"))
        digest.update(manifest)
    return digest.hexdigest()


def _runtime_versions(value: Mapping[str, Any]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for key, item in sorted(value.items()):
        if not isinstance(key, str) or not key.strip():
            raise ValueError("runtime version keys must be non-empty strings")
        if key.startswith("_") or _is_secret_key(key):
            continue
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"runtime version for {key!r} must be a non-empty string")
        if any(char in item for char in ("\n", "\r", "\0")):
            raise ValueError(f"runtime version for {key!r} contains control characters")
        versions[key] = _redact_string(item)
    return versions


def task_definitions_sha256(root: Path | str) -> str:
    """Path-independent digest of benchmark task definitions on disk."""
    resolved = Path(root).resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"task definitions root must be a directory: {resolved}")
    files = sorted(
        (path for path in resolved.rglob("*") if path.is_file()),
        key=lambda p: p.relative_to(resolved).as_posix(),
    )
    if not files:
        raise ValueError(f"task definitions root is empty: {resolved}")
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(resolved).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def build_run_provenance(
    *,
    workbench: Path | str | None = None,
    initial_harness: Path | str,
    split_file: Path | str,
    effective_config: Mapping[str, Any],
    runtimes: Mapping[str, Any] | None = None,
    train_task_ids: Iterable[str] | None = None,
    test_task_ids: Iterable[str] | None = None,
    evaluation_protocol: Mapping[str, Any] | None = None,
    evaluator_runtime: Mapping[str, Any] | None = None,
    source_roots: Sequence[Path | str] | None = None,
    task_defs_dir: Path | str | None = None,
    toolchain_lock_file: Path | str | None = None,
) -> dict[str, Any]:
    """Build a path-independent provenance record without persisting secrets."""
    split_path = Path(split_file)
    harness_digest = _hash_tree(initial_harness)
    runtimes_map = dict(runtimes or {})
    provenance: dict[str, Any] = {
        "initial_harness_sha256": harness_digest,
        "harness_tree_sha256": harness_digest,
        "split_sha256": _hash_bytes(split_path.read_bytes()),
        "effective_config_sha256": _hash_bytes(
            _canonical_effective_config(effective_config)
        ),
        "runtime_versions": _runtime_versions(runtimes_map),
    }
    if workbench is not None:
        provenance["meta_workbench_sha256"] = _hash_tree(workbench)
    if task_defs_dir is not None:
        provenance["task_defs_sha256"] = task_definitions_sha256(task_defs_dir)

    if toolchain_lock_file is not None:
        provenance["toolchain_lock_sha256"] = _hash_bytes(
            Path(toolchain_lock_file).read_bytes()
        )
    elif isinstance(runtimes_map.get("toolchain_lock_sha256"), str):
        provenance["toolchain_lock_sha256"] = runtimes_map["toolchain_lock_sha256"]
    else:
        default_lock = Path(__file__).resolve().parent / "runtime" / "toolchain.lock.json"
        if default_lock.is_file():
            provenance["toolchain_lock_sha256"] = _hash_bytes(default_lock.read_bytes())

    if source_roots is not None:
        provenance["code_sha256"] = _hash_source_roots(source_roots)

    formal_inputs = (
        train_task_ids,
        test_task_ids,
        evaluation_protocol,
        evaluator_runtime,
    )
    if all(value is None for value in formal_inputs):
        return provenance
    if any(value is None for value in formal_inputs):
        raise ValueError("formal provenance inputs must be provided together")

    provenance.update(
        {
            "train_task_ids_sha256": _hash_bytes(
                _canonical_task_ids(train_task_ids, split_name="train")
            ),
            "test_task_ids_sha256": _hash_bytes(
                _canonical_task_ids(test_task_ids, split_name="test")
            ),
            "evaluation_protocol_sha256": _hash_bytes(
                _canonical_mapping(evaluation_protocol)
            ),
            "evaluator_runtime_sha256": _hash_bytes(
                _canonical_mapping(evaluator_runtime)
            ),
        }
    )
    return provenance
