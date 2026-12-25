"""Strict, self-discovered RSIBench configuration catalog."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_SUPPORTED_ENVIRONMENT_TYPES = frozenset({"docker", "e2b"})
_SUPPORTED_PROTOCOLS = frozenset({
    "anthropic",
    "openai",
    "openai-chat",
    "openai-responses",
})


def _config_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".yaml", ".yml", ".json"}
    )


def _load(path: Path, allowed: set[str]) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        value = json.loads(text) if text.strip() else {}
    else:
        import yaml
        value = yaml.safe_load(text) or {}
    if not isinstance(value, dict):
        raise ValueError(f"config must be a mapping: {path}")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"unknown keys in {path}: {sorted(unknown)}")
    return value


@dataclass(frozen=True)
class EndpointConfig:
    base_url: str
    agent_base_url: str
    api_key: str
    model_id: str
    protocol: str
    env_prefix: str

    @property
    def placeholder(self) -> bool:
        return any(
            not value
            or "YOUR_" in value
            or "replace_me" in value.lower()
            or "example" in value.lower()
            for value in (self.base_url, self.api_key, self.model_id)
        )


@dataclass(frozen=True)
class ModelConfig:
    name: str
    endpoint: EndpointConfig
    max_output_tokens: int
    agents: dict[str, str | tuple[str, ...]]
    prices: dict[str, Any]
    eval_workers_cap: int | None = None
    harness_concurrency: dict[str, int] = field(default_factory=dict)
    provider_model_map: Path | None = None

    def _mapped_provider_route(self) -> tuple[str | None, str | None]:
        provider = os.getenv("RSIBENCH_PROVIDER", "").strip()
        if not provider:
            return None, None
        configured = os.getenv("RSIBENCH_PROVIDER_MODEL_MAP", "").strip()
        path = Path(configured) if configured else self.provider_model_map
        if path is None or not path.is_file():
            if os.getenv("RSIBENCH_PROVIDER_MODEL_MAP_REQUIRED") == "1":
                raise ValueError(
                    f"provider model map is required for {provider}/{self.name}"
                )
            return None, None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError(f"invalid provider model map: {path}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"provider model map must be an object: {path}")
        providers = value.get("providers", value)
        routes = providers.get(provider) if isinstance(providers, dict) else None
        mapped = routes.get(self.name) if isinstance(routes, dict) else None
        if isinstance(mapped, str) and mapped.strip():
            return mapped.strip(), None
        if isinstance(mapped, dict):
            unknown = set(mapped) - {"model_id", "protocol"}
            model_id = mapped.get("model_id")
            protocol = mapped.get("protocol")
            if unknown or not isinstance(model_id, str) or not model_id.strip():
                raise ValueError(
                    "provider model map object must contain a non-empty model_id "
                    f"and only model_id/protocol: {provider}/{self.name}"
                )
            if protocol is not None and (
                not isinstance(protocol, str) or not protocol.strip()
            ):
                raise ValueError(
                    f"provider protocol must be a non-empty string: "
                    f"{provider}/{self.name}"
                )
            normalized_protocol = protocol.strip().lower() if protocol else None
            if normalized_protocol is not None and normalized_protocol not in _SUPPORTED_PROTOCOLS:
                raise ValueError(
                    f"unsupported protocol {normalized_protocol!r} for {provider}/{self.name}"
                )
            return model_id.strip(), normalized_protocol
        if mapped is not None:
            raise ValueError(
                f"provider model map entry must be a non-empty string or route object: "
                f"{provider}/{self.name}"
            )
        if os.getenv("RSIBENCH_PROVIDER_MODEL_MAP_REQUIRED") == "1":
            raise ValueError(
                f"provider model map has no route for {provider}/{self.name}"
            )
        return None, None

    def _mapped_model_id(self) -> str | None:
        return self._mapped_provider_route()[0]

    def resolve_endpoint(self) -> EndpointConfig:
        prefix = self.endpoint.env_prefix
        base_override = os.getenv(f"{prefix}_BASE_URL")
        base_url = base_override or self.endpoint.base_url
        mapped_model_id, mapped_protocol = self._mapped_provider_route()
        protocol = (
            os.getenv(f"{prefix}_PROTOCOL")
            or mapped_protocol
            or self.endpoint.protocol
        ).strip().lower()
        if protocol not in _SUPPORTED_PROTOCOLS:
            raise ValueError(
                f"model {self.name} has unsupported protocol {protocol!r}"
            )
        agent_override = os.getenv(f"{prefix}_AGENT_BASE_URL")
        configured_agent_base = self.endpoint.agent_base_url
        return EndpointConfig(
            base_url=base_url,
            agent_base_url=(
                agent_override
                or base_override
                or configured_agent_base
                or base_url
            ),
            api_key=(
                os.getenv(f"{prefix}_API_KEY")
                or os.getenv("RSIBENCH_API_KEY")
                or os.getenv("API_KEY")
                or self.endpoint.api_key
            ),
            model_id=(
                os.getenv(f"{prefix}_MODEL_ID")
                or mapped_model_id
                or self.endpoint.model_id
            ),
            protocol=protocol,
            env_prefix=prefix,
        )


@dataclass(frozen=True)
class AgentConfig:
    name: str
    version: str
    harness: str
    request_timeout_ms: int | None = None
    max_retries: int | None = None
    load: str | None = None


@dataclass(frozen=True)
class BackendConfig:
    name: str
    environment_type: str
    cpu_max_active: int
    eval_workers: int | None = None
    eval_workers_cap: int = 32
    infra_retries: int = 0
    reuse_builtin_bridge: bool = False
    sandbox_timeout: int = 3600
    lease_renew_interval: int = 900
    max_memory_mb: int | None = None
    max_cpus: int | None = None
    max_storage_mb: int | None = None
    default: bool = False


@dataclass(frozen=True)
class BenchConfig:
    name: str
    provider: str
    tasks: str
    split: str
    values: dict[str, Any]


@dataclass(frozen=True)
class ConfigCatalog:
    root: Path
    benches: dict[str, BenchConfig]
    models: dict[str, ModelConfig]
    agents: dict[str, AgentConfig]
    backends: dict[str, BackendConfig]

    @property
    def default_backend(self) -> str:
        defaults = [name for name, backend in self.backends.items() if backend.default]
        if len(defaults) != 1:
            raise ValueError(
                "configs/backend must declare exactly one default backend, got "
                f"{defaults or 'none'}"
            )
        return defaults[0]

    @classmethod
    def load(cls, root: Path | str) -> "ConfigCatalog":
        root = Path(root)
        backends: dict[str, BackendConfig] = {}
        for path in _config_files(root / "backend"):
            raw = _load(
                path,
                {
                    "name", "environment-type", "cpu-max-active",
                    "eval-workers", "eval-workers-cap",
                    "infra-retries", "reuse-builtin-bridge", "sandbox-timeout",
                    "lease-renew-interval", "max-memory-mb", "max-cpus",
                    "max-storage-mb", "default",
                },
            )
            name = str(raw.get("name") or path.stem)
            environment_type = str(raw.get("environment-type") or name).strip().lower()
            if environment_type not in _SUPPORTED_ENVIRONMENT_TYPES:
                raise ValueError(
                    f"backend {name} has unsupported environment-type "
                    f"{environment_type!r}"
                )
            cpu_max_active = int(raw.get("cpu-max-active", 1))
            if cpu_max_active < 1:
                raise ValueError(
                    f"backend {name} cpu-max-active must be positive"
                )
            eval_workers = (
                int(raw["eval-workers"]) if "eval-workers" in raw else None
            )
            eval_workers_cap = int(raw.get("eval-workers-cap", 32))
            if (eval_workers is not None and eval_workers < 1) or eval_workers_cap < 1:
                raise ValueError(
                    f"backend {name} eval worker values must be positive"
                )
            if eval_workers is not None and eval_workers > eval_workers_cap:
                raise ValueError(
                    f"backend {name} eval-workers exceeds eval-workers-cap"
                )
            infra_retries = int(raw.get("infra-retries", 0))
            if infra_retries < 0:
                raise ValueError(
                    f"backend {name} infra-retries must be nonnegative"
                )
            reuse_builtin_bridge = bool(raw.get("reuse-builtin-bridge", False))
            if reuse_builtin_bridge and environment_type != "docker":
                raise ValueError(
                    f"backend {name} reuse-builtin-bridge requires Docker"
                )
            sandbox_timeout = int(raw.get("sandbox-timeout", 3600))
            lease_renew_interval = int(raw.get("lease-renew-interval", 900))
            if sandbox_timeout <= 0:
                raise ValueError(
                    f"backend {name} sandbox-timeout must be positive"
                )
            if not 0 < lease_renew_interval < sandbox_timeout:
                raise ValueError(
                    f"backend {name} lease-renew-interval must be positive "
                    "and shorter than sandbox-timeout"
                )
            resource_caps: dict[str, int | None] = {}
            for yaml_key, field_name in (
                ("max-memory-mb", "max_memory_mb"),
                ("max-cpus", "max_cpus"),
                ("max-storage-mb", "max_storage_mb"),
            ):
                raw_cap = raw.get(yaml_key)
                cap = int(raw_cap) if raw_cap is not None else None
                if cap is not None and cap <= 0:
                    raise ValueError(
                        f"backend {name} {yaml_key} must be positive"
                    )
                resource_caps[field_name] = cap
            backends[name] = BackendConfig(
                name=name,
                environment_type=environment_type,
                cpu_max_active=cpu_max_active,
                eval_workers=eval_workers,
                eval_workers_cap=eval_workers_cap,
                infra_retries=infra_retries,
                reuse_builtin_bridge=reuse_builtin_bridge,
                sandbox_timeout=sandbox_timeout,
                lease_renew_interval=lease_renew_interval,
                **resource_caps,
                default=bool(raw.get("default", False)),
            )
        if not backends:
            backends["docker"] = BackendConfig(
                name="docker", environment_type="docker", cpu_max_active=1,
                infra_retries=0, sandbox_timeout=3600,
                lease_renew_interval=900, default=True,
            )
        defaults = [name for name, backend in backends.items() if backend.default]
        if len(defaults) != 1:
            raise ValueError(
                "configs/backend must declare exactly one default backend, got "
                f"{defaults or 'none'}"
            )

        benches: dict[str, BenchConfig] = {}
        bench_allowed = {
            "name", "provider", "tasks", "split", "integration-status", "evolution",
            "sampling", "test",
            "train-size", "test-size",
            "eval-workers", "condition", "acceptance",
            "task-agent", "meta-agent", "environment",
            "verifier", "sforge", "train-min-clean-tasks",
            "train-min-clean-fraction", "lam", "rho",
        }
        for path in _config_files(root / "bench"):
            raw = _load(path, bench_allowed)
            integration_status = str(raw.get("integration-status", "ready"))
            if integration_status not in {"ready", "not-integrated"}:
                raise ValueError(
                    f"integration-status must be ready or not-integrated: {path}"
                )
            task_agent = raw.get("task-agent") or {}
            meta_agent = raw.get("meta-agent") or {}
            if not isinstance(task_agent, dict) or not isinstance(meta_agent, dict):
                raise ValueError(f"task-agent/meta-agent must be mappings: {path}")
            nested_schemas = {
                "evolution": {
                    "num_steps", "train_batch_size", "proposals_per_step",
                    "train_rollouts_per_task",
                },
                "sampling": {
                    "shuffle_seed", "without_replacement_until_exhausted",
                },
                "test": {"rollouts_per_task"},
            }
            for section, allowed_keys in nested_schemas.items():
                nested = raw.get(section) or {}
                if not isinstance(nested, dict):
                    raise ValueError(f"{section} must be a mapping: {path}")
                unknown_nested = set(nested) - allowed_keys
                if unknown_nested:
                    raise ValueError(
                        f"unknown {section} keys in {path}: "
                        f"{sorted(unknown_nested)}"
                    )
            unknown_task_agent = set(task_agent) - {"backend", "timeout"}
            unknown_meta_agent = set(meta_agent) - {"timeout"}
            if unknown_task_agent:
                raise ValueError(
                    f"unknown task-agent keys in {path}: {sorted(unknown_task_agent)}"
                )
            if unknown_meta_agent:
                raise ValueError(
                    f"unknown meta-agent keys in {path}: {sorted(unknown_meta_agent)}"
                )
            environment = raw.get("environment") or {}
            if not isinstance(environment, dict):
                raise ValueError(f"environment must be a mapping: {path}")
            unknown_environment = set(environment) - {
                "memory-mb", "cpus", "storage-mb"
            }
            if unknown_environment:
                raise ValueError(
                    f"backend selection does not belong in {path}: "
                    f"{sorted(unknown_environment)}"
                )
            verifier = raw.get("verifier") or {}
            if not isinstance(verifier, dict):
                raise ValueError(f"verifier must be a mapping: {path}")
            unknown_verifier = set(verifier) - {"timeout", "max-timeout"}
            if unknown_verifier:
                raise ValueError(
                    f"unknown verifier keys in {path}: {sorted(unknown_verifier)}"
                )
            name = str(raw.get("name") or path.stem)
            benches[name] = BenchConfig(
                name=name, provider=str(raw.get("provider", "harbor-local")),
                tasks=str(raw.get("tasks", "")), split=str(raw.get("split", "")),
                values=raw,
            )

        agents: dict[str, AgentConfig] = {}
        for path in _config_files(root / "agent"):
            raw = _load(
                path,
                {
                    "name", "version", "harness", "load",
                    "request-timeout-ms", "max-retries",
                },
            )
            name = str(raw.get("name") or path.stem)
            request_timeout_ms = raw.get("request-timeout-ms")
            max_retries = raw.get("max-retries")
            if request_timeout_ms is not None and int(request_timeout_ms) <= 0:
                raise ValueError(
                    f"agent {name} request-timeout-ms must be positive"
                )
            if max_retries is not None and int(max_retries) < 0:
                raise ValueError(f"agent {name} max-retries must be nonnegative")
            agents[name] = AgentConfig(
                name=name, version=str(raw.get("version", "")),
                harness=str(raw.get("harness", "")),
                request_timeout_ms=(
                    int(request_timeout_ms) if request_timeout_ms is not None else None
                ),
                max_retries=int(max_retries) if max_retries is not None else None,
                load=(str(raw["load"]) if raw.get("load") else None),
            )

        models: dict[str, ModelConfig] = {}
        model_allowed = {
            "name", "model-id", "protocol", "base-url", "agent-base-url", "api-key",
            "env-prefix", "max-output-tokens", "eval-workers-cap", "agents", "prices",
            "harness-concurrency",
        }
        for path in _config_files(root / "model"):
            raw = _load(path, model_allowed)
            name = str(raw.get("name") or path.stem)
            protocol = str(raw.get("protocol", "openai")).strip().lower()
            if protocol not in _SUPPORTED_PROTOCOLS:
                raise ValueError(
                    f"model {name} has unsupported protocol {protocol!r}"
                )
            max_output_tokens = raw.get("max-output-tokens")
            if (
                isinstance(max_output_tokens, bool)
                or not isinstance(max_output_tokens, int)
                or max_output_tokens <= 0
            ):
                raise ValueError(
                    f"model {name} max-output-tokens must be a positive integer"
                )
            eval_workers_cap = raw.get("eval-workers-cap")
            if eval_workers_cap is not None and (
                isinstance(eval_workers_cap, bool)
                or not isinstance(eval_workers_cap, int)
                or eval_workers_cap <= 0
            ):
                raise ValueError(
                    f"model {name} eval-workers-cap must be a positive integer"
                )
            harness_concurrency = dict(raw.get("harness-concurrency") or {})
            for harness_name, capacity in harness_concurrency.items():
                if harness_name not in agents:
                    raise ValueError(
                        f"model {name} harness-concurrency references unknown agent "
                        f"{harness_name}"
                    )
                if (
                    isinstance(capacity, bool)
                    or not isinstance(capacity, int)
                    or capacity <= 0
                ):
                    raise ValueError(
                        f"model {name} harness-concurrency for {harness_name} "
                        "must be a positive integer"
                    )
            mappings: dict[str, str | tuple[str, ...]] = {}
            for agent, spec in (raw.get("agents") or {}).items():
                if agent not in agents:
                    raise ValueError(f"model {name} references unknown agent {agent}")
                benches_value = (spec or {}).get("benches", "all")
                if benches_value == "all":
                    mappings[str(agent)] = "all"
                else:
                    names = tuple(str(item) for item in benches_value)
                    missing = set(names) - set(benches)
                    if missing:
                        raise ValueError(f"model {name} references unknown benches {sorted(missing)}")
                    mappings[str(agent)] = names
            prefix = str(raw.get("env-prefix") or f"RSIBENCH_{name.upper().replace('-', '_').replace('.', '_')}")
            models[name] = ModelConfig(
                name=name,
                endpoint=EndpointConfig(
                    base_url=str(raw.get("base-url", "")),
                    agent_base_url=str(raw.get("agent-base-url", "")),
                    api_key=str(raw.get("api-key", "")),
                    model_id=str(raw.get("model-id", name)),
                    protocol=protocol,
                    env_prefix=prefix,
                ),
                max_output_tokens=max_output_tokens,
                agents=mappings,
                prices=dict(raw.get("prices") or {}),
                eval_workers_cap=eval_workers_cap,
                harness_concurrency=harness_concurrency,
                provider_model_map=root / "provider-model-map.json",
            )
        return cls(
            root=root,
            benches=benches,
            models=models,
            agents=agents,
            backends=backends,
        )
