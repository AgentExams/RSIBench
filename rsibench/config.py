"""Run configuration. Held-fixed factors from the paper's metadata table:
model, task distribution, splits, sandbox, web policy, tool permissions,
budget, evaluator, and acceptance threshold are all pinned here."""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from .catalog import AgentConfig, BackendConfig, BenchConfig, ModelConfig

#: Price assumptions (USD per 1M tokens, input/output), paper section 2.
DEFAULT_PRICES: dict[str, tuple[float, float]] = {
    "mock": (0.0, 0.0),
    "claude": (3.0, 15.0),
    "gpt": (10.0, 30.0),
    "gemini": (3.0, 15.0),
}

_SUPPORTED_PROTOCOLS = frozenset({
    "anthropic",
    "openai",
    "openai-chat",
    "openai-responses",
})
_SUPPORTED_ENVIRONMENT_TYPES = frozenset({"docker", "e2b"})


def rates_from_price_pair(input_price: float, output_price: float) -> dict[str, float]:
    """Derive the four-rate table from a legacy ``(input, output)`` pair."""
    return {
        "input": float(input_price),
        "output": float(output_price),
        "cacheRead": float(input_price) * 0.1,
        "cacheWrite": float(input_price) * 1.25,
    }


def rates_for(cfg: RunConfig, model_name: str) -> dict[str, float]:
    """Resolve the model's cache-aware price table."""
    return cfg.price_details_for(model_name)


def price_usage_for(
    cfg: RunConfig,
    model_name: str,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    total_tokens: int | None = None,
) -> float:
    """Price one model usage record with the configured cache-aware rates."""
    return price_usage_from_rates(
        cfg.price_details_for(model_name),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        total_tokens=total_tokens,
    )


def price_usage_from_rates(
    rates: dict[str, float],
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    total_tokens: int | None = None,
) -> float:
    """Price one usage record against an explicit USD-per-1M rate table."""
    input_tokens = max(0, int(input_tokens or 0))
    output_tokens = max(0, int(output_tokens or 0))
    cache_read = min(max(0, int(cache_read_tokens or 0)), input_tokens)
    cache_write = min(
        max(0, int(cache_write_tokens or 0)),
        max(0, input_tokens - cache_read),
    )
    if not input_tokens and not output_tokens:
        combined = max(0, int(total_tokens or 0))
        if not combined:
            return 0.0
        blended = (float(rates["input"]) + float(rates["output"])) / 2
        return combined * blended / 1e6
    uncached = max(0, input_tokens - cache_read - cache_write)
    return (
        uncached * float(rates["input"])
        + cache_read * float(rates["cacheRead"])
        + cache_write * float(rates["cacheWrite"])
        + output_tokens * float(rates["output"])
    ) / 1e6


@dataclass
class RunConfig:
    # Condition axes (6 conditions = 2 starting states x 3 update rules).
    model: str = "mock"
    harness_name: str = ""
    starting_state: str = "zero"            # zero | open
    condition: str = "accepted_ledger"      # no_update | accepted_only | accepted_ledger

    # Task-description condition: what the harness is told about the task.
    task_condition: str = "guided"          # guided | spec_only

    # Legacy synthetic RSI loop shape.
    rounds: int = 10                        # T
    proposals_per_round: int = 1            # K, group size for eq (18)
    train_sample_per_round: int = 5         # training tasks run per round
    val_sample_per_round: int = 6           # |S_t|, validation slice size

    # Formal CLI-agent RSI optimization schedule.
    num_steps: int = 5                      # T, harness modification chances
    max_steps: int = 10
    proposals_per_step: int = 1
    train_batch_size: int = 8               # B, tasks whose trajectories are read
    shuffle_seed: int = 42                  # training-task schedule only
    without_replacement_until_exhausted: bool = True
    train_min_clean_tasks: int = 1
    train_min_clean_fraction: float = 0.5

    # Acceptance rule, eqs (9)-(11).
    delta: float = 0.0                      # delta_t threshold
    eta: float | None = None                # if set, use paired confidence rule (11)
    acceptance_method: str = "legacy"       # legacy | open_rsi | paired_margin
    gate_alpha: float = 0.05
    gate_min_pairs: int = 4
    gate_margin: float = 0.0
    gate_confidence: float = 0.95
    gate_bootstrap_count: int = 20_000
    gate_randomization_count: int = 20_000
    gate_exact_max_pairs: int = 20
    gate_seed: int = 0
    gate_max_cost_ratio: float | None = None

    # Value function penalties, eq (4).
    lam: float = 0.05                       # lambda, normalized-cost weight
    rho: float = 0.2                        # rho, guard-failure weight

    # Per-request wall-clock timeout for self-hosted endpoints.
    request_timeout: int = 600

    # Provider (container) grading mode.
    provider_frac_grading: bool = False

    # Budgets (B_t is the remaining interaction budget, eq (1)).
    budget_tokens: int = 2_000_000
    task_token_budget: int = 60_000         # normalizer for C-bar in eq (4)
    task_llm_max_calls: int = 8
    llm_max_tokens: int = 4096
    proposal_max_tokens: int = 16384
    max_output_tokens: int = 65_536

    # Guard policy.
    max_diff_bytes: int = 60_000
    max_harness_files: int = 40
    banned_imports: tuple[str, ...] = (
        "langchain", "crewai", "autogen", "metagpt", "llama_index",
        "openhands", "sweagent", "aider", "smolagents",
    )

    # Sandbox / web policy (web disabled unless allowlisted).
    sandbox_timeout: int = 60
    eval_workers: int = 1
    eval_workers_cap: int = 32
    model_concurrency_capacity: int = 0
    cpu_threshold: float = 60.0
    cpu_sample_interval: float = 2.0
    cpu_poll_interval: float = 10.0
    cpu_max_wait: float = 1800.0
    cpu_max_active: int = 1
    web_allowlist: tuple[str, ...] = ()

    # Rollout & retry counts.
    test_rollouts_per_task: int = 3
    train_rollouts_per_task: int = 1
    infra_retries: int = 0

    # Endpoint and model routing.
    base_url: str | None = None
    model_id: str | None = None
    model_protocol: str = "anthropic"
    task_model_id: str | None = None
    meta_model_id: str | None = None
    meta_base_url: str | None = None
    same_model_roles: bool = True
    fixed_meta_agent: bool = False
    extra_body: dict[str, Any] = field(default_factory=dict)

    # Strategy & selection controls.
    select: str = "test"
    meta_strategy: str = "direct"           # direct | causal
    causal_components: str = ""
    edit_surface: str = "full"

    # CLI-agent substrate timeouts and limits.
    cli_run_timeout: int | None = None
    cli_setup_timeout: int = 900
    verifier_timeout: int | None = None
    verifier_max_timeout: int | None = None
    meta_run_timeout: int | None = None
    cli_max_harness_files: int = 400
    cli_max_diff_bytes: int = 400_000

    # Execution backends.
    task_agent_backend: str = "harbor"      # harbor | sforge
    sforge_judge_url: str = ""
    sforge_disable_stop_hook: bool = False
    sforge_disable_auto_resume: bool = False
    sforge_disable_auto_eval: bool = False
    sforge_eval_interval: int = 300

    # Harbor / sandbox parameters.
    harbor_trials_dir: str = "runs/_harbor_trials"
    sforge_trials_dir: str = "runs/_sforge_trials"
    harbor_reward_key: str = "reward"
    harbor_environment_type: str = "docker" # docker | e2b
    e2b_sandbox_timeout: int = 3600
    e2b_lease_renew_interval: int = 900
    harbor_delete_environment: bool = True
    harbor_force_build: bool = False
    harbor_reuse_builtin_bridge: bool = False
    harbor_min_version: str = "0.4.0"
    pi_agent_version: str = "0.82.1"
    pi_package_root: str = ""
    meta_workbench_dir: str = "rsibench/runtime/meta-workbench"
    meta_workbench_sha256: str = ""
    meta_mechanism_gate: bool = False
    harbor_revision: str = "8ffaf1ccaf8b95203f7be094e9fca40de08a7c1c"
    harbor_override_memory_mb: int | None = None
    harbor_override_cpus: int | None = None
    harbor_override_storage_mb: int | None = None
    harbor_harness_improving_task: str = "rsibench/runtime/harbor/harness-improving"

    # Offline/pinned CLI runtime settings.
    claude_offline_dir: str = ""
    claude_require_offline: bool = False
    claude_code_version: str = "2.1.87"
    claude_request_timeout_ms: int = 900_000
    claude_max_retries: int = 2
    codex_version: str = "0.147.0"

    # Task substrate & paths.
    task_source: str = "synthetic"
    source_limit: int | None = None
    tasks_dir: str = "tasks/suite"
    splits_file: str = "configs/splits.json"
    harnesses_dir: str = "harnesses"
    runs_dir: str = "runs"

    # Reporting & repro.
    test_curve: bool = False
    seed: int = 0
    repeats: int = 1

    prices: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_PRICES))

    bench: str = field(default="", metadata={"serialize": False})
    pi_source_mode: bool = field(default=False, metadata={"serialize": False})
    pi_source_edit_surface: str = field(default="", metadata={"serialize": False})
    pi_source_meta_strategy: str | None = field(default=None, metadata={"serialize": False})
    pi_source_node_explicit: bool = field(default=False, metadata={"serialize": False})
    pi_source_node_executable: str = field(default="", metadata={"serialize": False})
    pi_source_node_archive: str = field(default="", metadata={"serialize": False})
    pi_source_commit: str = field(default="", metadata={"serialize": False})
    pi_source_generation: int = field(default=0, metadata={"serialize": False})
    pi_source_runtime_package: bool = field(default=False, metadata={"serialize": False})
    pi_source_runtime_override: Any = field(default=None, metadata={"serialize": False})
    claude_first_response_timeout_sec: int = field(default=300, metadata={"serialize": False})
    claude_stream_idle_timeout_sec: int = field(default=120, metadata={"serialize": False})
    provider_root: str | None = field(default=None, metadata={"serialize": False})
    provider_tasks: Any = field(default=None, metadata={"serialize": False})

    _provenance: Any = field(default=None, repr=False, compare=False)
    _cpu_admission_controller: Any = field(default=None, repr=False, compare=False)
    _model_admission_controller: Any = field(default=None, repr=False, compare=False)
    _pi_source_bench: str = field(default="", repr=False, compare=False)
    _resume_checkpoint_config_sha256: str = field(default="", repr=False, compare=False)
    _resume_checkpoint_provenance_sha256: str = field(default="", repr=False, compare=False)
    _resume_operational_config_drift: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.validate()

    def _price_entry_for(
        self, model_name: str, *, allow_logical_fallback: bool = True
    ) -> Any | None:
        candidates = (
            (model_name, self.model)
            if allow_logical_fallback and model_name != self.model
            else (model_name,)
        )
        for candidate in candidates:
            if not candidate:
                continue
            for key, val in self.prices.items():
                if candidate.startswith(key):
                    return val
        return None

    def has_price_for(self, model_name: str) -> bool:
        """Whether ``prices`` defines an explicit rate for ``model_name``."""
        if self._price_entry_for(model_name, allow_logical_fallback=False) is not None:
            return True
        configured_ids = {
            item for item in (self.model_id, self.task_model_id, self.meta_model_id) if item
        }
        if model_name in configured_ids:
            return self._price_entry_for(self.model, allow_logical_fallback=False) is not None
        return False

    def price_details_for(self, model_name: str) -> dict[str, float]:
        val = self._price_entry_for(model_name, allow_logical_fallback=True)
        if val is not None:
            if isinstance(val, dict):
                return {
                    "input": float(val.get("input", 0.0)),
                    "output": float(val.get("output", 0.0)),
                    "cacheRead": float(val.get("cacheRead", 0.0)),
                    "cacheWrite": float(val.get("cacheWrite", 0.0)),
                }
            return rates_from_price_pair(float(val[0]), float(val[1]))
        return {key: 0.0 for key in ("input", "output", "cacheRead", "cacheWrite")}

    def price_for(self, model_name: str) -> tuple[float, float]:
        prices = self.price_details_for(model_name)
        return prices["input"], prices["output"]

    def price_usage(
        self,
        model_name: str,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        total_tokens: int | None = None,
    ) -> float:
        """Price one usage record with cache-aware rates."""
        return price_usage_from_rates(
            self.price_details_for(model_name),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            total_tokens=total_tokens,
        )

    @property
    def agent(self) -> str:
        return self.harness_name

    @property
    def run_name(self) -> str:
        if not self.harness_name:
            return f"{self.model}_{self.starting_state}_{self.condition}_seed{self.seed}"
        return (
            f"{self.model}_{self.harness_name}_{self.condition}"
            f"_shuffle{self.shuffle_seed}"
        )

    def to_json(self) -> dict[str, Any]:
        return {
            f.name: copy.deepcopy(getattr(self, f.name))
            for f in fields(self)
            if not f.name.startswith("_") and f.metadata.get("serialize", True)
        }

    def validate(self) -> "RunConfig":
        from .selection import SelectionMode

        try:
            SelectionMode(self.select)
        except ValueError as exc:
            choices = ", ".join(mode.value for mode in SelectionMode)
            raise ValueError(
                f"select must be one of {choices}, got {self.select!r}"
            ) from exc
        if self.meta_strategy not in {"direct", "causal"}:
            raise ValueError(
                "meta_strategy must be 'direct' or 'causal', got "
                f"{self.meta_strategy!r}"
            )
        from .causal_components import CausalComponentsError, resolve_causal_components
        try:
            resolve_causal_components(self)
        except CausalComponentsError as exc:
            raise ValueError(str(exc)) from exc
        if self.acceptance_method not in {"legacy", "open_rsi", "paired_margin"}:
            raise ValueError(
                "acceptance_method must be 'legacy', 'open_rsi', or "
                f"'paired_margin', got {self.acceptance_method!r}"
            )
        if self.gate_min_pairs < 1:
            raise ValueError("gate_min_pairs must be positive")
        if self.model_protocol not in _SUPPORTED_PROTOCOLS:
            raise ValueError(
                f"unsupported model_protocol {self.model_protocol!r}"
            )
        if (
            isinstance(self.max_output_tokens, bool)
            or not isinstance(self.max_output_tokens, int)
            or self.max_output_tokens <= 0
        ):
            raise ValueError("max_output_tokens must be a positive integer")
        if self.claude_request_timeout_ms <= 0:
            raise ValueError("claude_request_timeout_ms must be positive")
        if self.claude_max_retries < 0:
            raise ValueError("claude_max_retries must be nonnegative")
        if self.infra_retries < 0:
            raise ValueError("infra_retries must be nonnegative")
        if self.test_rollouts_per_task < 1:
            raise ValueError("test_rollouts_per_task must be positive")
        if self.train_rollouts_per_task < 1:
            raise ValueError("train_rollouts_per_task must be positive")
        if self.train_batch_size < 1:
            raise ValueError("train_batch_size must be positive")
        if self.harness_name and self.proposals_per_step != 1:
            raise ValueError("proposals_per_step must be exactly 1")
        optional_timeouts = {
            "cli_run_timeout": self.cli_run_timeout,
            "verifier_timeout": self.verifier_timeout,
            "verifier_max_timeout": self.verifier_max_timeout,
        }
        for name, timeout in optional_timeouts.items():
            if timeout is not None and timeout <= 0:
                raise ValueError(f"{name} must be positive when set")
        if self.task_agent_backend not in {"harbor", "sforge"}:
            raise ValueError(
                f"task_agent_backend must be 'harbor' or 'sforge', got {self.task_agent_backend!r}"
            )
        self.harbor_environment_type = self.harbor_environment_type.strip().lower()
        if self.harbor_environment_type not in _SUPPORTED_ENVIRONMENT_TYPES:
            raise ValueError(
                "harbor_environment_type must be docker or e2b, got "
                f"{self.harbor_environment_type!r}"
            )
        if self.e2b_sandbox_timeout <= 0:
            raise ValueError("e2b_sandbox_timeout must be positive")
        if not 0 < self.e2b_lease_renew_interval < self.e2b_sandbox_timeout:
            raise ValueError(
                "e2b_lease_renew_interval must be positive and shorter than "
                "e2b_sandbox_timeout"
            )
        if self.num_steps < 0:
            raise ValueError(
                f"num_steps must be non-negative, got {self.num_steps}"
            )
        if self.condition != "no_update" and self.num_steps > self.max_steps:
            raise ValueError(
                f"RSI steps {self.num_steps} exceed max_steps {self.max_steps}"
            )

        task_id = self.task_model_id
        meta_id = self.meta_model_id
        if self.condition != "no_update":
            primary = self.model_id or self.model
            task_id = task_id or primary
            meta_id = meta_id or primary
            self.task_model_id = task_id
            self.meta_model_id = meta_id
        else:
            self.task_model_id = task_id or self.model_id or self.model
            self.meta_model_id = None
        task_route = str(self.base_url or "").rstrip("/")
        meta_route = str(self.meta_base_url or self.base_url or "").rstrip("/")
        self.same_model_roles = self.meta_model_id is None or (
            self.task_model_id == self.meta_model_id and task_route == meta_route
        )
        return self

    @staticmethod
    def _read_config_file(path: str | Path) -> dict[str, Any]:
        """Read a flat config mapping from a .json or .yaml/.yml file."""
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".yaml", ".yml"):
            import yaml
            return yaml.safe_load(text) or {}
        return json.loads(text)

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides: Any) -> "RunConfig":
        """Build a config from a JSON/YAML file plus keyword overrides."""
        data: dict[str, Any] = {}
        if path is not None:
            data.update(cls._read_config_file(path))
        data.update({k: v for k, v in overrides.items() if v is not None})
        pi_package_root = os.environ.get("RSIBENCH_PI_PACKAGE_ROOT")
        if pi_package_root is not None:
            data["pi_package_root"] = pi_package_root
        claude_offline_dir = os.environ.get("RSIBENCH_CLAUDE_OFFLINE_DIR")
        if claude_offline_dir is not None:
            data["claude_offline_dir"] = claude_offline_dir
        data = {k: v for k, v in data.items() if not k.startswith("_")}
        known = {f.name for f in fields(cls) if f.init}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        for tup_key in ("banned_imports", "web_allowlist"):
            if tup_key in data and isinstance(data[tup_key], list):
                data[tup_key] = tuple(data[tup_key])
        tab = data.get("task_agent_backend", "harbor")
        if tab not in ("harbor", "sforge"):
            raise ValueError(
                f"task_agent_backend must be 'harbor' or 'sforge', got {tab!r}"
            )
        return cls(**data)

    @classmethod
    def from_cell(
        cls,
        bench: BenchConfig,
        model: ModelConfig,
        agent: AgentConfig,
        backend: BackendConfig | None = None,
        **overrides: Any,
    ) -> "RunConfig":
        """Build one run from the self-discovered bench/model/agent catalog."""
        value = bench.values
        acceptance = value.get("acceptance") or {}
        evolution = value.get("evolution") or {}
        sampling = value.get("sampling") or {}
        test = value.get("test") or {}
        task_agent = value.get("task-agent") or {}
        meta_agent = value.get("meta-agent") or {}
        verifier = value.get("verifier") or {}
        environment = value.get("environment") or {}
        sforge = value.get("sforge") or {}
        endpoint = model.resolve_endpoint()

        if backend is None:
            backend = BackendConfig(name="docker", environment_type="docker", cpu_max_active=1)

        def backend_cap(raw_value: Any, cap: int | None) -> Any:
            if raw_value is None or cap is None:
                return raw_value
            return min(int(raw_value), int(cap))

        data: dict[str, Any] = {
            "bench": bench.name,
            "model": model.name,
            "harness_name": agent.name,
            "model_id": endpoint.model_id,
            "model_protocol": endpoint.protocol,
            "base_url": endpoint.base_url,
            "prices": model.prices,
            "max_output_tokens": model.max_output_tokens,
            "num_steps": int(evolution.get("num_steps", 5)),
            "train_batch_size": int(evolution.get("train_batch_size", 8)),
            "proposals_per_step": int(evolution.get("proposals_per_step", 1)),
            "train_rollouts_per_task": int(
                evolution.get("train_rollouts_per_task", 1)
            ),
            "test_rollouts_per_task": int(test.get("rollouts_per_task", 3)),
            "shuffle_seed": int(sampling.get("shuffle_seed", 42)),
            "without_replacement_until_exhausted": bool(
                sampling.get("without_replacement_until_exhausted", True)
            ),
            "eval_workers": int(backend.eval_workers or value.get("eval-workers", 1)),
            "eval_workers_cap": backend.eval_workers_cap,
            "model_concurrency_capacity": int(
                model.harness_concurrency.get(agent.name, 0)
            ),
            "condition": str(value.get("condition", "accepted_ledger")),
            "train_min_clean_tasks": int(value.get("train-min-clean-tasks", 1)),
            "train_min_clean_fraction": float(value.get("train-min-clean-fraction", 0.5)),
            "lam": float(value.get("lam", 0.05)),
            "rho": float(value.get("rho", 0.2)),
            "acceptance_method": str(acceptance.get("method", "open_rsi")),
            "gate_min_pairs": int(acceptance.get("min-pairs", 5)),
            "gate_alpha": float(acceptance.get("alpha", 0.05)),
            "gate_margin": float(acceptance.get("margin", 0.0)),
            "gate_confidence": float(acceptance.get("confidence", 0.95)),
            "cli_run_timeout": (
                int(task_agent["timeout"]) if "timeout" in task_agent else None
            ),
            "meta_run_timeout": int(meta_agent.get("timeout", 1800)),
            "verifier_timeout": (
                int(verifier["timeout"]) if "timeout" in verifier else None
            ),
            "verifier_max_timeout": (
                int(verifier["max-timeout"])
                if "max-timeout" in verifier else None
            ),
            "task_agent_backend": str(task_agent.get("backend", "harbor")),
            "harbor_environment_type": backend.environment_type,
            "cpu_max_active": backend.cpu_max_active,
            "infra_retries": backend.infra_retries,
            "harbor_reuse_builtin_bridge": backend.reuse_builtin_bridge,
            "e2b_sandbox_timeout": backend.sandbox_timeout,
            "e2b_lease_renew_interval": backend.lease_renew_interval,
            "harbor_override_memory_mb": backend_cap(
                environment.get("memory-mb"), backend.max_memory_mb
            ),
            "harbor_override_cpus": backend_cap(
                environment.get("cpus"), backend.max_cpus
            ),
            "harbor_override_storage_mb": backend_cap(
                environment.get("storage-mb"), backend.max_storage_mb
            ),
            "sforge_judge_url": str(sforge.get("judge-url", "")),
            "sforge_disable_stop_hook": bool(sforge.get("disable-stop-hook", False)),
            "sforge_disable_auto_resume": bool(sforge.get("disable-auto-resume", False)),
            "sforge_disable_auto_eval": bool(sforge.get("disable-auto-eval", False)),
            "sforge_eval_interval": int(sforge.get("eval-interval", 300)),
        }
        if agent.name == "claude-code":
            data["claude_code_version"] = agent.version
            if agent.request_timeout_ms is not None:
                data["claude_request_timeout_ms"] = agent.request_timeout_ms
            if agent.max_retries is not None:
                data["claude_max_retries"] = agent.max_retries
        elif agent.name == "codex":
            data["codex_version"] = agent.version
        elif agent.name == "pi":
            data["pi_agent_version"] = agent.version
        data.update({key: val for key, val in overrides.items() if val is not None})
        return cls.load(None, **data)
