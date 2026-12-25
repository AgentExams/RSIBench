"""Integrations that plug RSIBench into external harness runtimes.

Harbor owns formal task trials (Docker local/remote and E2B); EdgeBench uses
SForge with a Docker or E2B backend. Optional third-party packages (``harbor``,
``e2b``, ``sforge``, ``requests``) are imported lazily so importing
``rsibench.integrations`` never fails when extras are absent.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "E2BBackend": (".sforge_e2b_backend", "E2BBackend"),
    "E2BLeaseRenewalError": (".harbor_backend", "E2BLeaseRenewalError"),
    "HarborAdapter": (".harbor_task_agent", "HarborAdapter"),
    "HarborControllerTimeoutError": (".harbor_backend", "HarborControllerTimeoutError"),
    "HarborModules": (".harbor_backend", "HarborModules"),
    "HarborUnavailable": (".harbor_backend", "HarborUnavailable"),
    "MetaAgentResult": (".harbor_meta_agent", "MetaAgentResult"),
    "MetaReviewResult": (".harbor_meta_agent", "MetaReviewResult"),
    "PiSourceHarborResult": (".harbor_meta_agent", "PiSourceHarborResult"),
    "SForgeE2BOperationError": (".sforge_e2b_backend", "SForgeE2BOperationError"),
    "codex_http_provider_flags": (".codex_transport", "codex_http_provider_flags"),
    "codex_uses_local_account": (".codex_transport", "codex_uses_local_account"),
    "configure_e2b_runtime": (".harbor_backend", "configure_e2b_runtime"),
    "configure_harbor_remote_docker": (
        ".harbor_remote_docker",
        "configure_harbor_remote_docker",
    ),
    "ensure_local_judge": (".sforge_judge", "ensure_local_judge"),
    "normalize_result": (".harbor_backend", "normalize_result"),
    "prepare_codex_http_transport": (".codex_transport", "prepare_codex_http_transport"),
    "remote_docker_enabled": (".harbor_remote_docker", "remote_docker_enabled"),
    "remote_safe_mounts": (".harbor_remote_docker", "remote_safe_mounts"),
    "require_harbor": (".harbor_backend", "require_harbor"),
    "resolve_codex_auth_json": (".codex_transport", "resolve_codex_auth_json"),
    "run_harbor_meta_agent": (".harbor_meta_agent", "run_harbor_meta_agent"),
    "run_harbor_meta_review": (".harbor_meta_agent", "run_harbor_meta_review"),
    "run_harbor_pi_source_meta_agent": (
        ".harbor_meta_agent",
        "run_harbor_pi_source_meta_agent",
    ),
    "run_harbor_task_agent": (".harbor_task_agent", "run_harbor_task_agent"),
    "run_sforge_task_agent": (".sforge_task_agent", "run_sforge_task_agent"),
    "run_trial_sync": (".harbor_backend", "run_trial_sync"),
    "select_harbor_adapter": (".harbor_task_agent", "select_harbor_adapter"),
    "uses_e2b": (".harbor_backend", "uses_e2b"),
    "uses_unmounted_sandbox": (".harbor_backend", "uses_unmounted_sandbox"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
