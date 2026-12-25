"""Compatibility for native Harbor driven through a remote Docker daemon."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from typing import Any


_CONTROLLER_ONLY_TARGETS = frozenset(
    {"/logs/agent", "/logs/verifier", "/logs/artifacts"}
)


def remote_docker_enabled(environ: Mapping[str, str] | None = None) -> bool:
    values = os.environ if environ is None else environ
    return values.get("DOCKER_HOST", "").strip().lower().startswith("tcp://")


def remote_safe_mounts(mounts: Iterable[Any]) -> list[Any]:
    """Keep explicit remote-host mounts, excluding controller trial paths."""
    def target_of(mount: Any) -> str:
        if isinstance(mount, Mapping):
            return str(mount.get("target", ""))
        return str(getattr(mount, "target", ""))

    return [
        mount
        for mount in mounts
        if target_of(mount) not in _CONTROLLER_ONLY_TARGETS
    ]


def configure_harbor_remote_docker() -> None:
    """Make pinned Harbor use container copy for logs over ``tcp://``.

    Harbor's Docker provider already uploads tests and downloads agent/verifier
    output whenever ``capabilities.mounted`` is false. Its default is true and
    bind-mounts controller paths, which remote daemons resolve on the physical
    host. This narrow adapter switches that existing transfer path on and keeps
    only explicit mounts whose source has been synchronized to the remote host.
    """
    if not remote_docker_enabled():
        return

    from harbor.environments.docker.docker import DockerEnvironment

    if getattr(DockerEnvironment, "_rsibench_remote_docker_compat", False):
        return

    capabilities_property = DockerEnvironment.capabilities
    original_capabilities = capabilities_property.fget
    original_write_mounts = DockerEnvironment._write_mounts_compose_file
    if original_capabilities is None:
        raise RuntimeError("Harbor Docker capabilities property has no getter")

    def capabilities(self):
        value = original_capabilities(self)
        if not remote_docker_enabled():
            return value
        return value.model_copy(update={"mounted": False})

    def write_mounts(self):
        if not remote_docker_enabled():
            return original_write_mounts(self)
        original_mounts = self._mounts
        self._mounts = remote_safe_mounts(original_mounts)
        try:
            return original_write_mounts(self)
        finally:
            self._mounts = original_mounts

    DockerEnvironment.capabilities = property(
        capabilities,
        capabilities_property.fset,
        capabilities_property.fdel,
        capabilities_property.__doc__,
    )
    DockerEnvironment._write_mounts_compose_file = write_mounts
    DockerEnvironment._rsibench_remote_docker_compat = True
