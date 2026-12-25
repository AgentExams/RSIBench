"""Benchmark-provider registry for formal RSIBench substrates."""

from __future__ import annotations

import importlib

from .base import BenchmarkProvider, TaskRecord

#: provider name -> "module:ClassName", imported lazily so optional deps stay optional.
_REGISTRY: dict[str, str] = {
    "harbor-local": "rsibench.providers.harbor_local:HarborLocal",
    "edgebench": "rsibench.providers.edgebench:EdgeBench",
}


def available() -> list[str]:
    return sorted(_REGISTRY)


def get_provider(name: str) -> BenchmarkProvider:
    if name not in _REGISTRY:
        raise ValueError(f"unknown task source {name!r}; available: {available()}")
    mod_name, cls_name = _REGISTRY[name].split(":")
    cls = getattr(importlib.import_module(mod_name), cls_name)
    return cls()


__all__ = [
    "BenchmarkProvider",
    "TaskRecord",
    "available",
    "get_provider",
]
