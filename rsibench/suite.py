"""Catalog-driven suite matrix and scheduler primitives."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable

from .catalog import ConfigCatalog


@dataclass(frozen=True, order=True)
class SuiteCell:
    bench: str
    model: str
    agent: str

    @property
    def id(self) -> str:
        return f"{self.bench}__{self.model}__{self.agent}"


def parse_limit(value: str | int, *, total: int) -> int:
    if str(value).lower() == "all":
        return max(1, total)
    number = int(value)
    if number < 1:
        raise ValueError("parallel limit must be 'all' or a positive integer")
    return number


def expand_cells(
    catalog: ConfigCatalog, *, bench: str | None = None,
    model: str | None = None, agent: str | None = None,
) -> list[SuiteCell]:
    if bench and bench not in catalog.benches:
        raise ValueError(f"unknown bench {bench!r}")
    if model and model not in catalog.models:
        raise ValueError(f"unknown model {model!r}")
    if agent and agent not in catalog.agents:
        raise ValueError(f"unknown agent {agent!r}")
    if agent and not model:
        models = [m for m in catalog.models.values() if agent in m.agents]
    else:
        models = [catalog.models[model]] if model else list(catalog.models.values())
    cells: list[SuiteCell] = []
    for model_cfg in models:
        if agent and agent not in model_cfg.agents:
            raise ValueError(f"agent {agent!r} is not allowed for model {model_cfg.name!r}")
        for agent_name, allowed in model_cfg.agents.items():
            if agent and agent_name != agent:
                continue
            bench_names = sorted(catalog.benches) if allowed == "all" else list(allowed)
            for bench_name in bench_names:
                if bench and bench_name != bench:
                    continue
                cells.append(SuiteCell(bench_name, model_cfg.name, agent_name))
    if bench and model and agent and not cells:
        raise ValueError(f"agent {agent!r} is not allowed for model {model!r} on {bench!r}")
    return sorted(cells)


def run_scheduled(
    cells: list[SuiteCell], *, bench_limit: int, model_limit: int,
    launch: Callable[[SuiteCell], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run bench groups with bounded model groups; agents of one model run together."""
    by_bench: dict[str, list[SuiteCell]] = defaultdict(list)
    for cell in cells:
        by_bench[cell.bench].append(cell)

    def run_bench(bench_cells: list[SuiteCell]) -> list[dict[str, Any]]:
        by_model: dict[str, list[SuiteCell]] = defaultdict(list)
        for cell in bench_cells:
            by_model[cell.model].append(cell)

        def run_model(model_cells: list[SuiteCell]) -> list[dict[str, Any]]:
            with ThreadPoolExecutor(max_workers=len(model_cells)) as pool:
                return [
                    future.result()
                    for future in [pool.submit(launch, cell) for cell in model_cells]
                ]

        rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=min(model_limit, len(by_model))) as pool:
            futures = [pool.submit(run_model, group) for group in by_model.values()]
            for future in as_completed(futures):
                rows.extend(future.result())
        return rows

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(bench_limit, len(by_bench))) as pool:
        futures = [pool.submit(run_bench, group) for group in by_bench.values()]
        for future in as_completed(futures):
            rows.extend(future.result())
    return sorted(rows, key=lambda row: (row["bench"], row["model"], row["agent"]))
