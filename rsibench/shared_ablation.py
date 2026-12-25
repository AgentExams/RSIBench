"""Materialize net-changed cross-agent shared-module keep-one variants."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from .ablation_evaluation import evaluate_ablation_variants
from .shared_modules import (
    SHARED_MODULE_IDS,
    changed_shared_modules,
    inspect_shared_modules,
    shared_module_for_path,
)


_COPY_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")


def _safe_relpath(target: Path, start: Path) -> str:
    try:
        return os.path.relpath(target, start)
    except ValueError:
        return str(target)


def _owned_files(root: Path, agent: str, module: str) -> list[tuple[str, Path]]:
    return [
        (path.relative_to(root).as_posix(), path)
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix())
        if path.is_file()
        and "__pycache__" not in path.parts
        and shared_module_for_path(agent, path.relative_to(root).as_posix()) == module
    ]


def _copy_module(variant: Path, source_root: Path, agent: str, module: str) -> None:
    for _rel, path in reversed(_owned_files(variant, agent, module)):
        path.unlink()
    for rel, source in _owned_files(source_root, agent, module):
        destination = variant / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def materialize_shared_ablation_variants(
    baseline_harness: Path | str,
    full_harness: Path | str,
    output_dir: Path | str,
    *,
    resume: bool = False,
) -> dict[str, Any]:
    """Create one keep-one variant per net-changed module.

    Each variant starts from A0 and copies only its target module from Full.
    Unchanged modules are recorded as skipped and are not
    materialized, so the evaluator cannot accidentally spend task rollouts on
    byte-identical variants.
    """
    baseline = Path(baseline_harness).resolve()
    full = Path(full_harness).resolve()
    output = Path(output_dir).resolve()
    baseline_report = inspect_shared_modules(baseline)
    full_report = inspect_shared_modules(full)
    changed = changed_shared_modules(baseline, full)
    if output.exists():
        manifest_path = output / "manifest.json"
        if not resume:
            raise FileExistsError(f"shared ablation output already exists: {output}")
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                existing.get("baseline_harness_sha256")
                == baseline_report.harness_sha256
                and existing.get("full_harness_sha256")
                == full_report.harness_sha256
                and all(
                    (output / str(row.get("path", ""))).is_dir()
                    for row in existing.get("variants", [])
                )
            ):
                return existing
        shutil.rmtree(output)
    output.mkdir(parents=True)

    variants: list[dict[str, Any]] = []
    for module in changed:
        variant_id = f"only_{module}"
        variant = output / variant_id
        shutil.copytree(baseline, variant, ignore=_COPY_IGNORE)
        _copy_module(variant, full, full_report.agent, module)
        report = inspect_shared_modules(variant)
        if not report.ok:
            raise RuntimeError(
                f"materialized {variant_id} is invalid: "
                + "; ".join(report.diagnostics)
            )
        for other in SHARED_MODULE_IDS:
            expected = (
                full_report.module_sha256[other]
                if other == module
                else baseline_report.module_sha256[other]
            )
            if report.module_sha256[other] != expected:
                raise RuntimeError(f"{variant_id} changed unexpected module {other}")
        variants.append(
            {
                "id": variant_id,
                "label": f"only {module}",
                "path": variant_id,
                "target_module": module,
                "target_module_changed": True,
                "run_required": True,
                **report.to_json(),
            }
        )

    unchanged = [module for module in SHARED_MODULE_IDS if module not in changed]
    manifest = {
        "schema_version": 3,
        "ablation_method": "keep_one_changed_module",
        "agent": full_report.agent,
        "definition": (
            "A0 with exactly one net-changed shared module copied from Full; "
            "all other shared modules remain A0."
        ),
        "baseline_harness": _safe_relpath(baseline, output),
        "baseline_harness_sha256": baseline_report.harness_sha256,
        "full_harness": _safe_relpath(full, output),
        "full_harness_sha256": full_report.harness_sha256,
        "changed_modules": list(changed),
        "skipped_unchanged_modules": unchanged,
        # Retained as an empty compatibility field for older result readers.
        "reused_full_modules": [],
        "variants": variants,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def evaluate_shared_ablation_variants(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Evaluate a shared manifest with the common rollout/reuse evaluator.

    The underlying evaluator consumes a generic variant manifest. Shared
    materialization omits unchanged variants,
    so only net-changed modules can reach ``evaluate_harness``.
    """
    return evaluate_ablation_variants(*args, **kwargs)
