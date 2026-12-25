"""Causal-treatment component ablation for the direct Meta strategy."""

from __future__ import annotations

from .config import RunConfig

CAUSAL_COMPONENTS = ("findings", "targets", "review")


class CausalComponentsError(ValueError):
    """Raised when a causal-components spec is malformed or inconsistent."""


def parse_causal_components(spec: str | None) -> frozenset[str]:
    """Parse a comma-separated component spec into a validated frozenset."""

    tokens = [item.strip().lower() for item in str(spec or "").split(",") if item.strip()]
    unknown = sorted(set(tokens) - set(CAUSAL_COMPONENTS))
    if unknown:
        raise CausalComponentsError(
            f"unknown causal component(s) {', '.join(unknown)}; "
            f"allowed: {', '.join(CAUSAL_COMPONENTS)}"
        )
    if len(set(tokens)) != len(tokens):
        raise CausalComponentsError(f"causal components repeat a token: {spec!r}")
    return frozenset(tokens)


def resolve_causal_components(cfg: RunConfig) -> frozenset[str]:
    """Resolve the active component set from strategy + explicit spec."""

    strategy = cfg.pi_source_meta_strategy or cfg.meta_strategy
    explicit = parse_causal_components(cfg.causal_components)
    if strategy == "causal":
        if explicit and explicit != frozenset(CAUSAL_COMPONENTS):
            raise CausalComponentsError(
                "--meta-strategy causal implies all causal components; "
                "use --meta-strategy direct with --causal-components "
                f"{','.join(sorted(explicit))} for a partial treatment"
            )
        return frozenset(CAUSAL_COMPONENTS)
    return explicit


def describe_causal_components(components: frozenset[str]) -> str:
    """Stable human-readable label for run records and run ids."""

    if components == frozenset(CAUSAL_COMPONENTS):
        return "causal"
    if not components:
        return "direct"
    return "direct+" + "+".join(
        item for item in CAUSAL_COMPONENTS if item in components
    )
