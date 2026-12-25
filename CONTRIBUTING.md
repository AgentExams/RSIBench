# Contributing to RSIBench

RSIBench is a counterfactual benchmark first. All contributions must preserve the core protocol contract: fixed model weights, frozen train/test splits, sealed held-out evaluation, deterministic edit-surface ownership, and auditable provenance.

## Development Setup

```bash
uv sync --extra dev
uv run --extra dev pytest tests/ -q
```

Or with plain `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/ -q
```

Keep core controller modules lightweight and testable offline without requiring live LLM endpoints, Docker daemons, or cloud credentials. External runtime integrations (`harbor`, `e2b`, `sforge`) belong behind optional extras in [`pyproject.toml`](pyproject.toml).

## Adding a Benchmark

1. Add a declarative config under `configs/bench/<name>.yaml` specifying `provider`, `tasks`, `split`, rollout counts, and resource limits.
2. Add the frozen train/test split under `data/<dataset>/split.json` with reproducible stratification metadata.
3. Document task materialization in [`data/README.md`](data/README.md).
4. Add focused offline unit tests verifying catalog loading, preflight validation, and split integrity.

## Adding a Model Profile

Add a YAML profile under `configs/model/<name>.yaml` with `model-id`, `protocol` (`openai`, `openai-chat`, `openai-responses`, or `anthropic`), placeholder endpoints (`https://api.example.invalid/v1`, `REPLACE_ME_API_KEY`), `env-prefix`, `max-output-tokens`, and optional per-token pricing. Never commit real credentials or private endpoint URLs.

## Pull Request Checklist

- `uv run --extra dev pytest tests/ -q` passes completely offline.
- `uv run --extra dev rsibench preflight --bench terminal --agent pi --model gpt-5 --backend docker --dry-run --json` and `uv run --extra dev rsibench run --bench terminal --agent pi --model gpt-5 --backend docker --dry-run` exit cleanly.
- No real API keys, private endpoints, internal hostnames, or large task dumps are committed.
- Documentation under `README.md`, `data/README.md`, and `docs/` matches any CLI, config, or protocol changes.
- Guard or protocol changes include targeted regression tests.
