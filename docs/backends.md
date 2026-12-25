# Backends and Pinned Toolchains

RSIBench supports two open, container-isolated execution backends declared under `configs/backend/`:

- **`docker`** (`configs/backend/docker.yaml`, default): local or remote Docker daemon (`DOCKER_HOST=tcp://HOST:PORT`).
- **`e2b`** (`configs/backend/e2b.yaml`): managed E2B cloud sandboxes (`E2B_API_KEY` required).

Backend selection is recorded in run provenance and verified on resume, and must never alter splits, seeds, budgets, or acceptance rules.

## Pinned Agent Toolchains

All CLI coding-agent runtimes are version- and SHA-256-pinned in [`rsibench/runtime/toolchain.lock.json`](../rsibench/runtime/toolchain.lock.json):

- **Node.js** `22.19.0`
- **Pi** `0.82.1`
- **Claude Code** `2.1.87`
- **Codex** `0.147.0`
- **uv** `0.11.28`

Prefetch and verify offline integrity before running formal evaluations:

```bash
rsibench toolchain install --agent all
rsibench toolchain verify --agent all --offline
```

When online without `--assets-dir`, `node`, `claude-code`, `codex`, and `uv` download directly from their pinned official release URLs, while `pi` clones the pinned commit of `earendil-works/pi` and populates its local `pi_npm_cache` and `pi_model_data` cache directories automatically. For air-gapped environments or pre-downloaded archives, pass `--assets-dir /path/to/assets` for strict offline SHA-256 verification.

### Pi Source Mode Toolchain Auto-Resolution

After `rsibench toolchain install --agent pi` (or `--agent all`), running Pi in source-evolution mode (`rsibench run --agent pi --pi-evolution-mode source ...`) automatically resolves all four pinned assets from the toolchain cache (default `~/.cache/rsibench/toolchains-v1`):

- Pinned Pi source checkout (`pi_source`)
- Pinned Node.js executable (`node`)
- Offline npm dependency cache (`pi_npm_cache`)
- Pinned Pi model data (`pi_model_data`)

No manual path flags or environment variables are needed in the standard flow. When using a non-default cache directory or custom pre-staged paths, optional overrides are available:

- `RSIBENCH_TOOLCHAIN_CACHE` (alias `RSIBENCH_TOOLCHAIN_CACHE_ROOT`): override the toolchain cache root used by `rsibench toolchain` and Pi source mode auto-resolution (default `~/.cache/rsibench/toolchains-v1`; `rsibench toolchain` also accepts `--cache-root DIR`).
- `RSIBENCH_TOOLCHAIN_PI_NPM_CACHE_ROOT`: override the offline npm cache directory used for `npm ci --offline` during Pi source builds.
- `RSIBENCH_TOOLCHAIN_PI_MODEL_DATA_ROOT`: override the directory containing `packages/ai/src/providers/data` for Pi source builds.
- `--pi-source-root <DIR>` and `--pi-source-node-executable <PATH>`: explicitly override the Pi source checkout and Node binary on `rsibench run` (see [CLI Reference](cli.md)).

For Docker Pi runs in workspace mode (`--pi-evolution-mode workspace`), point `RSIBENCH_PI_PACKAGE_ROOT` at the pinned local `@earendil-works/pi-coding-agent` package directory.

## Environment Credentials

Model profiles under `configs/model/` intentionally ship with placeholder endpoints (`https://api.example.invalid/v1`) and keys (`REPLACE_ME_API_KEY`). Supply real credentials strictly via environment variables or a gitignored `.env` file (see [`.env.example`](../.env.example)):

```bash
export RSIBENCH_GPT_5_API_KEY="..."
export RSIBENCH_GPT_5_BASE_URL="https://api.openai.com/v1"
export RSIBENCH_GPT_5_AGENT_BASE_URL="https://api.openai.com/v1"
```

## Shared Concurrency Admission

Concurrent suites sharing a controller coordinate provider slots through kernel file locks (defaulting to `/tmp/rsibench-model-active-slots`, configurable via `RSIBENCH_MODEL_SLOT_ROOT`). Slot acquisitions and releases are recorded in `model_admission.jsonl`.

## Prewarming Images

When running Docker or E2B suites with many task images, use `scripts/prewarm_images.py` (`--provider docker|e2b`) to pull or verify container images ahead of paid execution.
