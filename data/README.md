# RSIBench Benchmark Splits and Datasets

This directory stores the **frozen train/test splits** for all six formal benchmarks so every run uses identical task assignments and stratification.

## Committed Assets

| Path | Contents |
|---|---|
| `data/terminal-bench-2-1/pass3_nonperfect37_split.json` | Frozen `15 / 15` split for `terminal` |
| `data/deepswe/split.json` | Frozen `15 / 15` split for `crafted-swe` (formal protocol evaluates the `8 / 8` slice: `train-size: 8`, `test-size: 8`) |
| `data/frontier-bench/split.json` | Frozen `12 / 12` split for `frontier` |
| `data/programbench/split.json` | Frozen `15 / 15` split for `repo-reconstruction` |
| `data/scienceagentbench/split.json` & `packages.json` | Frozen `12 / 12` split and SHA-256 pinned Harbor manifest for `science` |
| `data/edgebench/split.json` & `tasks/` | Frozen `15 / 15` split and 46 lightweight JSON task specs (`BENCHMARK.yaml` + `*.json`) for `environment-learning` |

> **Note on `crafted-swe`:** [`data/deepswe/split.json`](deepswe/split.json) holds the full frozen `15 / 15` split (and materialization fetches all 30 tasks), while the formal protocol in [`configs/bench/crafted-swe.yaml`](../configs/bench/crafted-swe.yaml) evaluates the fixed `8 / 8` slice (`train-size: 8`, `test-size: 8`, `train_batch_size: 8`).

## One-Command Materialization

To keep the Git repository lightweight, large upstream Harbor task directories (`data/<dataset>/tasks/`) are gitignored and materialized locally from pinned public upstream commits / Harbor Hub:

```bash
# Materialize all five Harbor benchmarks (requires git, plus the harbor CLI from
# `uv sync --extra harbor` or `uv sync --extra full` for terminal & science)
uv run python scripts/materialize_benchmarks.py --bench all

# Or materialize a single benchmark
uv run python scripts/materialize_benchmarks.py --bench terminal
uv run python scripts/materialize_benchmarks.py --bench crafted-swe
uv run python scripts/materialize_benchmarks.py --bench frontier
uv run python scripts/materialize_benchmarks.py --bench repo-reconstruction
uv run python scripts/materialize_benchmarks.py --bench science

# Verify all frozen split tasks are present and loadable
uv run python scripts/materialize_benchmarks.py --bench all --check
```

If you already cloned an upstream benchmark locally (`terminal`, `crafted-swe`, `frontier`, or `repo-reconstruction`), pass `--upstream /path/to/checkout` with a single `--bench`.

## EdgeBench (`environment-learning`) Judge Server

The 46 EdgeBench task JSON specs are already checked in under `data/edgebench/tasks/`. Install the `sforge` extra (`uv sync --extra sforge` or `uv sync --extra full`) and start the official judge service locally (Docker or E2B) before running `environment-learning`:

```bash
uv run --extra sforge python scripts/edgebench_serve_judge.py --backend docker --port 8080
export RSIBENCH_EDGEBENCH_JUDGE_URL=http://127.0.0.1:8080
```

Then run static or live preflight to confirm everything is ready:

```bash
# Offline static preflight check (no API or container calls)
uv run rsibench preflight --bench terminal --agent pi --model gpt-5 --backend docker --dry-run

# Live preflight check
uv run rsibench preflight --bench terminal --agent pi --model gpt-5 --backend docker
```
