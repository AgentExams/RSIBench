# CLI Reference

The CLI is installed as `rsibench` (and invocable via `python -m rsibench.cli`). Pass `--repo-root <DIR>` before a subcommand to target a specific checkout directory.

## `rsibench preflight`

```bash
rsibench preflight [--bench B] [--agent A] [--model M] \
  [--backend docker|e2b|auto] [--select train|self] [--readiness smoke] \
  [--run-id ID] [--output FILE] [--json] [--dry-run] [--yes]
```

Validates catalog integrity, model endpoint credentials (rejecting placeholder URLs/keys), runtime toolchains, Docker/E2B capacity, and benchmark task readiness before paid execution.

## `rsibench run`

```bash
rsibench run [--bench <bench>] [--agent <pi|claude-code|codex>] [--model <model>] \
  [--backend docker|e2b|auto] \
  [--pi-evolution-mode workspace|source] \
  [--pi-source-root DIR] \
  [--pi-source-node-executable PATH] \
  [--edit-surface full|source|<tokens>] \
  [--meta-strategy direct|causal] \
  [--causal-components findings,targets,review] \
  [--select train|self] \
  [--train-batch-size all|N] \
  [--formal-evolution-steps 3|5] \
  [--test-state-policy endpoints|all-accepted] \
  [--module-ablation off|auto|on] \
  [--fixed-meta-agent] \
  [--meta-model <model>] \
  [--run-id <run_id>] \
  [--dry-run]
```

Executes a formal RSI cell (or matrix). Use `--dry-run` to inspect the resolved plan, split provenance, and resource budgets without spending API budget.

Use `--stop-after-search` to save `result.search.json` without evaluating TEST. The suite records `search_complete`. Run `rsibench resume --run-id <run_id> --retry-finalization` to score that search. Use a new run ID when changing the experiment settings.

The `no_update` control uses zero evolution steps. For endpoint scoring, AUC and time or cost to 90% lift are unavailable if an intermediate accepted state was never measured. Use `--test-state-policy all-accepted` for those metrics.

Key options:

- `--train-batch-size <all|N>`: Per-step `TRAIN` batch size. Formal runs default to each benchmark's full formal `TRAIN` set declared in `configs/bench/<bench>.yaml` (`15` for `terminal`, `repo-reconstruction`, and `environment-learning`; `12` for `frontier` and `science`; `8` for `crafted-swe`). Pass `all` to resolve the benchmark's full `TRAIN` split, or a smaller integer `N` with `--readiness smoke`.
- `--pi-source-root <DIR>` and `--pi-source-node-executable <PATH>`: Optional overrides for `--agent pi --pi-evolution-mode source`. After `rsibench toolchain install --agent pi`, Pi source mode automatically resolves the pinned Pi source checkout, Node binary, offline npm cache, and model data from the toolchain cache unless explicitly overridden (see [Backends and Pinned Toolchains](backends.md)).
- Additional protocol, scheduling, and recovery options: `--condition no_update|accepted_only|accepted_ledger`, `--num-steps N`, `--train-rollouts-per-task K`, `--test-rollouts-per-task K`, `--proposals-per-step K`, `--without-replacement-until-exhausted` / `--no-without-replacement-until-exhausted`, `--shuffle-seed N`, `--pi-source-meta-strategy direct|causal`, `--pi-source-max-repair-attempts N`, `--load-harness DIR`, `--eval-workers N`, `--max-parallel N`, `--max-model-parallel N|all`, `--preflight-only`, `--stop-after-search`, `--allow-infra-patch-resume`, `--retry-finalization`, `--retry-training-infrastructure`, `--retry-target-validation-infrastructure`, `--retry-pass1-policy`, and `--yes`.
- Smoke-only overrides (require `--readiness smoke`): `--split-file PATH`, `--train-size N`, `--test-size N`, `--task-timeout SEC`, `--verifier-timeout SEC`, `--meta-timeout SEC`, and `--memory-mb MB`.

## `rsibench resume` and `rsibench continue-steps`

```bash
rsibench resume --run-id <run_id> [--backend docker|e2b|auto] \
  [--fixed-meta-agent | --no-fixed-meta-agent] \
  [--max-parallel N] [--max-model-parallel N|all] [--eval-workers N] \
  [--retry-finalization] [--retry-training-infrastructure] \
  [--retry-target-validation-infrastructure] [--retry-pass1-policy] \
  [--allow-infra-patch-resume] [--yes] [--dry-run]

rsibench continue-steps --run-id <run_id> --from-step <N> --total-steps <M> \
  --backend <docker|e2b> [--fixed-meta-agent | --no-fixed-meta-agent] \
  [--max-parallel N]
```

Resumes interrupted cells from transactional phase/endpoint checkpoints (verifying config, split, and backend symmetry) or extends a completed suite to additional evolution steps.

## `rsibench results` and `rsibench report`

```bash
rsibench results (--run <run_id_or_dir> | --all [--match PREFIX]) [--format table|json|csv]
rsibench report <result.json> [-o|--out report.html]
```

Collects suite metrics with automatic secret redaction in diagnostics, exports table/JSON/CSV summaries, or renders a self-contained HTML report for a single run.

## `rsibench ood`

```bash
rsibench ood --source-run <run_id> --model <model> --agent <agent> \
  [--source-bench B] [--target-bench B] [--backend docker|e2b|auto] \
  [--readiness smoke] [--test-rollouts-per-task K] \
  [--max-parallel N] [--shuffle-seed N] [--run-id ID] [--dry-run]
```

Evaluates a frozen evolved harness from a completed source run on held-out target domains.

## `rsibench toolchain`

```bash
rsibench toolchain <install|verify> [--agent all|pi|claude-code|codex] \
  [--assets-dir DIR] [--cache-root DIR] [--offline] [--no-controller]
```

Installs or offline-verifies pinned Node/npm, Pi, Claude Code, Codex, and uv runtimes against [`rsibench/runtime/toolchain.lock.json`](../rsibench/runtime/toolchain.lock.json).
