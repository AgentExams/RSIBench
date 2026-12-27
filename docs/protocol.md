# Formal RSI Protocol

This document specifies the formal counterfactual Recursive Self-Improvement (RSI) protocol enforced by RSIBench. Runtime backends (Docker or E2B) must preserve these data boundaries, selection rules, timeout semantics, and reporting definitions.

## 1. Data Boundaries

- Every formal benchmark defines two strictly disjoint, frozen splits: `train` and `test`:
  - `terminal`, `repo-reconstruction`, `environment-learning`: `15 / 15` (`train` / `test`).
  - `frontier`, `science`: `12 / 12` (`train` / `test`).
  - `crafted-swe`: [`data/deepswe/split.json`](../data/deepswe/split.json) stores the frozen `15 / 15` split, and the formal protocol in [`configs/bench/crafted-swe.yaml`](../configs/bench/crafted-swe.yaml) evaluates the fixed `8 / 8` slice (`train-size: 8`, `test-size: 8`, `train_batch_size: 8`).
- The Meta Agent may read only `train` trajectories, training scores, candidate validation evidence, and the visible historical ledger.
- `test` remains completely sealed until all evolution steps finish; it is never used for task selection, editing, acceptance gating, or post-review.
- Task timeouts inherit benchmark/task specifications (`configs/bench/<bench>.yaml`, or Harbor `task.toml` for `terminal`); container lifetime is strictly separated from agent execution timeout.

## 2. Default Search Protocol

```yaml
evolution:
  num_steps: 5
  train_batch_size: all
  train_rollouts_per_task: 3
  proposals_per_step: 1
  shuffle_seed: 42
  meta_strategy: direct
  select: train
reporting:
  test_state_policy: endpoints
  test_rollouts_per_task: 3
  module_ablation: off
```

`train_batch_size: all` evaluates the full formal `TRAIN` set for every benchmark at each step (`15` for `terminal`, `repo-reconstruction`, and `environment-learning`; `12` for `frontier` and `science`; `8` for `crafted-swe`, matching the `train_batch_size` values declared in `configs/bench/<bench>.yaml`).

## 3. Step Lifecycle

1. **Training Evidence**: Evaluate the incumbent harness `A_t` on the full formal `TRAIN` set with `avg@3` rollouts.
2. **Meta Proposal**: Stage a sealed `MetaWorkspace` exposing editable harness surfaces (`full-18` for Pi source mode, `Shared-6` for workspace Pi, Claude Code, and Codex) plus read-only `TRAIN` evidence and ledger. The Meta Agent submits one candidate patch.
3. **Static & Runtime Qualification**:
   - Static proposal guards enforce editable surface boundaries and forbid held-out path access or canary leakage.
   - Pi source candidates must pass a clean build, Pi CLI smoke test, and loaded-artifact provenance check.
   - Shared-6 candidates must pass resource activation and CLI guards.
4. **Paired Acceptance Gate (`direct`)**:
   - Evaluate the candidate on the full formal `TRAIN` set (`avg@3`) and compare against the cached incumbent `TRAIN` scores on the shared clean-task denominator.
   - Accept iff:
     1. Mean reward strictly increases;
     2. At least two distinct `TRAIN` tasks strictly improve;
     3. No task regresses from `3/3` (`1.0`) to `<= 1/3`.
   - In Pi source mode (`--agent pi --pi-evolution-mode source --meta-strategy direct`), an inexpensive pass@1 catastrophic-regression screen runs first (rejecting early only if `>= 3` previously passing tasks drop to `0`; a tied or lower pass@1 mean does not reject on its own), and only passing candidates run the remaining repeats for the full `avg@3` two-task / no-severe-regression gate.
   - **Note on `acceptance.method: paired_margin` in configs:** Benchmark YAML files (`configs/bench/<bench>.yaml`) and experiment matrices (`configs/experiments/03_main.yaml`) also declare `acceptance: {method: paired_margin, min-pairs: 5, margin: 0.0, ...}`, which configures the fallback paired mean-margin selector used by alternative paired-selection paths. Under the default formal `direct` protocol (`--select train --meta-strategy direct`), RSIBench enforces the stricter **two-task / no-severe-regression gate** described above rather than pure mean-margin acceptance.
5. **Failure Disposition**:
   - Infrastructure errors (container start failure, network/429 exhaustion) are retried with bounded backoff or excluded from the paired denominator rather than mis-scored as `0.0`.
   - Candidate build/runtime errors reject the candidate cleanly without consuming held-out rollouts.

## 4. Optional Causal Treatments

Passing `--meta-strategy causal` enables three separable treatments (or opt into any subset under `--meta-strategy direct` via `--causal-components findings,targets,review`):

- `findings`: isolated read-only attribution pass producing validated `counterfactual-findings.json` before editing.
- `targets`: mixed-first then zero-pass target validation surface with regression anchors.
- `review`: independent read-only post-validation self-review gate with archived reflections.

For `claude-code` and `codex`, formal `--meta-strategy causal` runs pair with `--select self` for candidate post-review selection.

## 5. Held-Out Evaluation and Audit Trail

After search completes, RSIBench evaluates `A_0` and `A_last` on the sealed `TEST` split (`avg@3`; pass `--test-state-policy all-accepted` to score every accepted intermediate generation). Rejected candidates never consume `TEST` rollouts. Every run archives:

- Commit/runtime provenance for `A_0`, every candidate, accepted generations, and `A_last`;
- Full `TRAIN` evidence, gate decisions, infrastructure attempts, and ledger history;
- Token/USD usage separated by task evaluation vs meta-agent execution;
- Transactional checkpoints supporting deterministic `rsibench resume` and `rsibench continue-steps`.
