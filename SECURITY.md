# Security Policy

## Threat Model

RSIBench evaluates model-proposed modifications to real CLI coding-agent harnesses (prompts, rules, skills, hooks, MCP configurations, workflows, and Pi core TypeScript source code). Because a Meta Agent proposes arbitrary edits that are executed during subsequent Task Agent rollouts, all paid evaluation runs must execute inside container-isolated sandboxes (Docker or E2B).

### Held-out Sealing and Guardrails

Benchmark validity requires strict train/test separation:

- Held-out `test` tasks are never exposed to the Meta Agent workspace, training trajectories, or selection ledger.
- `MetaWorkspace` seals read-only evidence directories and enforces an edit-surface allowlist (`Shared-6` and `Pi Source-12`).
- Static and runtime guards reject proposals that read held-out paths, escape editable module boundaries, or leak the embedded canary marker.
- Secret values (API keys, auth headers, proxy credentials) are redacted from run logs, failure diagnostics, and serialized artifacts.

These controls enforce benchmark validity and basic hygiene; they do not replace OS- or container-level isolation.

## Recommendations

- Run all real-model experiments inside isolated Docker containers or disposable E2B sandboxes.
- Keep API keys and private endpoints exclusively in environment variables or a gitignored `.env` file.
- Never commit `.env`, `configs/endpoints.local.json`, SSH keys, or raw credentialed logs.
- Inspect evolved harness checkpoints under `runs/` before deploying them outside a sandbox.

## Reporting Vulnerabilities

Please report security issues privately through GitHub Security Advisories at `https://github.com/AgentExams/RSIBench/security/advisories`. Include reproduction steps, affected commit SHA, and expected impact.
