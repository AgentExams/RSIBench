# Two-Layer Harness Architecture

RSIBench structures evolvable coding-agent harnesses into two explicit physical ownership layers so every modification can be validated, attributed, and ablated cleanly.

## Layer 1: Shared-6 Resources (All Agents)

Every supported CLI agent (`pi`, `claude-code`, `codex`) maps the same six logical modules onto its native workspace files (declared in `harnesses/<agent_dir>/workspace/.rsibench/shared-modules.json`, where `<agent_dir>` is `pi_agent`, `claude_code_agent`, or `codex_agent`):

| Module Token | Ownership | Purpose |
|---|---|---|
| `prompt` | System / instruction prompt files | Core agent operating instructions |
| `rules` | Rule files (`.claude/rules/`, `.codex/rules/`, `AGENTS.md`) | Guardrails and behavioral constraints |
| `skills` | Skill definitions (`SKILL.md`) | Reusable task-solving procedures |
| `hooks` | Hook configurations & scripts | Lifecycle guards and self-checks |
| `mcp` | MCP server configs / extensions | Tool server bindings |
| `workflow` | Reviewer / multi-step workflow prompts | Structured verification workflows |

## Layer 2: Pi Source-12 Core Modules (`--agent pi --pi-evolution-mode source`)

When running Pi in source-evolution mode, twelve path-owned TypeScript modules from the pinned Pi codebase are exposed alongside Shared-6 (`full-18`):

- `agent-loop`
- `harness-runtime`
- `coding-session`
- `observation`
- `context`
- `compaction`
- `prompt-loader`
- `skill-loader`
- `resource-loader`
- `tool-runtime`
- `extension-runtime`
- `provider-runtime`

## Edit-Surface Enforcement

- `--edit-surface full` enables all modules for the chosen agent (`18` for Pi source mode, `6` for Claude Code / Codex).
- `--edit-surface source` restricts Pi exclusively to `Pi Source-12`.
- Comma-separated subsets (e.g., `--edit-surface prompt,rules` or `--edit-surface skills,skill-loader`) restrict edits strictly to the listed modules.
- Out-of-surface edits are rejected before evaluation by `rsibench/guards.py` and `rsibench/edit_surface.py`.

## Package Module Map

| Subpackage | Responsibility |
|---|---|
| `rsibench/agents/` | CLI agent specs (`pi`, `claude_code`, `codex`) and harness factory |
| `rsibench/cli_cmds/` | Subcommands (`run_formal`, `preflight`, `resume`, `results`, `ood`, `toolchain`) |
| `rsibench/integrations/` | Harbor (Docker / remote Docker) and SForge (E2B / EdgeBench judge) adapters |
| `rsibench/pi_source/` | Pi source git evolution, build/smoke gate, attribution, resume, and ablation |
| `rsibench/preflight/` | Model endpoint, agent runtime, Docker/E2B capacity, and benchmark readiness checks |
| `rsibench/providers/` | Task loaders (`harbor-local`, `edgebench`) |
| `rsibench/runtime/` | Bundled `toolchain.lock.json`, MetaWorkbench docs/scripts, verifier assets |
