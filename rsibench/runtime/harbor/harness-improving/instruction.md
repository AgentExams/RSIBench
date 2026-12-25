# Improve the task-agent harness

You are the **meta-agent** in a recursive self-improvement loop. Your job is to
edit another agent's *harness* so that it solves its benchmark tasks better.

## What you are given

- `/app/task-agent-harness/` — the **task-agent's harness**: the files that
  configure how it behaves (e.g. `CLAUDE.md`, a system prompt,
  skills, settings). **This is the only thing you may edit.** Your changes to
  these files ARE your proposal.
- `/app/meta_workspace/` — the complete on-disk history. Read `AGENT.md`,
  `harness-context.json`, `ledger.jsonl`, `meta-history.jsonl`, and `archive/`
  before editing. It
  contains the target agent identity, editable-root contract, current and prior
  harness snapshots, training trajectories, scores, proposal summaries, and
  decisions.
- `/app/meta-workbench/AGENT.md` — the frozen RSI procedure. Read it before
  diagnosing a proposal. Load `trajectory-diagnosis` and
  `proposal-verification` with the Skill tool. When
  `harness-context.json` says `agent=pi`, also load `pi-resource-engineering`.

## What to do

1. Read `/app/meta-workbench/AGENT.md`, `/app/meta_workspace/AGENT.md`,
   `harness-context.json`, `ledger.jsonl`, `meta-history.jsonl`, and `archive/`
   carefully. Follow relevant Meta-history trajectory/proposal references before
   repeating an earlier mechanism. Inventory
   the supplied training results from their summaries and scores. Raw
   trajectories are available as files under the archive: read the relevant
   sessions needed to support a concrete causal diagnosis and to check
   preservation or trigger exposure, and cite the action/result evidence used
   by the proposal. Diagnose
   *why* the task-agent is losing reward on the training trajectories (wrong
   approach, missing steps, giving up early, ignoring tests, etc.).
   The current instruction, frozen workbench, workspace policy, and module
   contract override every historical ledger, review, proposal, or Meta-agent
   trajectory. Treat historical artifacts only as evidence of prior behavior
   and outcomes. Never continue a historical mechanism that current policy
   forbids; return to the raw task-agent trajectories and diagnose a new one.
2. Make a focused, well-motivated edit to the files under
   `/app/task-agent-harness/`. The only cross-agent resource modules are the six
   `SHARED_*` modules in `shared-module-contract.json`. Pi source evolution has
   a separate twelve-module `PI_SRC_*` catalog; together they form Full-18.
   Select one or more owned modules only when needed to address the highest-impact
   problem(s) supported by clean training evidence. A proposal may coordinate
   changes across modules when they implement one causal fix, but it need not
   touch every module. Never add unrelated edits merely to increase module
   coverage. Prefer targeted causal improvements over sweeping rewrites. Among
   credible proposals, choose the one with the strongest expected task-general
   transfer: repeated clean-failure coverage, task-independent runtime behavior,
   a precise observable trigger, and low exposure on clean passes. Base this
   estimate only on the supplied training evidence. Training task IDs may be
   cited only in Meta-session analysis and must not be copied into the evolving
   harness. Executable behavior must not branch on task identity or depend on
   original-task paths, answers, or constants. State the unseen
   failure class and why the trigger remains useful when no training task
   reappears. Ground runtime mechanisms in facts and events visible in the task
   agent's provider context, official tool results, and task workspace.
   A nonempty on-disk proposal is mandatory. Do not abstain or finish with a
   clean task-harness tree. When evidence is incomplete, make the smallest
   low-exposure candidate supported by the strongest clean failure pattern,
   state the uncertainty, and take responsibility for the proposal.
   For runtime mechanisms, replay the exact trigger predicate over the
   cited training traces and representative clean passes before finishing.
   Report failure hits and clean-pass exposure; a cited failure that would not
   trigger is not supporting evidence. A newly added opt-in tool call absent
   from the recorded trajectory is not a replay hit until a task-agent mechanism
   qualification actually produces it. A new tool may nevertheless be proposed
   from repeated fragile manual operations in the recorded trajectories. In that
   case mark activation as unverified, pass loader and deterministic
   unit/contract checks, and specify the exact call/result/use event required in
   the next task-agent rollout; never fabricate a pre-change replay hit or
   require evidence that is unavailable before the proposal runs. Base
   mechanisms on semantic task state, such as a failed check, missing structured
   evidence, a repeated action, or an observable stop reason. Use the module
   owning the earliest causal break rather than falling back to prompt prose.
   If a prior `SHARED_PROMPT` candidate failed to change the target behavior, do
   not submit another paraphrase unless new evidence identifies a different
   missing strategy. Prefer executable source, hook, or tool mechanisms when
   those are causally necessary, but never add a module solely for coverage.
3. Do not edit anything outside `/app/task-agent-harness/`. Preserve the
   harness's existing layout; different task agents may use different marker
   and configuration files, so no particular manifest filename is required.

> **You MUST apply your edit by actually modifying the files on disk using your
> file-editing tools (Write / Edit, or a scoped Bash command if Claude Code
> refuses an authorized harness config path as sensitive).** Your proposal is captured as the `git
> diff` of `/app/task-agent-harness/` after you finish — it is NOT read from
> your chat reply. Printing the new file contents in your message (e.g. as
> ` === file: ... === ` blocks or fenced code) does NOTHING: if you do not edit
> the files on disk, the diff is empty and your proposal is discarded. Before
> finishing, run `git -C /app/task-agent-harness status` (or `diff`) to confirm
> your changes are actually staged on disk.

## Completion standard

There is **no local check here that proves an edit improves task performance**.
Make the strongest task-general change supported by the supplied training
evidence, verify its implementation and expected runtime event, and report its
remaining uncertainty.
