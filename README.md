# LLM-KEE (Knowledge Evolution Engine)

**LLM-KEE 0.3 runs natively in Rust.** Build the library, CLI, RPC service and
both NOX workers with [Cargo](#install). The binaries use the existing
`.llm_kee/` workspace and require no Python installation.

When used with NOX, LLM-KEE is a candidate planner and proposal-only learner.
Set `LLM_KEE_RUNTIME_MODE=nox_adapter` to disable direct apply. Screening scores
are advisory and require an external experiment plus explicit activation.

LLM-KEE is a self-improving knowledge engine for LLM-based systems. It helps an AI system understand user intent, ground work in evidence, evolve knowledge safely, and improve from agent failures.

The project implements the controlled knowledge-evolution loop from the product framework:

```text
feedback / traces / graph signals
  -> learning signals
  -> update proposals
  -> multi-evaluator checks
  -> learning gate decisions
  -> review or safe apply to LLM-KG
```

It provides a generic eight-graph operating layer:

```text
Knowledge Graph + Evidence Graph + Skill Graph + Evaluation Graph + Evolution Graph
+ Intent Graph + Failure Graph + Improvement Graph
  -> Knowledge Evolution Loop
  -> Skill Selection Loop
  -> Agent Improvement Loop
```

## Governed Experience Learning (NOX Runtime v3.5)

The v3.5 integration adds a proposal-only learning lifecycle inspired by
recursive practice systems while keeping NOX's deterministic authority
boundary:

```text
ActorLearningHandoff
  -> Experience Distiller
  -> Memory Reconciler
  -> independent Experience Evaluator
  -> Curriculum Planner (only when more evidence is needed)
  -> Replay / sandbox practice owned by NOX
  -> FrozenMemoryArtifact candidate
  -> NOX release pipeline
```

- Only the terminal actor's signed handoff can start distillation. Its model,
  prompt, toolset, handoff mode, effect proof, verifier report and outcome stay
  bound to the experience through immutable IDs and hashes.
- Experience is conditional: every candidate declares a condition, action,
  expected outcome, applicability, uncertainty, causal status, counterexamples
  and invalidation conditions.
- Broad practice branches read one immutable memory snapshot and reconcile only
  after every branch completes; revisions merge sequentially. Deep practice
  cannot complete until the original target is retried and independently
  verified.
- Autonomous curricula seal every complete candidate claim into bounded,
  hash-bound chunks. NOX reconstructs and compares those claims with canonical
  candidate records, and the isolated Actor/Verifier receives the actual
  condition, action and expected outcome. A generic or ID-only practice cannot
  approve memory.
- The practice gateway generates a response schema from the sealed candidate
  hashes. Actor and Verifier must each assess every claim exactly once as
  supported, refuted or insufficient; both must explicitly support it at
  confidence 0.85 or higher before the practice can pass.
- KEE can freeze a candidate artifact, but it cannot publish it, grant
  permission, alter safety policy or execute an external action. Replay,
  Shadow, Canary, activation and rollback remain NOX responsibilities.
- `llm-kee-worker` consumes one configured
  tenant/domain scope and submits each Distiller + Reconciler result as a
  single retry-safe NOX transaction. It receives only a scoped learner token;
  no database, model, admin, execution, or release credential is required.
- `llm-kee-evolution-worker` may use two separately
  scoped services: `NOX_KEE_PRACTICE_RUNNER_URL` for bounded LLM Actor/Verifier
  practice, and `NOX_KEE_MEMORY_REPLAY_URL` for credential-isolated paired
  Connectome replay. Practice handoffs must be reconstructed and
  non-promotable; the state engine records them only to close their frozen
  curriculum run. Replay observations must retain the state-engine fixture
  digest and artifact binding before they can enter Shadow or Canary metrics.

### Paired practice wire contract (Rust workers)

Deploy the NOX state engine and practice runner together with the evaluator.
The v3.5 historical replay request to `/v1/practice` adds `parent_snapshot`,
the active ImmutableMemorySnapshot whose canonical digest must match the
plan's `memory_snapshot_hash`. The worker budgets one combined verification
and counterexample task, four calls and 100,000 micro-USD total. Both arms
assess the same sealed claims against one fetch of the same fixtures, with
the frozen memory alone or augmented by the candidate claims. This measures
sandbox claim verification, not live task performance or release readiness.

The runner returns `paired_evidence: {fixture_hash, parent, candidate}`.
The fixture hash covers canonical `{refs, sha256}` arrays in fetch order.
Both arms are separately attested, reconstructed, non-promotable
ActorLearningHandoffs with distinct IDs, source runs, reports and outcomes.
In addition to the existing curriculum/task binding, their signed
`action_refs` contain respectively:

- `nox:practice-arm-v1:parent:<plan_hash>:<fixture_hash>`
- `nox:practice-arm-v1:candidate:<plan_hash>:<fixture_hash>:<parent_handoff_hash>`

KEE submits parent then candidate to `practice-handoffs`, then one candidate
`practice-runs` record. NOX resolves the signed parent and returns
`paired_evidence` beside the unchanged `data` on `practice.completed` events.
NOX recomputes the ordered case digest and rates before accepting comparisons.
Only fail-to-pass supports improvement; pass-to-fail is negative transfer.
Legacy single-arm records remain readable but cannot establish a comparison.
The nonempty v3.5 bootstrap placeholder has zero successes and support, is
only for requesting practice, and must not be interpreted as a measured pair.

## FinQA Probe Proposals (Development Only)

Run `python3 -I tools/dev_probe_proposal.py` with Python 3.11+ (stdlib only).
Send one JSON object on stdin with `history` and `state`. Each history row has
`scope`, three binary integer scores in `arms`, and binary `hits` for every
action. Scopes: `available_total`, `none`, `single`, `pair`, `dense_context`,
`dense`. Actions: `adaptive`, `keep`, `lead`, `total`, `lexical`, `adjacent`.
State supplies the full `active` scope-to-action map, `denied` policy SHA-256
hashes and optional `blocked_actions` pairs `[scope, action]`.

Stdout is one JSON object: `trial` is the NOX shadow proposal or `null`;
`alternatives` lists each unselected change in observed scopes with
`scope, action, cases, fixed, lost, reasons`. Relative to current active hits,
eligible changes need 20+ cases, 2+ fixes, no losses and neither veto.
The greatest `(fixed, cases, scope, action)` wins; other eligible changes get
`lower_rank`. Invalid requests exit nonzero with diagnostics on stderr.
NOX retains state, pending trials, evaluation and activation authority.

## System Flow

```mermaid
flowchart TD
    A[Inputs: feedback, traces, graph signals, source changes] --> B[Learning Signals]
    B --> C[Update Proposal Generator]
    C --> D[Multi-Evaluator Layer]
    D --> D1[Rule Engine]
    D --> D2[Evidence Checker]
    D --> D3[Conflict Checker]
    D --> D4[Behavior Signal]
    D --> D5[Configurable LLM Judges]
    D1 --> E[Evaluation Aggregator]
    D2 --> E
    D3 --> E
    D4 --> E
    D5 --> E
    E --> F[Learning Gate]
    F -->|explicit standalone approval| G[Safe Apply Planner]
    F -->|pending_review| H[Human Review]
    F -->|need_more_evidence| I[Evidence Gap Queue]
    F -->|conflict_review| J[Conflict Review]
    F -->|reject| K[Audit Log]
    H --> G
    I --> B
    J --> B
    G --> L[LLM-KG Direct Adapter or Dry Run]
    G --> M[Evolution Graph: ChangeSet, Version, Event]

    N[Task / AI Action Request] --> O[Task Classifier]
    O --> P[Skill Retriever]
    P --> Q[Workflow Planner]
    Q --> R[Workflow Executor]
    R --> S[Action Artifact]
    S --> T[Artifact Validation]
    T --> C

    U[MAPE-K Loop] --> U1[Monitor]
    U1 --> U2[Analyze]
    U2 --> U3[Plan]
    U3 --> U4[Execute]
    U4 --> U5[Learn]
    U5 --> B

    V[Conversation / Task] --> W[Intent Detector]
    W --> IG
    R --> Y[Failure Detector]
    D --> Y
    Y --> Z[Failure Graph]
    Z --> AA[Improvement Proposal]
    AA --> AB[Improvement Graph]
    AB -->|human review| P

    subgraph EightGraph["Eight-Graph Operating Layer"]
      KG[Knowledge Graph]
      EG[Evidence Graph]
      SG[Skill Graph]
      EVG[Evaluation Graph]
      XG[Evolution Graph]
      IG[Intent Graph]
      FG[Failure Graph]
      IMG[Improvement Graph]
    end

    B -.reads/writes.-> KG
    D -.checks.-> EG
    P -.selects.-> SG
    E -.records.-> EVG
    M -.versions.-> XG
    W -.records.-> IG
    Y -.records.-> FG
    AA -.records.-> IMG
```

## Current Capabilities

- Rust library and CLI for local knowledge-evolution workflows.
- Embedded JSON Schema contracts for feedback, reasoning traces, learning signals, evaluation results, proposals, decisions, learned patterns, and schema suggestions.
- JSON file storage for local prototyping.
- Offline proposal generation from structured feedback.
- Multi-evaluator layer with rule, evidence, conflict, behavior, and configurable LLM-judge evaluators.
- Learning Gate decisions for new proposals: `pending_review`, `need_more_evidence`, `conflict_review`, and `reject`; legacy `auto_apply` records remain readable but are never newly issued.
- Safe apply planner with dry-run fallback and an optional direct Rust LLM-KG CLI adapter for approved proposals.
- Generic eight-graph models for knowledge, evidence, skills, evaluation, evolution, intent, failures, and improvements.
- Default skill/action registries for evidence retrieval, timeline reconstruction, evidence evaluation, ontology engineering, intelligence packs, timeline rebuilds, and missing/conflict detection.
- Snapshot file monitor that turns local source changes into learning signals.
- Executable MAPE-K loop that analyzes signals, plans actions/workflows, runs AI Actions, validates artifacts, creates proposals, evaluates them, and records gate decisions.
- Dedicated Knowledge Evolution, Skill Selection, and Agent Improvement loops.
- Deterministic intent detection and reviewable improvement proposals for missing sources, low evidence, skill routing issues, workflow errors, conflicts, and judge disagreement.
- Hash-guarded Markdown memory under `.llm_kee/memory/`, with draft/review/apply commands and sandbox path checks.
- Deterministic Dreaming pipeline that reviews audit traces, produces Dream Diary records, and proposes governed memory updates.
- Deterministic mock LLM judge plus optional OpenAI judge routing with safe fallback on provider errors or missing API keys.
- Generic structured generation from caller-owned instructions and JSON Schema, with validated artifacts and generation metadata.

## Install

The repository pins Rust 1.98.0. From the repository root, run

```sh
cargo build --release --locked
./target/release/llm-kee --version
cargo run --locked --example feedback
```

The [feedback example](examples/feedback.rs) creates a temporary workspace
and reports `need_more_evidence` because the example has no connected graph.
For a local installation on your PATH, use `cargo install --path . --locked`.
Remove any old Python CLI from PATH before switching writers.

| Executable | Purpose |
| --- | --- |
| `llm-kee` | Local commands and NOX v1 NDJSON events |
| `llm-kee-rpc` | Authenticated NOX v3.5 planner and learner on loopback |
| `kee-search` | Stateless JSON worker for offline rule learning and schedule optimization |
| `llm-kee-worker` | Convert verified handoffs into atomic learning batches |
| `llm-kee-evolution-worker` | Evaluate revisions, arrange practice and freeze candidates |

Both workers accept `--once` for one cycle. Configure `NOX_V3_INTERNAL_URL`,
`NOX_KEE_TENANT_ID`, `NOX_KEE_DOMAIN` and optionally `NOX_KEE_MEMORY_BINDING`.
Give the learner only `NOX_LEARNER_TOKEN`. Give the evaluator
`NOX_EXPERIENCE_EVALUATOR_TOKEN` and a 64-digit hexadecimal `NOX_KEE_SCHEMA_HASH`.
For isolated practice or replay, pair each configured service URL with
`NOX_KEE_PRACTICE_RUNNER_TOKEN` or `NOX_KEE_MEMORY_REPLAY_TOKEN`, respectively.

### Migrating a workspace

Set `LLM_KEE_WORKSPACE` to the directory **containing** `.llm_kee/`. The default
is the current directory. Back up the workspace before switching writers.
Stop the previous processes before starting their Rust replacements. The
Rust build embeds [contracts](config/contracts.json), [record defaults and
table mappings](config/records.json) and the [default registry](config/registry.json).
It reads existing JSON records, Markdown files and operation receipts in place.
Malformed JSON is reported so it can be repaired before a write.

The Python 0.2 package and its entry points have been retired. Use the
Rust CLI or RPC API. For historical replay, check out the original pinned
revision in a separate workspace.

### Offline learning

Build with `cargo build --locked --release --bin kee-search` in this checkout.
NOX uses `tools/search_lesson.py` for JSON transport. CTOLoopRust pins
the same Rust source in `engines/kee-search` and builds it independently.
Run `bash scripts/check-kee.sh --replay` from CTOLoopRust to check source
parity and the offline reports. Both adapters reject stale or missing
binaries. The native worker
implements proposal, failure vetoes, six-rule search and three-fold optimizer
selection. Queries contain only context. No operation authorizes production.
The remaining standalone Python experiments and their tests run separately.

### Local selection for CTOLoopRust

In the LLM + RSI + HL workflow, the Rust selectors run deterministic HL
directly. Each reads one JSON request from stdin and writes one JSON reply
to stdout. Invalid requests exit nonzero without a selection. Ties and
stalls never trigger a model call or a second scoring round.

```sh
cargo build --locked --offline --bin kee-route --bin kee-screen --bin kee-duel
./target/debug/kee-route <<'JSON'
{
  "policy": "expand",
  "early": [
    [[0,0],[2,3],[3,2],[0,1],[1,0]],
    [[0,0],[2,3],[3,2],[4,4],[1,0]],
    [[9,9],[1,2],[2,1],[3,3],[0,0]],
    [[0,0],[0,0],[0,0],[0,0],[0,0]],
    [[0,0],[0,1],[0,2],[0,3],[1,1]],
    [[0,0],[2,3],[3,2],[0,1],[1,0]]
  ],
  "parent": [0,0,0,1,0,2]
}
JSON
```

The reply is `{"chosen":[[1,2],[3],[3],[0,2],[4],[1]],"demand":[]}`.
A frame contains `early` and `parent` as above. Each of six stages has five
pairs of signed integer gains and a zero-based parent index. For each
metric, count how many of the five gains are strictly smaller. Add the two
counts and rank challengers by descending sum, breaking ties by lower
index. The parent contributes to the counts and is excluded from the picks.

| Worker | Request | Result |
| --- | --- | --- |
| `kee-route` (16 KiB) | Frame fields plus optional `policy` | Six lists in `chosen` and always `"demand":[]` |
| `kee-screen` (64 KiB) | `mode`, `k` (1 or 2), `current` frame and `history` | Top `k` per stage in `chosen`, 12 `weights` and the `observed` challenger count |
| `kee-duel` (32 KiB) | `learn`, `gate`, `history` and optional `current` context | `memory`, `proposal` and settled `decisions` |

- Route policy `fixed` (default) takes one challenger. `expand` adds the
  second only on a top tie. Only `local_tie` requires and accepts `ridge`,
  a list of six non-parent indices. It takes the supplied index if it
  shares the top rank and otherwise keeps the fixed winner. Omit
  `readouts` or send `[]` for compatibility. A null value also means absent.
- Screen mode `fixed` requires `"history":[]` and returns zero weights and
  count. Mode `ridge` fits locally from two or four `{"frame":…, "late":…}`
  records. Each `late` has the shape of `early` with `null` for unobserved
  challengers. Every parent and at least one challenger across the history
  must be observed. For `local_tie`, pass the first index of each Ridge
  result as `ridge`.
- Duel contexts contain only `parent` and six `seeds`. With `learn` enabled,
  settled votes and pair credit determine the challenger. Both current
  and historical contexts reject `support`.

The selectors reject unknown fields, including `qwen`, and reject
`ask_tie`, `cascade`, `fallback`, `qwen` and `blend` as policies or modes.
Nonempty route readouts are invalid. The standalone `kee-coupled`,
`kee-pooled` and `kee-preference` research programs remain for historical
reference outside this workflow.

### Verification

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

The transport test starts a temporary loopback server with simulated NOX
and model endpoints. The optional graph integration test uses a temporary
graph and an actual Rust `llm-kg` binary. Set `LLM_KG_BIN` to its absolute
path or build the sibling `../LLM-KG` checkout, then run

```sh
cargo test --locked --test engine -- --include-ignored
```

## CLI

```bash
llm-kee stats
llm-kee feedback feedback.json
llm-kee evaluate prop_123
llm-kee apply prop_123
llm-kee skills list
llm-kee actions list
llm-kee action run generate_intelligence_pack input.json
llm-kee action list-runs
llm-kee action artifacts
llm-kee action show-artifact artifact_123
llm-kee monitor scan ./raw_sources
llm-kee monitor diff ./raw_sources
llm-kee monitor signals ./raw_sources
llm-kee workflow plan task.json
llm-kee workflow run workflow.json
llm-kee evolution history claim_123
llm-kee mape run signals.json
llm-kee mape run --from-path ./raw_sources
llm-kee mape show mape_cycle_123
llm-kee intents detect input.json
llm-kee intents list
llm-kee failures record input.json
llm-kee failures list
llm-kee improvements propose failure_123
llm-kee improvements review improvement_123 --approve
llm-kee loops knowledge run signals.json
llm-kee loops skill run task.json
llm-kee loops agent run conversation.json
llm-kee memory search "permit history"
llm-kee memory read org
llm-kee memory draft memory_draft.json
llm-kee memory apply memory_draft_123 --approve
llm-kee memory reject memory_draft_123
llm-kee dream run audit_traces.json
llm-kee dream diary dream_run_123
llm-kee dream review dream_proposal_123 --approve
```

`llm-kee apply` mutates LLM-KG only when the proposal is approved and the direct adapter is enabled. Other proposal states are rejected before apply.

Memory writes are intentionally proposal-first. `memory apply` checks the target Markdown file hash before writing and rejects stale drafts when another process has changed the file. Dreaming generates proposals and diaries; it does not automatically apply high-risk memory updates.

## NOX Runtime Protocol

MAPE-K, knowledge/skill/agent loops, failure recording, memory recall and Dreaming support NOX RuntimeEvent v1 NDJSON:

```bash
llm-kee --event-stream --runtime-context runtime-command.json mape run signals.json
llm-kee --event-stream --runtime-context runtime-command.json loops knowledge run signals.json
```

MAPE-K emits monitor, analyze, plan, execute and knowledge progress events. Receipts under `.llm_kee/operations/` ensure retries do not duplicate cycles, proposals or artifacts. Learning signals keep NOX, CLAW and KG references plus the input hash, while evidence and long-term knowledge remain in their owning engines.

Example `feedback.json`:

```json
{
  "target_type": "claim",
  "target_id": "claim_123",
  "feedback_type": "correction",
  "old_value": {"text": "A requires B"},
  "new_value": {"text": "A requires C", "evidence_ids": ["ev_1"]},
  "comment": "The cited source names C, not B."
}
```

## AI Action Examples

AI Actions are generated from governed knowledge signals, not from free-form model intent. In a real estate or city-planning workflow, those signals usually come from LLM-KG: evidence gaps, conflicting claims, low confidence facts, source updates, or reasoning traces that should become repeatable review work.

Example product scenarios:

- `generate_intelligence_pack`: create a source-linked project intelligence packet with verified facts, open source gaps, review questions, and citation-backed notes.
- `rebuild_timeline`: reconstruct a public-record chronology from dated claims and evidence without treating it as a statutory deadline tracker.
- `detect_missing_or_conflicting_information`: flag missing zoning/APN/application sources or conflicting project facts, then produce planner review questions instead of official determinations.

For a housing project, an action can look like:

```json
{
  "action_type": "detect_missing_or_conflicting_information",
  "target_type": "project",
  "target_id": "3980-el-camino-real",
  "reason": "The plan set supports the unit count, but zoning/APN baseline evidence is still incomplete.",
  "evidence_ids": ["ev_001"],
  "allowed_output": "planner_review_note",
  "requires_human_approval": true
}
```

The expected output is an auditable artifact: what triggered the action, which evidence was used, what review question was produced, and whether a proposal should be sent through the learning gate before updating LLM-KG.

List available AI Action definitions:

```bash
llm-kee actions list
```

Run the built-in examples:

```bash
llm-kee action run generate_intelligence_pack examples/actions/generate_intelligence_pack.json
llm-kee action run rebuild_timeline examples/actions/rebuild_timeline.json
llm-kee action run detect_missing_or_conflicting_information examples/actions/detect_missing_or_conflicting_information.json
```

List executed AI Action instances and inspect their artifacts:

```bash
llm-kee action list-runs
llm-kee action list-runs --type rebuild_timeline
llm-kee action artifacts
llm-kee action artifacts --run-id action_run_123
llm-kee action show-artifact artifact_123
```

Run the self-improving loop examples:

```bash
llm-kee intents detect examples/loops/intent_permit_history.json
llm-kee failures record examples/loops/failure_missing_source.json
llm-kee loops knowledge run examples/loops/knowledge_signals.json
llm-kee loops skill run examples/loops/skill_timeline_task.json
llm-kee loops agent run examples/loops/agent_improvement_conversation.json
```

## Rust API

`llm_kee::Engine::open(path)` creates a standalone engine with defaults.
Use `Engine::new(llm_kee::settings()?)` to load TOML and environment overrides.
Records use `serde_json::Value`. The engine applies defaults and validates
records against the embedded schemas before saving them.

```rust
use llm_kee::Engine;
use serde_json::json;

fn main() -> anyhow::Result<()> {
    let engine = Engine::new(llm_kee::settings()?)?;
    let workflow = engine.workflow(&json!({
        "task_type": "timeline_reconstruction",
        "target_id": "claim_123"
    }))?;
    let run = engine.run_workflow(workflow)?;
    println!("{}", run["id"]);
    Ok(())
}
```

Use `Engine::feedback` and `Engine::evaluate` for proposal screening.
`Engine::review` records an explicit decision. Only standalone mode can
approve a graph proposal locally or apply a memory draft. For NOX experience
contracts, use [the experience module](src/experience.rs) and its
[reference lifecycle test](tests/experience.rs).

## Environment

- `LLM_KEE_WORKSPACE`: storage workspace; defaults to current directory.
- `LLM_KEE_CONFIG`: optional path to a TOML config file; defaults to `<workspace>/llm_kee.toml`.
- `LLM_KEE_KG_ENABLE_DIRECT_ADAPTER`: set to `true` to enable direct LLM-KG apply.
- `LLM_KG_WORKSPACE`: LLM-KG workspace used by the direct adapter.
- `LLM_KG_BIN` selects an explicit Rust LLM-KG executable. Otherwise KEE checks `LLM_KG_PROJECT_PATH/target/release`, then `target/debug`, then PATH.
- `LLM_KEE_GENERATION_PROVIDER` selects `openai` or `gemini`. Configure `LLM_KEE_GENERATION_MODEL` and `OPENAI_API_KEY` for OpenAI, or `GEMINI_MODEL` and `GEMINI_API_KEY` for Gemini.
- `LLM_KEE_REQUIRE_LLM=true` disables the caller-provided demo output fallback.

## Evaluation Config

Copy `config/llm_kee.toml.example` to `llm_kee.toml` to configure evaluators:

```toml
[kg]
enable_direct_adapter = false
workspace = "../LLM-KG"
project_path = "../LLM-KG"

[skills]
register_defaults = true

[actions]
register_defaults = true

[workflows]
record_step_outputs = true

[mape]
enabled = true

[evolution]
enabled = true
require_evidence_for_versions = false

[intent]
register_defaults = true
detector_provider = "deterministic"

[failures]
enabled = true

[improvements]
enabled = true
require_review = true

[loops]
knowledge_enabled = true
skill_enabled = true
agent_enabled = true

[evaluation]
enable_rule_engine = true
enable_evidence_checker = true
enable_conflict_checker = true
enable_behavior_signal = true
min_llm_judge_agreement = 0.67

[[evaluation.judges]]
name = "openai_judge"
provider = "mock"
model = "gpt-4.1-mini"
enabled = true
weight = 1.0
api_key_env = "OPENAI_API_KEY"

[[evaluation.judges]]
name = "anthropic_judge"
provider = "mock"
model = "claude-3-5-sonnet"
enabled = true
weight = 1.0
```

Use `provider = "mock"` for deterministic offline judgments. Set
`provider = "openai"` and `api_key_env = "OPENAI_API_KEY"` for an OpenAI
judge. The Rust HTTP client records a review concern on missing credentials
or provider errors. Gemini is available for structured generation. Only mock
and OpenAI providers implement the judge interface.

## Persistent NOX Runtime v3.5 RPC

```bash
NOX_ENGINE_RPC_TOKEN='<random-secret-at-least-32-characters>' \
  llm-kee-rpc --host 127.0.0.1 --port 7403 --workspace /srv/nox/engines/kee
```

The service accepts only `planner/plan` and proposal-only `learner/propose`.
Planner requests require a one-use loopback NOX model-gateway token. The
token stays local to that request and is never put into process environment
variables or stored in a receipt. KEE cannot receive executor permits or
activate its own memory proposals.
