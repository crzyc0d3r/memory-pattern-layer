# memory-pattern-layer

A pattern recognition layer for agent memory, built as a small, fully offline,
dependency-free Python project.

Every agent memory system today solves the same problem: store facts, retrieve
the right ones at query time. The part that is usually missing is **pattern
recognition** — the structure that spans facts.

The demo scenario makes the gap concrete. A project-management assistant reads
status updates from three engineers over one week:

- **Alice (Monday):** the API migration is blocked, waiting on the auth
  service refactor, which the backend team owns.
- **Bob (Wednesday):** the payments integration is stalled — also waiting on
  the auth service refactor.
- **Clara (Friday):** the checkout flow cannot move forward because the
  payments integration is not ready; that work belongs to Bob.

Every fact is accurate and individually retrievable. What the store does not
contain is the shape those facts form together: *all three blockers trace back
to a single delayed task.* Clara never even mentions the auth service — her
update is two hops away from the actual cause, so keyword rules ("flag any
task three people name") and retrieval tuning both miss it. A memory system
like this remembers everything and understands nothing.

This project implements the missing layer as a two-stage pipeline in which a
deterministic algorithm does the pattern *detection* and prose generation is
the only part that may involve a model:

1. **Signature reduction.** Every active fact is reduced to a signature: the
   pair of entities it connects. Each episode (conversation) becomes the set
   of signatures it referenced.
2. **Episode graph.** The perspective flips: conversations become nodes, and
   two conversations are linked when they share a signature. Connected
   components of this graph are clusters of episodes that reference the same
   relationships between the same entities. Alice's and Clara's updates share
   no entity at all, yet land in the same cluster because Bob's update touches
   both sides and bridges them. No embeddings, no semantic similarity, no ML —
   pure graph topology. (Embedding clustering would just group everything
   "about engineering.")
3. **Chain analysis.** Inside each cluster the dependency edges are walked to
   their sink — the root blocker — along with who waits on it directly, what
   is blocked downstream, and who owns it.
4. **Summarization.** The detected structure is rendered as a durable,
   evidence-backed **observation** (a name plus a summary such as *"the auth
   service refactor is the root blocker in a dependency chain affecting three
   workstreams... unblocking it clears all three"*). Offline this is a
   deterministic template; with `--live` it is a single constrained LLM call
   that receives only the cluster's entities, chronological episodes, and
   relationship types. The model never decides what gets grouped.

Observations are **read-only** and follow the evidence: new conversations that
fit an existing observation regenerate it with merged evidence, contradicting
evidence retires it, and the graph always reflects the current state of what
is known. The demo's second week shows the full lifecycle — the backend team
ships the refactor, the old observation retires, and the pattern reforms
around what is actually blocking work now.

The design is modeled on the Observations context type of the Zep memory
platform and its open-source temporal knowledge graph, Graphiti:

- Graphiti (open source): <https://github.com/getzep/graphiti>
- Observations documentation: <https://help.getzep.com/observations>
- Zep: <https://www.getzep.com/>

This repository is a self-contained re-implementation of the *idea* for study:
in-memory, deterministic, and runnable with zero keys.

## Code map

| File | Responsibility |
| --- | --- |
| `main.py` | CLI entry point; picks the offline template or `--live` LLM summarizer and runs the demo. |
| `pattern_layer/models.py` | Core data model: `Entity`, `Fact` (timestamped, deduplicated edges), `Episode`, `Signature` (order-insensitive entity pair), `Observation`, plus prose helpers. |
| `pattern_layer/extract.py` | Deterministic episode → facts extraction: entity registry, relation rules, and `InvalidateWhere` matchers for contradicting evidence. |
| `pattern_layer/graph.py` | `KnowledgeGraph`: ingestion with dedup and invalidation, per-episode signature sets, entity summaries, and the lexical retrieval baseline. |
| `pattern_layer/cluster.py` | Stage 1 of pattern detection: episode graph + union-find connected components (`detect_clusters`). |
| `pattern_layer/observe.py` | `ObservationEngine`: chain analysis (root blocker, direct/downstream waiters, owner) and the observation lifecycle (create / regenerate / retire). |
| `pattern_layer/summarize.py` | Stage 2: `TemplateSummarizer` (offline, deterministic) and `LLMSummarizer` (one constrained OpenAI-compatible call per cluster). |
| `pattern_layer/sdk.py` | `PatternLayerClient` — an in-process facade mirroring the upstream SDK retrieval surface (`graph.observation.get_by_graph_id`, `graph.observation.get`, `graph.search(scope="observations")`). |
| `pattern_layer/context.py` | Context assembly (facts + entity summaries + observations) and the with/without-observations answer comparison. |
| `pattern_layer/scenario.py` | The demo data: week-one updates, Bob's follow-up (regeneration), week-two updates (retirement + new pattern). |
| `pattern_layer/demo.py` | The staged end-to-end walkthrough printed by `main.py`. |
| `tests/test_pipeline.py` | Stdlib `unittest` suite covering extraction, signatures, clustering, lifecycle, and the SDK facade. |

## Architecture

```mermaid
flowchart TD
    E[Episodes<br/>raw status updates] -->|rule-based extraction| G[(Knowledge graph<br/>entities + facts + episodes)]
    G -->|lexical search| B[Retrieval baseline<br/>right facts, no structure]
    G -->|reduce facts to signatures| S[Per-episode signature sets]
    S --> EG[Episode graph<br/>episodes = nodes<br/>shared signatures = edges]
    EG -->|union-find| CC[Connected components]
    CC -->|walk WAITS_ON chain| AN[Chain analysis<br/>root blocker, waiters, owner]
    AN --> SUM{Summarizer}
    SUM -->|offline default| T[Template<br/>deterministic]
    SUM -->|--live + OPENAI_API_KEY| L[One constrained LLM call]
    T --> O[Observations<br/>durable, evidence-backed,<br/>read-only]
    L --> O
    O --> CTX[Context assembly / SDK facade]
    B --> CTX
    CTX --> A[Agent answer:<br/>action, not just description]
    G -.->|new or contradicting evidence| O
```

## Running it

Requires Python 3.9+. No packages to install.

```bash
python main.py            # full offline demo (deterministic, no keys needed)
python -m unittest discover -s tests -v    # test suite
```

Optional live mode — identical pipeline, but observation prose is written by
an OpenAI-compatible model:

```bash
export OPENAI_API_KEY=sk-...        # placeholder; never commit real keys
export OPENAI_MODEL=gpt-4o-mini     # optional
export OPENAI_BASE_URL=https://api.openai.com/v1   # optional
python main.py --live
```

If the key is missing or the call fails, the run warns and falls back to the
offline template summarizer, so the project always works without credentials.

## What the demo prints

1. **Ingestion** — each update becomes entities and timestamped facts (with
   dedup and provenance).
2. **Retrieval baseline** — "what is blocking the team" returns six accurate
   facts and zero structure.
3. **Signature reduction** — each episode as its set of entity pairs.
4. **Episode graph** — shared signatures link 1↔2 and 2↔3; episodes 1 and 3
   share nothing yet join the same component through the bridge.
5. **Observation** — name, summary, and the evidence behind it.
6. **Same query, same data** — the agent's answer without vs. with the layer.
7. **SDK-style retrieval** — list, fetch by UUID, and scoped search.
8. **Week two** — regeneration and retirement as the evidence changes.
