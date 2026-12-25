# TRUTHGRAPH

**Continuous AI Answer Integrity, Hallucination Detection, and Documentation Drift Engine**

Standard RAG systems fail in two ways: models hallucinate unsupported parameters or facts at answer time (`t0`), and updating a vector store never fixes previously generated answers, code snippets, or agent memories when upstream documentation changes (`t1`).

**TRUTHGRAPH** solves both with one unified **Continuous Claim Verification** pipeline over live public GitHub documentation (no manual file uploads):

1. **At answer time (`t0`):** Decomposes draft answers into self-contained atomic claims and code assertions, verifies every claim against *all* retrieved sections using a local windowed NLI model (`DeBERTa-v3`) plus deterministic code-symbol/numeric checks, re-derives provenance edges without trusting LLM citations, and fails closed on errors.
2. **After upstream updates (`t1`):** Syncs new GitHub releases atomically, detects heading renames, moves, splits, merges, and typo noise, traces affected answers via citation lineage and claim-embedding vector search, filters unaffected claims locally first, and runs verified auto-repair with a strict human-review fallback.

---

## System Flow

```text
[1. LIVE SYNC]                  [2. ASK & CATCH LIES (t0)]          [3. DRIFT & AUTO-FIX (t1)]
GitHub Releases & Docs          REST API / MCP Skill                New Release Arrives
        │                                  │                                    │
        ▼                                  ▼                                    ▼
Atomic Transaction +            Hybrid RRF Retrieval                Rename/Split/Noise Diffing
Postgres Advisory Lock          (Postgres FTS + pgvector)                       │
        │                                  │                                    ▼
        ▼                                  ▼                        Candidate Discovery:
Store Versioned Sections        LLM Draft + Self-Contained          • Path 1: Citation lineage
(text, hash, tsv,               Atomic Claims & Code Symbols        • Path 2: Claim vectors +
 384d BGE vectors,                         │                          entity overlap (intra-source)
 zero-LLM symbols)                         ▼                                    │
                                Windowed Local DeBERTa NLI                      ▼
                                + Symbol/Numeric Checks             Whole-Evidence Re-Check +
                                  ├─ Pass ──► Save Answer,          Deprecation Cue Escalation
                                  │           Provenance &            ├─ Still valid ──► Skip ($0)
                                  │           Claim Vectors           └─ Flipped ──► Verified Repair
                                  └─ Fail ──► 1 Scoped Retry                         ├─ Pass ──► Repaired
                                              or Block / Review                      └─ Fail ──► Needs Review
```

---

## Key Capabilities

| Area | What Is Implemented |
| :--- | :--- |
| **Data Engineering** | Source-agnostic `SourceConnector` (`GitHubDocsConnector`), single-transaction atomic `is_current` swaps, dedicated-connection `pg_try_advisory_lock` per source, rename/move/split/merge diff engine, zero-LLM deterministic entity extraction, `sync_runs` telemetry, and safe embedding retention pruning. |
| **AI / ML Verification** | Postgres FTS + `pgvector` Hybrid Retrieval (RRF `k=60`), 300-token overlapping NLI windowing (`DeBERTa-v3-base-mnli-fever-anli`, `truncation="only_first"`), deterministic code-symbol and numeric verification, version-scoped conflict detection, escaped `<source_document>` prompt-injection delimiters, and schema-locked repair slots. |
| **Change Impact & Lifecycle** | Whole-evidence-set re-evaluation, intra-source Path-2 claim-embedding + entity search, lifecycle-cue escalation (`deprecated`, `removed`, `replaced by`, `renamed to`), resumable `impact_status` jobs, and a DB-enforced 7-state machine (`verified`, `verified_override`, `stale`, `needs_review`, `blocked`, `superseded`, `archived`). |
| **Evaluation Benchmark** | 60 curated real Pydantic/FastAPI release-transition replay cases (20 dev / 40 test, 12 CI smoke) + 100-claim corruption suite with hard negatives, comparing 4 baselines (`plain_rag`, fair `brute_force_llm`, `citation_lineage_only`, `truthgraph_full`) with 95% bootstrap CIs, deterministic gold-fact grading, API token/USD cost, and local NLI latency/RAM. |
| **Interfaces & Tooling** | FastAPI REST API, thin 3-tool stdio MCP server (`ask_verified`, `verify_claims`, strictly read-only `list_stale_answers`) + companion `skills/truthgraph/SKILL.md`, 2-view React + Tailwind dashboard (**Drift & Review Inbox** + **Benchmark Scorecard**), plus 5 repository subagents and an automated post-change security gate (`.agents/`). |

---

## Temporal Scope

v1.0 models **document/snapshot valid time (`published_at`)** and **system ingestion time (`ingested_at`)** — **not** fine-grained real-world fact effective dates extracted from prose. Explicit `as_of_version` queries force `temporal_intent="as_of_version"` and pin retrieval and repair against the requested release tag rather than silently mixing versions.

---

## Repository Layout

- `src/truthgraph/connectors/` — `SourceConnector` protocol and hardened `GitHubDocsConnector` (HTTPS-only auth, host allowlisting, `max_pages` cap, heading-based Markdown splitter).
- `src/truthgraph/ingestion/` — atomic advisory-locked sync, rename/move/split/merge diffing, noise filter, zero-LLM entity extraction.
- `src/truthgraph/retrieval/` — Postgres FTS + `pgvector` Hybrid RRF (`k=60`) retrieval.
- `src/truthgraph/ml/` — local `BAAI/bge-small-en-v1.5` embeddings and windowed `DeBERTa-v3` NLI verifier.
- `src/truthgraph/llm/` — pluggable `LLMClient` (Gemini default, OpenAI, Ollama, deterministic Fake).
- `src/truthgraph/verification/` — fail-closed `t0` gate, symbol/numeric checks, delimited prompts, `ask_verified`, `verify_draft_claims`.
- `src/truthgraph/impact/` — resumable `t1` change-impact engine, Stage-2 verified auto-repair, and human review actions (`approve_candidate`, `keep_original`, `archive_answer`).
- `src/truthgraph/api/` & `src/truthgraph/mcp_server.py` — FastAPI REST endpoints and 3-tool stdio MCP server.
- `frontend/` — 2-view React + Vite + TypeScript + Tailwind dashboard.
- `evals/` — 60-case historical replay dataset, 100-claim corruption suite, and 4-baseline evaluation runner.
- `.agents/` — specialist subagent definitions (`data-ingestion-agent`, `verification-ml-agent`, `impact-eval-agent`, `api-ui-agent`, `security-test-agent`) and automated post-change security gate hook.

---

## Quickstart

### 1. Start PostgreSQL + `pgvector`

```bash
docker compose up -d
```

PostgreSQL binds to `127.0.0.1:5432`.

### 2. Install Python dependencies and run migrations

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e ".[dev]"
# Optional: install local ML models (DeBERTa NLI + BGE embeddings)
# .venv/bin/pip install -e ".[ml]"

cp .env.example .env
# Set GEMINI_API_KEY (or OPENAI_API_KEY / OLLAMA_BASE_URL) and optional GITHUB_TOKEN

.venv/bin/alembic upgrade head
```

### 3. Start the FastAPI backend

```bash
.venv/bin/uvicorn truthgraph.api.app:app --host 127.0.0.1 --port 8000 --reload
```

### 4. Start the React dashboard

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### 5. Connect the MCP server (Antigravity / Claude Code / Cursor)

```json
{
  "mcpServers": {
    "truthgraph": {
      "command": "/path/to/truthgraph/.venv/bin/python",
      "args": ["-m", "truthgraph.mcp_server"],
      "env": {
        "DATABASE_URL": "${DATABASE_URL}",
        "LLM_PROVIDER": "gemini",
        "GEMINI_API_KEY": "${GEMINI_API_KEY}",
        "GITHUB_TOKEN": "${GITHUB_TOKEN}"
      }
    }
  }
}
```

See [skills/truthgraph/SKILL.md](skills/truthgraph/SKILL.md) for agent tool usage guidance.

### 6. Run the historical-replay benchmark

```bash
# Offline deterministic smoke benchmark (no API keys or ML weights required)
.venv/bin/python -m evals.runner --mode smoke --mock

# Full live evaluation (requires configured LLM key + .[ml] extras)
.venv/bin/python -m evals.runner --mode full
```

Results write to `evals/results/latest.json` and `evals/results/scorecard.md`, and render in the **Benchmark Scorecard** view.

---

## Verification & Security Gate

```bash
.venv/bin/python .agents/scripts/security_gate.py --full
.venv/bin/pytest -q
.venv/bin/ruff check src tests evals alembic .agents/scripts/security_gate.py
cd frontend && npm test -- --run && npm run build
```

---

## Roadmap (v1.1)

- Pluggable `WikipediaConnector` (Wikimedia Revision API with CC BY-SA attribution) proving source-agnostic architecture without modifying core verification or impact logic.
- 35-case Wikipedia historical-replay extension + lazy per-diff `evolution vs correction` classifier.
- Sources/Section-Diff Explorer and interactive Verified Ask dashboard views + optional webhook alert digest.

## License

MIT — see [LICENSE](LICENSE).
