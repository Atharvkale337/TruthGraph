# TRUTHGRAPH

**Continuous AI Answer Integrity, Hallucination Detection, and Live Drift Engine**

Standard RAG systems fail in two ways: models hallucinate unsupported parameters or facts at answer time (`t0`), and updating a vector store never fixes previously generated answers, code snippets, or agent memories when upstream sources change (`t1`).

**TRUTHGRAPH** unifies both problems into one **Continuous Claim Verification** pipeline over live public **GitHub documentation** (`GitHubDocsConnector`) and **Wikipedia revisions** (`WikipediaConnector`) — with zero manual file uploads:

1. **At answer time (`t0`):** Decomposes draft answers into self-contained atomic claims and code assertions, verifies every claim against *all* retrieved sections using a local windowed NLI model (`DeBERTa-v3`) plus deterministic code-symbol/numeric checks, re-derives provenance edges without trusting LLM citations, and fails closed on errors.
2. **After upstream updates (`t1`):** Syncs new releases/revisions atomically, detects heading renames, moves, splits, merges, and typo noise, traces affected answers via citation lineage and claim-embedding vector search, lazily classifies `evolution` vs. `correction` only when historical answers are touched, filters unaffected claims locally first, and runs verified auto-repair with a strict human-review fallback.

---

## Dashboard Preview

### Drift & Review Inbox
Side-by-side Original vs. Candidate/Auto-Repaired diffs across live GitHub releases (`pydantic/pydantic`, `fastapi/fastapi`) and Wikipedia revisions (`Nvidia`), with human-in-the-loop **Approve candidate**, **Keep original**, and **Archive** controls.

![TRUTHGRAPH Drift & Review Inbox](docs/images/drift-inbox.png)

### Tracked Sources (GitHub Docs + Wikipedia)
Source-agnostic connector management with live sync triggers, version tracking, and `impact_status` observability.

![TRUTHGRAPH Tracked Sources](docs/images/sources.png)

### Benchmark Scorecard (95-Case Historical Replay)
4-baseline comparison with 95% bootstrap confidence intervals, per-dataset breakdown (`GitHub docs` + `Wikipedia`), and lazy change-classifier accuracy.

![TRUTHGRAPH Benchmark Scorecard](docs/images/benchmark-scorecard.png)

---

## Benchmark Results (95-Case Historical Replay)

Measured via `.venv/bin/python -m evals.runner --dataset all --mode full --mock` across **60 GitHub release-transition cases** (`pydantic/pydantic` + `fastapi/fastapi`) and **35 Wikipedia revision cases** (15 public companies, CC BY-SA 4.0) plus a **100-claim corruption suite** with hard negatives (1,000-resample 95% bootstrap CIs, seed `42`).

> **Note on offline `--mock` mode:** Uses deterministic scripted LLM responses, lexical `MockNLIVerifier`, and `HashFakeEmbeddingProvider` to validate pipeline contracts, noise filtering, Path-2 recall, lazy classification, and relative LLM call savings without API spend. Run `--mode full` with `GEMINI_API_KEY` + `.[ml]` extras for live DeBERTa/Gemini scoring.

### t1 Drift Detection & Cost Comparison (All 95 Cases)

| Baseline | Precision | Recall | F1 (95% CI) | Noise FPR | Repair Acc | t1 LLM Calls | t1 Cost (USD*) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Plain RAG** | 0.000 | 0.000 | 0.000 `[0.000, 0.000]` | 0.0% | 43.2% | 0 | \$0.000000 |
| **Brute-Force LLM** | 1.000 | 1.000 | 1.000 `[1.000, 1.000]` | 0.0% | 97.9% | 149 | \$0.028513 |
| **Citation-Lineage Only** | 0.561 | 0.593 | 0.577 `[0.462, 0.677]` | 100.0% | 74.7% | 57 | \$0.019578 |
| **TRUTHGRAPH Full** | **1.000** | **0.963** | **0.981** `[0.947, 1.000]` | **0.0%** | **97.6%** | **74** | **\$0.020314** |

*\*Estimated at `gemini-2.5-flash` rates (`$0.30/1M` input, `$2.50/1M` output).*

* **50.3% fewer t1 LLM calls** than Brute-Force LLM (`74` vs `149`) while achieving `1.000` precision and `0.981` F1.
* **0.0% false-positive rate on typo noise & heading moves/splits** (vs `100.0%` on Citation-Lineage Only).
* **100% recall on `new_addition` (16/16) and `retroactive_correction` (6/6)** (vs `0%` on Citation-Lineage Only).
* **Lazy `evolution vs correction` classifier:** `100.0%` accuracy (`12/12` historical cases, `0` wasted LLM calls on `current_state` answers).
* **t0 Hallucination Suite (100 claims + 4 false-premise probes):** `1.000` recall (`100%` catch across invented symbols, wrong versions, numeric/flag swaps, and partial truths; `4/4` false-premise probes caught).

---

## System Flow

```text
[1. LIVE SYNC]                  [2. ASK & CATCH LIES (t0)]          [3. DRIFT & AUTO-FIX (t1)]
GitHub Docs / Wikipedia API     REST API / MCP Skill                New Release / Edit Arrives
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
                                  ├─ Pass ──► Save Answer,          Lazy Evolution/Correction +
                                  │           Provenance &          Deprecation Cue Escalation
                                  │           Claim Vectors           ├─ Still valid ──► Skip ($0)
                                  └─ Fail ──► 1 Scoped Retry          └─ Flipped ──► Verified Repair
                                              or Block / Review                      ├─ Pass ──► Repaired
                                                                                     └─ Fail ──► Needs Review
```

---

## Key Capabilities

| Area | What Is Implemented |
| :--- | :--- |
| **Data Engineering** | Pluggable `SourceConnector` (`GitHubDocsConnector` + `WikipediaConnector` with CC BY-SA 4.0 attribution), single-transaction atomic `is_current` swaps, dedicated-connection `pg_try_advisory_lock`, rename/move/split/merge diff engine, zero-LLM deterministic entity extraction, `sync_runs` telemetry, and safe embedding retention pruning. |
| **AI / ML Verification** | Postgres FTS + `pgvector` Hybrid Retrieval (RRF `k=60`), 300-token overlapping NLI windowing (`DeBERTa-v3-base-mnli-fever-anli`, `truncation="only_first"`), deterministic code-symbol/numeric checks on both `code_assertion` and `verifiable_fact`, version-scoped conflict detection, escaped `<source_document>` prompt-injection delimiters, and schema-locked repair slots. |
| **Change Impact & Lifecycle** | Whole-evidence-set re-evaluation, intra-source Path-2 claim-embedding + entity matching, lazy `evolution vs correction` historical classifier, lifecycle-cue escalation (`deprecated`, `removed`, `replaced by`, `stepped down`), resumable `impact_status` jobs, and a DB-enforced 7-state machine (`verified`, `verified_override`, `stale`, `needs_review`, `blocked`, `superseded`, `archived`). |
| **Interfaces & Tooling** | FastAPI REST API, thin 3-tool stdio MCP server (`ask_verified`, `verify_claims`, strictly read-only `list_stale_answers`) + companion `skills/truthgraph/SKILL.md`, 4-view React + Tailwind dashboard (**Drift inbox**, **Verified ask**, **Sources**, **Benchmark scorecard**), plus 5 repository specialist subagents and an automated post-change security gate (`.agents/`). |

---

## Temporal Scope

TRUTHGRAPH models **document/snapshot valid time (`published_at`)** and **system ingestion time (`ingested_at`)** — **not** fine-grained real-world fact effective dates extracted from prose. Explicit `as_of_version` queries force `temporal_intent="as_of_version"` and pin retrieval and repair against the requested release tag rather than silently mixing versions.

---

## Quickstart

### 1. Start PostgreSQL + `pgvector`

```bash
docker compose up -d
```

PostgreSQL binds strictly to `127.0.0.1:5432`.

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

### 3. Start the FastAPI backend & React dashboard

```bash
# Terminal 1 — FastAPI backend
.venv/bin/uvicorn truthgraph.api.app:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — React dashboard (http://localhost:5173)
cd frontend && npm install && npm run dev
```

### 4. Connect the MCP server (Antigravity / Claude Code / Cursor)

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

### 5. Run Benchmarks, Tests & Security Gate

```bash
# 95-case offline benchmark (GitHub 60 + Wikipedia 35)
.venv/bin/python -m evals.runner --dataset all --mode full --mock

# Security gate + full Python & frontend verification
.venv/bin/python .agents/scripts/security_gate.py --full
.venv/bin/pytest -q
.venv/bin/ruff check src tests evals alembic .agents/scripts/security_gate.py
cd frontend && npm test -- --run && npm run build
```

## License

MIT — see [LICENSE](LICENSE).
