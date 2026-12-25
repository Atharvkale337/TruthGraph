# TRUTHGRAPH

**Catches AI answers that are wrong, and answers that became wrong when the docs changed.**

![TRUTHGRAPH Drift & Review Inbox](docs/images/drift-inbox.png)

Normal RAG updates its vector database when documentation changes, but every answer, code snippet, and agent memory generated *before* the change stays silently wrong. **TRUTHGRAPH** verifies every claim against live GitHub docs and Wikipedia revisions at answer time (`t0`), tracks claim-level provenance, and automatically flags and repairs broken past answers when upstream sources change (`t1`).

---

## Try It in 1 Minute (Zero Docker, Zero API Keys)

```bash
python3.13 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cd frontend && npm install && npm run build && cd ..
.venv/bin/python -m truthgraph.demo
```

Open **`http://127.0.0.1:8000`** to explore pre-loaded Pydantic, FastAPI, and Wikipedia drift items, approve or dismiss candidate repairs, ask verified questions, and inspect the benchmark scorecard.

---

## Benchmark Status (Honest Numbers)

TRUTHGRAPH ships a **95-case historical-replay benchmark** (60 real Pydantic/FastAPI release transitions + 35 Wikipedia revision pairs) and a **100-claim corruption suite** with hard negatives.

### Offline Pipeline-Contract Run (`--dataset all --mode full --mock`)

> **Important caveat:** The table below uses deterministic scripted LLM responses, a lexical `MockNLIVerifier`, and `HashFakeEmbeddingProvider`. It verifies the **pipeline, diffing, lineage, noise filtering, lazy classification, and relative LLM call savings** — it is **not** a substitute for real DeBERTa + Gemini accuracy. In particular, the lexical stand-in scores `50/50` on fake/swapped claims and `25/25` on code claims, but only `1/25` on `true_paraphrase` claims. Run `--mode full` with `.[ml]` weights and your own LLM key in `.env` for live model scores.

| Baseline | t1 Precision | t1 Recall | t1 F1 (95% CI) | Noise FPR | Repair Acc | t1 LLM Calls | Est. t1 Cost* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Plain RAG** | 0.000 | 0.000 | 0.000 `[0.000, 0.000]` | 0.0% | 43.2% | 0 | \$0.000000 |
| **Brute-Force LLM** | 1.000 | 1.000 | 1.000 `[1.000, 1.000]` | 0.0% | 97.9% | 149 | \$0.028513 |
| **Citation-Lineage Only** | 0.561 | 0.593 | 0.577 `[0.462, 0.677]` | 100.0% | 74.7% | 57 | \$0.019578 |
| **TRUTHGRAPH Full** | **1.000** | **0.963** | **0.981** `[0.947, 1.000]` | **0.0%** | **97.6%** | **74** | **\$0.020314** |

*\*Estimated at `gemini-2.5-flash` pricing (`$0.30/1M` input, `$2.50/1M` output); 1,000-resample bootstrap CIs, seed `42`.*

* **50.3% fewer t1 LLM calls** than Brute-Force LLM (`74` vs `149`).
* **0.0% false positives on typo edits and heading moves/splits** (vs `100.0%` on Citation-Lineage Only).
* **100% recall on `new_addition` (16/16) and `retroactive_correction` (6/6)** (vs `0%` on Citation-Lineage Only).
* **Lazy `evolution vs correction` classifier:** `12/12` on historical cases, `0` LLM calls wasted on `current_state` answers.

Run live scoring with real DeBERTa-v3 + Gemini/OpenAI/Ollama:

```bash
.venv/bin/pip install -e ".[ml]"
cp .env.example .env   # add GEMINI_API_KEY (or OPENAI_API_KEY / OLLAMA_BASE_URL)
.venv/bin/python -m evals.runner --dataset all --mode full
```

---

## Use as an MCP Server (Antigravity / Claude Code / Cursor)

TRUTHGRAPH exposes 3 stdio MCP tools — `ask_verified`, `verify_claims`, and strictly read-only `list_stale_answers`:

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

Companion agent skill: [skills/truthgraph/SKILL.md](skills/truthgraph/SKILL.md).

---

## More Views

| Tracked Sources (`GitHub docs` + `Wikipedia`) | Benchmark Scorecard |
| :---: | :---: |
| ![Tracked Sources](docs/images/sources.png) | ![Benchmark Scorecard](docs/images/benchmark-scorecard.png) |

---

## How It Works Under the Hood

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
                                Batched Tokenizer-Windowed                      ▼
                                Local DeBERTa NLI + Margin          Whole-Evidence Re-Check +
                                + Symbol/Numeric Checks             Lazy Evolution/Correction +
                                  ├─ Pass ──► Save Answer,          Deprecation Cue Escalation
                                  │           Provenance &            ├─ Still valid ──► Skip ($0)
                                  │           Claim Vectors           └─ Flipped ──► Verified Repair
                                  └─ Fail ──► 1 Scoped Retry                         ├─ Pass ──► Repaired
                                              or Block / Review                      └─ Fail ──► Needs Review
```

### Technical Details
* **Data Engineering:** Pluggable `SourceConnector` (`GitHubDocsConnector` + `WikipediaConnector` with CC BY-SA 4.0 attribution), atomic `is_current` swaps, dedicated-connection `pg_try_advisory_lock`, rename/move/split/merge diff engine, zero-LLM deterministic entity extraction, and `sync_runs` telemetry.
* **AI Verification:** Postgres FTS + `pgvector` Hybrid Retrieval (RRF `k=60`), batched DeBERTa-v3 NLI (`score_pairs`) with real subword-tokenizer chunking (`512` token cap) and early stopping, contradiction-dominance margin (`0.15`) to prevent paraphrase over-blocking, deterministic code-symbol/numeric checks, re-derived evidence provenance, and strict `<source_document>` prompt-injection delimiters.
* **Lifecycle & Temporal Scope:** DB-enforced 7-state machine (`verified`, `verified_override`, `stale`, `needs_review`, `blocked`, `superseded`, `archived`). Models **document/snapshot valid time (`published_at`)** and **system ingestion time (`ingested_at`)** — not prose-extracted event effective dates.

---

## Full Production Stack (PostgreSQL + `pgvector`)

```bash
docker compose up -d                    # PostgreSQL 16 + pgvector on 127.0.0.1:5432
.venv/bin/alembic upgrade head          # Apply schema migrations
.venv/bin/uvicorn truthgraph.api.app:app --host 127.0.0.1 --port 8000 --reload
cd frontend && npm run dev              # Vite UI on http://localhost:5173
```

## Verification & Security Gate

```bash
.venv/bin/python .agents/scripts/security_gate.py --full
.venv/bin/pytest -q
.venv/bin/ruff check src tests evals alembic .agents/scripts/security_gate.py
cd frontend && npm test -- --run && npm run build
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines and good first issues. Licensed under [MIT](LICENSE).
