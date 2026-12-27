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

## Benchmark Results (Real Models)

Measured locally on a MacBook Air (CPU) using **`gemini-2.5-flash`**, **`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`**, and **`BAAI/bge-small-en-v1.5`** on the curated historical replay snapshots (`--dataset all --mode smoke --fixture-snapshots`: **100 `t0` claims** + **20 `t1` smoke replay cases** across Pydantic, FastAPI, and 5 Wikipedia pages). Full report: [docs/benchmark-scorecard-live.md](docs/benchmark-scorecard-live.md).

### 1. Hallucination Detection (`t0`, 100-claim corruption suite)

| Claim Type | Correct | Total | Accuracy |
| :--- | ---: | ---: | ---: |
| Fake / swapped claims (`invented_symbol`, `flag_swap`, `numeric_swap`, `partial_truth`, `wrong_version`) | 50 | 50 | **100.0%** |
| Valid code claims (`supported_code_claim`) | 25 | 25 | **100.0%** |
| Reworded true claims (`true_paraphrase`) | 25 | 25 | **100.0%** |
| **Overall (`Precision` / `Recall` / `F1`)** | **100** | **100** | **1.000 / 1.000 / 1.000** |

* **False-premise probes caught:** `4 / 4`
* **Local DeBERTa NLI latency (MacBook Air CPU):** p50 **`161.8 ms`**, p95 **`216.4 ms`**

### 2. Drift Detection & Cost (`t1`, 20 live smoke cases, 4 baselines)

| Baseline | t1 Precision | t1 Recall | t1 F1 (95% CI) | Noise FPR | Repair Acc | t1 LLM Calls | t1 Cost* | NLI p50 / p95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Plain RAG** | 0.000 | 0.000 | 0.000 `[0.000, 0.000]` | 0.0% | 45.0% | 0 | \$0.000000 | — |
| **Brute-Force LLM** | 1.000 | 0.818 | 0.900 `[0.714, 1.000]` | 0.0% | 80.0% | 29 | \$0.010028 | 239.9 / 543.9 ms |
| **Citation-Lineage Only** | 0.444 | 0.364 | 0.400 `[0.111, 0.640]` | 100.0% | 76.5% | 9 | \$0.004919 | 224.5 / 332.2 ms |
| **TRUTHGRAPH Full** | **1.000** | **0.636** | **0.778** `[0.500, 0.947]` | **0.0%** | **78.6%** | **11** | **\$0.005295** | **206.7 / 251.2 ms** |

*\*Measured from Gemini `provider_usage_metadata` at `$0.30/1M` input and `$2.50/1M` output; 1,000-resample bootstrap CIs, seed `42`.*

**Where TRUTHGRAPH wins:**
* **62% fewer `t1` LLM calls** (`11` vs `29`) and **47% lower LLM cost** than Brute-Force LLM, with **1.000 precision** and **0.0% noise false positives** on typo edits and heading moves/splits (vs `100.0%` on Citation-Lineage Only).
* **1.000 F1 on Wikipedia** (`8/8` cases, beating Brute-Force's `0.750` by catching `2/2` `retroactive_correction` cases via the lazy `evolution vs correction` classifier: `4/4` on historical cases, `0` wasted calls on `current_state`).

**Where it loses (honest trade-off):**
* Lower recall on GitHub code-API `deprecation_rename` (`0/2`) and `breaking_api` (`1/2`) compared to Brute-Force LLM (`1.000` recall on GitHub), because local DeBERTa-v3 NLI is conservative when an updated API section stays lexically close to the deprecated signature. Improving code-deprecation escalation is tracked in [CONTRIBUTING.md](CONTRIBUTING.md).

Reproduce locally with real DeBERTa-v3 + Gemini/OpenAI/Ollama:

```bash
.venv/bin/pip install -e ".[ml]"
cp .env.example .env   # add GEMINI_API_KEY (or OPENAI_API_KEY / OLLAMA_BASE_URL)
.venv/bin/python -m evals.runner --dataset all --mode smoke --fixture-snapshots
# Full 95-case live run (slower on free-tier RPM limits):
.venv/bin/python -m evals.runner --dataset all --mode full --fixture-snapshots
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
