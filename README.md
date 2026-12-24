# TRUTHGRAPH v1.0

TRUTHGRAPH is a continuous claim-verification, change-impact, and provenance engine over versioned public documentation. It grounds Q&A answers and external drafts against indexed GitHub documentation snapshots using hybrid retrieval (FTS + pgvector RRF), local windowed NLI verification (`DeBERTa-v3-base-mnli-fever-anli`), and deterministic code-symbol/numeric checks. When newer releases land, TRUTHGRAPH diffs sections (tracking renames, moves, splits, merges, and noise), identifies impacted answers via citation lineage and claim-vector/entity matching, attempts verified auto-repair through the same t0 gate, and routes uncertain or failing updates to a human Drift Inbox.

## Temporal Scope

v1.0 models **document/snapshot valid time (`published_at`)** and **system ingestion time (`ingested_at`)** — **not** fine-grained real-world fact effective dates extracted from prose. Explicit `as_of_version` queries and `as_of_version` answers pin retrieval and repair against the requested release tag rather than silently mixing versions.

## Architecture

- `src/truthgraph/connectors/` — source-agnostic `SourceConnector` protocol and `GitHubDocsConnector` (tagged releases + heading-based Markdown splitting).
- `src/truthgraph/ingestion/` — atomic snapshot sync (Postgres advisory lock per source), rename/move/split/merge diffing, noise filter, zero-LLM entity extraction, and `sync_runs` telemetry.
- `src/truthgraph/retrieval/` — hybrid RRF retrieval combining Postgres FTS and `pgvector` cosine similarity.
- `src/truthgraph/verification/` — fail-closed t0 verification gate (windowed local NLI + deterministic symbol/version/numeric checking on both `code_assertion` and `verifiable_fact` claims), re-derived evidence provenance, 1-pass scoped repair, and `ask_verified` / `verify_draft_claims`.
- `src/truthgraph/impact/` — resumable t1 change-impact engine, Stage-2 verified auto-repair, and 7-state answer lifecycle (`verified`, `verified_override`, `stale`, `needs_review`, `blocked`, `superseded`, `archived`).
- `src/truthgraph/api/` — FastAPI REST API (`/api/sources`, `/api/ask`, `/api/verify-claims`, `/api/drift-inbox`, `/api/answers/{id}/*`, `/api/health/sync-runs`, `/api/benchmarks/latest`).
- `src/truthgraph/mcp_server.py` — thin stdio MCP server exposing `ask_verified`, `verify_claims`, and read-only `list_stale_answers` (companion skill: `skills/truthgraph/SKILL.md`).
- `frontend/` — 2-view React dashboard (Drift Inbox and Benchmark Scorecard).
- `evals/` — historical replay benchmark and 4-baseline evaluation runner.

## Quickstart

### 1. Start PostgreSQL + pgvector

```bash
docker compose up -d
```

PostgreSQL is bound to `127.0.0.1:5432`.

### 2. Python environment and migrations

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e ".[dev]"
# Optional: install local ML models (DeBERTa NLI + BGE embeddings)
# .venv/bin/pip install -e ".[ml]"

cp .env.example .env
# Edit .env to set GEMINI_API_KEY (or OPENAI_API_KEY / OLLAMA_BASE_URL) and optional GITHUB_TOKEN

.venv/bin/alembic upgrade head
```

### 3. Run the FastAPI backend

```bash
.venv/bin/uvicorn truthgraph.api.app:app --reload
```

### 4. Run the React dashboard

```bash
cd frontend
npm install
npm run dev
```

The Vite dev server runs at `http://localhost:5173` and is permitted via CORS on the FastAPI app.

### 5. Configure the MCP server

Add the stdio server to your MCP client configuration (keeping secrets in environment variables):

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

See [skills/truthgraph/SKILL.md](skills/truthgraph/SKILL.md) for tool usage guidance.

### 6. Run benchmarks

Offline deterministic smoke run (no API keys or ML weights required):

```bash
.venv/bin/python -m evals.runner --mode smoke --mock
```

Full live evaluation run (requires configured LLM provider and local ML dependencies):

```bash
.venv/bin/python -m evals.runner --mode full
```

Optional flags include `--split {all,dev,test}`, `--output-dir`, `--bootstrap-resamples`, and `--seed`. Reports are written to `evals/results/latest.json` and rendered in the Benchmark Scorecard view.

## Verification

```bash
.venv/bin/pytest -v
.venv/bin/ruff check src tests evals alembic
cd frontend && npm test -- --run && npm run build
```
