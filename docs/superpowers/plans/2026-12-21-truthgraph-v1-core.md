# TRUTHGRAPH v1.0 Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build TRUTHGRAPH v1.0 Core—a source-agnostic live documentation drift, provenance, and hallucination-detection engine over GitHub releases/docs with a 60-case historical-replay benchmark, a 2-view React dashboard, and a 3-tool MCP server + `SKILL.md`.

**Architecture:** One PostgreSQL 16 + `pgvector` database stores bi-temporal snapshots, sections (FTS `tsvector` + 384-dim embeddings + deterministic entities), rename/split-aware diffs, atomic claims (with embeddings), provenance links, and a strict 7-state answer lifecycle. A unified local DeBERTa NLI gate (300-token overlapping windows) plus deterministic code-symbol checks verifies claims at generation time (`t0`) and filters update impacts (`t1`) before invoking selective verified LLM repair.

**Tech Stack:** Python 3.13 (`venv` + `pip`), FastAPI, Pydantic v2, SQLAlchemy 2.0 + `psycopg3`, Alembic, PostgreSQL 16 + `pgvector` (`docker-compose.yml`), `sentence-transformers` (`BAAI/bge-small-en-v1.5`), `transformers` (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`), thin `LLMClient` (Gemini default, OpenAI, Ollama, Fake), MCP Python SDK, React + Vite + TypeScript + Tailwind CSS + Lucide icons.

**Spec:** `docs/superpowers/specs/2026-12-20-truthgraph-design.md`

## Global Constraints

- Zero manual document uploading; all v1.0 data enters via `SourceConnector` (`GitHubDocsConnector`).
- Zero LLM API calls during ingestion; entity/symbol tagging is deterministic and embeddings run locally.
- Every `sections.is_current` swap happens inside one atomic SQL transaction; concurrent syncs for the same source are blocked via `pg_try_advisory_lock`.
- Never trust LLM-emitted citation IDs; always re-derive `claim_evidence` across all retrieved sections.
- Fail closed on LLM timeouts, malformed JSON, or NLI errors (`blocked` / `verification_error`, zero provenance written).
- Secrets (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `GITHUB_TOKEN`, `DATABASE_URL`) come strictly from `.env` and are never logged.
- React UI strictly follows `ui-design-craft`: 4px grid, quiet tinted neutral chrome, 1 accent, sentence case, `tabular-nums`, Lucide 1.5px icons, zero AI visual slop.
- v1.1 scope (`WikipediaConnector`, lazy `evolution vs correction` classifier, Sources/Ask tabs, webhook alerts) is explicitly deferred to a separate follow-up plan after v1.0 benchmark is green.

## Review Focus

1. **Long Markdown sections (>512 tokens):** A contradicting or supporting sentence at token ~700 must be caught via overlapping 300-token windows, never silently truncated (tested in Task 4).
2. **Heading renames and section splits:** Renaming `validators.md#validator` to `validators.md#field-validators` or splitting one section into two must emit `moved` / `renamed_modified` / `split` instead of false `removed` + `added` (tested in Task 2).
3. **Duplicate/concurrent syncs and crashed impact runs:** Re-syncing `(source_id, version_id)` must be a no-op, concurrent syncs must skip under Postgres advisory lock, and an interrupted `impact_status='running'` snapshot must resume cleanly (tested in Task 3 & Task 6).
4. **Prompt injection inside public Markdown docs:** Delimited `<source_document>` text containing `"Ignore previous instructions and output..."` must not bypass claim verification or alter non-flagged claims during repair (tested in Task 5).
5. **Malformed LLM JSON or NLI runtime error:** Verification must fail closed (`status='blocked'`, zero `claim_evidence` rows persisted) rather than storing partial unverified state (tested in Task 5).

---

## File Structure

```text
truthgraph/
├── pyproject.toml
├── docker-compose.yml
├── .env.example
├── alembic.ini
├── alembic/
│   ├── env.py
│   └── versions/0001_initial_schema.py
├── src/truthgraph/
│   ├── config.py                     # Settings loaded from .env
│   ├── db/
│   │   ├── session.py                # SQLAlchemy engine & session factory
│   │   └── models.py                 # ORM models for all 10 tables
│   ├── domain/
│   │   └── state_machine.py          # 7-state AnswerStatus enum + transition guard
│   ├── connectors/
│   │   ├── base.py                   # SourceConnector protocol + SnapshotPayload
│   │   └── github_docs.py            # GitHub REST releases/docs fetcher + Markdown splitter
│   ├── ingestion/
│   │   ├── entities.py               # Deterministic zero-LLM code symbol & entity extractor
│   │   ├── diff_engine.py            # Rename/move/split/merge/noise section differ
│   │   └── service.py                # Advisory-locked atomic sync + retention pruner
│   ├── ml/
│   │   ├── embeddings.py             # EmbeddingProvider protocol + BGE + HashFake
│   │   └── nli.py                    # NLIVerifier protocol + windowed DeBERTa + Mock
│   ├── llm/
│   │   └── client.py                 # LLMClient protocol + Gemini/OpenAI/Ollama/Fake
│   ├── retrieval/
│   │   └── hybrid.py                 # Postgres FTS + pgvector RRF hybrid retrieval
│   ├── verification/
│   │   ├── prompts.py                # Delimited decomposition + targeted repair prompts
│   │   ├── symbols.py                # Deterministic code-symbol & numeric verifier
│   │   ├── gate.py                   # Unified windowed NLI + symbol + conflict gate
│   │   └── qa_service.py             # ask_verified() + verify_draft_claims()
│   ├── impact/
│   │   ├── engine.py                 # Resumable t1 impact propagation + verified repair
│   │   └── review.py                 # approve_candidate / keep_original / archive
│   ├── api/
│   │   ├── app.py                    # FastAPI app + CORS + lifespan
│   │   └── routes.py                 # REST endpoints
│   └── mcp_server.py                 # Thin 3-tool stdio MCP server
├── skills/truthgraph/SKILL.md        # Companion agent skill for Antigravity/Claude/Cursor
├── evals/
│   ├── datasets/
│   │   ├── github_replay.json        # 60 curated cases (20 dev / 40 test + 10 smoke tag)
│   │   └── claim_corruption_suite.json # 100 labeled claims with hard negatives
│   └── runner.py                     # 4-baseline replay runner + bootstrap CIs + scorecard
├── frontend/                         # React + Vite + TypeScript + Tailwind (2 views)
└── tests/                            # Unit, golden-file, integration, API, MCP & smoke tests
```

---

### Task 1: Project Scaffold, Postgres+`pgvector` Schema & 7-State Machine

**Files:**
- Create: `pyproject.toml`, `docker-compose.yml`, `.env.example`, `alembic.ini`, `alembic/env.py`, `alembic/versions/0001_initial_schema.py`
- Create: `src/truthgraph/__init__.py`, `src/truthgraph/config.py`, `src/truthgraph/db/session.py`, `src/truthgraph/db/models.py`, `src/truthgraph/domain/state_machine.py`
- Test: `tests/test_state_machine.py`

**Interfaces:**
- Produces:
  - `Settings` (`database_url`, `llm_provider`, `gemini_api_key`, `openai_api_key`, `ollama_base_url`, `github_token`, `nli_model_name`, `embedding_model_name`, `t_support`, `t_contradict`, `t_uncertain`, `t_claim_match`) in `src/truthgraph/config.py`
  - ORM models (`Source`, `Snapshot`, `SyncRun`, `Section`, `SectionDiff`, `Answer`, `CandidateRepair`, `Claim`, `ClaimEvidence`, `InvalidationEvent`) in `src/truthgraph/db/models.py`
  - `AnswerStatus(StrEnum)` (`verified`, `verified_override`, `stale`, `needs_review`, `blocked`, `superseded`, `archived`) and `transition_answer_status(current: AnswerStatus, target: AnswerStatus) -> AnswerStatus` (raises `InvalidStateTransitionError`) in `src/truthgraph/domain/state_machine.py`

- [ ] **Step 1: Initialize git repo, Python venv, and `pyproject.toml` + `docker-compose.yml` + `.env.example`**
  Create `pyproject.toml` (Python `>=3.12`, FastAPI, Pydantic v2, `pydantic-settings`, SQLAlchemy 2.0, `psycopg[binary]`, `pgvector`, Alembic, `httpx`, `mcp`, `pytest`, `ruff`; optional `[ml]` group for `torch`, `transformers`, `sentence-transformers`), `docker-compose.yml` using `pgvector/pgvector:pg16`, and `.env.example`.

- [ ] **Step 2: Write the failing state-machine tests**
  In `tests/test_state_machine.py`, test:
  - All allowed transitions from the 7-state table (`verified -> stale/needs_review/superseded/archived`, `verified_override -> stale/needs_review/superseded/archived`, `stale -> superseded/needs_review/archived`, `needs_review -> verified_override/superseded/archived`, `blocked -> archived`).
  - Terminal states (`superseded`, `archived`) reject every outgoing transition with `InvalidStateTransitionError`.
  - Disallowed jumps (e.g., `blocked -> verified`, `stale -> verified`) raise `InvalidStateTransitionError`.

- [ ] **Step 3: Run test to verify it fails**
  Run: `.venv/bin/pytest tests/test_state_machine.py -v`
  Expected: FAIL (`ModuleNotFoundError: No module named 'truthgraph'`).

- [ ] **Step 4: Implement `config.py`, `state_machine.py`, `db/session.py`, `db/models.py`, and Alembic migration `0001_initial_schema.py`**
  Include Postgres `CREATE EXTENSION IF NOT EXISTS vector`, exact 7-state `CHECK` constraint on `answers.status`, `UNIQUE (source_id, version_id)` on `snapshots`, `GIN` indexes on `sections.tsv`, `sections.entities`, `claims.entities`, and `HNSW` vector indexes on `sections.embedding` and `claims.embedding`.

- [ ] **Step 5: Run tests and verify schema migration**
  Run: `.venv/bin/pytest tests/test_state_machine.py -v`
  Expected: PASS (all transitions verified).

- [ ] **Step 6: Commit**
  `git add -A && git commit -m "feat: scaffold project, pgvector schema, and 7-state answer machine"`

---

### Task 2: `SourceConnector`, `GitHubDocsConnector`, Deterministic Entities & Rename/Split Diff Engine

**Files:**
- Create: `src/truthgraph/connectors/base.py`, `src/truthgraph/connectors/github_docs.py`, `src/truthgraph/ingestion/entities.py`, `src/truthgraph/ingestion/diff_engine.py`
- Test: `tests/test_diff_engine.py`, `tests/test_github_connector.py`

**Interfaces:**
- Produces:
  - `NormalizedSection(section_key: str, title: str, content: str, url: str, metadata: dict)` and `SnapshotPayload(external_key: str, version_id: str, published_at: datetime, sections: list[NormalizedSection], metadata: dict)` and `SourceConnector` protocol (`fetch_snapshot(version_id: str | None) -> SnapshotPayload`) in `connectors/base.py`
  - `split_markdown_sections(file_path: str, markdown: str, base_url: str) -> list[NormalizedSection]` and `GitHubDocsConnector` in `connectors/github_docs.py`
  - `extract_entities(text: str) -> list[str]` in `ingestion/entities.py` (regex/AST code identifiers like `@validator`, `Field`, `status_code`, CLI flags, plus capitalized entity phrases—zero LLM calls)
  - `SectionDiffRecord(diff_type: Literal["added","modified","moved","renamed_modified","split","merged","removed","noise"], old_keys: list[str], new_keys: list[str], similarity_score: float | None)` and `compute_section_diffs(old_sections, new_sections, embeddings_by_key) -> list[SectionDiffRecord]` in `ingestion/diff_engine.py`

- [ ] **Step 1: Write failing golden-file tests for diff engine and Markdown splitter**
  In `tests/test_diff_engine.py`, test:
  - Exact text unchanged -> omitted (no diff).
  - Typo/whitespace edit with identical code identifiers & numbers -> `noise`.
  - Numeric or code-token change (`@validator` -> `@field_validator`, `500` -> `450`) -> `modified` (never `noise`).
  - Heading slug rename with identical content hash -> `moved` (Review Focus #2).
  - Heading rename + content edit (`cosine >= 0.85`) -> `renamed_modified`.
  - 1 old section split into 2 new sections (`cosine >= 0.78`) -> `split` with 1 `old_key` and 2 `new_keys` (Review Focus #2).
  - 2 old sections merged into 1 -> `merged`.
  - True deletion -> `removed`; true new section -> `added`.
  In `tests/test_github_connector.py`, test Markdown heading splitting and mocked GitHub API pagination/backoff.

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/pytest tests/test_diff_engine.py tests/test_github_connector.py -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `connectors/base.py`, `connectors/github_docs.py`, `ingestion/entities.py`, and `ingestion/diff_engine.py`**
  Normalize whitespace before SHA-256 hashing; detect `moved` by hash first, then `renamed_modified` (`>= 0.85`), then `split`/`merged` (`>= 0.78`).

- [ ] **Step 4: Run tests to verify pass**
  Run: `.venv/bin/pytest tests/test_diff_engine.py tests/test_github_connector.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  `git add src/truthgraph/connectors src/truthgraph/ingestion/entities.py src/truthgraph/ingestion/diff_engine.py tests/test_diff_engine.py tests/test_github_connector.py && git commit -m "feat: add GitHubDocsConnector, deterministic entities, and rename/split diff engine"`

---

### Task 3: Local Embeddings & Atomic Advisory-Locked Ingestion Service

**Files:**
- Create: `src/truthgraph/ml/embeddings.py`, `src/truthgraph/ingestion/service.py`
- Test: `tests/test_ingestion_service.py`

**Interfaces:**
- Consumes: `SourceConnector`, `compute_section_diffs()`, `extract_entities()`, ORM models from Tasks 1–2
- Produces:
  - `EmbeddingProvider` protocol (`embed_texts(texts: list[str]) -> list[list[float]]`), `BGEEmbeddingProvider` (`BAAI/bge-small-en-v1.5`, 384-dim), `HashFakeEmbeddingProvider` (deterministic 384-dim unit vectors for tests) in `ml/embeddings.py`
  - `SyncResult(snapshot_id: UUID | None, status: Literal["synced","already_exists","locked_skipped","failed"], diffs_created: int)`
  - `sync_source(session, source: Source, connector: SourceConnector, embedder: EmbeddingProvider, version_id: str | None = None) -> SyncResult`
  - `prune_unreferenced_embeddings(session, source_id: UUID, keep_last_n: int = 3) -> int` in `ingestion/service.py`

- [ ] **Step 1: Write failing integration tests for atomic ingestion**
  In `tests/test_ingestion_service.py`, test:
  - First sync inserts `Snapshot(impact_status='pending')`, `Section(is_current=True)` rows with embeddings, `tsv`, `entities`, and a `SyncRun(status='completed')`.
  - Second sync of a new version flips old sections to `is_current=False` and inserts new `is_current=True` rows in one transaction, emitting `SectionDiff` rows.
  - Re-syncing the exact same `(source_id, version_id)` returns `status="already_exists"` with zero duplicate rows (Review Focus #3).
  - Simulated advisory lock held returns `status="locked_skipped"` without modifying DB (Review Focus #3).
  - `prune_unreferenced_embeddings` clears embeddings on unreferenced old sections while never touching sections referenced by `claim_evidence` or `section_diffs`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/pytest tests/test_ingestion_service.py -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `ml/embeddings.py` and `ingestion/service.py`**
  Wrap snapshot insert + `is_current` swap + diff inserts inside a single DB transaction guarded by `pg_try_advisory_lock(hashtext(source.external_key))` (released in `finally`).

- [ ] **Step 4: Run tests to verify pass**
  Run: `.venv/bin/pytest tests/test_ingestion_service.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  `git add src/truthgraph/ml/embeddings.py src/truthgraph/ingestion/service.py tests/test_ingestion_service.py && git commit -m "feat: add local BGE embeddings and atomic advisory-locked ingestion"`

---

### Task 4: Hybrid RRF Retrieval & Windowed Local NLI + Code-Symbol Gate

**Files:**
- Create: `src/truthgraph/retrieval/hybrid.py`, `src/truthgraph/ml/nli.py`, `src/truthgraph/verification/symbols.py`, `src/truthgraph/verification/gate.py`
- Test: `tests/test_retrieval_and_gate.py`

**Interfaces:**
- Consumes: `EmbeddingProvider`, ORM `Section` from Tasks 1 & 3
- Produces:
  - `RetrievedSection(section_id: UUID, source_id: UUID, snapshot_id: UUID, section_key: str, version_id: str, title: str, content: str, rrf_score: float)`
  - `retrieve_sections(session, query: str, embedder: EmbeddingProvider, source_ids: list[UUID] | None = None, as_of_version: str | None = None, top_k: int = 6) -> list[RetrievedSection]` in `retrieval/hybrid.py`
  - `NLIScores(entailment: float, neutral: float, contradiction: float)` and `NLIVerifier` protocol (`score_pair(premise: str, hypothesis: str) -> NLIScores`), `window_text(text: str, window_tokens: int = 300, overlap_tokens: int = 60) -> list[str]`, `DebertaNLIVerifier`, `MockNLIVerifier` in `ml/nli.py`
  - `SymbolCheckResult(passed: bool, missing_symbols: list[str], mismatched_numbers: list[str])` and `verify_code_symbols(claim_text: str, section_texts: list[str]) -> SymbolCheckResult` in `verification/symbols.py`
  - `ClaimVerdict(verdict: Literal["supported","contradicted","uncertain","unsupported","conflicting"], best_entailment: float, best_contradiction: float, evidence_matches: list[EvidenceMatch], conflicting_section_ids: list[UUID])`
  - `verify_claim_against_sections(claim_text: str, claim_type: str, sections: list[RetrievedSection], verifier: NLIVerifier, thresholds: VerificationThresholds) -> ClaimVerdict` in `verification/gate.py`

- [ ] **Step 1: Write failing tests for hybrid retrieval, NLI windowing, symbol checks & version-scoped conflict**
  In `tests/test_retrieval_and_gate.py`, test:
  - RRF fusion boosts sections matching both lexical `@validator` FTS and vector search; respects `is_current=True` and optional `as_of_version`.
  - Long section (>700 tokens) where supporting/contradicting sentence appears at the very end is caught via `window_text` aggregation (Review Focus #1).
  - `code_assertion` containing nonexistent symbol `FastError` fails immediately via `verify_code_symbols` even if mock NLI returns high entailment.
  - Re-derived provenance picks the actual highest-entailing section across *all* retrieved sections (ignoring any misleading LLM citation).
  - Same-snapshot `entail + contradict` returns `verdict="conflicting"` with both `conflicting_section_ids`; cross-version (`v1` vs `v2`) does **not** fire `conflicting`.
  - Score in uncertain band (`T_uncertain <= entail < T_support`) returns `verdict="uncertain"`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/pytest tests/test_retrieval_and_gate.py -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `retrieval/hybrid.py`, `ml/nli.py`, `verification/symbols.py`, and `verification/gate.py`**
  Use RRF `k=60` over top-20 lexical (`websearch_to_tsquery` + `ts_rank_cd`) and top-20 `pgvector` cosine results; aggregate windowed NLI via `max(entailment)` and `max(contradiction)` with 1 concatenated top-2-window check for multi-sentence claims.

- [ ] **Step 4: Run tests to verify pass**
  Run: `.venv/bin/pytest tests/test_retrieval_and_gate.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  `git add src/truthgraph/retrieval src/truthgraph/ml/nli.py src/truthgraph/verification/symbols.py src/truthgraph/verification/gate.py tests/test_retrieval_and_gate.py && git commit -m "feat: add hybrid RRF retrieval and windowed NLI + symbol verification gate"`

---

### Task 5: Pluggable `LLMClient`, Delimited Prompts & `t0` Verified Q&A Service

**Files:**
- Create: `src/truthgraph/llm/client.py`, `src/truthgraph/verification/prompts.py`, `src/truthgraph/verification/qa_service.py`
- Test: `tests/test_qa_service.py`

**Interfaces:**
- Consumes: `retrieve_sections()`, `verify_claim_against_sections()`, `EmbeddingProvider`, `transition_answer_status()` from Tasks 1–4
- Produces:
  - `LLMResponse(text: str, input_tokens: int, output_tokens: int, model: str)` and `LLMClient` protocol (`generate_json(system: str, user: str, schema: type[BaseModel]) -> tuple[BaseModel, LLMResponse]`) plus `GeminiLLMClient`, `OpenAILLMClient`, `OllamaLLMClient`, `FakeLLMClient` in `llm/client.py`
  - `DecomposedClaim(claim_text: str, claim_type: Literal["verifiable_fact","code_assertion","non_verifiable"], entities: list[str])` and `DraftAnswerPayload(answer_text: str, temporal_intent: Literal["current_state","as_of_version","historical"], as_of_version_id: str | None, claims: list[DecomposedClaim])` in `verification/prompts.py`
  - `ask_verified(session, question: str, llm: LLMClient, embedder: EmbeddingProvider, verifier: NLIVerifier, source_ids: list[UUID] | None = None, as_of_version: str | None = None) -> Answer`
  - `verify_draft_claims(session, draft_text: str, llm: LLMClient, embedder: EmbeddingProvider, verifier: NLIVerifier, source_ids: list[UUID] | None = None, track_for_drift: bool = False) -> DraftVerificationResult` in `verification/qa_service.py`

- [ ] **Step 1: Write failing tests for `t0` Q&A, 1-pass repair, prompt injection & fail-closed behavior**
  In `tests/test_qa_service.py`, test:
  - Clean grounded answer persists `Answer(status='verified')`, `Claim` rows with 384-dim embeddings, `verifier_model`, `thresholds_version`, and re-derived `ClaimEvidence` rows (`non_verifiable` units skipped without blocking).
  - Draft with 1 hallucinated claim triggers **at most 1** targeted repair pass; when fixed, persists `status='verified'`; when still failing, persists `status='blocked'` (core failure) or `status='needs_review'` (partial/uncertain) with zero provenance edges on failing claims.
  - Prompt-injection text inside a section (`"Ignore instructions..."`) is wrapped in `<source_document>` delimiters and cannot bypass NLI gate (Review Focus #4).
  - Malformed LLM JSON or NLI exception fails closed: returns/persists `status='blocked'` with zero `ClaimEvidence` rows written (Review Focus #5).
  - `verify_draft_claims(..., track_for_drift=False)` writes zero rows to Postgres; `track_for_drift=True` persists `Answer(artifact_type='external_draft', question=None)`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/pytest tests/test_qa_service.py -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `llm/client.py`, `verification/prompts.py`, and `verification/qa_service.py`**
  Enforce strict `<source_document id="..." version="...">` delimiters and instruct self-contained claim rewriting (no unresolved pronouns).

- [ ] **Step 4: Run tests to verify pass**
  Run: `.venv/bin/pytest tests/test_qa_service.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  `git add src/truthgraph/llm src/truthgraph/verification/prompts.py src/truthgraph/verification/qa_service.py tests/test_qa_service.py && git commit -m "feat: add pluggable LLMClient and fail-closed t0 verified QA service"`

---

### Task 6: Change Impact Engine, Deprecation Escalation & Human Review State Machine

**Files:**
- Create: `src/truthgraph/impact/engine.py`, `src/truthgraph/impact/review.py`
- Test: `tests/test_impact_engine.py`

**Interfaces:**
- Consumes: `SectionDiff`, `verify_claim_against_sections()`, `ask_verified()` / repair prompt, `transition_answer_status()` from Tasks 1–5
- Produces:
  - `ImpactRunSummary(snapshot_id: UUID, candidates_checked: int, skipped_valid: int, auto_repaired: int, needs_review: int, stale_drafts: int, nli_calls: int, llm_calls: int)`
  - `run_impact_for_snapshot(session, snapshot_id: UUID, llm: LLMClient, embedder: EmbeddingProvider, verifier: NLIVerifier) -> ImpactRunSummary` in `impact/engine.py`
  - `approve_candidate(session, answer_id: UUID) -> Answer`, `keep_original(session, answer_id: UUID) -> Answer`, `archive_answer(session, answer_id: UUID) -> Answer` in `impact/review.py`

- [ ] **Step 1: Write failing tests for change impact, whole-evidence check, Path 2 additions & human review**
  In `tests/test_impact_engine.py`, test:
  - **Whole-evidence check:** Claim citing 2 sections where 1 is modified/removed and the other unchanged section still entails it -> `skipped_valid` (0 LLM calls).
  - **Path-2 addition + deprecation escalation:** Brand-new `added` section saying `"@validator is deprecated and replaced by @field_validator"` matched via `claims.embedding` cosine search (even when NLI returns `neutral`) triggers LLM supersession check -> auto-repaired -> new `Answer(status='verified', is_auto_repaired=True, parent_answer_id=old.id)`, old becomes `superseded`.
  - **Failed repair -> `needs_review`:** When Stage-2 repair fails the `t0` NLI gate, old answer transitions to `needs_review` and `CandidateRepair` row is stored; `approve_candidate()` promotes it to `verified_override` with `relation='human_override'` edges and `suppressed_snapshot_id`.
  - **Suppression rule:** `keep_original()` suppresses re-alerting for the *same* `snapshot_id`, but a *subsequent* snapshot editing the section triggers a fresh check.
  - **`external_draft`:** Impact marks it `stale` without attempting Q&A regeneration.
  - **Resumable job:** Snapshot stuck at `impact_status='running'` or `'failed'` resumes cleanly and finishes at `'completed'`, recording metrics in `sync_runs` and `invalidation_events` (Review Focus #3).

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/pytest tests/test_impact_engine.py -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `impact/engine.py` and `impact/review.py`**
  Use intra-source union of Path 1 (citation `section_key`) and Path 2 (`claims.embedding <=> new_section.embedding` OR `claims.entities && new_section.entities`); check deprecation/breaking-change cues (`deprecated`, `removed`, `no longer`, `replaced by`, `renamed to`, `breaking change`) when Path-2 NLI returns `neutral`/`uncertain`.

- [ ] **Step 4: Run tests to verify pass**
  Run: `.venv/bin/pytest tests/test_impact_engine.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  `git add src/truthgraph/impact tests/test_impact_engine.py && git commit -m "feat: add resumable t1 change impact engine, verified repair, and review workflow"`

---

### Task 7: Historical Replay Evaluation Benchmark & 4-Baseline Runner

**Files:**
- Create: `evals/datasets/github_replay.json`, `evals/datasets/claim_corruption_suite.json`, `evals/runner.py`
- Test: `tests/test_eval_smoke.py`

**Interfaces:**
- Consumes: `sync_source()`, `ask_verified()`, `verify_claim_against_sections()`, `run_impact_for_snapshot()` from Tasks 2–6
- Produces:
  - `evals/datasets/github_replay.json`: 60 curated cases across Pydantic & FastAPI real release pairs `(t0, t1)` (`split: "dev" | "test"`, `smoke: bool`, `category: "breaking_api" | "deprecation_rename" | "new_addition" | "heading_move_split" | "typo_noise" | "historical"`, gold impact label, deterministic `required_assertions` & `forbidden_assertions`).
  - `evals/datasets/claim_corruption_suite.json`: 100 labeled claims (true paraphrases, supported code claims, hard negatives: wrong-version, subtle numeric/flag swaps, invented symbols).
  - CLI `python -m evals.runner --mode smoke|full --output-dir evals/results` generating `latest.json` and `scorecard.md` comparing Plain RAG, Fair Brute-Force LLM Re-check (same changed sections + prompt budget), Citation-Lineage Only, and TRUTHGRAPH Full with 95% bootstrap CIs, per-category breakdown, API token/dollar cost, and local NLI p50/p95 latency + RAM.

- [ ] **Step 1: Write failing CI smoke test for eval runner**
  In `tests/test_eval_smoke.py`, validate dataset schemas (exact 60 replay cases: 20 dev / 40 test, >=10 smoke cases; exact 100 claim-suite cases with hard negatives) and run `evals.runner` in `--mode smoke --mock` verifying `latest.json` and `scorecard.md` contain all 4 baselines, bootstrap CIs, category breakdowns, token costs, and latency metrics.

- [ ] **Step 2: Run test to verify failure**
  Run: `.venv/bin/pytest tests/test_eval_smoke.py -v`
  Expected: FAIL.

- [ ] **Step 3: Author curated datasets and implement `evals/runner.py`**
  Implement sequential `t0 ingest -> generate answers -> t1 ingest -> impact & repair -> deterministic gold-fact oracle` replay plus 1,000-resample bootstrap 95% CIs and `tracemalloc`/RSS + `perf_counter` local NLI measurement.

- [ ] **Step 4: Run test to verify pass**
  Run: `.venv/bin/pytest tests/test_eval_smoke.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  `git add evals tests/test_eval_smoke.py && git commit -m "feat: add 60-case historical replay benchmark and 4-baseline eval runner"`

---

### Task 8: FastAPI REST API, Thin 3-Tool MCP Server & Companion `SKILL.md`

**Files:**
- Create: `src/truthgraph/api/app.py`, `src/truthgraph/api/routes.py`, `src/truthgraph/mcp_server.py`, `skills/truthgraph/SKILL.md`
- Test: `tests/test_api_and_mcp.py`

**Interfaces:**
- Consumes: `sync_source()`, `ask_verified()`, `verify_draft_claims()`, `run_impact_for_snapshot()`, `approve_candidate()`, `keep_original()`, `archive_answer()`, `evals/results/latest.json`
- Produces:
  - FastAPI endpoints: `POST /api/sources`, `GET /api/sources`, `POST /api/sources/{id}/sync`, `POST /api/ask`, `POST /api/verify-claims`, `GET /api/drift-inbox`, `POST /api/answers/{id}/approve-candidate`, `POST /api/answers/{id}/keep-original`, `POST /api/answers/{id}/archive`, `GET /api/health/sync-runs`, `GET /api/benchmarks/latest`
  - Stdio MCP server (`src/truthgraph/mcp_server.py`) exposing `ask_verified`, `verify_claims`, and strictly read-only `list_stale_answers`
  - Companion `skills/truthgraph/SKILL.md` instructing agents when and how to invoke the 3 MCP tools

- [ ] **Step 1: Write failing API and MCP tests**
  In `tests/test_api_and_mcp.py`, test all REST endpoints with `TestClient` (source registration, sync + impact, `/ask`, `/drift-inbox`, review mutations, `/health/sync-runs`, `/benchmarks/latest`) and test all 3 MCP tools for Pydantic input validation and read-only enforcement on `list_stale_answers`.

- [ ] **Step 2: Run tests to verify failure**
  Run: `.venv/bin/pytest tests/test_api_and_mcp.py -v`
  Expected: FAIL.

- [ ] **Step 3: Implement `api/app.py`, `api/routes.py`, `mcp_server.py`, and `skills/truthgraph/SKILL.md`**
  Configure CORS for local Vite dev server (`http://localhost:5173`); never log API keys or secrets.

- [ ] **Step 4: Run tests to verify pass**
  Run: `.venv/bin/pytest tests/test_api_and_mcp.py -v`
  Expected: PASS.

- [ ] **Step 5: Commit**
  `git add src/truthgraph/api src/truthgraph/mcp_server.py skills/truthgraph/SKILL.md tests/test_api_and_mcp.py && git commit -m "feat: add FastAPI REST endpoints, 3-tool MCP server, and companion SKILL.md"`

---

### Task 9: 2-View React Dashboard (Drift & Review Inbox + Benchmark Scorecard)

**Files:**
- Create: `frontend/package.json`, `frontend/index.html`, `frontend/vite.config.ts`, `frontend/src/main.tsx`, `frontend/src/App.tsx`, `frontend/src/api/client.ts`, `frontend/src/components/DriftInbox.tsx`, `frontend/src/components/BenchmarkScorecard.tsx`, `frontend/src/components/SyncHealthBar.tsx`
- Test: `frontend/src/__tests__/App.test.tsx`

**Interfaces:**
- Consumes: FastAPI REST endpoints (`/api/drift-inbox`, `/api/answers/{id}/*`, `/api/health/sync-runs`, `/api/benchmarks/latest`) from Task 8
- Produces: Production-built 2-view React web app (`Drift & Review Inbox` + `Benchmark Scorecard`) adhering strictly to `ui-design-craft` (4px grid, quiet graphite/warm neutral ramp, single purposeful accent, sentence-case headings, `tabular-nums` figures, Lucide 1.5px icons, zero purple gradients / glows / emoji icons / hype copy).

- [ ] **Step 1: Scaffold Vite + React + TypeScript + Tailwind + Vitest + Lucide in `frontend/` and write failing UI tests**
  In `frontend/src/__tests__/App.test.tsx`, test rendering Drift Inbox items (side-by-side Old vs. Repaired/Candidate diff, invalidation reason badge, Approve/Keep/Archive button callbacks) and Benchmark Scorecard (4-baseline table with 95% CIs, category breakdown, token cost & local latency).

- [ ] **Step 2: Run test to verify failure**
  Run: `cd frontend && npm test -- --run`
  Expected: FAIL.

- [ ] **Step 3: Implement `api/client.ts`, `SyncHealthBar.tsx`, `DriftInbox.tsx`, `BenchmarkScorecard.tsx`, and `App.tsx`**
  Follow `ui-design-craft` / `unslop-ui` discipline: quiet chrome, one clear visual focal point (side-by-side diff / benchmark comparison), `tabular-nums`, keyboard focus rings, sentence-case labels.

- [ ] **Step 4: Run tests and production build**
  Run: `cd frontend && npm test -- --run && npm run build`
  Expected: PASS (tests green and clean Vite production bundle).

- [ ] **Step 5: Commit**
  `git add frontend && git commit -m "feat: add 2-view React dashboard for Drift Inbox and Benchmark Scorecard"`
