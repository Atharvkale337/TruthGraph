# TRUTHGRAPH Design Document (v1.0 Core + v1.1 Expansion)

**Date:** 2026-12-20 (Hardened 2026-12-21)  
**Target Directory:** `/Users/atharvkale/.gemini/antigravity/scratch/truthgraph`  
**Status:** Ready for Final User Approval

---

## 1. Intent & Why

Standard RAG and AI assistants fail in two connected ways:
1. **At answer time (t0):** Models hallucinate nonexistent APIs, wrong parameters, or unsupported facts even when ground-truth documentation is retrieved.
2. **After updates (t1 > t0):** Re-indexing a vector store only improves *future* queries. Previously generated answers, snippets, and agent memories silently remain wrong after upstream sources change.

**TRUTHGRAPH** unifies both problems into one **Continuous Claim Verification** engine:
- At **t0 (Hallucination Gate):** Every answer is decomposed into self-contained atomic claims (plus code-symbol assertions), verified independently against *all* retrieved sections via windowed local NLI + deterministic symbol/numeric checks, and only verified claims receive provenance edges.
- At **t1 (Change Impact & Verified Repair):** When live public sources update, an atomic, idempotent diff pipeline detects content changes (handling renames, moves, splits, and typo noise), locates affected answers via both citation lineage and semantic claim search, filters unaffected claims locally first, and performs verified auto-repair with a strict human-review fallback.

**Why this scope:**
- **Zero manual document uploading:** Ingests real, automatically updating public sources via a source-agnostic `SourceConnector` contract.
- **Full Data Engineering + AI Engineering depth:** Atomic versioned ingestion, rename/split diffing, hybrid BM25 + `pgvector` retrieval, local windowed NLI + code-symbol verification, formal answer state machine, reproducible historical-replay benchmarks, React dashboard, and a thin MCP server + `SKILL.md`.
- **Two-stage delivery so the benchmark never gets squeezed:**
  - **v1.0 Core:** Full hardened engine + `GitHubDocsConnector` + 60-case GitHub historical-replay benchmark + 2-view Dashboard (Drift Inbox, Benchmark Scorecard) + 3-tool MCP Server & `SKILL.md`.
  - **v1.1 Expansion:** Plug in `WikipediaConnector` (proving source-agnostic architecture with zero core rewrites) + 30-40 Wikipedia replay cases + lazy `evolution vs correction` historical classifier + Sources/Ask UI tabs + optional alert webhook.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Source-agnostic ingestion (`SourceConnector`):** Ship `GitHubDocsConnector` in v1.0; plug in `WikipediaConnector` in v1.1 without modifying core verification or impact logic.
- **Hardened t0 hallucination detection:** Handle long sections (windowed NLI), code/API claims (deterministic symbol checks), self-contained claim rewriting, and re-derived provenance (never trusting LLM-emitted citation IDs).
- **High-recall, low-cost t1 change impact:** Detect renames/moves/splits before diffing; filter typo noise; trace both edited/removed citations (whole-evidence-set evaluation) and brand-new contradicting pages (claim-embedding vector search + deterministic entity overlap); escalate deprecation/breaking-change cues rather than blindly skipping on NLI `neutral`.
- **Strict reliability & honesty:** Atomic `is_current` swaps, idempotent `(source_id, version_id)` syncs, resumable impact jobs, Postgres advisory locks against concurrent syncs, formal 7-state answer lifecycle, prompt-injection delimiting, fail-closed error handling, and explicit document-time vs. ingestion-time modeling.
- **Credible historical-replay benchmark:** Curated dev/test-split manifest with post-cutoff releases where available, hard negatives, bootstrap confidence intervals, and honest API token + local-latency cost accounting.
- **Live agent integration:** Thin 3-tool MCP server + `SKILL.md` usable directly from Antigravity, Claude Code, and Cursor.

### Non-Goals (Explicitly Out of v1.0/v1.1)
- Manual PDF/DOCX/file uploads.
- Runtime code execution / unit-test sandboxing to catch pure logic bugs (TRUTHGRAPH verifies factual/API grounding against documentation, not arbitrary runtime logic).
- SEC EDGAR / XBRL table parsing.
- Distributed infrastructure (Spark, Airflow, Kafka, Redis, Celery, Neo4j, Kubernetes).
- Multi-tenant auth, RBAC, billing, or SaaS deployment.

### Anti-Goals (Failure Modes Even If Code Runs)
- **Silent truncation or code-claim blindness:** Truncating sections past 512 tokens or flagging valid code snippets as `unsupported` via prose-only NLI.
- **False-positive alert storms:** Flagging answers on heading renames, typo fixes, or comparing v1 history sections against v2 sections as "conflicts".
- **Silent bad auto-repairs:** Overwriting an outdated answer with an unverified or conflicting repair.
- **Overclaimed benchmarks:** Circular LLM/NLI self-grading, synthetic-only easy corruptions, or ignoring ingestion/local-model latency costs.

---

## 3. Approaches Considered

| Approach | Summary | Tradeoff | Decision |
| :--- | :--- | :--- | :--- |
| **A. Manual-Upload TRUTHGRAPH** | Web app where users upload and edit PDFs manually. | Feels synthetic; user explicitly rejected manual uploads. | Rejected |
| **B. Standalone MCP Hallucination Guard** | Local AST/web checker exposed only as an MCP tool + skill. | Fast to build, strong AI tooling, but lacks Data Engineering depth (no ingestion pipelines, temporal schema, or lineage). | Rejected |
| **C. Phased Source-Agnostic Live-Data Engine + MCP Wrapper** | Single Postgres/`pgvector` + local windowed NLI engine; ship v1.0 (GitHub + benchmark + 2-view UI + MCP) first, then plug in Wikipedia in v1.1. | Delivers full Data + AI engineering depth on live data while protecting benchmark quality and timeline realism. | **Selected** |

---

## 4. Architecture & Deep Module Boundaries

```text
Live Public Sources                      Core TRUTHGRAPH Engine (Python / FastAPI)                  Surfaces
───────────────────                      ─────────────────────────────────────────                  ────────
GitHub Releases & Docs (v1.0) ─► GitHubDocsConnector ──┐
                                                       ├─► 1. Atomic Ingestion & Diff ──► Postgres + pgvector
Wikipedia Revision API (v1.1) ─► WikipediaConnector  ──┘      (advisory lock, rename/     (snapshots, sections,
                                                               split matcher, noise        FTS + vector indexes,
                                                               filter, zero-LLM tags)      claim vectors, lineage)
                                                                        │                          │
                                                                        ▼                          │
                                                           2. Hybrid Retrieval (RRF)               │
                                                              & Unified Verification Gate ◄────────┤
                                                              (windowed NLI + symbol checks,       │
                                                               re-derived evidence, fail-closed)   │
                                                                        │                          ▼
                                                                        ▼                 FastAPI REST API
                                                           3. Impact & Verified Repair    ├─► React Dashboard
                                                              (whole-evidence check,      │   (2 views v1.0;
                                                               claim-vector search,       │    4 views v1.1)
                                                               7-state machine)           └─► Thin MCP Server
                                                                                              + SKILL.md
```

### Module 1: `connectors/` (Source-Agnostic Contract)
Defines `SourceConnector` returning a normalized `SnapshotPayload`:
- `source_id`, `external_key`, `version_id`, `published_at` (document/release publication time), `sections: list[NormalizedSection]` (`section_key`, `title`, `content`, `url`, `metadata`).
- **Temporal Honesty Note:** v1 models **document/snapshot valid time (`published_at`)** and **system ingestion time (`ingested_at`)** — NOT fine-grained real-world fact effective dates extracted from prose (stated explicitly in README).
- **v1.0 — `GitHubDocsConnector`:** Pulls tagged releases and versioned Markdown docs (e.g., Pydantic, FastAPI) via GitHub REST API (supports `GITHUB_TOKEN`, retry/backoff). Splits Markdown by heading hierarchy into `path/to/file.md#heading-slug`.
- **v1.1 — `WikipediaConnector`:** Pulls live and historical revisions via Wikimedia REST / MediaWiki Revision API, sending a compliant `User-Agent`, respecting rate limits, and storing CC BY-SA attribution metadata (page URL, revision ID, license notice) for any displayed or benchmarked excerpts.

### Module 2: `ingestion/` (Atomic Sync, Rename/Split Diffing & Zero-LLM Tagging)
- **Concurrency & Idempotency:**
  - Acquires a Postgres advisory lock (`pg_try_advisory_lock(hashtext(external_key))`) per source so concurrent syncs never overlap.
  - Enforces unique constraint on `(source_id, version_id)` so re-syncing the same version is a safe no-op.
  - Flips `sections.is_current` from the previous snapshot to the new snapshot inside **one atomic SQL transaction** so retrieval never observes mixed versions.
  - Persists `impact_status` (`pending | running | completed | failed`) on `snapshots` and records pipeline telemetry (`sections_diffed`, `candidates_found`, `nli_calls`, `llm_calls`, `duration_ms`, `error_message`) in `sync_runs` so interrupted impact runs resume safely.
- **Rename, Move, Split & Merge Detection (Before Emitting Diffs):**
  1. Match incoming sections to previous sections by exact `section_key` first.
  2. For remaining unmatched old (`removed` candidates) and new (`added` candidates) sections:
     - Match by exact SHA-256 `content_hash` -> classify as `moved` (0 impact if identical text).
     - Else compute cosine similarity on section embeddings (`BAAI/bge-small-en-v1.5`, 384-dim):
       - Single match `>= 0.85` -> `renamed_modified` (runs normal noise filter & modification check).
       - 1 old -> N new (`>= 0.78`) -> `split`; N old -> 1 new (`>= 0.78`) -> `merged`.
     - Unmatched remain true `removed` or `added`.
  3. `section_diffs` stores `old_section_ids UUID[]` and `new_section_ids UUID[]` (supporting 1-to-N splits and N-to-1 merges cleanly).
- **Noise Filter:** For `modified` / `renamed_modified` diffs, if normalized similarity is above threshold **and** no numeric literals, version strings, or code identifiers changed, classify as `noise` (skips impact analysis).
- **Zero-LLM Ingestion Indexing:** Generates local section embeddings (`BAAI/bge-small-en-v1.5`), Postgres `tsvector` lexical column, and **deterministic** code/entity tokens (`entities text[]` via regex/AST identifier extraction + lightweight non-LLM proper-noun/symbol extraction) — **0 LLM API calls during ingestion**.
- **Retention:** Sections referenced by `claim_evidence` or `section_diffs` are never deleted. A CLI maintenance command prunes unreferenced historical section embeddings older than `N` snapshots.

### Module 3: `retrieval/` & `verification/` (Hybrid Search & Hardened NLI Gate)
- **Hybrid Retrieval (RRF):**
  - Default scope: `sections.is_current = true` (optional `as_of_version` queries an already-ingested snapshot if present; no forced historical backfill).
  - Runs two queries in Postgres:
    1. **Lexical FTS:** `websearch_to_tsquery` + `ts_rank_cd` over `title || ' ' || content` (critical for exact code identifiers like `@validator`, `--strict`, parameter names).
    2. **Dense Vector:** `pgvector` cosine distance over `sections.embedding`.
  - Fuses top-20 from each list via **Reciprocal Rank Fusion** (`score = sum(1 / (60 + rank))`), returning top-`k` (`k = 6` default) sections.
- **Prompt-Injection Defense:** Retrieved source text is always wrapped in strict data-only delimiters (`<source_document id="..." version="...">...</source_document>`) with system instructions treating all delimited text strictly as untrusted reference data. Repair prompts are constrained to revise only flagged claims.
- **Self-Contained Decomposition & Non-Factual Policy (t0):**
  - Structured LLM output splits the draft answer into typed units:
    - `verifiable_fact`: rewritten to be **fully self-contained** (no unresolved pronouns like *"it"*, *"this version"*, *"the decorator"*).
    - `code_assertion`: extracted API/symbol usage (imports, decorators, function/parameter names, CLI flags) from code blocks.
    - `non_verifiable`: formatting, glue text, or generic explanatory prose (skipped from NLI blocking so valid developer explanations aren't falsely rejected).
- **Windowed Local NLI + Deterministic Symbol Verification:**
  - **Windowing (fixes 512-token truncation):** Splits each premise section into overlapping sentence windows (~300 tokens, 60-token overlap), scores `(window, claim)` with local DeBERTa (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`), and aggregates: `entail = max(window_entail)`, `contradict = max(window_contradict)`. For multi-sentence claims that score below support on single windows, evaluates one concatenated top-2-window context.
  - **Three-Zone Thresholding (with Uncertainty Band):**
    - `supported`: `entail >= T_support` and `contradict < T_contradict`
    - `contradicted`: `contradict >= T_contradict`
    - `uncertain`: `T_uncertain <= entail < T_support` (routes to `needs_review` or targeted check rather than forcing a binary guess)
    - `unsupported`: `entail < T_uncertain`
  - **Code & Numeric Verification:** For `code_assertion` units and claims containing numbers/versions/identifiers, verifies extracted symbols/numbers against the retrieved sections deterministically alongside NLI. Missing invented symbols (e.g., `FastError`) fail immediately regardless of NLI score.
  - **Re-Derived Provenance (Never Trust LLM Citations):** Runs verification of each claim against **all** retrieved sections (`k = 6`), storing the actual highest-entailing section(s) in `claim_evidence` rather than blindly trusting LLM-generated `cited_section_ids`.
  - **Version-Scoped Conflict Detection:** A claim is flagged as `conflicting` **only** when two sections belonging to the **same active snapshot/version** (or two concurrently current sources in a multi-source query) simultaneously produce `entail >= T_support` and `contradict >= T_contradict`. Historical sections from older versions never trigger false conflicts.
  - **Model & Threshold Versioning + Fail-Closed Policy:** Every verification row records `verifier_model` and `thresholds_version`. On LLM timeout, malformed JSON, or NLI runtime/OOM error (after bounded retries), verification **fails closed** (`verification_error` — never marked `verified`, no provenance stored).
- **t0 Admission Control:**
  - If any claim is `unsupported` or `contradicted` (non-conflict), run **at most 1 targeted grounding repair pass** rewriting only failing claims from retrieved evidence, then re-verify.
  - Compute and store `claims.embedding vector(384)` for all verified claims to power t1 semantic addition matching.

### Module 4: `impact/` (Change Impact Analysis & Verified Auto-Repair)
Runs as a resumable job (`snapshots.impact_status`) after each non-noise snapshot commit:
1. **Candidate Claim Discovery (Two-Path Recall):**
   - **Path 1 — Citation Lineage:** Active claims with any `claim_evidence.section_key` in `modified`, `renamed_modified`, `split`, `merged`, or `removed` diffs for that `source_id`.
   - **Path 2 — Additions & New-Doc Catch (Dual Matching, Intra-Source):** For `added` sections (and newly split sections) within the same `source_id`, find active claims matching **either**:
     - **Claim-Embedding Vector Search (`pgvector`):** Top-K claims with cosine similarity `>= T_claim_match` against the new section's embedding (zero LLM cost, catches synonyms & missed entities), **OR**
     - **Deterministic Entity/Symbol Overlap:** `claims.entities && new_section.entities` (GIN-indexed, catches exact API identifiers like `@validator`).
2. **Whole-Evidence-Set Re-Evaluation (Fixes Multi-Citation & Removal Bugs):**
   - Never invalidate a claim based on a single modified/removed section in isolation.
   - Re-evaluate the claim across **all** its remaining active `claim_evidence` sections (including moved/split replacements) plus any newly matched contradicting sections:
     - If **any** active section contradicts it (`contradict >= T_contradict`) -> `stale`.
     - Else if **at least one** remaining active section still supports it (`entail >= T_support`) -> **still valid (skip, 0 LLM calls)**.
     - Else if **no** remaining active section supports it (e.g., removed without replacement, or edited so entailment dropped) -> `stale`.
3. **Deprecation & Breaking-Change Keyword Escalation (Fixes NLI `neutral` Recall Hole):**
   - For Path-2 matched additions where local NLI returns `neutral` or `uncertain`: if the new section contains high-signal lifecycle cues (`deprecated`, `removed`, `no longer`, `replaced by`, `renamed to`, `breaking change`, `stepped down`, `resigned`, `restated`), **do not skip** — escalate to a lightweight LLM equivalence/supersession check.
4. **Bi-Temporal Protection (v1.0 current_state focus; v1.1 lazy historical classifier):**
   - In **v1.0**, `current_state` answers flow directly through Steps 1-3, and explicitly tagged `historical`/`as_of_version` answers are protected from forward `evolution` releases unless manually flagged.
   - In **v1.1**, add the lazy per-diff LLM `evolution vs correction` classifier (invoked only when a `historical`/`as_of_version` claim is matched) and evaluate its standalone accuracy on the Wikipedia suite.
5. **Stage-2 Verified Auto-Repair:**
   - For `external_draft` artifacts (no `question`): alert-only (transitions to `stale`, no regeneration).
   - For `qa` answers: re-retrieve latest sections + changed sections, generate candidate repair, and run it through the **exact same t0 verification gate**.
     - Passes -> insert new answer row (`status = 'verified'`, `parent_answer_id = old.id`, `is_auto_repaired = true`), mark old answer `superseded`.
     - Fails or conflicts -> keep old answer at `status = 'needs_review'` and store the failed attempt in `candidate_repairs` table (or linked `candidate` row) with the exact diff/reason attached for human review.

### Formal Answer Lifecycle (7-State Machine)
Enforced via PostgreSQL `CHECK` constraint and a single Python `transition_answer_status()` function:

| Status | Meaning | Active for t1 Drift Tracking? | Allowed Next States |
| :--- | :--- | :---: | :--- |
| `verified` | Passed t0 verification gate (initial or auto-repaired) | **Yes** | `stale`, `needs_review`, `superseded`, `archived` |
| `verified_override` | Human approved candidate or dismissed alert | **Yes** *(suppressed for triggering `snapshot_id`; re-alerts on new snapshots)* | `stale`, `needs_review`, `superseded`, `archived` |
| `stale` | Confirmed outdated/invalidated (alert-only draft or pending repair) | **No** *(awaiting repair/action)* | `superseded`, `needs_review`, `archived` |
| `needs_review` | Partial t0 failure, same-version conflict, uncertain NLI band, or failed t1 repair | **No** *(awaiting human action)* | `verified_override`, `superseded`, `archived` |
| `blocked` | Core t0 hallucination failed after retry (or fail-closed verification error) | **No** | `archived` |
| `superseded` | Replaced by a newer `verified` or `verified_override` repair row | **No** | *(terminal)* |
| `archived` | Rejected or retired by user | **No** | *(terminal)* |

**Human-in-the-Loop Mutations (Drift Inbox & REST API):**
- **`Approve Candidate`:** Creates/promotes candidate repair as `verified_override` (keeping provenance edges tagged `relation = 'human_override'` + recording `suppressed_snapshot_id`), transitions old answer to `superseded`.
- **`Keep Original`:** Transitions old answer to `verified_override` (records `suppressed_snapshot_id` so the same snapshot never re-alerts, while future snapshots still trigger checks), discards candidate.
- **`Archive`:** Transitions answer to `archived` and discards candidate.

### Module 5: `interfaces/` (REST API, Dashboard, MCP Server & Skill)
- **FastAPI REST API:** Source management & sync trigger, `/ask`, `/verify-claims`, `/drift-inbox`, review mutations (`approve-candidate`, `keep-original`, `archive`), `/health/sync-runs` (pipeline observability), and `/benchmarks/latest`.
- **React + Vite + TypeScript + Tailwind Dashboard** (strictly following `ui-design-craft`):
  - **v1.0 (2 focused views):**
    1. **Drift & Review Inbox:** Affected answers grouped by release/snapshot, side-by-side Old vs. Repaired/Candidate diff, invalidation reason (`Modified`, `Removed`, `New Contradicting Section`, `Same-Version Conflict`), last-sync health indicator, and Approve / Keep Original / Archive buttons.
    2. **Benchmark Scorecard:** Live visualization of latest replay metrics (Precision/Recall/F1 with confidence intervals, per-category breakdown, API token + local-latency comparison across baselines).
  - **v1.1 (2 additional views):** Sources & Section Diff Explorer + Interactive Verified Ask view.
- **Thin MCP Server (`mcp_server.py`) + `SKILL.md`:**
  - Strict input validation (Pydantic schemas), API keys loaded strictly from `.env` (never logged), and read-only enforcement on `list_stale_answers`.
  - Exposes 3 stdio tools:
    1. `ask_verified(question, source_filter?, as_of_version?)` (persists Q&A for t1 monitoring)
    2. `verify_claims(draft_text, source_filter?, track_for_drift=False)` (stateless by default; optional alert-only persistence)
    3. `list_stale_answers(source_id?, status?)` (strictly read-only)

---

## 5. Database Schema (PostgreSQL 16 + `pgvector`)

| Table | Key Columns | Notes |
| :--- | :--- | :--- |
| `sources` | `id`, `connector_type`, `external_key` (unique), `display_name`, `sync_interval_minutes`, `config_json`, `last_synced_at` | Schedule persisted in DB; advisory lock on `external_key` |
| `snapshots` | `id`, `source_id`, `version_id`, `parent_snapshot_id`, `published_at`, `ingested_at`, `impact_status`, `metadata_json` | Unique `(source_id, version_id)`; resumable `impact_status` |
| `sync_runs` | `id`, `source_id`, `snapshot_id`, `stage`, `status`, `sections_diffed`, `candidates_found`, `nli_calls`, `llm_calls`, `duration_ms`, `error_message`, `started_at`, `finished_at` | Pipeline observability & health history |
| `sections` | `id`, `snapshot_id`, `source_id`, `section_key`, `title`, `content`, `content_hash`, `tsv tsvector`, `embedding vector(384)`, `entities text[]`, `valid_from`, `valid_until`, `is_current` | Atomic `is_current` swap; GIN on `tsv` & `entities`; HNSW on `embedding` |
| `section_diffs` | `id`, `source_id`, `from_snapshot_id`, `to_snapshot_id`, `diff_type`, `old_section_ids uuid[]`, `new_section_ids uuid[]`, `change_classification`, `similarity_score` | Handles `added`, `modified`, `moved`, `renamed_modified`, `split`, `merged`, `removed`, `noise` |
| `answers` | `id`, `artifact_type`, `question`, `temporal_intent`, `as_of_version_id`, `answer_text`, `status` (`CHECK` 7 states), `is_auto_repaired`, `parent_answer_id`, `suppressed_snapshot_id`, `created_at`, `updated_at` | Enforced 7-state machine + override suppression |
| `candidate_repairs` | `id`, `answer_id`, `snapshot_id`, `candidate_text`, `failure_reason`, `conflicting_section_ids uuid[]`, `created_at` | Clean separation of unverified repair drafts for human review |
| `claims` | `id`, `answer_id`, `claim_index`, `claim_type`, `claim_text`, `embedding vector(384)`, `entities text[]`, `verification_status`, `nli_score`, `verifier_model`, `thresholds_version`, `verified_at` | Claim embeddings power Path-2 semantic matching; tracks verifier version |
| `claim_evidence` | `id`, `claim_id`, `section_id`, `section_key`, `source_id`, `relation`, `nli_label`, `nli_score`, `verifier_model`, `checked_at` | Whole-evidence-set lineage (`verified_support`, `recheck_support`, `recheck_contradiction`, `human_override`) |
| `invalidation_events` | `id`, `snapshot_id`, `answer_id`, `trigger_type`, `reason`, `old_status`, `new_status`, `nli_calls_used`, `llm_calls_used`, `created_at` | Full audit trail & cost telemetry |

---

## 6. Historical Replay Evaluation Benchmark (`evals/`)

Built to be **credible, leak-free, and reproducible**:

- **Replay Protocol (Explicit):** For each `(t0, t1)` pair in the manifest, the runner ingests `t0` as current, generates and verifies answers strictly against `t0` (explicitly noting model knowledge-cutoff caveats and prioritizing **post-cutoff releases** where available), then ingests `t1` as current and measures impact detection + repair.
- **v1.0 GitHub Replay Dataset (`evals/datasets/github_replay.json` — 60 curated cases):**
  - Covers 2 active Python repos (e.g., Pydantic + FastAPI) across real minor/major release transitions, split **20 cases dev** (for calibrating `T_support`, `T_contradict`, `T_uncertain`, noise cutoff) and **40 cases held-out test** (plus a **10-case fast smoke suite** run in CI on every PR).
  - Stratified with reported class balance across categories: breaking API changes, deprecations/renames, newly added features (Path 2), heading renames/splits, typo-only edits, and historical queries.
- **Two-Track t0 Hallucination Suite (including Hard Negatives):**
  1. **Controlled Claim Suite (100 labeled claims):** True paraphrases, supported code claims, **hard negatives** (partially true claims, wrong-version claims, subtle numeric/flag swaps, invented API symbols) fed directly to the verifier. Also measures **decomposition claim coverage** on a 20-answer sample.
  2. **End-to-End False-Premise Probes:** Natural queries asking about nonexistent flags/parameters.
- **v1.1 Wikipedia Replay Extension (+35 cases):** Added once v1.0 is green, evaluating `WikipediaConnector` noise filtering and standalone `evolution vs correction` classifier accuracy.
- **Fair Baseline Comparisons & Honest Cost Accounting:**
  - Compare 4 modes: (1) Plain RAG, (2) **Fair Brute-Force LLM Re-check** (given the *same* changed sections and prompt budget), (3) Citation-Lineage Only (no claim embeddings / no NLI filter), (4) **TRUTHGRAPH Full**.
  - Report: Precision / Recall / F1 with **95% bootstrap confidence intervals**, per-category breakdown, noise-edit false-positive rate, **API token & dollar cost** (naming exact model prices) **alongside local NLI hardware latency (p50/p95 ms) and RAM footprint**, and deterministic gold-fact post-repair accuracy.

---

## 7. Phased Milestones & Technical Calls

- **Stack:** Python 3.12+ (`uv`), FastAPI, Pydantic v2, SQLAlchemy 2.0 + `psycopg3`, Alembic, PostgreSQL 16 + `pgvector` (via `docker-compose.yml`), `BAAI/bge-small-en-v1.5`, `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, thin pluggable `LLMClient` (Gemini default, OpenAI, Ollama, `FakeLLMClient`), React + Vite + TypeScript + Tailwind CSS.
- **CI Strategy:** Golden-file unit tests for rename/split diff engine and 7-state machine transitions + 10-case mock/local smoke benchmark on every PR.

### v1.0 Core Milestones (Ship & Prove First)
1. **M1 — Foundation & Hardened GitHub Ingestion:** Postgres+`pgvector` schema + migrations, advisory locks, atomic snapshot swap, `GitHubDocsConnector`, rename/move/split diff engine, noise filter, golden-file tests.
2. **M2 — Hybrid Retrieval & Hardened t0 Gate:** Postgres FTS + `pgvector` RRF retrieval, self-contained claim + code-symbol decomposition, windowed local NLI + symbol verification, re-derived provenance, version-scoped conflict detection, fail-closed error handling.
3. **M3 — Change Impact, 7-State Machine & Verified Repair:** Whole-evidence-set evaluation, Path-2 claim-embedding + entity matching, deprecation-keyword escalation, verified auto-repair + `candidate_repairs` + human review endpoints, resumable `impact_status` + `sync_runs`.
4. **M4 — GitHub Replay Benchmark (v1.0 Proof):** 60-case curated replay manifest + 100-claim hard-negative suite + 4-baseline runner + bootstrap CIs + Markdown scorecard.
5. **M5 — 2-View Dashboard + MCP Server & `SKILL.md`:** Drift & Review Inbox + Benchmark Scorecard UI (built with `ui-design-craft`) + 3-tool stdio MCP server + `SKILL.md`.

### v1.1 Expansion Milestones (Once v1.0 Benchmark Is Green)
6. **M6 — Wikipedia Connector & Historical Classifier:** Plug in `WikipediaConnector` (CC BY-SA attribution + Wikimedia etiquette), +35 Wikipedia replay cases, lazy `evolution vs correction` classifier + standalone eval, Sources & Verified Ask UI tabs, optional webhook alert digest.

---

## 8. Left Explicitly to the Builder

- Exact prompt wording for claim decomposition, code-assertion extraction, and targeted repair.
- Exact calibrated thresholds (`T_support`, `T_contradict`, `T_uncertain`, `T_claim_match`, noise cutoff) determined on the 20-case dev split in M4.
- HTTP retry/backoff details and exact visual CSS tokens inside the React dashboard (following `ui-design-craft`).
- Internal package layout under `src/truthgraph/`.
