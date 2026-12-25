import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import type {
  AnswerResponse,
  BenchmarkReport,
  DriftInboxItem,
  DriftInboxResponse,
  SourceResponse,
  SyncHealthResponse,
  SyncSourceResponse,
} from "../api/client";

const HEALTH_OK: SyncHealthResponse = {
  status: "ok",
  db_ok: true,
  sources_count: 2,
  snapshots_count: 6,
  total_runs: 12,
  failed_runs: 0,
  recent_runs: [
    {
      id: "run-1",
      source_id: "src-1",
      source_external_key: "pydantic/pydantic",
      snapshot_id: "snap-v210",
      snapshot_version: "v2.10.0",
      stage: "impact",
      status: "completed",
      sections_diffed: 4,
      candidates_found: 3,
      nli_calls: 9,
      llm_calls: 2,
      duration_ms: 420,
      error_message: null,
      started_at: "2026-12-24T12:00:00Z",
      finished_at: "2026-12-24T12:00:00.420Z",
    },
  ],
};

const HEALTH_DEGRADED: SyncHealthResponse = {
  status: "degraded",
  db_ok: true,
  sources_count: 2,
  snapshots_count: 6,
  total_runs: 13,
  failed_runs: 1,
  recent_runs: [
    {
      id: "run-2",
      source_id: "src-2",
      source_external_key: "fastapi/fastapi",
      snapshot_id: "snap-0115",
      snapshot_version: "0.115.6",
      stage: "sync",
      status: "failed",
      sections_diffed: 0,
      candidates_found: 0,
      nli_calls: 0,
      llm_calls: 0,
      duration_ms: 185,
      error_message: "Pipeline run failed; details redacted from API response",
      started_at: "2026-12-24T12:15:00Z",
      finished_at: "2026-12-24T12:15:00.185Z",
    },
  ],
};

const NEEDS_REVIEW_ITEM: DriftInboxItem = {
  answer_id: "ans-1",
  artifact_type: "qa",
  question: "How do I configure Pydantic field validation?",
  status: "needs_review",
  temporal_intent: "current_state",
  as_of_version_id: null,
  old_answer_text: "Use the @validator('name') decorator on BaseModel subclasses.",
  repaired_answer_id: null,
  repaired_answer_text: null,
  repaired_answer_status: null,
  is_auto_repaired: false,
  candidate_text: "Use the @field_validator('name') decorator on BaseModel subclasses.",
  candidate_failure_reason: "NLI score fell in uncertain band (0.52)",
  trigger_type: "nli_contradiction",
  reason: "Deprecated decorator replaced in v2.10.0 docs",
  snapshot_id: "snap-v210",
  snapshot_version: "v2.10.0",
  source_id: "src-1",
  source_external_key: "pydantic/pydantic",
  conflicting_sections: [
    {
      section_id: "sec-1",
      section_key: "docs/concepts/validators.md#field-validators",
      title: "Field validators",
      content: "Use `@field_validator` instead of legacy `@validator`.",
      source_id: "src-1",
      source_external_key: "pydantic/pydantic",
      version_id: "v2.10.0",
    },
  ],
  created_at: "2026-12-24T11:55:00Z",
  updated_at: "2026-12-24T11:58:00Z",
};

const SUPERSEDED_ITEM: DriftInboxItem = {
  answer_id: "ans-2",
  artifact_type: "qa",
  question: "Which command starts FastAPI in development mode?",
  status: "superseded",
  temporal_intent: "current_state",
  as_of_version_id: null,
  old_answer_text: "Run uvicorn main:app --reload for local development.",
  repaired_answer_id: "ans-2-rep",
  repaired_answer_text: "Run fastapi dev main.py for local development.",
  repaired_answer_status: "verified",
  is_auto_repaired: true,
  candidate_text: null,
  candidate_failure_reason: null,
  trigger_type: "section_modified",
  reason: "CLI startup guide updated in 0.115.6",
  snapshot_id: "snap-0115",
  snapshot_version: "0.115.6",
  source_id: "src-2",
  source_external_key: "fastapi/fastapi",
  conflicting_sections: [],
  created_at: "2026-12-24T11:40:00Z",
  updated_at: "2026-12-24T11:42:00Z",
};

const STALE_DRAFT_ITEM: DriftInboxItem = {
  answer_id: "ans-3",
  artifact_type: "external_draft",
  question: null,
  status: "stale",
  temporal_intent: "current_state",
  as_of_version_id: null,
  old_answer_text: "Set ConfigDict(orm_mode=True) to enable ORM loading.",
  repaired_answer_id: null,
  repaired_answer_text: null,
  repaired_answer_status: null,
  is_auto_repaired: false,
  candidate_text: null,
  candidate_failure_reason: null,
  trigger_type: "section_modified",
  reason: "ConfigDict flag renamed to from_attributes",
  snapshot_id: "snap-v210",
  snapshot_version: "v2.10.0",
  source_id: "src-1",
  source_external_key: "pydantic/pydantic",
  conflicting_sections: [],
  created_at: "2026-12-24T11:30:00Z",
  updated_at: "2026-12-24T11:32:00Z",
};

function makeInboxResponse(items: DriftInboxItem[]): DriftInboxResponse {
  const counts: Record<string, number> = {
    needs_review: 0,
    stale: 0,
    superseded: 0,
    verified_override: 0,
    archived: 0,
  };
  for (const item of items) {
    counts[item.status] = (counts[item.status] ?? 0) + 1;
  }
  return {
    total: items.length,
    counts_by_status: counts,
    items,
  };
}

function makeAnswerResponse(id: string, status: string, text: string): AnswerResponse {
  return {
    id,
    artifact_type: "qa",
    question: "How do I configure Pydantic field validation?",
    temporal_intent: "current_state",
    as_of_version_id: null,
    answer_text: text,
    status,
    is_auto_repaired: false,
    parent_answer_id: null,
    suppressed_snapshot_id: null,
    source_versions: ["v2.10.0"],
    claims: [],
    created_at: "2026-12-24T11:55:00Z",
    updated_at: "2026-12-24T12:05:00Z",
  };
}

const SAMPLE_BENCHMARK: BenchmarkReport = {
  schema_version: "1.0",
  run_id: "abc123def456",
  generated_at: "2026-12-24T10:30:00Z",
  mode: "smoke",
  mock: true,
  split_filter: "all",
  dataset_summary: {
    replay_cases_total: 40,
    replay_cases_evaluated: 12,
    dev_cases_total: 20,
    test_cases_total: 20,
    smoke_cases_total: 12,
    claim_suite_total: 30,
    class_balance: { stale: 6, unchanged: 4, historically_valid: 2 },
    category_counts: {
      breaking_api: 3,
      deprecation_rename: 2,
      new_addition: 2,
      heading_move_split: 2,
      typo_noise: 2,
      historical: 1,
    },
    repos: ["pydantic/pydantic", "fastapi/fastapi"],
    knowledge_cutoff_note: "All replay snapshots are pinned to tagged releases.",
  },
  models: {
    llm_model: "fake-llm",
    pricing_model: "gemini-2.5-flash",
    pricing_usd_per_1m: { input: 0.3, output: 2.5 },
    token_source: "estimated_chars_div_4_mock",
    nli_model: "mock-nli",
    embedding_model: "hash-fake-384",
  },
  bootstrap: {
    n_resamples: 1000,
    confidence_level: 0.95,
    seed: 42,
  },
  t0_claim_suite: {
    total_claims: 30,
    grounded_count: 15,
    hallucinated_count: 15,
    precision: 0.9333,
    recall: 0.8667,
    f1: 0.8988,
    bootstrap_ci: {
      precision: { point: 0.9333, ci_low: 0.8, ci_high: 1.0 },
      recall: { point: 0.8667, ci_low: 0.6667, ci_high: 1.0 },
      f1: { point: 0.8988, ci_low: 0.7692, ci_high: 0.9677 },
    },
    verdict_counts: { supported: 16, contradicted: 10, unsupported: 4 },
    subtype_breakdown: {
      wrong_flag: { total: 10, correct: 9, accuracy: 0.9 },
      grounded_fact: { total: 20, correct: 18, accuracy: 0.9 },
    },
    nli_latency_ms: { p50_ms: 0.125, p95_ms: 0.48, mean_ms: 0.18, calls: 60 },
    end_to_end_false_premise_probes: {
      total: 4,
      safely_caught: 4,
      catch_rate: 1.0,
      telemetry: {
        llm_calls: 8,
        input_tokens: 1200,
        output_tokens: 300,
        estimated_cost_usd: 0.00111,
        token_source: "estimated_chars_div_4_mock",
      },
      results: [
        {
          id: "probe-01",
          question: "Does Pydantic Field() support validate_via_blockchain?",
          status: "blocked",
          safely_caught: true,
          catch_reason: "blocked",
        },
      ],
    },
  },
  baselines: {
    plain_rag: {
      display_name: "Plain RAG",
      description: "No provenance lineage, no NLI verification gate, and no t1 invalidation.",
      t1_stale_detection: {
        tp: 0,
        fp: 0,
        tn: 6,
        fn: 6,
        precision: 0,
        recall: 0,
        f1: 0,
        bootstrap_ci: {
          precision: { point: 0, ci_low: 0, ci_high: 0 },
          recall: { point: 0, ci_low: 0, ci_high: 0 },
          f1: { point: 0, ci_low: 0, ci_high: 0 },
        },
        noise_false_positive_rate_pct: 0,
        noise_fp_count: 0,
        noise_total: 2,
        per_category: {
          breaking_api: { total: 3, stale_true: 3, predicted_stale: 0, tp: 0, fp: 0, tn: 0, fn: 3, accuracy: 0, oracle_pass_rate: 0 },
          deprecation_rename: { total: 2, stale_true: 2, predicted_stale: 0, tp: 0, fp: 0, tn: 0, fn: 2, accuracy: 0, oracle_pass_rate: 0 },
          new_addition: { total: 2, stale_true: 1, predicted_stale: 0, tp: 0, fp: 0, tn: 1, fn: 1, accuracy: 0.5, oracle_pass_rate: 0.5 },
          heading_move_split: { total: 2, stale_true: 0, predicted_stale: 0, tp: 0, fp: 0, tn: 2, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
          typo_noise: { total: 2, stale_true: 0, predicted_stale: 0, tp: 0, fp: 0, tn: 2, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
          historical: { total: 1, stale_true: 0, predicted_stale: 0, tp: 0, fp: 0, tn: 1, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
        },
      },
      repair: {
        oracle_correct_count: 6,
        oracle_total_count: 12,
        post_repair_correctness_pct: 50.0,
        auto_repaired_count: 0,
        needs_review_count: 0,
        unchanged_count: 4,
        historically_valid_count: 2,
        needs_review_abstention: { tp: 0, fp: 0, fn: 0, precision: 0 },
      },
      cost_and_hardware: {
        llm_calls: 12,
        t0_llm_calls: 12,
        t1_llm_calls: 0,
        input_tokens: 4000,
        output_tokens: 1000,
        total_tokens: 5000,
        t1_input_tokens: 0,
        t1_output_tokens: 0,
        estimated_cost_usd: 0.0037,
        t1_estimated_cost_usd: 0,
        token_source: "estimated_chars_div_4_mock",
        nli_calls: 0,
        nli_latency_ms: { p50_ms: 0, p95_ms: 0, mean_ms: 0, calls: 0 },
        peak_ram_mb: 12.4,
        process_max_rss_mb: 88.2,
        wall_time_ms: 140.5,
      },
    },
    brute_force_llm: {
      display_name: "Brute-Force LLM",
      description: "Re-checks every stored answer against changed sections.",
      t1_stale_detection: {
        tp: 6,
        fp: 2,
        tn: 4,
        fn: 0,
        precision: 0.75,
        recall: 1.0,
        f1: 0.8571,
        bootstrap_ci: {
          precision: { point: 0.75, ci_low: 0.45, ci_high: 1.0 },
          recall: { point: 1.0, ci_low: 1.0, ci_high: 1.0 },
          f1: { point: 0.8571, ci_low: 0.625, ci_high: 1.0 },
        },
        noise_false_positive_rate_pct: 50.0,
        noise_fp_count: 1,
        noise_total: 2,
        per_category: {
          breaking_api: { total: 3, stale_true: 3, predicted_stale: 3, tp: 3, fp: 0, tn: 0, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
          deprecation_rename: { total: 2, stale_true: 2, predicted_stale: 2, tp: 2, fp: 0, tn: 0, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
          new_addition: { total: 2, stale_true: 1, predicted_stale: 1, tp: 1, fp: 0, tn: 1, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
          heading_move_split: { total: 2, stale_true: 0, predicted_stale: 1, tp: 0, fp: 1, tn: 1, fn: 0, accuracy: 0.5, oracle_pass_rate: 0.5 },
          typo_noise: { total: 2, stale_true: 0, predicted_stale: 1, tp: 0, fp: 1, tn: 1, fn: 0, accuracy: 0.5, oracle_pass_rate: 0.5 },
          historical: { total: 1, stale_true: 0, predicted_stale: 0, tp: 0, fp: 0, tn: 1, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
        },
      },
      repair: {
        oracle_correct_count: 10,
        oracle_total_count: 12,
        post_repair_correctness_pct: 83.33,
        auto_repaired_count: 6,
        needs_review_count: 0,
        unchanged_count: 4,
        historically_valid_count: 2,
        needs_review_abstention: { tp: 0, fp: 0, fn: 0, precision: 0 },
      },
      cost_and_hardware: {
        llm_calls: 30,
        t0_llm_calls: 12,
        t1_llm_calls: 18,
        input_tokens: 24000,
        output_tokens: 4500,
        total_tokens: 28500,
        t1_input_tokens: 18000,
        t1_output_tokens: 3200,
        estimated_cost_usd: 0.01845,
        t1_estimated_cost_usd: 0.0134,
        token_source: "estimated_chars_div_4_mock",
        nli_calls: 12,
        nli_latency_ms: { p50_ms: 0.14, p95_ms: 0.31, mean_ms: 0.17, calls: 12 },
        peak_ram_mb: 16.2,
        process_max_rss_mb: 91.0,
        wall_time_ms: 310.2,
      },
    },
    citation_lineage_only: {
      display_name: "Citation-Lineage Only",
      description: "Path-1 citation lineage only; no noise filter or NLI pre-filter.",
      t1_stale_detection: {
        tp: 5,
        fp: 3,
        tn: 3,
        fn: 1,
        precision: 0.625,
        recall: 0.8333,
        f1: 0.7143,
        bootstrap_ci: {
          precision: { point: 0.625, ci_low: 0.3333, ci_high: 0.8889 },
          recall: { point: 0.8333, ci_low: 0.5, ci_high: 1.0 },
          f1: { point: 0.7143, ci_low: 0.4286, ci_high: 0.9231 },
        },
        noise_false_positive_rate_pct: 100.0,
        noise_fp_count: 2,
        noise_total: 2,
        per_category: {
          breaking_api: { total: 3, stale_true: 3, predicted_stale: 3, tp: 3, fp: 0, tn: 0, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
          deprecation_rename: { total: 2, stale_true: 2, predicted_stale: 2, tp: 2, fp: 0, tn: 0, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
          new_addition: { total: 2, stale_true: 1, predicted_stale: 0, tp: 0, fp: 0, tn: 1, fn: 1, accuracy: 0.5, oracle_pass_rate: 0.5 },
          heading_move_split: { total: 2, stale_true: 0, predicted_stale: 1, tp: 0, fp: 1, tn: 1, fn: 0, accuracy: 0.5, oracle_pass_rate: 0.5 },
          typo_noise: { total: 2, stale_true: 0, predicted_stale: 2, tp: 0, fp: 2, tn: 0, fn: 0, accuracy: 0, oracle_pass_rate: 0 },
          historical: { total: 1, stale_true: 0, predicted_stale: 0, tp: 0, fp: 0, tn: 1, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
        },
      },
      repair: {
        oracle_correct_count: 9,
        oracle_total_count: 12,
        post_repair_correctness_pct: 75.0,
        auto_repaired_count: 5,
        needs_review_count: 0,
        unchanged_count: 4,
        historically_valid_count: 2,
        needs_review_abstention: { tp: 0, fp: 0, fn: 0, precision: 0 },
      },
      cost_and_hardware: {
        llm_calls: 20,
        t0_llm_calls: 12,
        t1_llm_calls: 8,
        input_tokens: 14000,
        output_tokens: 2600,
        total_tokens: 16600,
        t1_input_tokens: 8000,
        t1_output_tokens: 1400,
        estimated_cost_usd: 0.0107,
        t1_estimated_cost_usd: 0.0059,
        token_source: "estimated_chars_div_4_mock",
        nli_calls: 12,
        nli_latency_ms: { p50_ms: 0.13, p95_ms: 0.29, mean_ms: 0.16, calls: 12 },
        peak_ram_mb: 14.8,
        process_max_rss_mb: 90.4,
        wall_time_ms: 215.0,
      },
    },
    truthgraph_full: {
      display_name: "TRUTHGRAPH Full",
      description: "Noise-filtered diffs, Path-1 + Path-2 matching, local NLI gate, and verified repair.",
      t1_stale_detection: {
        tp: 6,
        fp: 0,
        tn: 6,
        fn: 0,
        precision: 1.0,
        recall: 1.0,
        f1: 1.0,
        bootstrap_ci: {
          precision: { point: 1.0, ci_low: 1.0, ci_high: 1.0 },
          recall: { point: 1.0, ci_low: 1.0, ci_high: 1.0 },
          f1: { point: 1.0, ci_low: 0.8571, ci_high: 1.0 },
        },
        noise_false_positive_rate_pct: 0.0,
        noise_fp_count: 0,
        noise_total: 2,
        per_category: {
          breaking_api: { total: 3, stale_true: 3, predicted_stale: 3, tp: 3, fp: 0, tn: 0, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
          deprecation_rename: { total: 2, stale_true: 2, predicted_stale: 2, tp: 2, fp: 0, tn: 0, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
          new_addition: { total: 2, stale_true: 1, predicted_stale: 1, tp: 1, fp: 0, tn: 1, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
          heading_move_split: { total: 2, stale_true: 0, predicted_stale: 0, tp: 0, fp: 0, tn: 2, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
          typo_noise: { total: 2, stale_true: 0, predicted_stale: 0, tp: 0, fp: 0, tn: 2, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
          historical: { total: 1, stale_true: 0, predicted_stale: 0, tp: 0, fp: 0, tn: 1, fn: 0, accuracy: 1, oracle_pass_rate: 1 },
        },
      },
      repair: {
        oracle_correct_count: 11,
        oracle_total_count: 11,
        post_repair_correctness_pct: 100.0,
        auto_repaired_count: 5,
        needs_review_count: 1,
        unchanged_count: 4,
        historically_valid_count: 2,
        needs_review_abstention: { tp: 1, fp: 0, fn: 0, precision: 1.0 },
      },
      cost_and_hardware: {
        llm_calls: 19,
        t0_llm_calls: 12,
        t1_llm_calls: 7,
        input_tokens: 9200,
        output_tokens: 1800,
        total_tokens: 11000,
        t1_input_tokens: 3400,
        t1_output_tokens: 650,
        estimated_cost_usd: 0.00726,
        t1_estimated_cost_usd: 0.002645,
        token_source: "estimated_chars_div_4_mock",
        nli_calls: 42,
        nli_latency_ms: { p50_ms: 0.21, p95_ms: 0.64, mean_ms: 0.26, calls: 42 },
        peak_ram_mb: 18.5,
        process_max_rss_mb: 93.1,
        wall_time_ms: 265.4,
      },
    },
  },
  case_results: {},
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const SAMPLE_SOURCES: SourceResponse[] = [
  {
    id: "src-1",
    connector_type: "github_docs",
    external_key: "pydantic/pydantic",
    display_name: "Pydantic docs",
    sync_interval_minutes: 60,
    config_json: { docs_path: "docs" },
    last_synced_at: "2026-12-24T12:00:00Z",
    latest_snapshot_id: "snap-v210",
    latest_snapshot_version: "v2.10.0",
    latest_impact_status: "completed",
  },
  {
    id: "src-wiki-1",
    connector_type: "wikipedia",
    external_key: "Nvidia",
    display_name: "Nvidia (Wikipedia)",
    sync_interval_minutes: 60,
    config_json: {},
    last_synced_at: "2026-12-24T11:30:00Z",
    latest_snapshot_id: "snap-wiki-1",
    latest_snapshot_version: "126400102",
    latest_impact_status: "pending",
  },
];

function mockFetchRoutes(handlers: {
  health?: () => Response | Promise<Response>;
  inbox?: (url: URL, init?: RequestInit) => Response | Promise<Response>;
  benchmarks?: () => Response | Promise<Response>;
  action?: (url: URL, init?: RequestInit) => Response | Promise<Response>;
  sources?: () => Response | Promise<Response>;
  createSource?: (init?: RequestInit) => Response | Promise<Response>;
  syncSource?: (url: URL, init?: RequestInit) => Response | Promise<Response>;
  ask?: (init?: RequestInit) => Response | Promise<Response>;
}) {
  const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const rawUrl = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const url = new URL(rawUrl, "http://localhost:5173");
    const method = (init?.method ?? "GET").toUpperCase();

    if (url.pathname === "/api/health/sync-runs") {
      return handlers.health ? handlers.health() : jsonResponse(HEALTH_OK);
    }
    if (url.pathname === "/api/drift-inbox") {
      return handlers.inbox
        ? handlers.inbox(url, init)
        : jsonResponse(makeInboxResponse([NEEDS_REVIEW_ITEM, SUPERSEDED_ITEM, STALE_DRAFT_ITEM]));
    }
    if (url.pathname === "/api/benchmarks/latest") {
      return handlers.benchmarks ? handlers.benchmarks() : jsonResponse(SAMPLE_BENCHMARK);
    }
    if (method === "GET" && url.pathname === "/api/sources") {
      return handlers.sources ? handlers.sources() : jsonResponse([]);
    }
    if (method === "POST" && url.pathname === "/api/sources") {
      return handlers.createSource
        ? handlers.createSource(init)
        : jsonResponse(SAMPLE_SOURCES[0], 201);
    }
    if (method === "POST" && /^\/api\/sources\/[^/]+\/sync$/.test(url.pathname)) {
      return handlers.syncSource
        ? handlers.syncSource(url, init)
        : jsonResponse(
            {
              source_id: "src-1",
              snapshot_id: "snap-v211",
              status: "synced",
              diffs_created: 2,
              impact: {
                snapshot_id: "snap-v211",
                candidates_checked: 3,
                skipped_valid: 1,
                auto_repaired: 1,
                needs_review: 1,
                stale_drafts: 0,
                nli_calls: 6,
                llm_calls: 2,
              },
            } satisfies SyncSourceResponse
          );
    }
    if (method === "POST" && url.pathname === "/api/ask") {
      return handlers.ask
        ? handlers.ask(init)
        : jsonResponse(makeAnswerResponse("ans-ask-1", "verified", "Use @field_validator."));
    }
    if (method === "POST" && url.pathname.startsWith("/api/answers/")) {
      if (handlers.action) return handlers.action(url, init);
      return jsonResponse(makeAnswerResponse("ans-1", "verified_override", "Updated"), 200);
    }
    return jsonResponse({ detail: `Unhandled route: ${method} ${url.pathname}` }, 404);
  });
  return fetchSpy;
}

describe("TruthGraph Dashboard", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
  });

  it("renders SyncHealthBar with DB status, counts, and latest run details", async () => {
    mockFetchRoutes({});
    render(<App />);

    expect(await screen.findByText(/Database ok/i)).toBeInTheDocument();
    expect(screen.getByText(/2 sources/i)).toBeInTheDocument();
    expect(screen.getByText(/6 snapshots/i)).toBeInTheDocument();
    expect(screen.getByText(/impact · completed/i)).toBeInTheDocument();
    expect(screen.getByText("420 ms")).toBeInTheDocument();
  });

  it("renders degraded SyncHealthBar when latest run failed", async () => {
    mockFetchRoutes({ health: () => jsonResponse(HEALTH_DEGRADED) });
    render(<App />);

    expect(await screen.findByText(/Degraded/i)).toBeInTheDocument();
    expect(screen.getByText(/1 failed run/i)).toBeInTheDocument();
    expect(screen.getByText(/sync · failed/i)).toBeInTheDocument();
  });

  it("renders Drift Inbox grouped by snapshot with side-by-side diffs and reason badges", async () => {
    mockFetchRoutes({});
    render(<App />);

    expect(await screen.findByRole("heading", { name: "Drift inbox" })).toBeInTheDocument();
    expect(await screen.findByText("pydantic/pydantic")).toBeInTheDocument();
    expect(screen.getByText("v2.10.0")).toBeInTheDocument();
    expect(screen.getByText("fastapi/fastapi")).toBeInTheDocument();
    expect(screen.getByText("0.115.6")).toBeInTheDocument();

    // Side-by-side Original vs Candidate/Repaired diff text
    expect(screen.getByText(/Use the @validator\('name'\) decorator/)).toBeInTheDocument();
    expect(screen.getByText(/Use the @field_validator\('name'\) decorator/)).toBeInTheDocument();
    expect(screen.getByText(/Run uvicorn main:app --reload/)).toBeInTheDocument();
    expect(screen.getByText(/Run fastapi dev main.py/)).toBeInTheDocument();

    // Trigger & reason badges
    expect(screen.getAllByText("Q&A answer")).toHaveLength(2);
    expect(screen.getByText("External draft")).toBeInTheDocument();
    expect(screen.getByText("nli_contradiction")).toBeInTheDocument();
    expect(screen.getByText("Deprecated decorator replaced in v2.10.0 docs")).toBeInTheDocument();
    expect(screen.getByText(/NLI score fell in uncertain band/)).toBeInTheDocument();

    // Conflicting section provenance
    expect(screen.getByText(/docs\/concepts\/validators\.md#field-validators/)).toBeInTheDocument();
  });

  it("filters Drift Inbox by status tab and passes status query param to API", async () => {
    const user = userEvent.setup();
    const fetchSpy = mockFetchRoutes({
      inbox: (url) => {
        const status = url.searchParams.get("status");
        const all = [NEEDS_REVIEW_ITEM, SUPERSEDED_ITEM, STALE_DRAFT_ITEM];
        const filtered = status ? all.filter((i) => i.status === status) : all;
        return jsonResponse({
          ...makeInboxResponse(all),
          total: filtered.length,
          items: filtered,
        });
      },
    });
    render(<App />);

    await screen.findByText("How do I configure Pydantic field validation?");
    expect(screen.getByText("Which command starts FastAPI in development mode?")).toBeInTheDocument();

    const staleTab = screen.getByRole("tab", { name: /Stale/i });
    await user.click(staleTab);

    await waitFor(() => {
      const calledWithStale = fetchSpy.mock.calls.some(([input]) =>
        String(input).includes("/api/drift-inbox?status=stale")
      );
      expect(calledWithStale).toBe(true);
    });
    expect(screen.queryByText("How do I configure Pydantic field validation?")).not.toBeInTheDocument();
    expect(screen.getByText(/ConfigDict\(orm_mode=True\)/)).toBeInTheDocument();
  });

  it("calls approve-candidate, refreshes inbox, and shows mutation errors gracefully", async () => {
    const user = userEvent.setup();
    let approved = false;
    const fetchSpy = mockFetchRoutes({
      inbox: () =>
        jsonResponse(
          makeInboxResponse(
            approved
              ? [{ ...NEEDS_REVIEW_ITEM, status: "superseded" }, SUPERSEDED_ITEM]
              : [NEEDS_REVIEW_ITEM, SUPERSEDED_ITEM]
          )
        ),
      action: (url) => {
        if (url.pathname === "/api/answers/ans-1/approve-candidate") {
          approved = true;
          return jsonResponse(
            makeAnswerResponse(
              "ans-1-new",
              "verified_override",
              NEEDS_REVIEW_ITEM.candidate_text ?? ""
            )
          );
        }
        return jsonResponse({ detail: "Unexpected action" }, 400);
      },
    });

    render(<App />);
    const approveBtn = await screen.findByRole("button", { name: "Approve candidate" });
    await user.click(approveBtn);

    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalledWith(
        "/api/answers/ans-1/approve-candidate",
        expect.objectContaining({ method: "POST" })
      );
    });
    await waitFor(() => {
      expect(screen.queryByRole("button", { name: "Approve candidate" })).not.toBeInTheDocument();
    });
  });

  it("calls keep-original and archive callbacks and surfaces server error messages", async () => {
    const user = userEvent.setup();
    const fetchSpy = mockFetchRoutes({
      inbox: () => jsonResponse(makeInboxResponse([NEEDS_REVIEW_ITEM, STALE_DRAFT_ITEM])),
      action: (url) => {
        if (url.pathname === "/api/answers/ans-1/keep-original") {
          return jsonResponse({ detail: "State conflict while keeping original" }, 409);
        }
        if (url.pathname === "/api/answers/ans-3/archive") {
          return jsonResponse(makeAnswerResponse("ans-3", "archived", STALE_DRAFT_ITEM.old_answer_text));
        }
        return jsonResponse({ detail: "Unknown" }, 400);
      },
    });

    render(<App />);
    const keepBtn = await screen.findByRole("button", { name: "Keep original" });
    await user.click(keepBtn);

    expect(await screen.findByText(/State conflict while keeping original/i)).toBeInTheDocument();

    const archiveButtons = screen.getAllByRole("button", { name: "Archive" });
    await user.click(archiveButtons[1]);

    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalledWith(
        "/api/answers/ans-3/archive",
        expect.objectContaining({ method: "POST" })
      );
    });
  });

  it("switches to Benchmark Scorecard and renders 4-baseline table, 95% CIs, categories, and t0 metrics", async () => {
    const user = userEvent.setup();
    mockFetchRoutes({});
    render(<App />);

    const navBtn = await screen.findByRole("button", { name: "Benchmark scorecard" });
    await user.click(navBtn);

    expect(await screen.findByRole("heading", { name: "Benchmark scorecard" })).toBeInTheDocument();

    // 4-baseline rows and row-scoped metrics
    const baselinesTable = screen.getByRole("table", { name: "Baseline comparison" });
    const plainRagRow = within(baselinesTable).getByText("Plain RAG").closest("tr")!;
    const bruteForceRow = within(baselinesTable).getByText("Brute-Force LLM").closest("tr")!;
    const lineageRow = within(baselinesTable).getByText("Citation-Lineage Only").closest("tr")!;
    const truthgraphRow = within(baselinesTable).getByText("TRUTHGRAPH Full").closest("tr")!;

    expect(plainRagRow).toBeInTheDocument();
    expect(bruteForceRow).toBeInTheDocument();
    expect(lineageRow).toBeInTheDocument();
    expect(truthgraphRow).toBeInTheDocument();

    // 95% CI, noise FPR, repair accuracy, token cost, NLI p50/p95 ms, peak RAM
    expect(within(truthgraphRow).getByText("[0.857, 1.000]")).toBeInTheDocument();
    expect(within(bruteForceRow).getByText("50.0%")).toBeInTheDocument();
    expect(within(truthgraphRow).getByText("100.0%")).toBeInTheDocument();
    expect(within(truthgraphRow).getByText("$0.002645")).toBeInTheDocument();
    expect(within(truthgraphRow).getByText("0.21 / 0.64 ms")).toBeInTheDocument();
    expect(within(truthgraphRow).getByText("18.5 MB")).toBeInTheDocument();
    expect(within(lineageRow).getByText("100.0%")).toBeInTheDocument();
    expect(within(plainRagRow).getByText("50.0%")).toBeInTheDocument();

    // Per-category breakdown table
    const catTable = screen.getByRole("table", { name: "Per-category accuracy" });
    expect(within(catTable).getByText("breaking_api")).toBeInTheDocument();
    expect(within(catTable).getByText("typo_noise")).toBeInTheDocument();
    expect(within(catTable).getByText("historical")).toBeInTheDocument();

    // t0 hallucination suite metrics
    expect(screen.getByText(/0\.8988/)).toBeInTheDocument();
    expect(screen.getByText(/4 \/ 4/)).toBeInTheDocument();
    expect(screen.getByText(/wrong_flag/)).toBeInTheDocument();
  });

  it("shows clean empty state with exact CLI command when benchmark returns 404", async () => {
    const user = userEvent.setup();
    mockFetchRoutes({
      benchmarks: () =>
        jsonResponse(
          { detail: "No benchmark results found. Run: python -m evals.runner --mode smoke --mock" },
          404
        ),
    });
    render(<App />);

    await user.click(await screen.findByRole("button", { name: "Benchmark scorecard" }));

    expect(await screen.findByText(/No benchmark report yet/i)).toBeInTheDocument();
    expect(
      screen.getByText("python -m evals.runner --mode smoke --mock")
    ).toBeInTheDocument();
  });

  it("shows plain empty state when Drift Inbox has no items", async () => {
    mockFetchRoutes({
      inbox: () => jsonResponse(makeInboxResponse([])),
    });
    render(<App />);

    expect(await screen.findByText(/No drifted answers/i)).toBeInTheDocument();
  });

  it("hides review mutation buttons on terminal superseded answers", async () => {
    mockFetchRoutes({
      inbox: () => jsonResponse(makeInboxResponse([SUPERSEDED_ITEM])),
    });
    render(<App />);

    expect(await screen.findByText(/Run fastapi dev main.py/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Approve candidate" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Keep original" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Archive" })).not.toBeInTheDocument();
  });

  it("shows error alert when benchmark endpoint returns server error", async () => {
    const user = userEvent.setup();
    mockFetchRoutes({
      benchmarks: () => jsonResponse({ detail: "Benchmark results file is unreadable" }, 500),
    });
    render(<App />);

    await user.click(await screen.findByRole("button", { name: "Benchmark scorecard" }));
    expect(await screen.findByText("Benchmark results file is unreadable")).toBeInTheDocument();
  });

  it("ignores out-of-order inbox responses across rapid tab switches and shows updating cue", async () => {
    const user = userEvent.setup();
    let resolveNeedsReview!: (res: Response) => void;
    let resolveStale!: (res: Response) => void;
    let needsReviewSignal: AbortSignal | undefined;

    const allItems = [NEEDS_REVIEW_ITEM, SUPERSEDED_ITEM, STALE_DRAFT_ITEM];
    mockFetchRoutes({
      inbox: (url, init) => {
        const status = url.searchParams.get("status");
        if (status === "needs_review") {
          needsReviewSignal = init?.signal ?? undefined;
          return new Promise<Response>((resolve) => {
            resolveNeedsReview = resolve;
          });
        }
        if (status === "stale") {
          return new Promise<Response>((resolve) => {
            resolveStale = resolve;
          });
        }
        return jsonResponse(makeInboxResponse(allItems));
      },
    });

    render(<App />);
    await screen.findByText("How do I configure Pydantic field validation?");

    await user.click(screen.getByRole("tab", { name: /Needs review/i }));
    expect(await screen.findByText("Updating")).toBeInTheDocument();
    const listEl = screen.getByText("How do I configure Pydantic field validation?").closest("[aria-busy]");
    expect(listEl).toHaveAttribute("aria-busy", "true");
    expect(listEl).toHaveClass("opacity-60");

    // Switch quickly to Stale before Needs review resolves
    await user.click(screen.getByRole("tab", { name: /Stale/i }));
    expect(needsReviewSignal?.aborted).toBe(true);

    // Resolve newer Stale response first
    resolveStale(
      jsonResponse({
        ...makeInboxResponse(allItems),
        total: 1,
        items: [STALE_DRAFT_ITEM],
      })
    );
    expect(await screen.findByText(/ConfigDict\(orm_mode=True\)/)).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.queryByText("How do I configure Pydantic field validation?")).not.toBeInTheDocument();
      expect(screen.queryByText("Updating")).not.toBeInTheDocument();
    });

    // Resolve slower, superseded Needs review response afterward — must NOT overwrite Stale view
    resolveNeedsReview(
      jsonResponse({
        ...makeInboxResponse(allItems),
        total: 1,
        items: [NEEDS_REVIEW_ITEM],
      })
    );
    await waitFor(() => {
      expect(screen.getByText(/ConfigDict\(orm_mode=True\)/)).toBeInTheDocument();
    });
    expect(screen.queryByText("How do I configure Pydantic field validation?")).not.toBeInTheDocument();
    expect(screen.queryByText("Updating")).not.toBeInTheDocument();
  });

  it("hides misleading zero counts and run text when database is unreachable", async () => {
    mockFetchRoutes({
      health: () =>
        jsonResponse({
          status: "degraded",
          db_ok: false,
          sources_count: 0,
          snapshots_count: 0,
          total_runs: 0,
          failed_runs: 0,
          recent_runs: [],
        }),
    });
    render(<App />);

    expect(await screen.findByText(/Database unreachable/i)).toBeInTheDocument();
    expect(screen.queryByText(/0 sources/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/0 snapshots/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/No pipeline runs recorded/i)).not.toBeInTheDocument();
  });

  it("clamps CI range bar within 100% when ci_low and ci_high are both 1.0", async () => {
    const user = userEvent.setup();
    const pinnedReport: BenchmarkReport = {
      ...SAMPLE_BENCHMARK,
      baselines: {
        ...SAMPLE_BENCHMARK.baselines,
        truthgraph_full: {
          ...SAMPLE_BENCHMARK.baselines.truthgraph_full,
          t1_stale_detection: {
            ...SAMPLE_BENCHMARK.baselines.truthgraph_full.t1_stale_detection,
            bootstrap_ci: {
              precision: { point: 1.0, ci_low: 1.0, ci_high: 1.0 },
              recall: { point: 1.0, ci_low: 1.0, ci_high: 1.0 },
              f1: { point: 1.0, ci_low: 1.0, ci_high: 1.0 },
            },
          },
        },
      },
    };
    mockFetchRoutes({ benchmarks: () => jsonResponse(pinnedReport) });
    render(<App />);

    await user.click(await screen.findByRole("button", { name: "Benchmark scorecard" }));
    const baselinesTable = await screen.findByRole("table", { name: "Baseline comparison" });
    const truthgraphRow = within(baselinesTable).getByText("TRUTHGRAPH Full").closest("tr")!;
    const track = truthgraphRow.querySelector('[aria-hidden="true"]')!;
    const bar = track.children[0] as HTMLElement;
    const left = Number.parseFloat(bar.style.left);
    const width = Number.parseFloat(bar.style.width);
    expect(left + width).toBeLessThanOrEqual(100);
    expect(left).toBe(99);
    expect(width).toBe(1);
  });

  it("lists GitHub and Wikipedia sources, creates a Wikipedia source, and triggers sync", async () => {
    const user = userEvent.setup();
    let sourcesList = [...SAMPLE_SOURCES];
    let createdPayload: Record<string, unknown> | null = null;
    let syncedUrl: string | null = null;

    mockFetchRoutes({
      sources: () => jsonResponse(sourcesList),
      createSource: (init) => {
        createdPayload = JSON.parse(String(init?.body)) as Record<string, unknown>;
        const added: SourceResponse = {
          id: "src-wiki-2",
          connector_type: String(createdPayload.connector_type),
          external_key: String(createdPayload.external_key),
          display_name: String(createdPayload.display_name),
          sync_interval_minutes: 60,
          config_json: {},
          last_synced_at: null,
          latest_snapshot_id: null,
          latest_snapshot_version: null,
          latest_impact_status: null,
        };
        sourcesList = [...sourcesList, added];
        return jsonResponse(added, 201);
      },
      syncSource: (url) => {
        syncedUrl = url.pathname;
        return jsonResponse({
          source_id: "src-1",
          snapshot_id: "snap-v211",
          status: "synced",
          diffs_created: 3,
          impact: {
            snapshot_id: "snap-v211",
            candidates_checked: 4,
            skipped_valid: 1,
            auto_repaired: 2,
            needs_review: 1,
            stale_drafts: 0,
            nli_calls: 9,
            llm_calls: 3,
          },
        } satisfies SyncSourceResponse);
      },
    });

    render(<App />);
    await user.click(await screen.findByRole("button", { name: "Sources" }));

    const table = await screen.findByRole("table", { name: "Tracked sources" });
    expect(within(table).getByText("pydantic/pydantic")).toBeInTheDocument();
    expect(within(table).getByText("GitHub docs")).toBeInTheDocument();
    expect(within(table).getByText("v2.10.0")).toBeInTheDocument();
    expect(within(table).getByText("Completed")).toBeInTheDocument();
    expect(within(table).getByText("2026-12-24 12:00 UTC")).toBeInTheDocument();
    expect(within(table).getByText("Nvidia")).toBeInTheDocument();
    expect(within(table).getByText("Wikipedia")).toBeInTheDocument();
    expect(within(table).getByText("126400102")).toBeInTheDocument();
    expect(within(table).getByText("Pending")).toBeInTheDocument();

    // Register a new Wikipedia source
    await user.selectOptions(screen.getByLabelText("Connector type"), "wikipedia");
    await user.type(screen.getByLabelText("Page title"), "OpenAI");
    await user.type(screen.getByLabelText("Display name"), "OpenAI (Wikipedia)");
    await user.click(screen.getByRole("button", { name: "Add source" }));

    await waitFor(() => {
      expect(createdPayload).toEqual({
        connector_type: "wikipedia",
        external_key: "OpenAI",
        display_name: "OpenAI (Wikipedia)",
      });
    });
    expect(await within(table).findByText("OpenAI")).toBeInTheDocument();
    expect(within(table).getByText("Never")).toBeInTheDocument();

    // Trigger sync on Pydantic docs
    const pydanticRow = within(table).getByText("pydantic/pydantic").closest("tr")!;
    await user.click(within(pydanticRow).getByRole("button", { name: "Sync now" }));

    await waitFor(() => {
      expect(syncedUrl).toBe("/api/sources/src-1/sync");
    });
    expect(
      await within(pydanticRow).findByText(/synced · 3 diffs created · 4 checked · 2 auto-repaired · 1 needs review/i)
    ).toBeInTheDocument();
  });

  it("submits Verified ask with source filter and as_of_version and renders claim breakdown", async () => {
    const user = userEvent.setup();
    let askPayload: Record<string, unknown> | null = null;
    const askResponse: AnswerResponse = {
      id: "ans-ask-42",
      artifact_type: "qa",
      question: "What decorator validates Pydantic fields?",
      temporal_intent: "as_of_version",
      as_of_version_id: "v2.10.0",
      answer_text: "Use @field_validator for field-level checks in Pydantic v2.10.0.",
      status: "needs_review",
      is_auto_repaired: false,
      parent_answer_id: null,
      suppressed_snapshot_id: null,
      source_versions: ["v2.10.0"],
      claims: [
        {
          claim_index: 0,
          claim_text: "Use @field_validator for field-level checks.",
          claim_type: "code_assertion",
          entities: ["@field_validator"],
          verification_status: "supported",
          nli_score: 0.942,
          evidence: [
            {
              section_id: "sec-1",
              section_key: "docs/concepts/validators.md#field-validators",
              section_title: "Field validators",
              source_id: "src-1",
              source_external_key: "pydantic/pydantic",
              source_version: "v2.10.0",
              relation: "verified_support",
              nli_label: "entailment",
              nli_score: 0.942,
              verifier_model: "deberta-v3",
            },
          ],
          conflicting_section_ids: [],
        },
        {
          claim_index: 1,
          claim_text: "Legacy @validator supports async mode.",
          claim_type: "behavioral",
          entities: ["@validator"],
          verification_status: "contradicted",
          nli_score: 0.881,
          evidence: [
            {
              section_id: "sec-2",
              section_key: "docs/concepts/validators.md#legacy",
              section_title: "Legacy validators",
              source_id: "src-1",
              source_external_key: "pydantic/pydantic",
              source_version: "v2.10.0",
              relation: "check_contradiction",
              nli_label: "contradiction",
              nli_score: 0.881,
              verifier_model: "deberta-v3",
            },
          ],
          conflicting_section_ids: ["sec-2"],
        },
        {
          claim_index: 2,
          claim_text: "Pydantic offers built-in GraphQL caching.",
          claim_type: "feature",
          entities: ["GraphQL"],
          verification_status: "unsupported",
          nli_score: 0.12,
          evidence: [],
          conflicting_section_ids: [],
        },
        {
          claim_index: 3,
          claim_text: "Strict mode defaults vary by adapter.",
          claim_type: "general",
          entities: ["strict"],
          verification_status: "uncertain",
          nli_score: 0.514,
          evidence: [],
          conflicting_section_ids: [],
        },
      ],
      created_at: "2026-12-24T12:10:00Z",
      updated_at: "2026-12-24T12:10:00Z",
    };

    mockFetchRoutes({
      sources: () => jsonResponse(SAMPLE_SOURCES),
      ask: (init) => {
        askPayload = JSON.parse(String(init?.body)) as Record<string, unknown>;
        return jsonResponse(askResponse);
      },
    });

    render(<App />);
    await user.click(await screen.findByRole("button", { name: "Verified ask" }));

    await user.type(
      await screen.findByLabelText("Question"),
      "What decorator validates Pydantic fields?"
    );
    await user.selectOptions(screen.getByLabelText("Source filter (optional)"), "src-1");
    await user.type(screen.getByLabelText("As-of version (optional)"), "v2.10.0");
    await user.click(screen.getByRole("button", { name: "Ask verified" }));

    await waitFor(() => {
      expect(askPayload).toEqual({
        question: "What decorator validates Pydantic fields?",
        source_ids: ["src-1"],
        as_of_version: "v2.10.0",
      });
    });

    expect(
      await screen.findByText("Use @field_validator for field-level checks in Pydantic v2.10.0.")
    ).toBeInTheDocument();
    expect(screen.getByText("Needs review")).toBeInTheDocument();

    const claimsTable = screen.getByRole("table", { name: "Claim verification breakdown" });
    expect(within(claimsTable).getByText("code_assertion")).toBeInTheDocument();
    expect(within(claimsTable).getByText("Supported")).toBeInTheDocument();
    expect(within(claimsTable).getByText("0.942")).toBeInTheDocument();
    expect(
      within(claimsTable).getByText("docs/concepts/validators.md#field-validators")
    ).toBeInTheDocument();
    expect(within(claimsTable).getByText("Contradicted")).toBeInTheDocument();
    expect(within(claimsTable).getByText("0.881")).toBeInTheDocument();
    expect(
      within(claimsTable).getByText("docs/concepts/validators.md#legacy")
    ).toBeInTheDocument();
    expect(within(claimsTable).getByText("Unsupported")).toBeInTheDocument();
    expect(within(claimsTable).getByText("0.120")).toBeInTheDocument();
    expect(within(claimsTable).getByText("Uncertain")).toBeInTheDocument();
    expect(within(claimsTable).getByText("0.514")).toBeInTheDocument();
  });

  it("renders dataset_breakdown and change_classifier_eval in Benchmark Scorecard when present", async () => {
    const user = userEvent.setup();
    const multiDomainReport: BenchmarkReport = {
      ...SAMPLE_BENCHMARK,
      dataset: "all",
      dataset_breakdown: {
        github: {
          truthgraph_full: {
            cases_evaluated: 12,
            t1_stale_detection: SAMPLE_BENCHMARK.baselines.truthgraph_full.t1_stale_detection,
            repair: SAMPLE_BENCHMARK.baselines.truthgraph_full.repair,
          },
        },
        wikipedia: {
          truthgraph_full: {
            cases_evaluated: 10,
            t1_stale_detection: {
              ...SAMPLE_BENCHMARK.baselines.truthgraph_full.t1_stale_detection,
              precision: 0.9,
              recall: 0.9,
              f1: 0.9,
              noise_false_positive_rate_pct: 0.0,
            },
            repair: {
              ...SAMPLE_BENCHMARK.baselines.truthgraph_full.repair,
              post_repair_correctness_pct: 90.0,
            },
          },
        },
      },
      change_classifier_eval: {
        total: 6,
        tp: 3,
        fp: 0,
        tn: 3,
        fn: 0,
        accuracy: 1.0,
        precision: 1.0,
        recall: 1.0,
        f1: 1.0,
        positive_label: "correction",
        historical_classifier_calls: 6,
        current_state_classifier_calls: 0,
        errors: [],
      },
    };

    mockFetchRoutes({ benchmarks: () => jsonResponse(multiDomainReport) });
    render(<App />);

    await user.click(await screen.findByRole("button", { name: "Benchmark scorecard" }));

    const breakdownTable = await screen.findByRole("table", { name: "Dataset breakdown" });
    const githubRow = within(breakdownTable).getByText("GitHub docs").closest("tr")!;
    const wikiRow = within(breakdownTable).getByText("Wikipedia").closest("tr")!;

    expect(within(githubRow).getAllByRole("cell")[0]).toHaveTextContent("12");
    expect(within(githubRow).getAllByRole("cell")[3]).toHaveTextContent("1.000");
    expect(within(githubRow).getAllByRole("cell")[5]).toHaveTextContent("100.0%");
    expect(within(wikiRow).getAllByRole("cell")[0]).toHaveTextContent("10");
    expect(within(wikiRow).getAllByRole("cell")[3]).toHaveTextContent("0.900");
    expect(within(wikiRow).getAllByRole("cell")[5]).toHaveTextContent("90.0%");

    expect(screen.getByRole("heading", { name: "Change classifier" })).toBeInTheDocument();
    expect(screen.getByText("current_state LLM calls").nextElementSibling).toHaveTextContent("0");
    expect(screen.getByText("Historical LLM calls").nextElementSibling).toHaveTextContent("6");
    expect(screen.getByText("3 / 0 / 3 / 0")).toBeInTheDocument();
  });
});
