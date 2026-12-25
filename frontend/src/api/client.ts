export type ConnectorType = "github_docs" | "wikipedia";

export interface SourceCreateRequest {
  connector_type: ConnectorType;
  external_key: string;
  display_name: string;
  sync_interval_minutes?: number;
  config_json?: Record<string, unknown>;
}

export interface SourceResponse {
  id: string;
  connector_type: string;
  external_key: string;
  display_name: string;
  sync_interval_minutes: number;
  config_json: Record<string, unknown>;
  last_synced_at: string | null;
  latest_snapshot_id: string | null;
  latest_snapshot_version: string | null;
  latest_impact_status: string | null;
}

export interface ImpactSummaryResponse {
  snapshot_id: string;
  candidates_checked: number;
  skipped_valid: number;
  auto_repaired: number;
  needs_review: number;
  stale_drafts: number;
  nli_calls: number;
  llm_calls: number;
}

export interface SyncSourceResponse {
  source_id: string;
  snapshot_id: string | null;
  status: string;
  diffs_created: number;
  impact: ImpactSummaryResponse | null;
}

export interface AskRequest {
  question: string;
  source_ids?: string[] | null;
  as_of_version?: string | null;
}

export interface ConflictingSection {
  section_id: string;
  section_key: string;
  title: string;
  content: string;
  source_id: string;
  source_external_key: string | null;
  version_id: string | null;
}

export interface DriftInboxItem {
  answer_id: string;
  artifact_type: string;
  question: string | null;
  status: string;
  temporal_intent: string;
  as_of_version_id: string | null;
  old_answer_text: string;
  repaired_answer_id: string | null;
  repaired_answer_text: string | null;
  repaired_answer_status: string | null;
  is_auto_repaired: boolean;
  candidate_text: string | null;
  candidate_failure_reason: string | null;
  trigger_type: string | null;
  reason: string | null;
  snapshot_id: string | null;
  snapshot_version: string | null;
  source_id: string | null;
  source_external_key: string | null;
  conflicting_sections: ConflictingSection[];
  created_at: string;
  updated_at: string;
}

export interface DriftInboxResponse {
  total: number;
  counts_by_status: Record<string, number>;
  items: DriftInboxItem[];
}

export interface EvidenceResponse {
  section_id: string;
  section_key: string;
  section_title: string | null;
  source_id: string;
  source_external_key: string | null;
  source_version: string | null;
  relation: string;
  nli_label: string;
  nli_score: number;
  verifier_model: string;
}

export interface ClaimResponse {
  claim_index: number;
  claim_text: string;
  claim_type: string;
  entities: string[];
  verification_status: string;
  nli_score: number | null;
  evidence: EvidenceResponse[];
  conflicting_section_ids: string[];
}

export interface AnswerResponse {
  id: string;
  artifact_type: string;
  question: string | null;
  temporal_intent: string;
  as_of_version_id: string | null;
  answer_text: string;
  status: string;
  is_auto_repaired: boolean;
  parent_answer_id: string | null;
  suppressed_snapshot_id: string | null;
  source_versions: string[];
  claims: ClaimResponse[];
  created_at: string;
  updated_at: string;
}

export interface SyncRun {
  id: string;
  source_id: string;
  source_external_key: string | null;
  snapshot_id: string | null;
  snapshot_version: string | null;
  stage: string;
  status: string;
  sections_diffed: number;
  candidates_found: number;
  nli_calls: number;
  llm_calls: number;
  duration_ms: number;
  error_message: string | null;
  started_at: string;
  finished_at: string | null;
}

export interface SyncHealthResponse {
  status: "ok" | "degraded";
  db_ok: boolean;
  sources_count: number;
  snapshots_count: number;
  total_runs: number;
  failed_runs: number;
  recent_runs: SyncRun[];
}

export interface MetricCI {
  point: number;
  ci_low: number;
  ci_high: number;
}

export interface LatencySummary {
  p50_ms: number;
  p95_ms: number;
  mean_ms: number;
  calls: number;
}

export interface CategoryStats {
  total: number;
  stale_true: number;
  predicted_stale: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  accuracy: number;
  oracle_pass_rate: number;
}

export interface BaselineSummary {
  display_name: string;
  description: string;
  t1_stale_detection: {
    tp: number;
    fp: number;
    tn: number;
    fn: number;
    precision: number;
    recall: number;
    f1: number;
    bootstrap_ci: {
      precision: MetricCI;
      recall: MetricCI;
      f1: MetricCI;
    };
    noise_false_positive_rate_pct: number;
    noise_fp_count: number;
    noise_total: number;
    per_category: Record<string, CategoryStats>;
  };
  repair: {
    oracle_correct_count: number;
    oracle_total_count: number;
    post_repair_correctness_pct: number;
    auto_repaired_count: number;
    needs_review_count: number;
    unchanged_count: number;
    historically_valid_count: number;
    needs_review_abstention: {
      tp: number;
      fp: number;
      fn: number;
      precision: number;
    };
  };
  cost_and_hardware: {
    llm_calls: number;
    t0_llm_calls: number;
    t1_llm_calls: number;
    input_tokens: number;
    output_tokens: number;
    total_tokens: number;
    t1_input_tokens: number;
    t1_output_tokens: number;
    estimated_cost_usd: number;
    t1_estimated_cost_usd: number;
    token_source: string;
    nli_calls: number;
    nli_latency_ms: LatencySummary;
    peak_ram_mb: number;
    process_max_rss_mb: number;
    wall_time_ms: number;
  };
}

export interface DatasetBaselineBreakdown {
  cases_evaluated: number;
  t1_stale_detection: BaselineSummary["t1_stale_detection"];
  repair: BaselineSummary["repair"];
}

export interface ChangeClassifierEval {
  total: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  positive_label: string;
  historical_classifier_calls: number;
  current_state_classifier_calls: number;
  errors: Array<{
    id: string;
    gold: string;
    predicted: string | null;
  }>;
}

export interface BenchmarkReport {
  schema_version: string;
  run_id: string;
  generated_at: string;
  mode: string;
  mock: boolean;
  dataset?: string;
  split_filter: string;
  dataset_summary: {
    dataset?: string;
    datasets_included?: string[];
    categories?: string[];
    replay_cases_total: number;
    replay_cases_evaluated: number;
    dev_cases_total: number;
    test_cases_total: number;
    smoke_cases_total: number;
    claim_suite_total: number;
    class_balance: Record<string, number>;
    category_counts: Record<string, number>;
    repos: string[];
    knowledge_cutoff_note: string;
  };
  models: {
    llm_model: string;
    pricing_model: string;
    pricing_usd_per_1m: { input: number; output: number };
    token_source: string;
    nli_model: string;
    embedding_model: string;
  };
  bootstrap: {
    n_resamples: number;
    confidence_level: number;
    seed: number;
  };
  t0_claim_suite: {
    total_claims: number;
    grounded_count: number;
    hallucinated_count: number;
    precision: number;
    recall: number;
    f1: number;
    bootstrap_ci: {
      precision: MetricCI;
      recall: MetricCI;
      f1: MetricCI;
    };
    verdict_counts: Record<string, number>;
    subtype_breakdown: Record<
      string,
      { total: number; correct: number; accuracy: number }
    >;
    nli_latency_ms: LatencySummary;
    end_to_end_false_premise_probes: {
      total: number;
      safely_caught: number;
      catch_rate: number;
      telemetry: {
        llm_calls: number;
        input_tokens: number;
        output_tokens: number;
        estimated_cost_usd: number;
        token_source: string;
      };
      results: Array<{
        id: string;
        question: string;
        status: string;
        safely_caught: boolean;
        catch_reason: string;
      }>;
    };
  };
  baselines: Record<string, BaselineSummary>;
  case_results: Record<string, unknown[]>;
  dataset_breakdown?: Record<string, Record<string, DatasetBaselineBreakdown>>;
  change_classifier_eval?: ChangeClassifierEval;
}

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function parseErrorDetail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string" && body.detail.trim().length > 0) {
      return body.detail;
    }
  } catch {
    // Fallback to HTTP status text when response body is not JSON.
  }
  return `Request failed with status ${response.status}`;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) {
    throw new ApiError(response.status, await parseErrorDetail(response));
  }
  return (await response.json()) as T;
}

export function fetchSources(signal?: AbortSignal): Promise<SourceResponse[]> {
  return requestJson<SourceResponse[]>(
    "/api/sources",
    signal ? { signal } : undefined
  );
}

export function createSource(
  payload: SourceCreateRequest
): Promise<SourceResponse> {
  return requestJson<SourceResponse>("/api/sources", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function syncSource(
  sourceId: string,
  versionId?: string
): Promise<SyncSourceResponse> {
  const trimmedVersion = versionId?.trim();
  const body = trimmedVersion ? { version_id: trimmedVersion } : {};
  return requestJson<SyncSourceResponse>(
    `/api/sources/${encodeURIComponent(sourceId)}/sync`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }
  );
}

export function askVerified(payload: AskRequest): Promise<AnswerResponse> {
  return requestJson<AnswerResponse>("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchDriftInbox(
  status?: string,
  sourceId?: string,
  signal?: AbortSignal
): Promise<DriftInboxResponse> {
  const params = new URLSearchParams();
  if (status) params.set("status", status);
  if (sourceId) params.set("source_id", sourceId);
  const query = params.toString();
  return requestJson<DriftInboxResponse>(
    query ? `/api/drift-inbox?${query}` : "/api/drift-inbox",
    signal ? { signal } : undefined
  );
}

export function approveCandidate(answerId: string): Promise<AnswerResponse> {
  return requestJson<AnswerResponse>(
    `/api/answers/${encodeURIComponent(answerId)}/approve-candidate`,
    { method: "POST" }
  );
}

export function keepOriginal(answerId: string): Promise<AnswerResponse> {
  return requestJson<AnswerResponse>(
    `/api/answers/${encodeURIComponent(answerId)}/keep-original`,
    { method: "POST" }
  );
}

export function archiveAnswer(answerId: string): Promise<AnswerResponse> {
  return requestJson<AnswerResponse>(
    `/api/answers/${encodeURIComponent(answerId)}/archive`,
    { method: "POST" }
  );
}

export function fetchSyncHealth(limit = 50): Promise<SyncHealthResponse> {
  return requestJson<SyncHealthResponse>(`/api/health/sync-runs?limit=${limit}`);
}

export async function fetchLatestBenchmark(): Promise<BenchmarkReport | null> {
  const response = await fetch("/api/benchmarks/latest");
  if (response.status === 404) {
    return null;
  }
  if (!response.ok) {
    throw new ApiError(response.status, await parseErrorDetail(response));
  }
  return (await response.json()) as BenchmarkReport;
}
