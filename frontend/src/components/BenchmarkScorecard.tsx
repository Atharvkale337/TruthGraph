import { BarChart3, Terminal } from "lucide-react";
import type { BaselineSummary, BenchmarkReport } from "../api/client";

const DATASET_LABELS: Record<string, string> = {
  github: "GitHub docs",
  wikipedia: "Wikipedia",
};

const BASELINE_ORDER = [
  "plain_rag",
  "brute_force_llm",
  "citation_lineage_only",
  "truthgraph_full",
] as const;

const CATEGORY_ORDER = [
  "breaking_api",
  "deprecation_rename",
  "new_addition",
  "heading_move_split",
  "typo_noise",
  "historical",
] as const;

interface BenchmarkScorecardProps {
  report: BenchmarkReport | null;
  loading: boolean;
  error: string | null;
}

function formatCI(low: number, high: number): string {
  return `[${low.toFixed(3)}, ${high.toFixed(3)}]`;
}

function formatUsd(value: number): string {
  return `$${value.toFixed(6)}`;
}

function formatLatency(p50: number, p95: number): string {
  return `${p50.toFixed(2)} / ${p95.toFixed(2)} ms`;
}

function formatRam(mb: number): string {
  return `${mb.toFixed(1)} MB`;
}

function formatTimestamp(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso;
  }
  return parsed.toISOString().slice(0, 19).replace("T", " ") + " UTC";
}

function orderedBaselines(
  baselines: Record<string, BaselineSummary>
): Array<[string, BaselineSummary]> {
  const seen = new Set<string>();
  const rows: Array<[string, BaselineSummary]> = [];
  for (const key of BASELINE_ORDER) {
    if (key in baselines) {
      rows.push([key, baselines[key]]);
      seen.add(key);
    }
  }
  for (const [key, summary] of Object.entries(baselines)) {
    if (!seen.has(key)) {
      rows.push([key, summary]);
    }
  }
  return rows;
}

function orderedCategories(rows: Array<[string, BaselineSummary]>): string[] {
  const allKeys = new Set<string>();
  for (const [, summary] of rows) {
    for (const key of Object.keys(summary.t1_stale_detection.per_category)) {
      allKeys.add(key);
    }
  }
  const ordered: string[] = [];
  for (const key of CATEGORY_ORDER) {
    if (allKeys.has(key)) {
      ordered.push(key);
      allKeys.delete(key);
    }
  }
  return [...ordered, ...Array.from(allKeys).sort()];
}

export function BenchmarkScorecard({
  report,
  loading,
  error,
}: BenchmarkScorecardProps) {
  if (error) {
    return (
      <section aria-labelledby="benchmark-heading" className="space-y-6">
        <header className="space-y-1">
          <h1
            id="benchmark-heading"
            className="text-2xl font-medium leading-8 text-ink"
          >
            Benchmark scorecard
          </h1>
        </header>
        <div
          role="alert"
          className="rounded-lg border border-[#fecaca] bg-[#fef2f2] px-4 py-3 text-[13px] text-[#991b1b]"
        >
          {error}
        </div>
      </section>
    );
  }

  if (loading && !report) {
    return (
      <section aria-labelledby="benchmark-heading" className="space-y-6">
        <header className="space-y-1">
          <h1
            id="benchmark-heading"
            className="text-2xl font-medium leading-8 text-ink"
          >
            Benchmark scorecard
          </h1>
        </header>
        <div className="rounded-xl border border-hairline bg-surface px-6 py-12 text-center text-[14px] text-ink-muted">
          Loading benchmark report
        </div>
      </section>
    );
  }

  if (!report) {
    return (
      <section aria-labelledby="benchmark-heading" className="space-y-6">
        <header className="space-y-1">
          <h1
            id="benchmark-heading"
            className="text-2xl font-medium leading-8 text-ink"
          >
            Benchmark scorecard
          </h1>
          <p className="text-[14px] leading-5 text-ink-secondary">
            Four-baseline t1 drift detection and t0 claim verification metrics.
          </p>
        </header>

        <div className="rounded-xl border border-hairline bg-surface p-6 max-w-2xl space-y-4">
          <div className="flex items-start gap-3">
            <BarChart3
              size={18}
              strokeWidth={1.5}
              className="mt-0.5 text-ink-muted"
              aria-hidden="true"
            />
            <div className="space-y-1">
              <h2 className="text-[15px] font-medium text-ink">
                No benchmark report yet
              </h2>
              <p className="text-[13px] leading-5 text-ink-secondary">
                Generate a local replay report to compare all four baselines and t0 claim accuracy.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 rounded-lg border border-hairline bg-canvas px-3 py-2.5">
            <Terminal
              size={16}
              strokeWidth={1.5}
              className="shrink-0 text-ink-muted"
              aria-hidden="true"
            />
            <code className="font-mono text-[13px] text-ink">
              python -m evals.runner --mode smoke --mock
            </code>
          </div>
        </div>
      </section>
    );
  }

  const baselines = orderedBaselines(report.baselines);
  const categories = orderedCategories(baselines);
  const tg = report.baselines.truthgraph_full;
  const bf = report.baselines.brute_force_llm;
  const t0 = report.t0_claim_suite;
  const ds = report.dataset_summary;
  const probes = t0.end_to_end_false_premise_probes;
  const breakdownEntries = report.dataset_breakdown
    ? Object.entries(report.dataset_breakdown)
    : [];
  const classifierEval = report.change_classifier_eval ?? null;
  const hasExtendedEval =
    breakdownEntries.length > 0 || classifierEval !== null;

  return (
    <section aria-labelledby="benchmark-heading" className="space-y-6">
      <header className="space-y-2">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h1
            id="benchmark-heading"
            className="text-2xl font-medium leading-8 text-ink"
          >
            Benchmark scorecard
          </h1>
          <span className="font-mono text-xs text-ink-muted tabular-nums">
            {`${report.run_id} · ${formatTimestamp(report.generated_at)}`}
          </span>
        </div>
        <p className="text-[14px] leading-5 text-ink-secondary tabular-nums">
          {`Mode ${report.mode} · split ${report.split_filter} · ${ds.replay_cases_evaluated} / ${ds.replay_cases_total} replay cases · ${ds.claim_suite_total} t0 claims`}
        </p>
      </header>

      {report.mock && (
        <div className="rounded-lg border border-[#fde68a] bg-[#fffbeb] px-4 py-3 text-[13px] leading-5 text-[#92400e]">
          Offline mock run using deterministic scripted LLM outputs, lexical NLI, and hash embeddings. Use these figures to verify pipeline structure and relative cost, not live model accuracy.
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-hairline bg-surface p-5 space-y-2">
          <p className="text-[13px] text-ink-secondary">TRUTHGRAPH t1 F1</p>
          <p className="text-[28px] font-medium leading-none text-accent tabular-nums">
            {tg ? tg.t1_stale_detection.f1.toFixed(3) : "—"}
          </p>
          <p className="font-mono text-xs text-ink-muted tabular-nums">
            {tg
              ? `95% CI ${formatCI(tg.t1_stale_detection.bootstrap_ci.f1.ci_low, tg.t1_stale_detection.bootstrap_ci.f1.ci_high)}`
              : "Unavailable"}
          </p>
        </div>

        <div className="rounded-xl border border-hairline bg-surface p-5 space-y-2">
          <p className="text-[13px] text-ink-secondary">Noise FPR</p>
          <p className="text-[28px] font-medium leading-none text-ink tabular-nums">
            {tg ? `${tg.t1_stale_detection.noise_false_positive_rate_pct.toFixed(1)}%` : "—"}
          </p>
          <p className="font-mono text-xs text-ink-muted tabular-nums">
            {bf
              ? `vs ${bf.t1_stale_detection.noise_false_positive_rate_pct.toFixed(1)}% Brute-Force LLM`
              : "No baseline comparator"}
          </p>
        </div>

        <div className="rounded-xl border border-hairline bg-surface p-5 space-y-2">
          <p className="text-[13px] text-ink-secondary">t0 claim F1</p>
          <p className="text-[28px] font-medium leading-none text-ink tabular-nums">
            {t0.f1.toFixed(3)}
          </p>
          <p className="font-mono text-xs text-ink-muted tabular-nums">
            {`P ${t0.precision.toFixed(3)} · R ${t0.recall.toFixed(3)}`}
          </p>
        </div>

        <div className="rounded-xl border border-hairline bg-surface p-5 space-y-2">
          <p className="text-[13px] text-ink-secondary">False-premise probes</p>
          <p className="text-[28px] font-medium leading-none text-ink tabular-nums">
            {`${probes.safely_caught} / ${probes.total}`}
          </p>
          <p className="font-mono text-xs text-ink-muted tabular-nums">
            {`${(probes.catch_rate * 100).toFixed(1)}% safely caught`}
          </p>
        </div>
      </div>

      <div className="rounded-xl border border-hairline bg-surface overflow-hidden">
        <div className="border-b border-hairline px-5 py-4 space-y-1">
          <h2 className="text-[15px] font-medium text-ink">
            Baseline comparison
          </h2>
          <p className="text-[13px] text-ink-secondary">
            t1 stale detection precision, recall, F1 with 95% bootstrap confidence intervals, repair accuracy, API cost, and local NLI overhead.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table
            aria-label="Baseline comparison"
            className="w-full min-w-[1040px] border-collapse text-[13px]"
          >
            <thead>
              <tr className="border-b border-hairline bg-canvas text-ink-secondary">
                <th scope="col" className="px-5 py-3 text-left font-medium">
                  Baseline
                </th>
                <th scope="col" className="px-3 py-3 text-right font-medium">
                  Precision
                </th>
                <th scope="col" className="px-3 py-3 text-right font-medium">
                  Recall
                </th>
                <th scope="col" className="px-3 py-3 text-left font-medium">
                  F1 (95% CI)
                </th>
                <th scope="col" className="px-3 py-3 text-right font-medium">
                  Noise FPR
                </th>
                <th scope="col" className="px-3 py-3 text-right font-medium">
                  Repair acc
                </th>
                <th scope="col" className="px-3 py-3 text-right font-medium">
                  t1 LLM calls
                </th>
                <th scope="col" className="px-3 py-3 text-right font-medium">
                  t1 tokens (in/out)
                </th>
                <th scope="col" className="px-3 py-3 text-right font-medium">
                  t1 cost (USD)
                </th>
                <th scope="col" className="px-3 py-3 text-right font-medium">
                  NLI p50 / p95
                </th>
                <th scope="col" className="px-5 py-3 text-right font-medium">
                  Peak RAM
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline">
              {baselines.map(([key, b]) => {
                const isTarget = key === "truthgraph_full";
                const det = b.t1_stale_detection;
                const f1Ci = det.bootstrap_ci.f1;
                const cost = b.cost_and_hardware;
                const rawLeftPct = Math.max(0, Math.min(100, f1Ci.ci_low * 100));
                const widthPct = Math.max(
                  1,
                  Math.min(100, (f1Ci.ci_high - f1Ci.ci_low) * 100)
                );
                const leftPct = Math.min(rawLeftPct, 100 - widthPct);
                const pointPct = Math.max(0, Math.min(100, f1Ci.point * 100));

                return (
                  <tr
                    key={key}
                    className={
                      isTarget ? "bg-accent-soft/45" : "hover:bg-canvas/70"
                    }
                  >
                    <th
                      scope="row"
                      className="px-5 py-3.5 text-left align-top font-normal"
                    >
                      <div className="font-medium text-ink">{b.display_name}</div>
                      <div className="mt-0.5 max-w-[260px] text-xs text-ink-muted">
                        {b.description}
                      </div>
                    </th>
                    <td className="px-3 py-3.5 text-right align-top font-mono text-ink tabular-nums">
                      {det.precision.toFixed(3)}
                    </td>
                    <td className="px-3 py-3.5 text-right align-top font-mono text-ink tabular-nums">
                      {det.recall.toFixed(3)}
                    </td>
                    <td className="px-3 py-3.5 align-top">
                      <div className="flex items-baseline gap-2 font-mono tabular-nums">
                        <span
                          className={
                            isTarget ? "font-medium text-accent" : "text-ink"
                          }
                        >
                          {f1Ci.point.toFixed(3)}
                        </span>
                        <span className="text-xs text-ink-muted">
                          {formatCI(f1Ci.ci_low, f1Ci.ci_high)}
                        </span>
                      </div>
                      <div
                        className="relative mt-2 h-1.5 w-32 rounded-full bg-[#e5e7eb]"
                        aria-hidden="true"
                      >
                        <div
                          className={`absolute top-0 h-1.5 rounded-full ${
                            isTarget ? "bg-accent/35" : "bg-[#a3a3a3]/50"
                          }`}
                          style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                        />
                        <div
                          className={`absolute -top-0.5 h-2.5 w-1 -translate-x-1/2 rounded-sm ${
                            isTarget ? "bg-accent" : "bg-[#525252]"
                          }`}
                          style={{ left: `${pointPct}%` }}
                        />
                      </div>
                    </td>
                    <td className="px-3 py-3.5 text-right align-top font-mono text-ink tabular-nums">
                      {`${det.noise_false_positive_rate_pct.toFixed(1)}%`}
                    </td>
                    <td className="px-3 py-3.5 text-right align-top font-mono text-ink tabular-nums">
                      {`${b.repair.post_repair_correctness_pct.toFixed(1)}%`}
                    </td>
                    <td className="px-3 py-3.5 text-right align-top font-mono text-ink tabular-nums">
                      {cost.t1_llm_calls}
                    </td>
                    <td className="px-3 py-3.5 text-right align-top font-mono text-ink-secondary tabular-nums">
                      {`${cost.t1_input_tokens.toLocaleString("en-US")} / ${cost.t1_output_tokens.toLocaleString("en-US")}`}
                    </td>
                    <td className="px-3 py-3.5 text-right align-top font-mono text-ink tabular-nums">
                      {formatUsd(cost.t1_estimated_cost_usd)}
                    </td>
                    <td className="px-3 py-3.5 text-right align-top font-mono text-ink-secondary tabular-nums whitespace-nowrap">
                      {formatLatency(
                        cost.nli_latency_ms.p50_ms,
                        cost.nli_latency_ms.p95_ms
                      )}
                    </td>
                    <td className="px-5 py-3.5 text-right align-top font-mono text-ink-secondary tabular-nums whitespace-nowrap">
                      {formatRam(cost.peak_ram_mb)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
        <div className="xl:col-span-2 rounded-xl border border-hairline bg-surface overflow-hidden">
          <div className="border-b border-hairline px-5 py-4 space-y-1">
            <h2 className="text-[15px] font-medium text-ink">
              Per-category accuracy
            </h2>
            <p className="text-[13px] text-ink-secondary">
              Accuracy across change types with true-positive and false-positive counts.
            </p>
          </div>
          <div className="overflow-x-auto">
            <table
              aria-label="Per-category accuracy"
              className="w-full min-w-[640px] border-collapse text-[13px]"
            >
              <thead>
                <tr className="border-b border-hairline bg-canvas text-ink-secondary">
                  <th scope="col" className="px-5 py-3 text-left font-medium">
                    Category
                  </th>
                  {baselines.map(([key, b]) => (
                    <th
                      key={key}
                      scope="col"
                      className="px-3 py-3 text-right font-medium"
                    >
                      {b.display_name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline">
                {categories.map((cat) => (
                  <tr key={cat} className="hover:bg-canvas/70">
                    <th
                      scope="row"
                      className="px-5 py-3 text-left font-mono text-xs font-normal text-ink"
                    >
                      {cat}
                    </th>
                    {baselines.map(([key, b]) => {
                      const stats = b.t1_stale_detection.per_category[cat];
                      const isTarget = key === "truthgraph_full";
                      return (
                        <td
                          key={key}
                          className={`px-3 py-3 text-right font-mono tabular-nums ${
                            isTarget ? "bg-accent-soft/35" : ""
                          }`}
                        >
                          {stats ? (
                            <>
                              <div className="text-ink">
                                {`${(stats.accuracy * 100).toFixed(1)}%`}
                              </div>
                              <div className="text-xs text-ink-muted">
                                {`TP ${stats.tp} · FP ${stats.fp}`}
                              </div>
                            </>
                          ) : (
                            <span className="text-ink-muted">—</span>
                          )}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-xl border border-hairline bg-surface overflow-hidden flex flex-col">
          <div className="border-b border-hairline px-5 py-4 space-y-1">
            <h2 className="text-[15px] font-medium text-ink">
              t0 hallucination suite
            </h2>
            <p className="text-[13px] text-ink-secondary tabular-nums">
              {`${t0.grounded_count} grounded · ${t0.hallucinated_count} hallucinated`}
            </p>
          </div>
          <div className="p-5 space-y-4 text-[13px]">
            <dl className="space-y-2 font-mono tabular-nums">
              <div className="flex items-center justify-between gap-2">
                <dt className="font-sans text-ink-secondary">Precision</dt>
                <dd className="text-ink">
                  {`${t0.bootstrap_ci.precision.point.toFixed(4)} ${formatCI(t0.bootstrap_ci.precision.ci_low, t0.bootstrap_ci.precision.ci_high)}`}
                </dd>
              </div>
              <div className="flex items-center justify-between gap-2">
                <dt className="font-sans text-ink-secondary">Recall</dt>
                <dd className="text-ink">
                  {`${t0.bootstrap_ci.recall.point.toFixed(4)} ${formatCI(t0.bootstrap_ci.recall.ci_low, t0.bootstrap_ci.recall.ci_high)}`}
                </dd>
              </div>
              <div className="flex items-center justify-between gap-2">
                <dt className="font-sans text-ink-secondary">F1</dt>
                <dd className="text-ink">
                  {`${t0.bootstrap_ci.f1.point.toFixed(4)} ${formatCI(t0.bootstrap_ci.f1.ci_low, t0.bootstrap_ci.f1.ci_high)}`}
                </dd>
              </div>
              <div className="flex items-center justify-between gap-2 border-t border-hairline pt-2">
                <dt className="font-sans text-ink-secondary">Local NLI p50 / p95</dt>
                <dd className="text-ink-secondary">
                  {formatLatency(
                    t0.nli_latency_ms.p50_ms,
                    t0.nli_latency_ms.p95_ms
                  )}
                </dd>
              </div>
            </dl>

            <div className="space-y-2 border-t border-hairline pt-3">
              <p className="text-xs font-medium text-ink-secondary">
                Subtype accuracy
              </p>
              <table className="w-full border-collapse text-xs">
                <tbody className="divide-y divide-hairline">
                  {Object.entries(t0.subtype_breakdown).map(([subtype, st]) => (
                    <tr key={subtype}>
                      <td className="py-1.5 font-mono text-ink">{subtype}</td>
                      <td className="py-1.5 text-right font-mono text-ink-muted tabular-nums">
                        {`${st.correct} / ${st.total}`}
                      </td>
                      <td className="py-1.5 pl-3 text-right font-mono text-ink tabular-nums">
                        {`${(st.accuracy * 100).toFixed(1)}%`}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {Object.keys(t0.verdict_counts).length > 0 && (
              <div className="flex flex-wrap gap-2 border-t border-hairline pt-3">
                {Object.entries(t0.verdict_counts).map(([verdict, count]) => (
                  <span
                    key={verdict}
                    className="rounded-md border border-hairline bg-canvas px-2 py-0.5 font-mono text-xs text-ink-secondary tabular-nums"
                  >
                    {`${verdict}: ${count}`}
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {(hasExtendedEval) && (
        <div
          className={`grid grid-cols-1 gap-6 ${
            breakdownEntries.length > 0 && classifierEval
              ? "xl:grid-cols-3"
              : ""
          }`}
        >
          {breakdownEntries.length > 0 && (
            <div
              className={`${
                classifierEval ? "xl:col-span-2" : ""
              } overflow-hidden rounded-xl border border-hairline bg-surface`}
            >
              <div className="border-b border-hairline px-5 py-4 space-y-1">
                <h2 className="text-[15px] font-medium text-ink">
                  Dataset breakdown
                </h2>
                <p className="text-[13px] text-ink-secondary">
                  TRUTHGRAPH Full t1 performance across included evaluation domains.
                </p>
              </div>
              <div className="overflow-x-auto">
                <table
                  aria-label="Dataset breakdown"
                  className="w-full min-w-[520px] border-collapse text-[13px]"
                >
                  <thead>
                    <tr className="border-b border-hairline bg-canvas text-ink-secondary">
                      <th scope="col" className="px-5 py-3 text-left font-medium">
                        Domain
                      </th>
                      <th scope="col" className="px-3 py-3 text-right font-medium">
                        Cases
                      </th>
                      <th scope="col" className="px-3 py-3 text-right font-medium">
                        Precision
                      </th>
                      <th scope="col" className="px-3 py-3 text-right font-medium">
                        Recall
                      </th>
                      <th scope="col" className="px-3 py-3 text-right font-medium">
                        F1
                      </th>
                      <th scope="col" className="px-3 py-3 text-right font-medium">
                        Noise FPR
                      </th>
                      <th scope="col" className="px-5 py-3 text-right font-medium">
                        Repair acc
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-hairline">
                    {breakdownEntries.map(([datasetKey, perBaseline]) => {
                      const entry =
                        perBaseline.truthgraph_full ??
                        Object.values(perBaseline)[0];
                      if (!entry) return null;
                      const det = entry.t1_stale_detection;
                      const rep = entry.repair;
                      const domainLabel =
                        DATASET_LABELS[datasetKey] ?? datasetKey;

                      return (
                        <tr key={datasetKey} className="hover:bg-canvas/70">
                          <th
                            scope="row"
                            className="px-5 py-3 text-left font-medium text-ink"
                          >
                            {domainLabel}
                          </th>
                          <td className="px-3 py-3 text-right font-mono text-ink-secondary tabular-nums">
                            {entry.cases_evaluated}
                          </td>
                          <td className="px-3 py-3 text-right font-mono text-ink tabular-nums">
                            {det.precision.toFixed(3)}
                          </td>
                          <td className="px-3 py-3 text-right font-mono text-ink tabular-nums">
                            {det.recall.toFixed(3)}
                          </td>
                          <td className="px-3 py-3 text-right font-mono font-medium text-accent tabular-nums">
                            {det.f1.toFixed(3)}
                          </td>
                          <td className="px-3 py-3 text-right font-mono text-ink tabular-nums">
                            {`${det.noise_false_positive_rate_pct.toFixed(1)}%`}
                          </td>
                          <td className="px-5 py-3 text-right font-mono text-ink tabular-nums">
                            {`${rep.post_repair_correctness_pct.toFixed(1)}%`}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {classifierEval && (
            <div className="overflow-hidden rounded-xl border border-hairline bg-surface flex flex-col">
              <div className="border-b border-hairline px-5 py-4 space-y-1">
                <h2 className="text-[15px] font-medium text-ink">
                  Change classifier
                </h2>
                <p className="text-[13px] text-ink-secondary">
                  Lazy evolution vs correction classification on historical cases.
                </p>
              </div>
              <div className="p-5 space-y-4 text-[13px]">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="text-ink-secondary">Accuracy</span>
                  <span className="text-[24px] font-medium leading-none text-ink tabular-nums">
                    {`${(classifierEval.accuracy * 100).toFixed(1)}%`}
                  </span>
                </div>
                <dl className="space-y-2 border-t border-hairline pt-3 font-mono tabular-nums">
                  <div className="flex items-center justify-between gap-2">
                    <dt className="font-sans text-ink-secondary">
                      Historical cases
                    </dt>
                    <dd className="text-ink">{classifierEval.total}</dd>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <dt className="font-sans text-ink-secondary">
                      Correction F1
                    </dt>
                    <dd className="text-ink">
                      {`${classifierEval.f1.toFixed(3)} (P ${classifierEval.precision.toFixed(3)} · R ${classifierEval.recall.toFixed(3)})`}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <dt className="font-sans text-ink-secondary">
                      TP / FP / TN / FN
                    </dt>
                    <dd className="text-ink-secondary">
                      {`${classifierEval.tp} / ${classifierEval.fp} / ${classifierEval.tn} / ${classifierEval.fn}`}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2 border-t border-hairline pt-2">
                    <dt className="font-sans text-ink-secondary">
                      Historical LLM calls
                    </dt>
                    <dd className="text-ink">
                      {classifierEval.historical_classifier_calls}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <dt className="font-sans text-ink-secondary">
                      current_state LLM calls
                    </dt>
                    <dd
                      className={
                        classifierEval.current_state_classifier_calls === 0
                          ? "font-medium text-accent"
                          : "text-ink"
                      }
                    >
                      {classifierEval.current_state_classifier_calls}
                    </dd>
                  </div>
                </dl>
              </div>
            </div>
          )}
        </div>
      )}

      <footer className="rounded-xl border border-hairline bg-surface px-5 py-4 text-xs leading-5 text-ink-muted space-y-1">
        <p className="font-mono">
          {`Models: LLM ${report.models.llm_model} · NLI ${report.models.nli_model} · Embeddings ${report.models.embedding_model} · Pricing ${report.models.pricing_model} ($${report.models.pricing_usd_per_1m.input.toFixed(2)} in / $${report.models.pricing_usd_per_1m.output.toFixed(2)} out per 1M) · Tokens ${report.models.token_source}`}
        </p>
        <p className="tabular-nums">
          {`Bootstrap: ${report.bootstrap.n_resamples} resamples, ${(report.bootstrap.confidence_level * 100).toFixed(0)}% CI, seed ${report.bootstrap.seed}.`}
        </p>
        {ds.knowledge_cutoff_note && <p>{ds.knowledge_cutoff_note}</p>}
      </footer>
    </section>
  );
}
