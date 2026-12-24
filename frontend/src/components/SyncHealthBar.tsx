import { Database, GitCommitHorizontal, Timer } from "lucide-react";
import type { SyncHealthResponse } from "../api/client";

interface SyncHealthBarProps {
  health: SyncHealthResponse | null;
  loading: boolean;
  error: string | null;
}

export function SyncHealthBar({ health, loading, error }: SyncHealthBarProps) {
  if (error) {
    return (
      <div
        role="status"
        className="flex flex-wrap items-center justify-between gap-4 border-b border-hairline bg-surface px-6 py-3 text-[13px] md:px-8"
      >
        <div className="flex items-center gap-2 text-[#991b1b]">
          <span className="h-2 w-2 rounded-full bg-[#dc2626]" aria-hidden="true" />
          <span className="font-medium">Health unavailable</span>
          <span className="text-ink-muted">{error}</span>
        </div>
      </div>
    );
  }

  if (loading && !health) {
    return (
      <div
        role="status"
        className="flex items-center gap-2 border-b border-hairline bg-surface px-6 py-3 text-[13px] text-ink-muted md:px-8"
      >
        <Database size={16} strokeWidth={1.5} aria-hidden="true" />
        <span>Checking pipeline health</span>
      </div>
    );
  }

  if (!health) {
    return null;
  }

  const latestRun = health.recent_runs[0] ?? null;
  const isOk = health.db_ok && health.status === "ok";
  const statusDotClass = !health.db_ok
    ? "bg-[#dc2626]"
    : isOk
      ? "bg-[#059669]"
      : "bg-[#d97706]";
  const statusLabel = !health.db_ok
    ? "Database unreachable"
    : isOk
      ? "Database ok"
      : "Degraded";
  const runStatusClass =
    latestRun?.status === "failed" ? "text-[#991b1b]" : "text-ink-secondary";

  return (
    <div
      role="status"
      aria-label="Pipeline health"
      className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 border-b border-hairline bg-surface px-6 py-3 text-[13px] md:px-8"
    >
      <div className="flex flex-wrap items-center gap-4">
        <div className="flex items-center gap-2">
          <span className={`h-2 w-2 rounded-full ${statusDotClass}`} aria-hidden="true" />
          <span className="font-medium text-ink">{statusLabel}</span>
        </div>

        {health.db_ok && (
          <>
            <span className="hidden h-4 w-px bg-hairline sm:inline-block" aria-hidden="true" />

            <div className="flex flex-wrap items-center gap-4 text-ink-secondary tabular-nums">
              <span className="inline-flex items-center gap-2">
                <Database size={16} strokeWidth={1.5} className="text-ink-muted" aria-hidden="true" />
                <span>
                  {health.sources_count} {health.sources_count === 1 ? "source" : "sources"}
                </span>
              </span>
              <span className="inline-flex items-center gap-2">
                <GitCommitHorizontal
                  size={16}
                  strokeWidth={1.5}
                  className="text-ink-muted"
                  aria-hidden="true"
                />
                <span>
                  {health.snapshots_count} {health.snapshots_count === 1 ? "snapshot" : "snapshots"}
                </span>
              </span>
              {health.failed_runs > 0 && (
                <span className="text-[#991b1b] font-medium">
                  {health.failed_runs} {health.failed_runs === 1 ? "failed run" : "failed runs"}
                </span>
              )}
            </div>
          </>
        )}
      </div>

      {health.db_ok &&
        (latestRun ? (
          <div className="flex flex-wrap items-center gap-4 text-ink-secondary">
            <span className={`inline-flex items-center gap-2 font-mono text-xs ${runStatusClass}`}>
              {`${latestRun.stage} · ${latestRun.status}`}
            </span>
            {(latestRun.source_external_key || latestRun.snapshot_version) && (
              <span className="font-mono text-xs text-ink-muted">
                {[latestRun.source_external_key, latestRun.snapshot_version]
                  .filter(Boolean)
                  .join(" @ ")}
              </span>
            )}
            <span className="inline-flex items-center gap-1.5 font-mono text-xs text-ink-muted tabular-nums">
              <Timer size={16} strokeWidth={1.5} aria-hidden="true" />
              <span>{`${latestRun.duration_ms} ms`}</span>
            </span>
          </div>
        ) : (
          <span className="text-xs text-ink-muted">No pipeline runs recorded</span>
        ))}
    </div>
  );
}
