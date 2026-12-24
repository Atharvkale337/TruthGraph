import { useMemo, useState } from "react";
import { Archive, Check, FileDiff, FileText, GitCommitHorizontal, X } from "lucide-react";
import type { DriftInboxItem, DriftInboxResponse } from "../api/client";

const STATUS_TABS: ReadonlyArray<{ key: string; label: string }> = [
  { key: "all", label: "All" },
  { key: "needs_review", label: "Needs review" },
  { key: "stale", label: "Stale" },
  { key: "superseded", label: "Superseded" },
  { key: "verified_override", label: "Verified override" },
  { key: "archived", label: "Archived" },
];

const STATUS_META: Record<
  string,
  { label: string; dot: string; badge: string }
> = {
  needs_review: {
    label: "Needs review",
    dot: "bg-[#d97706]",
    badge: "bg-[#fffbeb] text-[#92400e] border-[#fde68a]",
  },
  stale: {
    label: "Stale",
    dot: "bg-[#dc2626]",
    badge: "bg-[#fef2f2] text-[#991b1b] border-[#fecaca]",
  },
  blocked: {
    label: "Blocked",
    dot: "bg-[#dc2626]",
    badge: "bg-[#fef2f2] text-[#991b1b] border-[#fecaca]",
  },
  superseded: {
    label: "Superseded",
    dot: "bg-[#0f766e]",
    badge: "bg-[#f0fdfa] text-[#0f766e] border-[#99f6e4]",
  },
  verified: {
    label: "Verified",
    dot: "bg-[#059669]",
    badge: "bg-[#ecfdf5] text-[#065f46] border-[#a7f3d0]",
  },
  verified_override: {
    label: "Verified override",
    dot: "bg-[#059669]",
    badge: "bg-[#ecfdf5] text-[#065f46] border-[#a7f3d0]",
  },
  archived: {
    label: "Archived",
    dot: "bg-[#737373]",
    badge: "bg-[#f4f4f5] text-[#525252] border-[#e5e7eb]",
  },
};

const TERMINAL_STATUSES = new Set(["superseded", "archived"]);

interface DriftInboxProps {
  data: DriftInboxResponse | null;
  activeStatus: string;
  loading: boolean;
  error: string | null;
  onStatusChange: (status: string) => void;
  onApproveCandidate: (answerId: string) => Promise<void>;
  onKeepOriginal: (answerId: string) => Promise<void>;
  onArchive: (answerId: string) => Promise<void>;
}

interface SnapshotGroup {
  key: string;
  sourceKey: string;
  snapshotVersion: string | null;
  items: DriftInboxItem[];
}

function groupBySnapshot(items: DriftInboxItem[]): SnapshotGroup[] {
  const map = new Map<string, SnapshotGroup>();
  for (const item of items) {
    const sourceKey = item.source_external_key ?? "Unlinked source";
    const snapshotVersion = item.snapshot_version ?? null;
    const key = `${item.source_id ?? sourceKey}::${item.snapshot_id ?? snapshotVersion ?? "none"}`;
    let group = map.get(key);
    if (!group) {
      group = { key, sourceKey, snapshotVersion, items: [] };
      map.set(key, group);
    }
    group.items.push(item);
  }
  return Array.from(map.values());
}

function formatTimestamp(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso;
  }
  return parsed.toISOString().slice(0, 16).replace("T", " ") + " UTC";
}

function formatArtifactType(artifactType: string): string {
  if (artifactType === "qa_answer") return "Q&A answer";
  if (artifactType === "external_draft") return "External draft";
  return artifactType.replace(/_/g, " ");
}

function getStatusMeta(status: string) {
  return (
    STATUS_META[status] ?? {
      label: status.replace(/_/g, " "),
      dot: "bg-[#737373]",
      badge: "bg-[#f4f4f5] text-[#525252] border-[#e5e7eb]",
    }
  );
}

export function DriftInbox({
  data,
  activeStatus,
  loading,
  error,
  onStatusChange,
  onApproveCandidate,
  onKeepOriginal,
  onArchive,
}: DriftInboxProps) {
  const [busyByAnswer, setBusyByAnswer] = useState<Record<string, string>>({});
  const [actionErrors, setActionErrors] = useState<Record<string, string>>({});

  const countsByStatus = data?.counts_by_status ?? {};
  const allCount = useMemo(
    () =>
      Object.values(countsByStatus).reduce(
        (sum, count) => sum + (Number.isFinite(count) ? count : 0),
        0
      ),
    [countsByStatus]
  );

  const groups = useMemo(
    () => groupBySnapshot(data?.items ?? []),
    [data?.items]
  );

  async function runAction(
    answerId: string,
    actionKey: "approve" | "keep" | "archive",
    fn: (id: string) => Promise<void>
  ) {
    setBusyByAnswer((prev) => ({ ...prev, [answerId]: actionKey }));
    setActionErrors((prev) => {
      if (!(answerId in prev)) return prev;
      const next = { ...prev };
      delete next[answerId];
      return next;
    });
    try {
      await fn(answerId);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Review action failed";
      setActionErrors((prev) => ({ ...prev, [answerId]: message }));
    } finally {
      setBusyByAnswer((prev) => {
        const next = { ...prev };
        delete next[answerId];
        return next;
      });
    }
  }

  return (
    <section aria-labelledby="drift-inbox-heading" className="space-y-6">
      <header className="space-y-1">
        <h1
          id="drift-inbox-heading"
          className="text-2xl font-medium leading-8 text-ink"
        >
          Drift inbox
        </h1>
        <p className="text-[14px] leading-5 text-ink-secondary">
          Answers flagged after documentation snapshot updates, grouped by triggering release.
        </p>
      </header>

      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline">
        <div
          role="tablist"
          aria-label="Filter answers by status"
          className="flex flex-wrap items-center gap-1"
        >
          {STATUS_TABS.map((tab) => {
            const isActive = activeStatus === tab.key;
            const count =
              tab.key === "all" ? allCount : (countsByStatus[tab.key] ?? 0);
            return (
              <button
                key={tab.key}
                type="button"
                role="tab"
                aria-selected={isActive}
                onClick={() => onStatusChange(tab.key)}
                className={`inline-flex h-9 items-center gap-2 border-b-2 px-3 text-[13px] transition-colors ${
                  isActive
                    ? "border-accent font-medium text-ink"
                    : "border-transparent text-ink-secondary hover:bg-raised hover:text-ink"
                }`}
              >
                <span>{tab.label}</span>
                <span className="font-mono text-xs text-ink-muted tabular-nums">
                  {count}
                </span>
              </button>
            );
          })}
        </div>
        {loading && data && (
          <span
            role="status"
            aria-live="polite"
            className="pr-2 font-mono text-xs text-ink-muted"
          >
            Updating
          </span>
        )}
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-lg border border-[#fecaca] bg-[#fef2f2] px-4 py-3 text-[13px] text-[#991b1b]"
        >
          {error}
        </div>
      )}

      {loading && !data && (
        <div className="rounded-xl border border-hairline bg-surface px-6 py-12 text-center text-[14px] text-ink-muted">
          Loading drift inbox
        </div>
      )}

      {!loading && !error && groups.length === 0 && (
        <div className="rounded-xl border border-hairline bg-surface px-6 py-12 text-center">
          <FileDiff
            size={18}
            strokeWidth={1.5}
            className="mx-auto mb-3 text-ink-muted"
            aria-hidden="true"
          />
          <p className="text-[15px] font-medium text-ink">No drifted answers</p>
          <p className="mt-1 text-[13px] text-ink-secondary">
            {activeStatus === "all"
              ? "Synced snapshots have not invalidated any tracked answers."
              : `No answers currently have status ${getStatusMeta(activeStatus).label.toLowerCase()}.`}
          </p>
        </div>
      )}

      <div
        aria-busy={loading}
        className={`space-y-8 transition-opacity ${loading && data ? "opacity-60" : "opacity-100"}`}
      >
        {groups.map((group) => (
          <div key={group.key} className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <GitCommitHorizontal
                  size={16}
                  strokeWidth={1.5}
                  className="text-ink-muted"
                  aria-hidden="true"
                />
                <span className="text-[14px] font-medium text-ink">
                  {group.sourceKey}
                </span>
                {group.snapshotVersion && (
                  <span className="rounded-md border border-hairline bg-raised px-2 py-0.5 font-mono text-xs text-ink-secondary">
                    {group.snapshotVersion}
                  </span>
                )}
              </div>
              <span className="font-mono text-xs text-ink-muted tabular-nums">
                {`${group.items.length} ${group.items.length === 1 ? "item" : "items"}`}
              </span>
            </div>

            <div className="space-y-4">
              {group.items.map((item) => {
                const meta = getStatusMeta(item.status);
                const hasRepaired = Boolean(item.repaired_answer_text?.trim());
                const hasCandidate = Boolean(item.candidate_text?.trim());
                const comparisonText = hasRepaired
                  ? item.repaired_answer_text
                  : hasCandidate
                    ? item.candidate_text
                    : null;
                const comparisonLabel = hasRepaired
                  ? item.is_auto_repaired
                    ? "Auto-repaired answer"
                    : "Repaired answer"
                  : hasCandidate
                    ? "Candidate repair"
                    : "Replacement";
                const comparisonChanged =
                  comparisonText !== null &&
                  comparisonText.trim() !== item.old_answer_text.trim();

                const canApprove =
                  item.status === "needs_review" && hasCandidate;
                const canKeepOriginal = item.status === "needs_review";
                const canArchive = !TERMINAL_STATUSES.has(item.status);
                const busyAction = busyByAnswer[item.answer_id] ?? null;
                const actionError = actionErrors[item.answer_id] ?? null;

                return (
                  <article
                    key={item.answer_id}
                    className="rounded-xl border border-hairline bg-surface p-5 space-y-4"
                  >
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="space-y-1.5 min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span
                            className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium ${meta.badge}`}
                          >
                            <span
                              className={`h-1.5 w-1.5 rounded-full ${meta.dot}`}
                              aria-hidden="true"
                            />
                            {meta.label}
                          </span>
                          <span className="text-xs text-ink-muted">
                            {formatArtifactType(item.artifact_type)}
                          </span>
                          {item.temporal_intent !== "current_state" && (
                            <span className="rounded-md border border-hairline bg-raised px-2 py-0.5 font-mono text-xs text-ink-secondary">
                              {item.as_of_version_id
                                ? `${item.temporal_intent} (${item.as_of_version_id})`
                                : item.temporal_intent}
                            </span>
                          )}
                        </div>
                        <h2 className="text-[15px] font-medium leading-6 text-ink">
                          {item.question ?? "Tracked draft answer"}
                        </h2>
                      </div>
                      <time
                        dateTime={item.updated_at}
                        className="shrink-0 font-mono text-xs text-ink-muted tabular-nums"
                      >
                        {formatTimestamp(item.updated_at)}
                      </time>
                    </div>

                    {(item.trigger_type || item.reason) && (
                      <div className="flex flex-wrap items-center gap-2 text-[13px] text-ink-secondary">
                        {item.trigger_type && (
                          <span className="rounded-md border border-hairline bg-raised px-2 py-0.5 font-mono text-xs text-ink">
                            {item.trigger_type}
                          </span>
                        )}
                        {item.reason && <span>{item.reason}</span>}
                      </div>
                    )}

                    <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                      <div
                        className={`rounded-lg border p-4 space-y-2 ${
                          comparisonChanged
                            ? "border-[#fecaca] bg-[#fef2f2]/40"
                            : "border-hairline bg-canvas"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2 text-xs">
                          <span className="font-medium text-ink-secondary">
                            Original answer
                          </span>
                          <span className="font-mono text-ink-muted">
                            {item.status}
                          </span>
                        </div>
                        <p className="whitespace-pre-wrap text-[14px] leading-6 text-ink">
                          {item.old_answer_text}
                        </p>
                      </div>

                      <div
                        className={`rounded-lg border p-4 space-y-2 ${
                          comparisonText
                            ? hasRepaired
                              ? "border-[#a7f3d0] bg-[#ecfdf5]/40"
                              : "border-accent-border bg-accent-soft/50"
                            : "border-hairline bg-canvas"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2 text-xs">
                          <span className="font-medium text-ink-secondary">
                            {comparisonLabel}
                          </span>
                          {hasRepaired && item.repaired_answer_status && (
                            <span className="font-mono text-ink-muted">
                              {item.repaired_answer_status}
                            </span>
                          )}
                          {!hasRepaired && hasCandidate && (
                            <span className="font-mono text-ink-muted">
                              pending review
                            </span>
                          )}
                        </div>
                        {comparisonText ? (
                          <p className="whitespace-pre-wrap text-[14px] leading-6 text-ink">
                            {comparisonText}
                          </p>
                        ) : (
                          <p className="text-[13px] leading-6 text-ink-muted">
                            No repaired candidate attached for this snapshot.
                          </p>
                        )}
                        {item.candidate_failure_reason && (
                          <p className="border-t border-hairline pt-2 text-xs text-[#92400e]">
                            {item.candidate_failure_reason}
                          </p>
                        )}
                      </div>
                    </div>

                    {item.conflicting_sections.length > 0 && (
                      <div className="rounded-lg border border-hairline bg-canvas p-3 space-y-2">
                        <div className="flex items-center gap-2 text-xs font-medium text-ink-secondary">
                          <FileText size={16} strokeWidth={1.5} className="text-ink-muted" aria-hidden="true" />
                          <span>
                            {`Conflicting sections (${item.conflicting_sections.length})`}
                          </span>
                        </div>
                        <ul className="space-y-2">
                          {item.conflicting_sections.map((section) => (
                            <li
                              key={section.section_id}
                              className="rounded-md border border-hairline bg-surface px-3 py-2 space-y-1"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <span className="text-[13px] font-medium text-ink">
                                  {section.title}
                                </span>
                                <span className="font-mono text-xs text-ink-muted">
                                  {[section.section_key, section.version_id]
                                    .filter(Boolean)
                                    .join(" · ")}
                                </span>
                              </div>
                              <p className="text-xs leading-5 text-ink-secondary whitespace-pre-wrap">
                                {section.content}
                              </p>
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {actionError && (
                      <div
                        role="alert"
                        className="rounded-lg border border-[#fecaca] bg-[#fef2f2] px-3 py-2 text-xs text-[#991b1b]"
                      >
                        {actionError}
                      </div>
                    )}

                    {(canApprove || canKeepOriginal || canArchive) && (
                      <div className="flex flex-wrap items-center justify-end gap-2 border-t border-hairline pt-3">
                        {canApprove && (
                          <button
                            type="button"
                            disabled={busyAction !== null}
                            aria-busy={busyAction === "approve"}
                            onClick={() =>
                              void runAction(
                                item.answer_id,
                                "approve",
                                onApproveCandidate
                              )
                            }
                            className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-accent px-3 text-[13px] font-medium text-white transition-colors hover:bg-accent-hover disabled:opacity-60"
                          >
                            <Check size={16} strokeWidth={1.5} aria-hidden="true" />
                            <span>
                              {busyAction === "approve"
                                ? "Approving"
                                : "Approve candidate"}
                            </span>
                          </button>
                        )}
                        {canKeepOriginal && (
                          <button
                            type="button"
                            disabled={busyAction !== null}
                            aria-busy={busyAction === "keep"}
                            onClick={() =>
                              void runAction(
                                item.answer_id,
                                "keep",
                                onKeepOriginal
                              )
                            }
                            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-hairline-strong bg-surface px-3 text-[13px] font-medium text-ink transition-colors hover:bg-raised disabled:opacity-60"
                          >
                            <X size={16} strokeWidth={1.5} aria-hidden="true" />
                            <span>
                              {busyAction === "keep"
                                ? "Saving"
                                : "Keep original"}
                            </span>
                          </button>
                        )}
                        {canArchive && (
                          <button
                            type="button"
                            disabled={busyAction !== null}
                            aria-busy={busyAction === "archive"}
                            onClick={() =>
                              void runAction(
                                item.answer_id,
                                "archive",
                                onArchive
                              )
                            }
                            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-hairline bg-surface px-3 text-[13px] text-ink-secondary transition-colors hover:bg-raised hover:text-ink disabled:opacity-60"
                          >
                            <Archive size={16} strokeWidth={1.5} aria-hidden="true" />
                            <span>
                              {busyAction === "archive"
                                ? "Archiving"
                                : "Archive"}
                            </span>
                          </button>
                        )}
                      </div>
                    )}
                  </article>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
