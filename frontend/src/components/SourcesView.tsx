import { useState, type FormEvent } from "react";
import { Database, Plus, RefreshCw } from "lucide-react";
import type {
  ConnectorType,
  SourceCreateRequest,
  SourceResponse,
  SyncSourceResponse,
} from "../api/client";

const GITHUB_REPO_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;

const CONNECTOR_LABELS: Record<string, string> = {
  github_docs: "GitHub docs",
  wikipedia: "Wikipedia",
};

const IMPACT_STATUS_META: Record<
  string,
  { label: string; dot: string; badge: string }
> = {
  completed: {
    label: "Completed",
    dot: "bg-[#059669]",
    badge: "bg-[#ecfdf5] text-[#065f46] border-[#a7f3d0]",
  },
  running: {
    label: "Running",
    dot: "bg-[#0f766e]",
    badge: "bg-[#f0fdfa] text-[#0f766e] border-[#99f6e4]",
  },
  pending: {
    label: "Pending",
    dot: "bg-[#d97706]",
    badge: "bg-[#fffbeb] text-[#92400e] border-[#fde68a]",
  },
  failed: {
    label: "Failed",
    dot: "bg-[#dc2626]",
    badge: "bg-[#fef2f2] text-[#991b1b] border-[#fecaca]",
  },
};

interface SourcesViewProps {
  sources: SourceResponse[];
  loading: boolean;
  error: string | null;
  onCreateSource: (payload: SourceCreateRequest) => Promise<SourceResponse>;
  onSyncSource: (sourceId: string) => Promise<SyncSourceResponse>;
}

function formatTimestamp(iso: string | null): string {
  if (!iso) return "Never";
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso;
  }
  return parsed.toISOString().slice(0, 16).replace("T", " ") + " UTC";
}

function validateExternalKey(
  connectorType: ConnectorType,
  rawKey: string
): string | null {
  const cleaned = rawKey.trim();
  if (!cleaned) {
    return connectorType === "github_docs"
      ? "Enter a repository in owner/repo format"
      : "Enter a Wikipedia page title";
  }
  if (connectorType === "github_docs") {
    if (cleaned.length < 3 || cleaned.length > 255 || !GITHUB_REPO_RE.test(cleaned)) {
      return "Repository must use owner/repo format";
    }
    const [owner, repo] = cleaned.split("/", 2);
    if (owner === "." || owner === ".." || repo === "." || repo === "..") {
      return "Repository must not use '.' or '..' path segments";
    }
    return null;
  }
  if (cleaned.length > 256) {
    return "Wikipedia page title must be at most 256 characters";
  }
  if (cleaned.includes("\\") || cleaned.startsWith("/") || cleaned.endsWith("/")) {
    return "Wikipedia page title must not contain backslashes or edge slashes";
  }
  if (cleaned.split("/").some((segment) => segment === "." || segment === "..")) {
    return "Wikipedia page title must not contain '.' or '..' path segments";
  }
  for (let i = 0; i < cleaned.length; i += 1) {
    const code = cleaned.charCodeAt(i);
    if (code < 32 || code === 127) {
      return "Wikipedia page title must not contain control characters";
    }
  }
  return null;
}

function getImpactMeta(status: string | null) {
  if (!status) return null;
  return (
    IMPACT_STATUS_META[status] ?? {
      label: status.replace(/_/g, " "),
      dot: "bg-[#737373]",
      badge: "bg-[#f4f4f5] text-[#525252] border-[#e5e7eb]",
    }
  );
}

function formatSyncOutcome(result: SyncSourceResponse): string {
  const parts = [
    result.status,
    `${result.diffs_created} ${result.diffs_created === 1 ? "diff" : "diffs"} created`,
  ];
  if (result.impact) {
    const imp = result.impact;
    parts.push(
      `${imp.candidates_checked} checked`,
      `${imp.auto_repaired} auto-repaired`,
      `${imp.needs_review} needs review`,
      `${imp.skipped_valid} valid`,
      `${imp.stale_drafts} stale drafts`
    );
  }
  return parts.join(" · ");
}

export function SourcesView({
  sources,
  loading,
  error,
  onCreateSource,
  onSyncSource,
}: SourcesViewProps) {
  const [connectorType, setConnectorType] = useState<ConnectorType>("github_docs");
  const [externalKey, setExternalKey] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [docsPath, setDocsPath] = useState("");
  const [formError, setFormError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const [syncingById, setSyncingById] = useState<Record<string, boolean>>({});
  const [syncResultsById, setSyncResultsById] = useState<
    Record<string, SyncSourceResponse>
  >({});
  const [syncErrorsById, setSyncErrorsById] = useState<Record<string, string>>(
    {}
  );

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const keyError = validateExternalKey(connectorType, externalKey);
    if (keyError) {
      setFormError(keyError);
      return;
    }
    const cleanedDisplay = displayName.trim();
    if (!cleanedDisplay) {
      setFormError("Enter a display name");
      return;
    }

    const payload: SourceCreateRequest = {
      connector_type: connectorType,
      external_key: externalKey.trim(),
      display_name: cleanedDisplay,
    };
    const cleanedDocsPath = docsPath.trim();
    if (connectorType === "github_docs" && cleanedDocsPath) {
      payload.config_json = { docs_path: cleanedDocsPath };
    }

    setSubmitting(true);
    setFormError(null);
    try {
      await onCreateSource(payload);
      setExternalKey("");
      setDisplayName("");
      setDocsPath("");
    } catch (err) {
      setFormError(
        err instanceof Error ? err.message : "Failed to register source"
      );
    } finally {
      setSubmitting(false);
    }
  }

  async function handleSync(sourceId: string) {
    setSyncingById((prev) => ({ ...prev, [sourceId]: true }));
    setSyncErrorsById((prev) => {
      if (!(sourceId in prev)) return prev;
      const next = { ...prev };
      delete next[sourceId];
      return next;
    });
    try {
      const result = await onSyncSource(sourceId);
      setSyncResultsById((prev) => ({ ...prev, [sourceId]: result }));
    } catch (err) {
      setSyncErrorsById((prev) => ({
        ...prev,
        [sourceId]: err instanceof Error ? err.message : "Sync failed",
      }));
    } finally {
      setSyncingById((prev) => {
        const next = { ...prev };
        delete next[sourceId];
        return next;
      });
    }
  }

  const isGithub = connectorType === "github_docs";

  return (
    <section aria-labelledby="sources-heading" className="space-y-6">
      <header className="space-y-1">
        <h1
          id="sources-heading"
          className="text-2xl font-medium leading-8 text-ink"
        >
          Sources
        </h1>
        <p className="text-[14px] leading-5 text-ink-secondary">
          Track GitHub documentation repositories and Wikipedia pages for snapshot drift.
        </p>
      </header>

      <form
        onSubmit={(event) => void handleSubmit(event)}
        noValidate
        className="rounded-xl border border-hairline bg-surface p-5 space-y-4"
      >
        <div className="space-y-1">
          <h2 className="text-[15px] font-medium text-ink">Add source</h2>
          <p className="text-[13px] text-ink-secondary">
            Register a GitHub docs repository or Wikipedia article to sync snapshots.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
          <div className="space-y-1.5 md:col-span-2">
            <label
              htmlFor="source-connector-type"
              className="block text-[13px] font-medium text-ink-secondary"
            >
              Connector type
            </label>
            <select
              id="source-connector-type"
              value={connectorType}
              onChange={(event) => {
                setConnectorType(event.target.value as ConnectorType);
                setFormError(null);
              }}
              className="h-9 w-full rounded-lg border border-hairline-strong bg-surface px-3 text-[13px] text-ink transition-colors hover:border-ink-muted"
            >
              <option value="github_docs">GitHub docs</option>
              <option value="wikipedia">Wikipedia</option>
            </select>
          </div>

          <div className={`space-y-1.5 ${isGithub ? "md:col-span-3" : "md:col-span-4"}`}>
            <label
              htmlFor="source-external-key"
              className="block text-[13px] font-medium text-ink-secondary"
            >
              {isGithub ? "Repository (owner/repo)" : "Page title"}
            </label>
            <input
              id="source-external-key"
              type="text"
              value={externalKey}
              onChange={(event) => setExternalKey(event.target.value)}
              placeholder={isGithub ? "pydantic/pydantic" : "Nvidia"}
              className="h-9 w-full rounded-lg border border-hairline-strong bg-surface px-3 text-[13px] text-ink placeholder:text-ink-muted transition-colors hover:border-ink-muted"
            />
          </div>

          <div className={`space-y-1.5 ${isGithub ? "md:col-span-3" : "md:col-span-4"}`}>
            <label
              htmlFor="source-display-name"
              className="block text-[13px] font-medium text-ink-secondary"
            >
              Display name
            </label>
            <input
              id="source-display-name"
              type="text"
              value={displayName}
              onChange={(event) => setDisplayName(event.target.value)}
              placeholder={isGithub ? "Pydantic docs" : "Nvidia"}
              className="h-9 w-full rounded-lg border border-hairline-strong bg-surface px-3 text-[13px] text-ink placeholder:text-ink-muted transition-colors hover:border-ink-muted"
            />
          </div>

          {isGithub && (
            <div className="space-y-1.5 md:col-span-2">
              <label
                htmlFor="source-docs-path"
                className="block text-[13px] font-medium text-ink-secondary"
              >
                Docs path (optional)
              </label>
              <input
                id="source-docs-path"
                type="text"
                value={docsPath}
                onChange={(event) => setDocsPath(event.target.value)}
                placeholder="docs"
                className="h-9 w-full rounded-lg border border-hairline-strong bg-surface px-3 font-mono text-[13px] text-ink placeholder:text-ink-muted transition-colors hover:border-ink-muted"
              />
            </div>
          )}

          <div className="flex items-end md:col-span-2">
            <button
              type="submit"
              disabled={submitting}
              aria-busy={submitting}
              className="inline-flex h-9 w-full items-center justify-center gap-1.5 rounded-lg bg-accent px-3 text-[13px] font-medium text-white transition-colors hover:bg-accent-hover disabled:opacity-60"
            >
              <Plus size={16} strokeWidth={1.5} aria-hidden="true" />
              <span>{submitting ? "Adding" : "Add source"}</span>
            </button>
          </div>
        </div>

        {formError && (
          <div
            role="alert"
            className="rounded-lg border border-[#fecaca] bg-[#fef2f2] px-3 py-2 text-[13px] text-[#991b1b]"
          >
            {formError}
          </div>
        )}
      </form>

      {error && (
        <div
          role="alert"
          className="rounded-lg border border-[#fecaca] bg-[#fef2f2] px-4 py-3 text-[13px] text-[#991b1b]"
        >
          {error}
        </div>
      )}

      {loading && sources.length === 0 && (
        <div className="rounded-xl border border-hairline bg-surface px-6 py-12 text-center text-[14px] text-ink-muted">
          Loading tracked sources
        </div>
      )}

      {!loading && !error && sources.length === 0 && (
        <div className="rounded-xl border border-hairline bg-surface px-6 py-12 text-center">
          <Database
            size={18}
            strokeWidth={1.5}
            className="mx-auto mb-3 text-ink-muted"
            aria-hidden="true"
          />
          <p className="text-[15px] font-medium text-ink">
            No sources tracked yet
          </p>
          <p className="mt-1 text-[13px] text-ink-secondary">
            Add a GitHub docs repository or Wikipedia page above to begin syncing snapshots.
          </p>
        </div>
      )}

      {sources.length > 0 && (
        <div className="overflow-hidden rounded-xl border border-hairline bg-surface">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-5 py-4">
            <h2 className="text-[15px] font-medium text-ink">Tracked sources</h2>
            <span className="font-mono text-xs text-ink-muted tabular-nums">
              {`${sources.length} ${sources.length === 1 ? "source" : "sources"}`}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table
              aria-label="Tracked sources"
              className="w-full min-w-[780px] border-collapse text-[13px]"
            >
              <thead>
                <tr className="border-b border-hairline bg-canvas text-ink-secondary">
                  <th scope="col" className="px-5 py-3 text-left font-medium">
                    Source
                  </th>
                  <th scope="col" className="px-3 py-3 text-left font-medium">
                    Type
                  </th>
                  <th scope="col" className="px-3 py-3 text-left font-medium">
                    Latest version
                  </th>
                  <th scope="col" className="px-3 py-3 text-left font-medium">
                    Impact status
                  </th>
                  <th scope="col" className="px-3 py-3 text-left font-medium">
                    Last synced
                  </th>
                  <th scope="col" className="px-5 py-3 text-right font-medium">
                    Action
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline">
                {sources.map((source) => {
                  const connectorLabel =
                    CONNECTOR_LABELS[source.connector_type] ??
                    source.connector_type.replace(/_/g, " ");
                  const impactMeta = getImpactMeta(source.latest_impact_status);
                  const isSyncing = Boolean(syncingById[source.id]);
                  const syncResult = syncResultsById[source.id] ?? null;
                  const syncError = syncErrorsById[source.id] ?? null;

                  return (
                    <tr key={source.id} className="align-top hover:bg-canvas/70">
                      <td className="px-5 py-3.5">
                        <div className="font-medium text-ink">
                          {source.display_name}
                        </div>
                        <div className="mt-0.5 font-mono text-xs text-ink-muted">
                          {source.external_key}
                        </div>
                        {syncResult && (
                          <p
                            role="status"
                            className="mt-2 rounded-md border border-accent-border bg-accent-soft px-2.5 py-1.5 font-mono text-xs text-ink tabular-nums"
                          >
                            {formatSyncOutcome(syncResult)}
                          </p>
                        )}
                        {syncError && (
                          <p
                            role="alert"
                            className="mt-2 rounded-md border border-[#fecaca] bg-[#fef2f2] px-2.5 py-1.5 text-xs text-[#991b1b]"
                          >
                            {syncError}
                          </p>
                        )}
                      </td>
                      <td className="px-3 py-3.5">
                        <span className="inline-flex items-center rounded-md border border-hairline bg-raised px-2 py-0.5 text-xs text-ink-secondary whitespace-nowrap">
                          {connectorLabel}
                        </span>
                      </td>
                      <td className="px-3 py-3.5 font-mono text-xs text-ink tabular-nums whitespace-nowrap">
                        {source.latest_snapshot_version ?? "—"}
                      </td>
                      <td className="px-3 py-3.5 whitespace-nowrap">
                        {impactMeta ? (
                          <span
                            className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium ${impactMeta.badge}`}
                          >
                            <span
                              className={`h-1.5 w-1.5 rounded-full ${impactMeta.dot}`}
                              aria-hidden="true"
                            />
                            {impactMeta.label}
                          </span>
                        ) : (
                          <span className="text-xs text-ink-muted">—</span>
                        )}
                      </td>
                      <td className="px-3 py-3.5 font-mono text-xs text-ink-secondary tabular-nums whitespace-nowrap">
                        {formatTimestamp(source.last_synced_at)}
                      </td>
                      <td className="px-5 py-3.5 text-right whitespace-nowrap">
                        <button
                          type="button"
                          disabled={isSyncing}
                          aria-busy={isSyncing}
                          onClick={() => void handleSync(source.id)}
                          className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-hairline-strong bg-surface px-3 text-[13px] font-medium text-ink transition-colors hover:bg-raised disabled:opacity-60"
                        >
                          <RefreshCw
                            size={16}
                            strokeWidth={1.5}
                            aria-hidden="true"
                          />
                          <span>{isSyncing ? "Syncing" : "Sync now"}</span>
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
