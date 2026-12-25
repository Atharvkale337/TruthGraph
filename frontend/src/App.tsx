import { useCallback, useEffect, useRef, useState } from "react";
import { BarChart3, Database, Inbox, RefreshCw, ShieldCheck } from "lucide-react";
import {
  approveCandidate,
  archiveAnswer,
  askVerified,
  createSource,
  fetchDriftInbox,
  fetchLatestBenchmark,
  fetchSources,
  fetchSyncHealth,
  keepOriginal,
  syncSource,
  type AskRequest,
  type BenchmarkReport,
  type DriftInboxResponse,
  type SourceCreateRequest,
  type SourceResponse,
  type SyncHealthResponse,
} from "./api/client";
import { BenchmarkScorecard } from "./components/BenchmarkScorecard";
import { DriftInbox } from "./components/DriftInbox";
import { SourcesView } from "./components/SourcesView";
import { SyncHealthBar } from "./components/SyncHealthBar";
import { VerifiedAskView } from "./components/VerifiedAskView";

type ViewKey = "inbox" | "ask" | "sources" | "benchmarks";

export default function App() {
  const [activeView, setActiveView] = useState<ViewKey>("inbox");
  const [activeStatus, setActiveStatus] = useState<string>("all");

  const [health, setHealth] = useState<SyncHealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [inbox, setInbox] = useState<DriftInboxResponse | null>(null);
  const [inboxLoading, setInboxLoading] = useState(true);
  const [inboxError, setInboxError] = useState<string | null>(null);
  const inboxRequestIdRef = useRef(0);
  const inboxAbortRef = useRef<AbortController | null>(null);

  const [benchmark, setBenchmark] = useState<BenchmarkReport | null>(null);
  const [benchmarkLoading, setBenchmarkLoading] = useState(true);
  const [benchmarkError, setBenchmarkError] = useState<string | null>(null);

  const [sources, setSources] = useState<SourceResponse[]>([]);
  const [sourcesLoading, setSourcesLoading] = useState(true);
  const [sourcesError, setSourcesError] = useState<string | null>(null);
  const sourcesAbortRef = useRef<AbortController | null>(null);

  const loadHealth = useCallback(async () => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const next = await fetchSyncHealth();
      setHealth(next);
    } catch (err) {
      setHealthError(
        err instanceof Error ? err.message : "Failed to load pipeline health"
      );
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const loadInbox = useCallback(async (statusKey: string) => {
    inboxAbortRef.current?.abort();
    const controller = new AbortController();
    inboxAbortRef.current = controller;
    const requestId = inboxRequestIdRef.current + 1;
    inboxRequestIdRef.current = requestId;

    setInboxLoading(true);
    setInboxError(null);
    try {
      const next = await fetchDriftInbox(
        statusKey === "all" ? undefined : statusKey,
        undefined,
        controller.signal
      );
      if (requestId !== inboxRequestIdRef.current || controller.signal.aborted) {
        return;
      }
      setInbox(next);
    } catch (err) {
      if (
        requestId !== inboxRequestIdRef.current ||
        controller.signal.aborted ||
        (err instanceof DOMException && err.name === "AbortError")
      ) {
        return;
      }
      setInboxError(
        err instanceof Error ? err.message : "Failed to load drift inbox"
      );
    } finally {
      if (requestId === inboxRequestIdRef.current && !controller.signal.aborted) {
        setInboxLoading(false);
      }
    }
  }, []);

  const loadBenchmark = useCallback(async () => {
    setBenchmarkLoading(true);
    setBenchmarkError(null);
    try {
      const next = await fetchLatestBenchmark();
      setBenchmark(next);
    } catch (err) {
      setBenchmarkError(
        err instanceof Error ? err.message : "Failed to load benchmark report"
      );
    } finally {
      setBenchmarkLoading(false);
    }
  }, []);

  const loadSources = useCallback(async () => {
    sourcesAbortRef.current?.abort();
    const controller = new AbortController();
    sourcesAbortRef.current = controller;

    setSourcesLoading(true);
    setSourcesError(null);
    try {
      const next = await fetchSources(controller.signal);
      if (controller.signal.aborted) return;
      setSources(next);
    } catch (err) {
      if (
        controller.signal.aborted ||
        (err instanceof DOMException && err.name === "AbortError")
      ) {
        return;
      }
      setSourcesError(
        err instanceof Error ? err.message : "Failed to load sources"
      );
    } finally {
      if (!controller.signal.aborted) {
        setSourcesLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadHealth();
    void loadBenchmark();
    void loadSources();
    return () => {
      sourcesAbortRef.current?.abort();
    };
  }, [loadHealth, loadBenchmark, loadSources]);

  useEffect(() => {
    void loadInbox(activeStatus);
    return () => {
      inboxAbortRef.current?.abort();
    };
  }, [activeStatus, loadInbox]);

  const handleRefresh = useCallback(() => {
    void loadHealth();
    void loadInbox(activeStatus);
    void loadBenchmark();
    void loadSources();
  }, [activeStatus, loadBenchmark, loadHealth, loadInbox, loadSources]);

  const handleApprove = useCallback(
    async (answerId: string) => {
      await approveCandidate(answerId);
      await Promise.all([loadInbox(activeStatus), loadHealth()]);
    },
    [activeStatus, loadHealth, loadInbox]
  );

  const handleKeepOriginal = useCallback(
    async (answerId: string) => {
      await keepOriginal(answerId);
      await Promise.all([loadInbox(activeStatus), loadHealth()]);
    },
    [activeStatus, loadHealth, loadInbox]
  );

  const handleArchive = useCallback(
    async (answerId: string) => {
      await archiveAnswer(answerId);
      await Promise.all([loadInbox(activeStatus), loadHealth()]);
    },
    [activeStatus, loadHealth, loadInbox]
  );

  const handleCreateSource = useCallback(
    async (payload: SourceCreateRequest) => {
      const created = await createSource(payload);
      await Promise.all([loadSources(), loadHealth()]);
      return created;
    },
    [loadHealth, loadSources]
  );

  const handleSyncSource = useCallback(
    async (sourceId: string) => {
      const result = await syncSource(sourceId);
      await Promise.all([loadSources(), loadHealth(), loadInbox(activeStatus)]);
      return result;
    },
    [activeStatus, loadHealth, loadInbox, loadSources]
  );

  const handleAsk = useCallback(
    (payload: AskRequest) => askVerified(payload),
    []
  );

  const isRefreshing =
    healthLoading || inboxLoading || benchmarkLoading || sourcesLoading;

  return (
    <div className="flex min-h-screen flex-col bg-canvas text-ink lg:flex-row">
      <aside className="flex shrink-0 flex-col border-b border-hairline bg-surface lg:w-60 lg:border-b-0 lg:border-r">
        <div className="flex h-14 items-center justify-between border-b border-hairline px-4 lg:px-5">
          <div className="flex items-center gap-2.5">
            <span
              className="h-2.5 w-2.5 rounded-sm bg-accent"
              aria-hidden="true"
            />
            <span className="text-[16px] font-semibold leading-none text-ink">
              TruthGraph
            </span>
          </div>
          <button
            type="button"
            onClick={handleRefresh}
            disabled={isRefreshing}
            aria-label="Refresh data"
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-hairline text-ink-secondary transition-colors hover:bg-raised hover:text-ink disabled:opacity-50 lg:hidden"
          >
            <RefreshCw size={16} strokeWidth={1.5} aria-hidden="true" />
          </button>
        </div>

        <nav
          aria-label="Primary"
          className="flex flex-row flex-wrap gap-1 p-3 lg:flex-1 lg:flex-col lg:p-4"
        >
          <button
            type="button"
            aria-current={activeView === "inbox" ? "page" : undefined}
            onClick={() => setActiveView("inbox")}
            className={`inline-flex h-9 items-center gap-2.5 rounded-lg px-3 text-[14px] transition-colors ${
              activeView === "inbox"
                ? "bg-raised font-medium text-ink"
                : "text-ink-secondary hover:bg-raised/70 hover:text-ink"
            }`}
          >
            <Inbox
              size={16}
              strokeWidth={1.5}
              className={activeView === "inbox" ? "text-accent" : "text-ink-muted"}
              aria-hidden="true"
            />
            <span>Drift inbox</span>
          </button>

          <button
            type="button"
            aria-current={activeView === "ask" ? "page" : undefined}
            onClick={() => setActiveView("ask")}
            className={`inline-flex h-9 items-center gap-2.5 rounded-lg px-3 text-[14px] transition-colors ${
              activeView === "ask"
                ? "bg-raised font-medium text-ink"
                : "text-ink-secondary hover:bg-raised/70 hover:text-ink"
            }`}
          >
            <ShieldCheck
              size={16}
              strokeWidth={1.5}
              className={activeView === "ask" ? "text-accent" : "text-ink-muted"}
              aria-hidden="true"
            />
            <span>Verified ask</span>
          </button>

          <button
            type="button"
            aria-current={activeView === "sources" ? "page" : undefined}
            onClick={() => setActiveView("sources")}
            className={`inline-flex h-9 items-center gap-2.5 rounded-lg px-3 text-[14px] transition-colors ${
              activeView === "sources"
                ? "bg-raised font-medium text-ink"
                : "text-ink-secondary hover:bg-raised/70 hover:text-ink"
            }`}
          >
            <Database
              size={16}
              strokeWidth={1.5}
              className={
                activeView === "sources" ? "text-accent" : "text-ink-muted"
              }
              aria-hidden="true"
            />
            <span>Sources</span>
          </button>

          <button
            type="button"
            aria-current={activeView === "benchmarks" ? "page" : undefined}
            onClick={() => setActiveView("benchmarks")}
            className={`inline-flex h-9 items-center gap-2.5 rounded-lg px-3 text-[14px] transition-colors ${
              activeView === "benchmarks"
                ? "bg-raised font-medium text-ink"
                : "text-ink-secondary hover:bg-raised/70 hover:text-ink"
            }`}
          >
            <BarChart3
              size={16}
              strokeWidth={1.5}
              className={
                activeView === "benchmarks" ? "text-accent" : "text-ink-muted"
              }
              aria-hidden="true"
            />
            <span>Benchmark scorecard</span>
          </button>
        </nav>

        <div className="hidden border-t border-hairline p-4 lg:block">
          <button
            type="button"
            onClick={handleRefresh}
            disabled={isRefreshing}
            className="inline-flex h-9 w-full items-center justify-center gap-2 rounded-lg border border-hairline bg-surface px-3 text-[13px] text-ink-secondary transition-colors hover:bg-raised hover:text-ink disabled:opacity-60"
          >
            <RefreshCw size={16} strokeWidth={1.5} aria-hidden="true" />
            <span>{isRefreshing ? "Refreshing" : "Refresh"}</span>
          </button>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <SyncHealthBar
          health={health}
          loading={healthLoading}
          error={healthError}
        />

        <main className="w-full max-w-[1440px] flex-1 px-6 py-6 md:px-8">
          {activeView === "inbox" && (
            <DriftInbox
              data={inbox}
              activeStatus={activeStatus}
              loading={inboxLoading}
              error={inboxError}
              onStatusChange={setActiveStatus}
              onApproveCandidate={handleApprove}
              onKeepOriginal={handleKeepOriginal}
              onArchive={handleArchive}
            />
          )}
          {activeView === "ask" && (
            <VerifiedAskView sources={sources} onAsk={handleAsk} />
          )}
          {activeView === "sources" && (
            <SourcesView
              sources={sources}
              loading={sourcesLoading}
              error={sourcesError}
              onCreateSource={handleCreateSource}
              onSyncSource={handleSyncSource}
            />
          )}
          {activeView === "benchmarks" && (
            <BenchmarkScorecard
              report={benchmark}
              loading={benchmarkLoading}
              error={benchmarkError}
            />
          )}
        </main>
      </div>
    </div>
  );
}
