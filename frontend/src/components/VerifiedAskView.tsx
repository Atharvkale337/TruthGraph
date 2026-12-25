import { useState, type FormEvent } from "react";
import { ShieldCheck } from "lucide-react";
import type {
  AnswerResponse,
  AskRequest,
  SourceResponse,
} from "../api/client";

const ANSWER_STATUS_META: Record<
  string,
  { label: string; dot: string; badge: string }
> = {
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
  needs_review: {
    label: "Needs review",
    dot: "bg-[#d97706]",
    badge: "bg-[#fffbeb] text-[#92400e] border-[#fde68a]",
  },
  blocked: {
    label: "Blocked",
    dot: "bg-[#dc2626]",
    badge: "bg-[#fef2f2] text-[#991b1b] border-[#fecaca]",
  },
  stale: {
    label: "Stale",
    dot: "bg-[#dc2626]",
    badge: "bg-[#fef2f2] text-[#991b1b] border-[#fecaca]",
  },
};

const CLAIM_STATUS_META: Record<
  string,
  { label: string; dot: string; badge: string }
> = {
  supported: {
    label: "Supported",
    dot: "bg-[#059669]",
    badge: "bg-[#ecfdf5] text-[#065f46] border-[#a7f3d0]",
  },
  contradicted: {
    label: "Contradicted",
    dot: "bg-[#dc2626]",
    badge: "bg-[#fef2f2] text-[#991b1b] border-[#fecaca]",
  },
  unsupported: {
    label: "Unsupported",
    dot: "bg-[#737373]",
    badge: "bg-[#f4f4f5] text-[#525252] border-[#e5e7eb]",
  },
  uncertain: {
    label: "Uncertain",
    dot: "bg-[#d97706]",
    badge: "bg-[#fffbeb] text-[#92400e] border-[#fde68a]",
  },
  conflicting: {
    label: "Conflicting",
    dot: "bg-[#dc2626]",
    badge: "bg-[#fef2f2] text-[#991b1b] border-[#fecaca]",
  },
};

interface VerifiedAskViewProps {
  sources: SourceResponse[];
  onAsk: (payload: AskRequest) => Promise<AnswerResponse>;
}

function getBadgeMeta(
  table: Record<string, { label: string; dot: string; badge: string }>,
  status: string
) {
  return (
    table[status] ?? {
      label: status.replace(/_/g, " "),
      dot: "bg-[#737373]",
      badge: "bg-[#f4f4f5] text-[#525252] border-[#e5e7eb]",
    }
  );
}

export function VerifiedAskView({ sources, onAsk }: VerifiedAskViewProps) {
  const [question, setQuestion] = useState("");
  const [selectedSourceId, setSelectedSourceId] = useState("");
  const [asOfVersion, setAsOfVersion] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnswerResponse | null>(null);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const cleanedQuestion = question.trim();
    if (!cleanedQuestion) {
      setError("Enter a question to verify");
      return;
    }

    const payload: AskRequest = { question: cleanedQuestion };
    if (selectedSourceId) {
      payload.source_ids = [selectedSourceId];
    }
    const cleanedVersion = asOfVersion.trim();
    if (cleanedVersion) {
      payload.as_of_version = cleanedVersion;
    }

    setSubmitting(true);
    setError(null);
    try {
      const response = await onAsk(payload);
      setResult(response);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to verify answer"
      );
    } finally {
      setSubmitting(false);
    }
  }

  const answerMeta = result
    ? getBadgeMeta(ANSWER_STATUS_META, result.status)
    : null;

  return (
    <section aria-labelledby="verified-ask-heading" className="space-y-6">
      <header className="space-y-1">
        <h1
          id="verified-ask-heading"
          className="text-2xl font-medium leading-8 text-ink"
        >
          Verified ask
        </h1>
        <p className="text-[14px] leading-5 text-ink-secondary">
          Ask against tracked snapshots and inspect claim-level NLI verification and cited sections.
        </p>
      </header>

      <form
        onSubmit={(event) => void handleSubmit(event)}
        noValidate
        className="rounded-xl border border-hairline bg-surface p-5 space-y-4"
      >
        <div className="space-y-1.5">
          <label
            htmlFor="ask-question"
            className="block text-[13px] font-medium text-ink-secondary"
          >
            Question
          </label>
          <textarea
            id="ask-question"
            rows={3}
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="How do I configure field validation in Pydantic?"
            className="w-full rounded-lg border border-hairline-strong bg-surface px-3 py-2 text-[14px] leading-5 text-ink placeholder:text-ink-muted transition-colors hover:border-ink-muted"
          />
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
          <div className="space-y-1.5 md:col-span-5">
            <label
              htmlFor="ask-source-filter"
              className="block text-[13px] font-medium text-ink-secondary"
            >
              Source filter (optional)
            </label>
            <select
              id="ask-source-filter"
              value={selectedSourceId}
              onChange={(event) => setSelectedSourceId(event.target.value)}
              className="h-9 w-full rounded-lg border border-hairline-strong bg-surface px-3 text-[13px] text-ink transition-colors hover:border-ink-muted"
            >
              <option value="">All sources</option>
              {sources.map((src) => (
                <option key={src.id} value={src.id}>
                  {`${src.display_name} (${src.external_key})`}
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1.5 md:col-span-4">
            <label
              htmlFor="ask-as-of-version"
              className="block text-[13px] font-medium text-ink-secondary"
            >
              As-of version (optional)
            </label>
            <input
              id="ask-as-of-version"
              type="text"
              value={asOfVersion}
              onChange={(event) => setAsOfVersion(event.target.value)}
              placeholder="v2.10.0"
              className="h-9 w-full rounded-lg border border-hairline-strong bg-surface px-3 font-mono text-[13px] text-ink placeholder:text-ink-muted transition-colors hover:border-ink-muted"
            />
          </div>

          <div className="flex items-end md:col-span-3">
            <button
              type="submit"
              disabled={submitting}
              aria-busy={submitting}
              className="inline-flex h-9 w-full items-center justify-center gap-1.5 rounded-lg bg-accent px-4 text-[13px] font-medium text-white transition-colors hover:bg-accent-hover disabled:opacity-60"
            >
              <ShieldCheck size={16} strokeWidth={1.5} aria-hidden="true" />
              <span>{submitting ? "Verifying" : "Ask verified"}</span>
            </button>
          </div>
        </div>

        {error && (
          <div
            role="alert"
            className="rounded-lg border border-[#fecaca] bg-[#fef2f2] px-3 py-2 text-[13px] text-[#991b1b]"
          >
            {error}
          </div>
        )}
      </form>

      {result && answerMeta && (
        <article className="overflow-hidden rounded-xl border border-hairline bg-surface">
          <div className="space-y-3 border-b border-hairline p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium ${answerMeta.badge}`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${answerMeta.dot}`}
                    aria-hidden="true"
                  />
                  {answerMeta.label}
                </span>
                <span className="rounded-md border border-hairline bg-raised px-2 py-0.5 font-mono text-xs text-ink-secondary">
                  {result.temporal_intent}
                </span>
                {result.as_of_version_id && (
                  <span className="rounded-md border border-hairline bg-raised px-2 py-0.5 font-mono text-xs text-ink-secondary tabular-nums">
                    {`as of ${result.as_of_version_id}`}
                  </span>
                )}
              </div>

              {result.source_versions.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5">
                  {result.source_versions.map((ver) => (
                    <span
                      key={ver}
                      className="rounded-md border border-hairline bg-canvas px-2 py-0.5 font-mono text-xs text-ink-muted tabular-nums"
                    >
                      {ver}
                    </span>
                  ))}
                </div>
              )}
            </div>

            <p className="whitespace-pre-wrap text-[15px] leading-6 text-ink">
              {result.answer_text}
            </p>
          </div>

          <div className="space-y-0">
            <div className="flex items-center justify-between border-b border-hairline bg-canvas px-5 py-3">
              <h2 className="text-[13px] font-medium text-ink">
                Claim verification breakdown
              </h2>
              <span className="font-mono text-xs text-ink-muted tabular-nums">
                {`${result.claims.length} ${result.claims.length === 1 ? "claim" : "claims"}`}
              </span>
            </div>

            {result.claims.length === 0 ? (
              <div className="px-5 py-6 text-[13px] text-ink-muted">
                No atomic claims returned for this answer.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table
                  aria-label="Claim verification breakdown"
                  className="w-full min-w-[780px] border-collapse text-[13px]"
                >
                  <thead>
                    <tr className="border-b border-hairline bg-canvas text-ink-secondary">
                      <th scope="col" className="px-5 py-2.5 text-left font-medium">
                        #
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-left font-medium">
                        Claim
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-left font-medium">
                        Type
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-left font-medium">
                        Status
                      </th>
                      <th scope="col" className="px-3 py-2.5 text-right font-medium">
                        NLI score
                      </th>
                      <th scope="col" className="px-5 py-2.5 text-left font-medium">
                        Cited sections
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-hairline">
                    {result.claims.map((claim) => {
                      const claimMeta = getBadgeMeta(
                        CLAIM_STATUS_META,
                        claim.verification_status
                      );
                      const sectionKeys = Array.from(
                        new Set(claim.evidence.map((ev) => ev.section_key))
                      );

                      return (
                        <tr key={claim.claim_index} className="align-top hover:bg-canvas/70">
                          <td className="px-5 py-3 font-mono text-xs text-ink-muted tabular-nums">
                            {claim.claim_index + 1}
                          </td>
                          <td className="px-3 py-3 text-ink max-w-[340px]">
                            {claim.claim_text}
                          </td>
                          <td className="px-3 py-3 font-mono text-xs text-ink-secondary whitespace-nowrap">
                            {claim.claim_type}
                          </td>
                          <td className="px-3 py-3 whitespace-nowrap">
                            <span
                              className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium ${claimMeta.badge}`}
                            >
                              <span
                                className={`h-1.5 w-1.5 rounded-full ${claimMeta.dot}`}
                                aria-hidden="true"
                              />
                              {claimMeta.label}
                            </span>
                          </td>
                          <td className="px-3 py-3 text-right font-mono text-xs text-ink tabular-nums whitespace-nowrap">
                            {claim.nli_score !== null
                              ? claim.nli_score.toFixed(3)
                              : "—"}
                          </td>
                          <td className="px-5 py-3">
                            {sectionKeys.length > 0 ? (
                              <ul className="space-y-1">
                                {sectionKeys.map((key) => (
                                  <li
                                    key={key}
                                    className="font-mono text-xs text-ink-secondary break-all"
                                  >
                                    {key}
                                  </li>
                                ))}
                              </ul>
                            ) : (
                              <span className="text-xs text-ink-muted">—</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </article>
      )}
    </section>
  );
}
