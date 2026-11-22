"use client";

import React, { useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  ArrowRight,
  Check,
  CheckCircle2,
  Columns2,
  Copy,
  FileWarning,
  Info,
  Loader2,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { useReportContext } from "@/context/ReportContext";
import {
  CertaintyBadge,
  PolarityBadge,
  VerificationStatusBadge,
} from "@/components/StatusBadges";
import { verifyReport } from "@/lib/api";
import type { VerificationStatus } from "@/types/api";

type StatusFilter = "all" | "flagged" | VerificationStatus;

export default function ResultsPage() {
  const { result, hydrated, updateFromReverify } = useReportContext();
  const [copied, setCopied] = useState<boolean>(false);
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [showReverify, setShowReverify] = useState<boolean>(false);
  const [customDraft, setCustomDraft] = useState<string>("");
  const [reverifying, setReverifying] = useState<boolean>(false);
  const [reverifyErr, setReverifyErr] = useState<string | null>(null);

  if (!hydrated) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
        Loading results workspace...
      </div>
    );
  }

  if (!result) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-10 text-center shadow-sm">
        <FileWarning className="mx-auto h-10 w-10 text-slate-400" />
        <h1 className="mt-3 text-lg font-semibold text-slate-900">
          No Simplified Report Yet
        </h1>
        <p className="mx-auto mt-1 max-w-md text-sm text-slate-600">
          Submit a radiology report on the Report Simplification page to generate
          plain-language explanations, clinical claims, and Stage C NLI
          verification results.
        </p>
        <Link
          href="/"
          className="mt-5 inline-flex items-center gap-2 rounded-md bg-teal-600 px-4 py-2 text-sm font-semibold text-white hover:bg-teal-700"
        >
          <span>Go to Report Simplification</span>
          <ArrowRight className="h-4 w-4" />
        </Link>
      </div>
    );
  }

  const {
    simplified_report,
    extracted_claims,
    verification,
    readability,
    timing,
    model_mode,
  } = result;

  const summary = verification.summary;
  const filteredVerified = verification.verified_claims.filter((item) => {
    if (statusFilter === "all") return true;
    if (statusFilter === "flagged") return item.flagged_for_human_review;
    return item.status === statusFilter;
  });

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(simplified_report);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      // Ignore clipboard permission errors
    }
  };

  const handleReverify = async () => {
    if (!customDraft.trim()) return;
    setReverifyErr(null);
    setReverifying(true);
    try {
      const updated = await verifyReport(result.source_report, customDraft);
      updateFromReverify(updated);
      setShowReverify(false);
    } catch (err) {
      setReverifyErr(
        err instanceof Error ? err.message : "Failed to verify custom text.",
      );
    } finally {
      setReverifying(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Triage Banner */}
      <div
        className={`rounded-lg border p-5 shadow-sm ${
          verification.needs_human_review
            ? "border-amber-300 bg-amber-50/70"
            : "border-teal-200 bg-teal-50/60"
        }`}
      >
        <div className="flex flex-col gap-3 md:flex-row md:items-start md:justify-between">
          <div className="flex items-start gap-3">
            {verification.needs_human_review ? (
              <ShieldAlert className="mt-0.5 h-6 w-6 shrink-0 text-amber-700" />
            ) : (
              <ShieldCheck className="mt-0.5 h-6 w-6 shrink-0 text-teal-700" />
            )}
            <div>
              <h1 className="text-base font-semibold text-slate-900">
                {verification.needs_human_review
                  ? "Clinician / Human Review Recommended"
                  : "All Extracted Source Claims Aligned in Automated Audit"}
              </h1>
              {verification.review_reasons.length > 0 ? (
                <p className="mt-1 text-sm text-amber-900">
                  Flagged discrepancies:{" "}
                  <span className="font-medium">
                    {verification.review_reasons.join(" • ")}
                  </span>
                </p>
              ) : (
                <p className="mt-1 text-sm text-teal-900">
                  No omitted claims, polarity contradictions, certainty shifts, or
                  unsupported statements detected by Stage C (
                  {verification.verifier_model}).
                </p>
              )}
              <p className="mt-2 text-xs leading-relaxed text-slate-700">
                <strong className="font-semibold">Clinical Boundary:</strong>{" "}
                {verification.disclaimer}
              </p>
            </div>
          </div>

          <Link
            href="/compare"
            className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 shadow-sm hover:bg-slate-50"
          >
            <Columns2 className="h-4 w-4 text-blue-600" />
            <span>Side-by-Side Highlight View</span>
          </Link>
        </div>
      </div>

      {/* Section A: Simple Explanation */}
      <section className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <span className="text-xs font-semibold uppercase tracking-wide text-teal-700">
              Section A
            </span>
            <h2 className="text-lg font-semibold text-slate-900">
              Simple Explanation
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {result.document_id && (
              <span className="rounded-md bg-teal-50 px-2.5 py-1 text-xs font-medium text-teal-800">
                Doc: {result.document_pages ?? 1}p • Quality:{" "}
                <strong className="uppercase">
                  {result.extraction_quality ?? "high"}
                </strong>
              </span>
            )}
            <span className="rounded-md bg-slate-100 px-2.5 py-1 text-xs font-medium text-slate-700">
              Model: <strong>{model_mode}</strong>
            </span>
            <span className="rounded-md bg-blue-50 px-2.5 py-1 text-xs font-medium text-blue-800 tabular-nums">
              Gen {timing.generation_ms.toFixed(0)} ms • Verify{" "}
              {timing.verification_ms.toFixed(0)} ms
            </span>
            <button
              type="button"
              onClick={() => void handleCopy()}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-teal-600" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  <span>Copy</span>
                </>
              )}
            </button>
          </div>
        </div>

        <div className="mt-4 space-y-3 text-base leading-relaxed text-slate-900">
          {result.simplification_strategy?.startsWith("domain_") && (
            <div className="rounded-md border border-blue-200 bg-blue-50/70 px-3.5 py-2 text-xs text-blue-900">
              <strong>Multi-Domain Plain-English Mode:</strong> Detected non-chest
              report (<code>{result.detected_domain}</code>). Applied everyday-English
              clinical translation + Stage C NLI verification so Chest X-Ray FLAN-T5
              weights do not hallucinate lung or heart anatomy.
            </div>
          )}
          {simplified_report.split(/\n\n+/).map((block, bIdx) => {
            const lines = block.split("\n").map((ln) => ln.trim()).filter(Boolean);
            const bullets = lines.filter((ln) => ln.startsWith("- "));
            const heading = lines.find((ln) => !ln.startsWith("- "));
            if (bullets.length > 0) {
              return (
                <div key={bIdx} className="space-y-1.5">
                  {heading && (
                    <div className="text-sm font-semibold text-slate-900">
                      {heading}
                    </div>
                  )}
                  <ul className="list-disc space-y-1.5 pl-5 text-[15px] text-slate-800">
                    {bullets.map((b, i) => (
                      <li key={i}>{b.slice(2)}</li>
                    ))}
                  </ul>
                </div>
              );
            }
            return (
              <p key={bIdx} className="whitespace-pre-wrap text-[15px] text-slate-900">
                {block}
              </p>
            );
          })}
        </div>

        <div className="mt-5 grid grid-cols-1 gap-3 rounded-md border border-slate-200 bg-slate-50 p-4 sm:grid-cols-3">
          <div>
            <div className="text-xs text-slate-500">
              Flesch Reading Ease (Source → Simplified)
            </div>
            <div className="mt-0.5 text-sm font-semibold text-slate-900 tabular-nums">
              {readability.source_fre.toFixed(1)} →{" "}
              <span className="text-teal-700">
                {readability.simplified_fre.toFixed(1)}
              </span>{" "}
              <span className="text-xs font-normal text-slate-600">
                ({readability.fre_gain >= 0 ? "+" : ""}
                {readability.fre_gain.toFixed(1)})
              </span>
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">
              Avg. Sentence Length (Words)
            </div>
            <div className="mt-0.5 text-sm font-semibold text-slate-900 tabular-nums">
              {readability.source_avg_sentence_length.toFixed(1)} →{" "}
              {readability.simplified_avg_sentence_length.toFixed(1)}
            </div>
          </div>
          <div className="flex items-start gap-2 text-xs text-slate-600">
            <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-blue-600" />
            <span>{readability.limitation_note}</span>
          </div>
        </div>

        <div className="mt-4">
          <button
            type="button"
            onClick={() => {
              setCustomDraft(simplified_report);
              setShowReverify((v) => !v);
            }}
            className="text-xs font-semibold text-blue-700 hover:text-blue-800"
          >
            {showReverify
              ? "Hide Custom Verification Tester"
              : "Test / Re-verify a Custom Plain-Language Edit with Stage C →"}
          </button>

          {showReverify && (
            <div className="mt-3 rounded-md border border-blue-200 bg-blue-50/40 p-4">
              <label
                htmlFor="custom-draft-input"
                className="block text-xs font-semibold text-slate-800"
              >
                Edit simplified text below and run independent Stage C audit (POST
                /api/reports/verify)
              </label>
              <textarea
                id="custom-draft-input"
                rows={4}
                value={customDraft}
                onChange={(e) => setCustomDraft(e.target.value)}
                className="mt-2 w-full rounded-md border border-slate-300 bg-white p-2.5 text-sm text-slate-900 focus:border-blue-500 focus:outline-none"
              />
              {reverifyErr && (
                <p className="mt-1.5 text-xs text-rose-700">{reverifyErr}</p>
              )}
              <div className="mt-2.5 flex justify-end">
                <button
                  type="button"
                  disabled={reverifying}
                  onClick={() => void handleReverify()}
                  className="inline-flex items-center gap-1.5 rounded-md bg-blue-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-60"
                >
                  {reverifying && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  <span>Run Stage C Verification</span>
                </button>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Section B: Important Clinical Claims */}
      <section className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
          <div>
            <span className="text-xs font-semibold uppercase tracking-wide text-blue-700">
              Section B
            </span>
            <h2 className="text-lg font-semibold text-slate-900">
              Important Clinical Claims ({extracted_claims.claims.length})
            </h2>
          </div>
          <span className="text-xs text-slate-500">
            Extractor: {extracted_claims.extractor_version} •{" "}
            {extracted_claims.sentence_count} source sentence(s)
          </span>
        </div>

        {extracted_claims.claims.length === 0 ? (
          <p className="mt-4 text-sm text-slate-600">
            No discrete ontology clinical findings were extracted from this text.
          </p>
        ) : (
          <div className="mt-4 overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
              <thead>
                <tr className="bg-slate-50 text-xs font-semibold uppercase tracking-wide text-slate-600">
                  <th className="px-3 py-2.5">Finding</th>
                  <th className="px-3 py-2.5">Location</th>
                  <th className="px-3 py-2.5">Status</th>
                  <th className="px-3 py-2.5">Certainty</th>
                  <th className="px-3 py-2.5">Original Supporting Sentence</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {extracted_claims.claims.map((claim) => (
                  <tr key={claim.claim_id} className="align-top hover:bg-slate-50/70">
                    <td className="px-3 py-3">
                      <div className="font-medium text-slate-900">
                        {claim.canonical_finding}
                      </div>
                      <div className="text-xs text-slate-500">
                        &ldquo;{claim.finding}&rdquo;
                        {claim.severity ? ` • sev: ${claim.severity}` : ""}
                      </div>
                    </td>
                    <td className="px-3 py-3 text-xs text-slate-700">
                      {claim.anatomical_location ?? (
                        <span className="text-slate-400">Unspecified</span>
                      )}
                    </td>
                    <td className="px-3 py-3">
                      <PolarityBadge polarity={claim.polarity} />
                    </td>
                    <td className="px-3 py-3">
                      <CertaintyBadge certainty={claim.certainty} />
                    </td>
                    <td className="px-3 py-3 text-xs leading-relaxed text-slate-700">
                      {claim.supporting_sentence}
                      {claim.source_page && (
                        <span className="ml-1.5 rounded bg-teal-50 px-1.5 py-0.5 text-[10px] font-semibold text-teal-800">
                          Page {claim.source_page}
                        </span>
                      )}
                      {claim.source_section && (
                        <span className="ml-1.5 rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-500">
                          {claim.source_section}
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Section C: Verification Results */}
      <section className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
          <div>
            <span className="text-xs font-semibold uppercase tracking-wide text-teal-700">
              Section C
            </span>
            <h2 className="text-lg font-semibold text-slate-900">
              Verification Results ({verification.verifier_model})
            </h2>
          </div>
          <div className="text-xs text-slate-500 tabular-nums">
            Coverage: {(summary.claim_coverage * 100).toFixed(1)}% • Polarity Pres.:{" "}
            {(summary.polarity_preservation_rate * 100).toFixed(1)}%
          </div>
        </div>

        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {[
            {
              label: "Preserved",
              count: summary.preserved_count,
              tone: "border-teal-200 bg-teal-50/70 text-teal-900",
            },
            {
              label: "Missing",
              count: summary.missing_count,
              tone: "border-rose-200 bg-rose-50/70 text-rose-900",
            },
            {
              label: "Changed Polarity",
              count: summary.polarity_changed_count,
              tone: "border-rose-300 bg-rose-50 text-rose-900",
            },
            {
              label: "Changed Certainty",
              count: summary.certainty_changed_count,
              tone: "border-amber-200 bg-amber-50/70 text-amber-900",
            },
            {
              label: "Unsupported",
              count: summary.unsupported_count,
              tone: "border-rose-200 bg-rose-50/70 text-rose-900",
            },
            {
              label: "Inconclusive",
              count: summary.inconclusive_count,
              tone: "border-amber-200 bg-amber-50/70 text-amber-900",
            },
          ].map((tile) => (
            <div
              key={tile.label}
              className={`rounded-md border px-3 py-2.5 ${tile.tone}`}
            >
              <div className="text-xs font-medium">{tile.label}</div>
              <div className="mt-0.5 text-xl font-semibold tabular-nums">
                {tile.count}
              </div>
            </div>
          ))}
        </div>

        <div className="mt-5 flex flex-wrap gap-2">
          {(
            [
              ["all", `All Source Claims (${verification.verified_claims.length})`],
              [
                "flagged",
                `Flagged (${
                  verification.verified_claims.filter((c) => c.flagged_for_human_review)
                    .length
                })`,
              ],
              ["preserved", `Preserved (${summary.preserved_count})`],
              ["missing", `Missing (${summary.missing_count})`],
              ["polarity_changed", `Polarity Changed (${summary.polarity_changed_count})`],
              ["certainty_changed", `Certainty Changed (${summary.certainty_changed_count})`],
              ["inconclusive_human_review", "Inconclusive"],
            ] as Array<[StatusFilter, string]>
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setStatusFilter(key)}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                statusFilter === key
                  ? "bg-slate-900 text-white"
                  : "border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="mt-4 space-y-3">
          {filteredVerified.map((item) => (
            <div
              key={item.source_claim.claim_id}
              className={`rounded-md border p-4 ${
                item.flagged_for_human_review
                  ? "border-amber-200 bg-amber-50/30"
                  : "border-slate-200 bg-white"
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <VerificationStatusBadge status={item.status} />
                  <span className="text-sm font-semibold text-slate-900">
                    {item.source_claim.canonical_finding}
                  </span>
                  <PolarityBadge polarity={item.source_claim.polarity} />
                  <CertaintyBadge certainty={item.source_claim.certainty} />
                </div>
                {item.nli_scores && (
                  <div className="text-xs text-slate-600 tabular-nums">
                    NLI: Entail {(item.nli_scores.entailment * 100).toFixed(1)}% •
                    Neutral {(item.nli_scores.neutral * 100).toFixed(1)}% •
                    Contradict {(item.nli_scores.contradiction * 100).toFixed(1)}%
                    <span
                      className="ml-2 text-slate-400"
                      title="Surface similarity is reported for diagnostics only and never certifies a claim as verified."
                    >
                      (Sim {(item.surface_similarity * 100).toFixed(0)}%)
                    </span>
                  </div>
                )}
              </div>

              <p className="mt-2 text-xs text-slate-700">{item.explanation}</p>

              <div className="mt-3 grid grid-cols-1 gap-3 text-xs md:grid-cols-2">
                <div className="rounded border border-slate-200 bg-slate-50 p-2.5">
                  <div className="flex items-center justify-between font-semibold text-slate-600">
                    <span>Source Evidence</span>
                    {item.source_claim.source_page && (
                      <span className="rounded bg-teal-100 px-1.5 py-0.5 text-[10px] font-semibold text-teal-800">
                        Page {item.source_claim.source_page}
                      </span>
                    )}
                  </div>
                  <div className="mt-1 text-slate-800">
                    {item.source_claim.supporting_sentence}
                  </div>
                </div>
                <div className="rounded border border-slate-200 bg-slate-50 p-2.5">
                  <div className="font-semibold text-slate-600">
                    Matched Simplified Output
                  </div>
                  <div className="mt-1 text-slate-800">
                    {item.matched_simplified_sentence ?? (
                      <span className="italic text-slate-400">
                        No matching sentence found
                      </span>
                    )}
                  </div>
                </div>
              </div>
            </div>
          ))}
          {filteredVerified.length === 0 && (
            <p className="rounded-md border border-slate-200 bg-slate-50 p-4 text-center text-xs text-slate-500">
              No claims match the selected filter.
            </p>
          )}
        </div>

        {/* Unsupported Claims Block */}
        <div className="mt-6 border-t border-slate-200 pt-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            {verification.unsupported_claims.length > 0 ? (
              <AlertTriangle className="h-4 w-4 text-rose-600" />
            ) : (
              <CheckCircle2 className="h-4 w-4 text-teal-600" />
            )}
            <span>
              Unsupported or Newly Introduced Claims in Simplified Text (
              {verification.unsupported_claims.length})
            </span>
          </h3>

          {verification.unsupported_claims.length === 0 ? (
            <p className="mt-2 text-xs text-slate-600">
              No unsupported newly introduced findings were detected in the
              simplified explanation.
            </p>
          ) : (
            <div className="mt-3 space-y-3">
              {verification.unsupported_claims.map((u, idx) => (
                <div
                  key={`${u.simplified_claim.claim_id}-${idx}`}
                  className="rounded-md border border-rose-200 bg-rose-50/40 p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <VerificationStatusBadge status={u.status} />
                      <span className="text-sm font-semibold text-slate-900">
                        {u.simplified_claim.canonical_finding}
                      </span>
                      <PolarityBadge polarity={u.simplified_claim.polarity} />
                      <CertaintyBadge certainty={u.simplified_claim.certainty} />
                    </div>
                    {u.nli_scores && (
                      <div className="text-xs text-slate-600 tabular-nums">
                        Source Entailment:{" "}
                        {(u.nli_scores.entailment * 100).toFixed(1)}%
                      </div>
                    )}
                  </div>
                  <p className="mt-2 text-xs text-slate-700">{u.explanation}</p>
                  <div className="mt-2 grid grid-cols-1 gap-3 text-xs md:grid-cols-2">
                    <div className="rounded border border-rose-200 bg-white p-2.5">
                      <div className="font-semibold text-rose-800">
                        Generated Statement Flagged
                      </div>
                      <div className="mt-1 text-slate-800">
                        {u.simplified_claim.supporting_sentence}
                      </div>
                    </div>
                    <div className="rounded border border-slate-200 bg-white p-2.5">
                      <div className="font-semibold text-slate-600">
                        Closest Source Sentence Checked
                      </div>
                      <div className="mt-1 text-slate-800">
                        {u.best_source_sentence ?? (
                          <span className="italic text-slate-400">None</span>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
