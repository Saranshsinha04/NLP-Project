"use client";

import React, { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { ArrowRight, Columns2, MousePointerClick } from "lucide-react";
import { useReportContext } from "@/context/ReportContext";
import {
  CertaintyBadge,
  PolarityBadge,
  VerificationStatusBadge,
} from "@/components/StatusBadges";
import type { VerificationStatus } from "@/types/api";

function renderHighlightedText(
  text: string,
  start: number | null,
  end: number | null,
  highlightClass: string,
  markRef: React.RefObject<HTMLElement | null>,
) {
  if (
    start === null ||
    end === null ||
    start < 0 ||
    end > text.length ||
    start >= end
  ) {
    return <span>{text}</span>;
  }
  const before = text.slice(0, start);
  const focus = text.slice(start, end);
  const after = text.slice(end);
  return (
    <>
      <span>{before}</span>
      <mark ref={markRef} className={`rounded px-1 py-0.5 ${highlightClass}`}>
        {focus}
      </mark>
      <span>{after}</span>
    </>
  );
}

const STATUS_MARK_STYLE: Record<VerificationStatus, string> = {
  preserved: "bg-teal-100 text-teal-950 ring-1 ring-teal-400",
  missing: "bg-rose-100 text-rose-950 ring-1 ring-rose-400",
  polarity_changed: "bg-rose-200 text-rose-950 ring-1 ring-rose-500",
  certainty_changed: "bg-amber-100 text-amber-950 ring-1 ring-amber-400",
  unsupported: "bg-rose-200 text-rose-950 ring-1 ring-rose-500",
  inconclusive_human_review: "bg-amber-100 text-amber-950 ring-1 ring-amber-400",
};

export default function ComparePage() {
  const { result, hydrated } = useReportContext();
  const [selectedKind, setSelectedKind] = useState<"verified" | "unsupported">(
    "verified",
  );
  const [selectedIndex, setSelectedIndex] = useState<number>(0);

  const srcMarkRef = useRef<HTMLElement | null>(null);
  const simpMarkRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    srcMarkRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    simpMarkRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [selectedKind, selectedIndex]);

  if (!hydrated) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
        Loading side-by-side comparison...
      </div>
    );
  }

  if (!result) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-10 text-center shadow-sm">
        <Columns2 className="mx-auto h-10 w-10 text-slate-400" />
        <h1 className="mt-3 text-lg font-semibold text-slate-900">
          No Report Loaded for Comparison
        </h1>
        <p className="mx-auto mt-1 max-w-md text-sm text-slate-600">
          Process a radiology report first to inspect side-by-side source vs.
          simplified highlights linked to clinical claims.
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

  const verifiedList = result.verification.verified_claims;
  const unsupportedList = result.verification.unsupported_claims;

  const activeVerified =
    selectedKind === "verified" ? verifiedList[selectedIndex] ?? null : null;
  const activeUnsupported =
    selectedKind === "unsupported"
      ? unsupportedList[selectedIndex] ?? null
      : null;

  const srcStart = activeVerified
    ? activeVerified.source_claim.char_start
    : activeUnsupported
      ? activeUnsupported.source_char_start
      : null;
  const srcEnd = activeVerified
    ? activeVerified.source_claim.char_end
    : activeUnsupported
      ? activeUnsupported.source_char_end
      : null;

  const simpStart = activeVerified
    ? activeVerified.simplified_char_start
    : activeUnsupported
      ? activeUnsupported.simplified_claim.char_start
      : null;
  const simpEnd = activeVerified
    ? activeVerified.simplified_char_end
    : activeUnsupported
      ? activeUnsupported.simplified_claim.char_end
      : null;

  const activeStatus: VerificationStatus = activeVerified
    ? activeVerified.status
    : activeUnsupported
      ? activeUnsupported.status
      : "preserved";

  const markClass = STATUS_MARK_STYLE[activeStatus];

  return (
    <div className="space-y-5">
      <div className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h1 className="text-xl font-semibold text-slate-900">
              Original vs Simplified — Evidence-Linked Traceability
            </h1>
            <p className="mt-0.5 flex items-center gap-1.5 text-xs text-slate-600">
              <MousePointerClick className="h-3.5 w-3.5 text-teal-600" />
              <span>
                Click any clinical claim in the right panel to highlight its exact
                supporting sentence in the original and simplified reports.
              </span>
            </p>
          </div>
          <Link
            href="/results"
            className="text-xs font-semibold text-blue-700 hover:underline"
          >
            ← Back to Full Verification Summary
          </Link>
        </div>

        {(activeVerified || activeUnsupported) && (
          <div className="mt-3 rounded-md border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700">
            <div className="flex flex-wrap items-center gap-2">
              <VerificationStatusBadge status={activeStatus} />
              <span className="font-semibold text-slate-900">
                {activeVerified
                  ? activeVerified.source_claim.canonical_finding
                  : activeUnsupported?.simplified_claim.canonical_finding}
              </span>
              <span className="text-slate-600">
                —{" "}
                {activeVerified
                  ? activeVerified.explanation
                  : activeUnsupported?.explanation}
              </span>
            </div>
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Original Report Pane */}
        <div className="flex flex-col rounded-lg border border-slate-200 bg-white shadow-sm lg:col-span-4">
          <div className="border-b border-slate-200 bg-slate-50/70 px-4 py-3">
            <h2 className="text-sm font-semibold text-slate-900">
              Original Radiology Report
            </h2>
            <p className="text-[11px] text-slate-500">
              {srcStart !== null && srcEnd !== null
                ? `${
                    activeVerified?.source_claim.source_page
                      ? `Page ${activeVerified.source_claim.source_page} • `
                      : ""
                  }Highlighted characters ${srcStart}–${srcEnd}`
                : "Select a claim to highlight evidence span"}
            </p>
          </div>
          <div className="max-h-[34rem] overflow-y-auto whitespace-pre-wrap p-4 text-sm leading-relaxed text-slate-800">
            {renderHighlightedText(
              result.source_report,
              srcStart,
              srcEnd,
              "bg-blue-100 text-blue-950 ring-1 ring-blue-400",
              srcMarkRef,
            )}
          </div>
        </div>

        {/* Simplified Report Pane */}
        <div className="flex flex-col rounded-lg border border-slate-200 bg-white shadow-sm lg:col-span-4">
          <div className="border-b border-slate-200 bg-slate-50/70 px-4 py-3">
            <h2 className="text-sm font-semibold text-slate-900">
              Simplified Explanation ({result.model_mode})
            </h2>
            <p className="text-[11px] text-slate-500">
              {simpStart !== null && simpEnd !== null
                ? `Highlighted characters ${simpStart}–${simpEnd}`
                : activeStatus === "missing"
                  ? "No corresponding sentence detected in simplified output"
                  : "Select a claim to inspect alignment"}
            </p>
          </div>
          <div className="max-h-[34rem] overflow-y-auto whitespace-pre-wrap p-4 text-sm leading-relaxed text-slate-800">
            {renderHighlightedText(
              result.simplified_report,
              simpStart,
              simpEnd,
              markClass,
              simpMarkRef,
            )}
          </div>
        </div>

        {/* Clickable Claims Rail */}
        <div className="flex flex-col rounded-lg border border-slate-200 bg-white shadow-sm lg:col-span-4">
          <div className="border-b border-slate-200 bg-slate-50/70 px-4 py-3">
            <h2 className="text-sm font-semibold text-slate-900">
              Extracted Clinical Claims ({verifiedList.length}
              {unsupportedList.length > 0
                ? ` + ${unsupportedList.length} Unsupported`
                : ""}
              )
            </h2>
            <p className="text-[11px] text-slate-500">
              Click a claim below to jump to its sentence evidence
            </p>
          </div>

          <div className="max-h-[34rem] space-y-2.5 overflow-y-auto p-3">
            {verifiedList.map((item, idx) => {
              const isSelected =
                selectedKind === "verified" && selectedIndex === idx;
              return (
                <button
                  key={item.source_claim.claim_id}
                  type="button"
                  onClick={() => {
                    setSelectedKind("verified");
                    setSelectedIndex(idx);
                  }}
                  className={`w-full rounded-md border p-3 text-left transition-colors ${
                    isSelected
                      ? "border-blue-500 bg-blue-50/70 ring-1 ring-blue-300"
                      : "border-slate-200 bg-white hover:bg-slate-50"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <span className="text-xs font-semibold text-slate-900">
                      {item.source_claim.canonical_finding}
                    </span>
                    <VerificationStatusBadge status={item.status} />
                  </div>
                  <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                    <PolarityBadge polarity={item.source_claim.polarity} />
                    <CertaintyBadge certainty={item.source_claim.certainty} />
                    {item.source_claim.source_page && (
                      <span className="rounded bg-teal-50 px-1.5 py-0.5 text-[10px] font-semibold text-teal-800">
                        Page {item.source_claim.source_page}
                      </span>
                    )}
                    {item.source_claim.anatomical_location && (
                      <span className="text-[11px] text-slate-500">
                        • {item.source_claim.anatomical_location}
                      </span>
                    )}
                  </div>
                  <p className="mt-1.5 line-clamp-2 text-xs text-slate-600">
                    {item.source_claim.supporting_sentence}
                  </p>
                </button>
              );
            })}

            {unsupportedList.length > 0 && (
              <div className="border-t border-slate-200 pt-2.5">
                <div className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-rose-700">
                  Unsupported / Newly Introduced
                </div>
                <div className="space-y-2">
                  {unsupportedList.map((u, idx) => {
                    const isSelected =
                      selectedKind === "unsupported" && selectedIndex === idx;
                    return (
                      <button
                        key={`unsup-${idx}`}
                        type="button"
                        onClick={() => {
                          setSelectedKind("unsupported");
                          setSelectedIndex(idx);
                        }}
                        className={`w-full rounded-md border p-3 text-left transition-colors ${
                          isSelected
                            ? "border-rose-500 bg-rose-50 ring-1 ring-rose-300"
                            : "border-rose-200 bg-rose-50/40 hover:bg-rose-50"
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-1.5">
                          <span className="text-xs font-semibold text-slate-900">
                            {u.simplified_claim.canonical_finding}
                          </span>
                          <VerificationStatusBadge status={u.status} />
                        </div>
                        <p className="mt-1.5 line-clamp-2 text-xs text-slate-700">
                          {u.simplified_claim.supporting_sentence}
                        </p>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
