"use client";

import React, { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  FileSearch,
  FileUp,
  Info,
  Loader2,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Upload,
} from "lucide-react";
import { useReportContext } from "@/context/ReportContext";
import {
  extractDocument,
  fetchSampleReports,
  getDocumentStatus,
  reprocessDocument,
  reviewDocument,
  simplifyReport,
  uploadDocument,
} from "@/lib/api";
import type {
  DocumentExtractionResponse,
  DocumentProcessingStage,
  DocumentUploadMetadata,
  ExtractionQualityLevel,
  ModelMode,
  PreprocessingProfile,
  SampleReportItem,
} from "@/types/api";

const MODEL_OPTIONS: Array<{
  mode: ModelMode;
  title: string;
  subtitle: string;
}> = [
  {
    mode: "claim_guided",
    title: "Claim-Guided FLAN-T5 (Proposed)",
    subtitle:
      "Conditions Stage B on Stage A structured claims (polarity, certainty, anatomy, severity) + runs Stage C NLI audit.",
  },
  {
    mode: "baseline",
    title: "Baseline Fine-Tuned FLAN-T5",
    subtitle:
      "Conventional end-to-end fine-tuned simplification on raw radiology text + independent Stage C audit.",
  },
  {
    mode: "ablation_findings_only",
    title: "Findings-Only Ablation FLAN-T5",
    subtitle:
      "Conditioned on canonical finding names without explicit polarity or uncertainty tags + Stage C audit.",
  },
];

const PIPELINE_STEPS = [
  "Stage A: Extracting structured clinical claims, polarity, and certainty...",
  "Stage B: Generating plain-language explanation with fine-tuned FLAN-T5...",
  "Stage C: Running independent DeBERTa-v3 NLI claim verification...",
];

const PREPROCESS_OPTIONS: Array<{ value: PreprocessingProfile; label: string }> = [
  { value: "standard", label: "Standard (300 DPI + Selective Denoise)" },
  { value: "adaptive_threshold", label: "Adaptive Binarization (Low Contrast / Photo)" },
  { value: "high_dpi_400", label: "High-Resolution 400 DPI Render" },
];

const QUALITY_STYLES: Record<
  ExtractionQualityLevel,
  { badge: string; border: string; label: string }
> = {
  high: {
    badge: "bg-teal-100 text-teal-900 border-teal-300",
    border: "border-teal-200 bg-teal-50/50",
    label: "HIGH QUALITY",
  },
  medium: {
    badge: "bg-amber-100 text-amber-900 border-amber-300",
    border: "border-amber-200 bg-amber-50/60",
    label: "MEDIUM QUALITY — REVIEW RECOMMENDED",
  },
  low: {
    badge: "bg-rose-100 text-rose-900 border-rose-300",
    border: "border-rose-300 bg-rose-50/70",
    label: "LOW QUALITY — SUMMARIZATION BLOCKED UNTIL REVIEWED",
  },
};

export default function SimplificationPage() {
  const router = useRouter();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const {
    reportText,
    setReportText,
    modelMode,
    setModelMode,
    result,
    setResult,
    setUploadMeta,
    extractedDoc,
    setExtractedDoc,
    clearWorkspace,
  } = useReportContext();

  const [samples, setSamples] = useState<SampleReportItem[]>([]);
  const [samplesError, setSamplesError] = useState<string | null>(null);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [isReprocessing, setIsReprocessing] = useState<boolean>(false);
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [activeStageIdx, setActiveStageIdx] = useState<number>(0);
  const [docMeta, setDocMeta] = useState<DocumentUploadMetadata | null>(null);
  const [ingestionStages, setIngestionStages] = useState<DocumentProcessingStage[]>([]);
  const [preprocessProfile, setPreprocessProfile] =
    useState<PreprocessingProfile>("standard");
  const [confirmLowReview, setConfirmLowReview] = useState<boolean>(false);
  const [reviewTab, setReviewTab] = useState<"sections" | "pages" | "metadata">(
    "sections",
  );
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState<boolean>(false);

  useEffect(() => {
    let mounted = true;
    fetchSampleReports()
      .then((rows) => {
        if (mounted) setSamples(rows);
      })
      .catch((err: Error) => {
        if (mounted) setSamplesError(err.message);
      });
    return () => {
      mounted = false;
      if (pollTimerRef.current !== null) {
        window.clearInterval(pollTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (!isProcessing) {
      setActiveStageIdx(0);
      return;
    }
    const timer = window.setInterval(() => {
      setActiveStageIdx((prev) => (prev < 2 ? prev + 1 : 2));
    }, 850);
    return () => window.clearInterval(timer);
  }, [isProcessing]);

  const applyCompletedExtraction = (doc: DocumentExtractionResponse) => {
    setExtractedDoc(doc);
    setIngestionStages(doc.stages);
    setReportText(doc.reviewed_text ?? doc.extracted_text);
    setConfirmLowReview(false);
    setUploadMeta({
      filename: doc.filename,
      file_type: doc.file_type === "pdf" ? "pdf" : "txt",
      size_bytes: doc.size_bytes,
      page_count: doc.total_pages,
      char_count: (doc.reviewed_text ?? doc.extracted_text).length,
      extracted_text: doc.reviewed_text ?? doc.extracted_text,
    });
  };

  const handleFileUpload = async (file: File) => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    setErrorMsg(null);
    setExtractedDoc(null);
    setResult(null);
    setConfirmLowReview(false);
    setIsUploading(true);

    try {
      const uploaded = await uploadDocument(file);
      setDocMeta(uploaded);
      setIngestionStages(uploaded.stages);

      const started = await extractDocument(uploaded.document_id, {
        preprocessingProfile: preprocessProfile,
        forceOcr: false,
        background: true,
      });

      if ("pages" in started) {
        applyCompletedExtraction(started);
        setIsUploading(false);
        return;
      }

      setIngestionStages(started.stages);
      pollTimerRef.current = window.setInterval(async () => {
        try {
          const st = await getDocumentStatus(uploaded.document_id);
          setIngestionStages(st.stages);
          if (st.extraction) {
            if (pollTimerRef.current !== null) {
              window.clearInterval(pollTimerRef.current);
              pollTimerRef.current = null;
            }
            applyCompletedExtraction(st.extraction);
            setIsUploading(false);
          } else if (st.document_status === "failed") {
            if (pollTimerRef.current !== null) {
              window.clearInterval(pollTimerRef.current);
              pollTimerRef.current = null;
            }
            setErrorMsg(st.error_detail || "Document OCR extraction failed.");
            setIsUploading(false);
          }
        } catch (pollErr) {
          if (pollTimerRef.current !== null) {
            window.clearInterval(pollTimerRef.current);
            pollTimerRef.current = null;
          }
          setErrorMsg(
            pollErr instanceof Error
              ? pollErr.message
              : "Failed while polling document status.",
          );
          setIsUploading(false);
        }
      }, 420);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Document upload failed.");
      setIsUploading(false);
    }
  };

  const handleReprocess = async () => {
    if (!extractedDoc) return;
    setErrorMsg(null);
    setIsReprocessing(true);
    try {
      const reExtracted = await reprocessDocument(
        extractedDoc.document_id,
        preprocessProfile,
        true,
      );
      applyCompletedExtraction(reExtracted);
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Failed to reprocess document.",
      );
    } finally {
      setIsReprocessing(false);
    }
  };

  const isEditedFromOcr = Boolean(
    extractedDoc &&
      reportText.trim() !==
        (extractedDoc.reviewed_text ?? extractedDoc.extracted_text).trim(),
  );

  const handleProcess = async () => {
    const trimmed = reportText.trim();
    if (trimmed.length < 5) {
      setErrorMsg(
        "Please paste a radiology report or upload a PDF, JPG/PNG image, or TXT file first.",
      );
      return;
    }

    if (
      extractedDoc &&
      extractedDoc.blocks_auto_summarization &&
      !confirmLowReview &&
      !isEditedFromOcr
    ) {
      setErrorMsg(
        "Automatic summarization is blocked for LOW extraction quality. Please correct the text above or check the manual review confirmation box before summarizing.",
      );
      return;
    }

    setErrorMsg(null);
    setIsProcessing(true);
    try {
      let activeDocId: string | undefined = extractedDoc?.document_id;
      let confirmed = confirmLowReview;
      if (extractedDoc && (isEditedFromOcr || confirmLowReview)) {
        const updatedDoc = await reviewDocument(
          extractedDoc.document_id,
          trimmed,
          true,
        );
        setExtractedDoc(updatedDoc);
        activeDocId = updatedDoc.document_id;
        confirmed = true;
      }

      const response = await simplifyReport(trimmed, modelMode, 4, {
        documentId: activeDocId,
        confirmReview: confirmed,
      });
      setResult(response);
      router.push("/results");
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "Failed to process report. Verify the FastAPI server is running.",
      );
    } finally {
      setIsProcessing(false);
    }
  };

  const wordCount = reportText.trim()
    ? reportText.trim().split(/\s+/).length
    : 0;

  const qualityStyle = extractedDoc
    ? QUALITY_STYLES[extractedDoc.overall_quality]
    : null;
  const clinicalSectionEntries = extractedDoc
    ? Object.entries(extractedDoc.sections)
    : [];
  const adminEntries = extractedDoc
    ? Object.entries(extractedDoc.administrative_metadata)
    : [];

  return (
    <div className="space-y-6">
      <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <span className="inline-flex items-center rounded-md bg-teal-50 px-2.5 py-1 text-xs font-semibold text-teal-800">
              Hybrid Document OCR + Three-Stage Explainable NLP Pipeline
            </span>
            <h1 className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">
              Radiology Report Simplification &amp; Verification
            </h1>
            <p className="mt-1 max-w-3xl text-sm text-slate-600">
              Upload a digital or scanned PDF, photographed medical report
              (JPG/PNG), or TXT document—or paste report text below. ClaimPreserve
              runs page-level native/OCR extraction with quality review, then
              extracts claims (Stage A), simplifies (Stage B), and audits with
              DeBERTa-v3 NLI (Stage C).
            </p>
          </div>
          {result && (
            <button
              type="button"
              onClick={() => router.push("/results")}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-blue-200 bg-blue-50 px-3 py-2 text-xs font-semibold text-blue-700 hover:bg-blue-100"
            >
              <span>View Latest Results</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {errorMsg && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <div>{errorMsg}</div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="space-y-5 lg:col-span-2">
          {/* Document Upload & 6-Stage Processing Panel */}
          <div className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="text-sm font-semibold text-slate-900">
                1. Upload Medical Document (PDF, JPG, PNG, TXT)
              </div>
              <div className="flex items-center gap-2 text-xs text-slate-500">
                <span>Local processing • Up to 15 MB</span>
                {(docMeta || extractedDoc || reportText) && (
                  <button
                    type="button"
                    onClick={() => {
                      clearWorkspace();
                      setDocMeta(null);
                      setIngestionStages([]);
                      setConfirmLowReview(false);
                      setErrorMsg(null);
                    }}
                    className="inline-flex items-center gap-1 font-medium text-slate-600 hover:text-slate-900"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    <span>Reset</span>
                  </button>
                )}
              </div>
            </div>

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragActive(false);
                const dropped = e.dataTransfer.files?.[0];
                if (dropped) void handleFileUpload(dropped);
              }}
              className={`flex flex-col items-center justify-between gap-3 rounded-md border border-dashed px-4 py-4 sm:flex-row ${
                dragActive
                  ? "border-teal-500 bg-teal-50/70"
                  : "border-slate-300 bg-slate-50"
              }`}
            >
              <div className="flex items-center gap-3 text-xs text-slate-600">
                <FileUp className="h-6 w-6 shrink-0 text-teal-600" />
                <div>
                  <div className="font-semibold text-slate-800">
                    Drag &amp; drop digital PDF, scanned PDF, or report photo
                  </div>
                  <div className="mt-0.5 text-slate-500">
                    Supports multi-page PDFs, mixed native+scanned pages, JPG, JPEG,
                    PNG, and TXT.
                  </div>
                  {(docMeta || extractedDoc) && (
                    <div className="mt-1.5 flex flex-wrap items-center gap-2 text-teal-800">
                      <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                      <span>
                        <strong>{extractedDoc?.filename ?? docMeta?.filename}</strong>{" "}
                        •{" "}
                        {((extractedDoc?.size_bytes ?? docMeta?.size_bytes ?? 0) / 1024).toFixed(
                          1,
                        )}{" "}
                        KB • {extractedDoc?.total_pages ?? docMeta?.total_pages}{" "}
                        page(s) • Status:{" "}
                        <span className="font-medium uppercase">
                          {extractedDoc?.document_status ?? docMeta?.document_status}
                        </span>
                      </span>
                    </div>
                  )}
                </div>
              </div>

              <div>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".pdf,.jpg,.jpeg,.png,.txt,application/pdf,image/jpeg,image/png,text/plain"
                  className="hidden"
                  onChange={(e) => {
                    const selected = e.target.files?.[0];
                    if (selected) void handleFileUpload(selected);
                    e.currentTarget.value = "";
                  }}
                />
                <button
                  type="button"
                  disabled={isUploading || isProcessing || isReprocessing}
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                >
                  {isUploading ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Upload className="h-3.5 w-3.5" />
                  )}
                  <span>{isUploading ? "Extracting..." : "Choose Document"}</span>
                </button>
              </div>
            </div>

            {/* 6-Stage Document Processing Tracker */}
            {(isUploading || ingestionStages.length > 0) && (
              <div className="mt-4 rounded-md border border-slate-200 bg-slate-50/70 p-3.5">
                <div className="mb-2 flex items-center justify-between">
                  <div className="flex items-center gap-2 text-xs font-semibold text-slate-800">
                    {isUploading ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />
                    ) : (
                      <FileSearch className="h-3.5 w-3.5 text-teal-600" />
                    )}
                    <span>Document Processing Stages (Hybrid Native + Local OCR)</span>
                  </div>
                  {extractedDoc && (
                    <span className="text-[11px] font-medium text-slate-500 tabular-nums">
                      {extractedDoc.extraction_method.toUpperCase()} •{" "}
                      {extractedDoc.ocr_engine} •{" "}
                      {extractedDoc.processing_time_ms.toFixed(0)} ms
                    </span>
                  )}
                </div>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
                  {ingestionStages.map((st) => {
                    const tone =
                      st.status === "completed"
                        ? "border-teal-200 bg-white text-slate-800"
                        : st.status === "running"
                          ? "border-blue-300 bg-blue-50 text-blue-900"
                          : st.status === "failed"
                            ? "border-rose-300 bg-rose-50 text-rose-900"
                            : "border-slate-200 bg-slate-100/60 text-slate-500";
                    return (
                      <div key={st.step} className={`rounded border px-2.5 py-2 text-xs ${tone}`}>
                        <div className="flex items-center justify-between gap-1 font-semibold">
                          <span>
                            {st.step}. {st.label}
                          </span>
                          <span className="text-[10px] uppercase">{st.status}</span>
                        </div>
                        {st.detail && (
                          <p className="mt-0.5 line-clamp-2 text-[11px] text-slate-500">
                            {st.detail}
                          </p>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* Extracted Text Review & Editable Source Box */}
          <div className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <label
                  htmlFor="report-input"
                  className="text-sm font-semibold text-slate-900"
                >
                  2. Extracted Text Review &amp; Clinical Report Input
                </label>
                {isEditedFromOcr && (
                  <span className="rounded bg-blue-100 px-2 py-0.5 text-[11px] font-semibold text-blue-800">
                    Manually Edited
                  </span>
                )}
              </div>
              <div className="flex items-center gap-3 text-xs text-slate-500 tabular-nums">
                <span>{wordCount} words</span>
                <span>{reportText.length} chars</span>
              </div>
            </div>

            {extractedDoc && qualityStyle && (
              <div className={`mb-4 rounded-md border p-3.5 ${qualityStyle.border}`}>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    {extractedDoc.overall_quality === "low" ? (
                      <ShieldAlert className="h-4 w-4 text-rose-700" />
                    ) : extractedDoc.overall_quality === "medium" ? (
                      <AlertTriangle className="h-4 w-4 text-amber-700" />
                    ) : (
                      <ShieldCheck className="h-4 w-4 text-teal-700" />
                    )}
                    <span
                      className={`rounded border px-2 py-0.5 text-[11px] font-bold ${qualityStyle.badge}`}
                    >
                      {qualityStyle.label}
                    </span>
                    {extractedDoc.quality.mean_ocr_confidence !== null && (
                      <span className="text-xs font-medium text-slate-700 tabular-nums">
                        OCR Confidence:{" "}
                        {(extractedDoc.quality.mean_ocr_confidence * 100).toFixed(1)}%
                      </span>
                    )}
                  </div>
                  <div className="text-[11px] text-slate-600">
                    Sections detected:{" "}
                    <strong>
                      {clinicalSectionEntries.length > 0
                        ? clinicalSectionEntries.map(([k]) => k).join(", ")
                        : "Unsectioned"}
                    </strong>
                  </div>
                </div>

                <p className="mt-1.5 text-xs text-slate-700">
                  {extractedDoc.quality.rationale}
                </p>

                {extractedDoc.warnings.length > 0 && (
                  <ul className="mt-2 list-disc space-y-0.5 pl-4 text-xs text-slate-700">
                    {extractedDoc.warnings.map((w) => (
                      <li key={w}>{w}</li>
                    ))}
                  </ul>
                )}

                {/* Reprocess & Inspector Tabs */}
                <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-200/80 pt-3">
                  <div className="flex items-center gap-1.5">
                    {(
                      [
                        ["sections", `Clinical Sections (${clinicalSectionEntries.length})`],
                        ["pages", `Pages & OCR (${extractedDoc.pages.length})`],
                        ["metadata", `Separated Admin/Footer (${adminEntries.length})`],
                      ] as const
                    ).map(([tabKey, tabLabel]) => (
                      <button
                        key={tabKey}
                        type="button"
                        onClick={() => setReviewTab(tabKey)}
                        className={`rounded px-2.5 py-1 text-[11px] font-medium ${
                          reviewTab === tabKey
                            ? "bg-slate-800 text-white"
                            : "bg-white text-slate-700 ring-1 ring-slate-200 hover:bg-slate-100"
                        }`}
                      >
                        {tabLabel}
                      </button>
                    ))}
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <select
                      aria-label="OCR preprocessing profile"
                      value={preprocessProfile}
                      onChange={(e) =>
                        setPreprocessProfile(e.target.value as PreprocessingProfile)
                      }
                      className="rounded border border-slate-300 bg-white px-2 py-1 text-xs text-slate-700"
                    >
                      {PREPROCESS_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      disabled={isReprocessing || isProcessing}
                      onClick={() => void handleReprocess()}
                      className="inline-flex items-center gap-1.5 rounded border border-slate-300 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                    >
                      {isReprocessing ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <RefreshCw className="h-3.5 w-3.5" />
                      )}
                      <span>Reprocess Document</span>
                    </button>
                  </div>
                </div>

                {/* Review sub-view */}
                {reviewTab === "sections" && clinicalSectionEntries.length > 0 && (
                  <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {clinicalSectionEntries.map(([secName, secBody]) => (
                      <div
                        key={secName}
                        className="rounded border border-slate-200 bg-white p-2.5 text-xs"
                      >
                        <div className="font-semibold uppercase tracking-wide text-teal-800">
                          {secName.replace("_", " ")}
                        </div>
                        <p className="mt-1 whitespace-pre-wrap text-slate-700">
                          {secBody}
                        </p>
                      </div>
                    ))}
                  </div>
                )}

                {reviewTab === "pages" && (
                  <div className="mt-3 space-y-2">
                    {extractedDoc.pages.map((pg) => (
                      <div
                        key={pg.page_number}
                        className="rounded border border-slate-200 bg-white p-2.5 text-xs"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2 font-semibold text-slate-800">
                          <span>
                            Page {pg.page_number} • {pg.method.toUpperCase()} ({pg.engine})
                          </span>
                          <span className="tabular-nums text-slate-600">
                            {pg.word_count} words • Status: {pg.status}
                            {pg.confidence !== null
                              ? ` • Conf: ${(pg.confidence * 100).toFixed(1)}%`
                              : ""}
                          </span>
                        </div>
                        <p className="mt-1 line-clamp-3 whitespace-pre-wrap text-slate-600">
                          {pg.extracted_text || "(blank / unreadable page)"}
                        </p>
                      </div>
                    ))}
                  </div>
                )}

                {reviewTab === "metadata" && (
                  <div className="mt-3 rounded border border-slate-200 bg-white p-2.5 text-xs text-slate-600">
                    {adminEntries.length === 0 ? (
                      <span>No separate administrative headers or signature footers isolated.</span>
                    ) : (
                      <div className="space-y-1">
                        {adminEntries.map(([k, v]) => (
                          <div key={k}>
                            <strong className="uppercase text-slate-700">
                              {k.replace(/_/g, " ")}:
                            </strong>{" "}
                            <span className="whitespace-pre-wrap">{v}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            <textarea
              id="report-input"
              rows={11}
              value={reportText}
              onChange={(e) => {
                setReportText(e.target.value);
              }}
              placeholder="Paste radiology FINDINGS and IMPRESSION text here, or upload a PDF/image above to review extracted text..."
              className="w-full rounded-md border border-slate-300 bg-slate-50/40 p-3.5 text-sm leading-relaxed text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-100"
            />

            {extractedDoc && extractedDoc.blocks_auto_summarization && (
              <label className="mt-3 flex items-start gap-2 rounded border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900">
                <input
                  type="checkbox"
                  checked={confirmLowReview}
                  onChange={(e) => setConfirmLowReview(e.target.checked)}
                  className="mt-0.5 h-3.5 w-3.5 accent-rose-600"
                />
                <span>
                  I have manually reviewed/corrected this LOW-quality extracted text
                  and want to proceed to summarization despite extraction warnings.
                </span>
              </label>
            )}

            {isProcessing && (
              <div className="mt-4 rounded-md border border-blue-200 bg-blue-50/70 p-4">
                <div className="flex items-center gap-2 text-sm font-semibold text-blue-900">
                  <Loader2 className="h-4 w-4 animate-spin text-blue-600" />
                  <span>Running ClaimPreserve NLP Pipeline...</span>
                </div>
                <ul className="mt-2.5 space-y-1.5 text-xs">
                  {PIPELINE_STEPS.map((label, idx) => (
                    <li
                      key={label}
                      className={`flex items-center gap-2 ${
                        idx <= activeStageIdx
                          ? "font-medium text-blue-900"
                          : "text-slate-400"
                      }`}
                    >
                      <span
                        className={`h-2 w-2 rounded-full ${
                          idx < activeStageIdx
                            ? "bg-teal-600"
                            : idx === activeStageIdx
                              ? "bg-blue-600"
                              : "bg-slate-300"
                        }`}
                      />
                      <span>{label}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4">
              <div className="flex items-center gap-1.5 text-xs text-slate-500">
                <Info className="h-3.5 w-3.5 shrink-0 text-blue-600" />
                <span>
                  OCR legibility scores do not guarantee clinical accuracy. Every
                  statement is verified by Stage C NLI.
                </span>
              </div>
              <button
                type="button"
                disabled={isProcessing || isUploading || isReprocessing}
                onClick={() => void handleProcess()}
                className="inline-flex items-center gap-2 rounded-md bg-teal-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-teal-700 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {isProcessing ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Sparkles className="h-4 w-4" />
                )}
                <span>
                  {isProcessing
                    ? "Generating Summary..."
                    : extractedDoc
                      ? "Confirm and Generate Summary"
                      : "Process Report"}
                </span>
              </button>
            </div>
          </div>
        </div>

        <div className="space-y-5">
          <div className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
            <h2 className="text-sm font-semibold text-slate-900">
              Stage B Model Configuration
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Compare local fine-tuned checkpoints trained on patient-split OpenI
              radiology data.
            </p>
            <div className="mt-3 space-y-2.5">
              {MODEL_OPTIONS.map((opt) => {
                const selected = modelMode === opt.mode;
                return (
                  <button
                    key={opt.mode}
                    type="button"
                    onClick={() => setModelMode(opt.mode)}
                    className={`w-full rounded-md border p-3 text-left transition-colors ${
                      selected
                        ? "border-blue-500 bg-blue-50/70"
                        : "border-slate-200 bg-white hover:bg-slate-50"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-slate-900">
                        {opt.title}
                      </span>
                      <span
                        className={`h-3.5 w-3.5 rounded-full border ${
                          selected
                            ? "border-4 border-blue-600 bg-white"
                            : "border-slate-300 bg-white"
                        }`}
                      />
                    </div>
                    <p className="mt-1 text-xs leading-snug text-slate-600">
                      {opt.subtitle}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
            <h2 className="text-sm font-semibold text-slate-900">
              Public OpenI Sample Reports
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Load real de-identified OpenI / IU X-Ray examples across clinical
              complexity strata.
            </p>

            {samplesError && (
              <p className="mt-3 text-xs text-rose-600">{samplesError}</p>
            )}

            <div className="mt-3 max-h-80 space-y-2 overflow-y-auto pr-1">
              {samples.map((s) => (
                <button
                  key={s.report_id}
                  type="button"
                  onClick={() => {
                    setReportText(s.source_report);
                    setUploadMeta(null);
                    setExtractedDoc(null);
                    setDocMeta(null);
                    setIngestionStages([]);
                    setConfirmLowReview(false);
                    setErrorMsg(null);
                  }}
                  className="w-full rounded-md border border-slate-200 bg-slate-50/70 p-2.5 text-left hover:border-teal-400 hover:bg-teal-50/40"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-slate-800">
                      Report #{s.report_id}
                    </span>
                    <span className="rounded bg-white px-1.5 py-0.5 text-[11px] font-medium text-slate-600 ring-1 ring-slate-200">
                      {s.stratum}
                    </span>
                  </div>
                  <p className="mt-1 line-clamp-2 text-xs text-slate-600">
                    {s.source_report}
                  </p>
                </button>
              ))}
              {samples.length === 0 && !samplesError && (
                <p className="text-xs text-slate-400">Loading OpenI samples...</p>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
