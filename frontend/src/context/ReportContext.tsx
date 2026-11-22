"use client";

import React, { createContext, useContext, useEffect, useState } from "react";
import type {
  DocumentExtractionResponse,
  ModelMode,
  SimplifyReportResponse,
  UploadReportResponse,
  VerifyReportResponse,
} from "@/types/api";

interface ReportContextValue {
  reportText: string;
  setReportText: (text: string) => void;
  modelMode: ModelMode;
  setModelMode: (mode: ModelMode) => void;
  result: SimplifyReportResponse | null;
  setResult: (res: SimplifyReportResponse | null) => void;
  uploadMeta: UploadReportResponse | null;
  setUploadMeta: (meta: UploadReportResponse | null) => void;
  extractedDoc: DocumentExtractionResponse | null;
  setExtractedDoc: (doc: DocumentExtractionResponse | null) => void;
  updateFromReverify: (verified: VerifyReportResponse) => void;
  clearWorkspace: () => void;
  hydrated: boolean;
}

const STORAGE_KEY = "claimpreserve_workspace_v1";

const ReportContext = createContext<ReportContextValue | undefined>(undefined);

export function ReportProvider({ children }: { children: React.ReactNode }) {
  const [reportText, setReportText] = useState<string>("");
  const [modelMode, setModelMode] = useState<ModelMode>("claim_guided");
  const [result, setResult] = useState<SimplifyReportResponse | null>(null);
  const [uploadMeta, setUploadMeta] = useState<UploadReportResponse | null>(
    null,
  );
  const [extractedDoc, setExtractedDoc] =
    useState<DocumentExtractionResponse | null>(null);
  const [hydrated, setHydrated] = useState<boolean>(false);

  useEffect(() => {
    try {
      const raw = window.sessionStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as {
          reportText?: string;
          modelMode?: ModelMode;
          result?: SimplifyReportResponse | null;
          uploadMeta?: UploadReportResponse | null;
          extractedDoc?: DocumentExtractionResponse | null;
        };
        if (typeof parsed.reportText === "string") setReportText(parsed.reportText);
        if (
          parsed.modelMode === "claim_guided" ||
          parsed.modelMode === "baseline" ||
          parsed.modelMode === "ablation_findings_only"
        ) {
          setModelMode(parsed.modelMode);
        }
        if (parsed.result) setResult(parsed.result);
        if (parsed.uploadMeta) setUploadMeta(parsed.uploadMeta);
        if (parsed.extractedDoc) setExtractedDoc(parsed.extractedDoc);
      }
    } catch {
      // Ignore malformed sessionStorage
    } finally {
      setHydrated(true);
    }
  }, []);

  useEffect(() => {
    if (!hydrated) return;
    try {
      window.sessionStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          reportText,
          modelMode,
          result,
          uploadMeta,
          extractedDoc,
        }),
      );
    } catch {
      // Ignore storage quota errors
    }
  }, [reportText, modelMode, result, uploadMeta, extractedDoc, hydrated]);

  const updateFromReverify = (verified: VerifyReportResponse) => {
    setReportText(verified.source_report);
    setResult((prev) => {
      if (prev) {
        return {
          ...prev,
          source_report: verified.source_report,
          simplified_report: verified.simplified_report,
          extracted_claims: verified.extracted_claims,
          verification: verified.verification,
          readability: verified.readability,
          disclaimer: verified.disclaimer,
        };
      }
      return {
        source_report: verified.source_report,
        simplified_report: verified.simplified_report,
        model_mode: modelMode,
        model_checkpoint: "custom_reverification",
        extracted_claims: verified.extracted_claims,
        verification: verified.verification,
        readability: verified.readability,
        timing: {
          extraction_ms: 0,
          generation_ms: 0,
          verification_ms: verified.verification.latency_ms,
          total_ms: verified.verification.latency_ms,
          device: "stage_c_only",
        },
        disclaimer: verified.disclaimer,
      };
    });
  };

  const clearWorkspace = () => {
    setReportText("");
    setResult(null);
    setUploadMeta(null);
    setExtractedDoc(null);
    try {
      window.sessionStorage.removeItem(STORAGE_KEY);
    } catch {
      // Ignore
    }
  };

  return (
    <ReportContext.Provider
      value={{
        reportText,
        setReportText,
        modelMode,
        setModelMode,
        result,
        setResult,
        uploadMeta,
        setUploadMeta,
        extractedDoc,
        setExtractedDoc,
        updateFromReverify,
        clearWorkspace,
        hydrated,
      }}
    >
      {children}
    </ReportContext.Provider>
  );
}

export function useReportContext(): ReportContextValue {
  const ctx = useContext(ReportContext);
  if (!ctx) {
    throw new Error("useReportContext must be used inside ReportProvider");
  }
  return ctx;
}
