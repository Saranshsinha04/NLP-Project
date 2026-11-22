import type {
  DocumentExtractionResponse,
  DocumentStatusResponse,
  DocumentUploadMetadata,
  HealthResponse,
  ModelMode,
  PreprocessingProfile,
  ResearchMetricsResponse,
  SampleReportItem,
  SimplifyReportResponse,
  UploadReportResponse,
  VerifyReportResponse,
} from "@/types/api";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (body && typeof body === "object") {
      if (typeof body.detail === "string") return body.detail;
      if (typeof body.error === "string") return body.error;
    }
  } catch {
    // Fall back to status text
  }
  return `Request failed with HTTP ${res.status} (${res.statusText || "Error"})`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/api/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json() as Promise<HealthResponse>;
}

export async function fetchSampleReports(): Promise<SampleReportItem[]> {
  const res = await fetch(`${API_BASE_URL}/api/reports/samples`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json() as Promise<SampleReportItem[]>;
}

export async function uploadReportFile(
  file: File,
): Promise<UploadReportResponse> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE_URL}/api/reports/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json() as Promise<UploadReportResponse>;
}

export async function uploadDocument(
  file: File,
): Promise<DocumentUploadMetadata> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE_URL}/api/documents/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json() as Promise<DocumentUploadMetadata>;
}

export async function extractDocument(
  documentId: string,
  options?: {
    preprocessingProfile?: PreprocessingProfile;
    forceOcr?: boolean;
    background?: boolean;
  },
): Promise<DocumentExtractionResponse | DocumentStatusResponse> {
  const res = await fetch(`${API_BASE_URL}/api/documents/extract`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      document_id: documentId,
      preprocessing_profile: options?.preprocessingProfile ?? "standard",
      force_ocr: options?.forceOcr ?? false,
      background: options?.background ?? false,
    }),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json() as Promise<DocumentExtractionResponse | DocumentStatusResponse>;
}

export async function getDocumentStatus(
  documentId: string,
): Promise<DocumentStatusResponse> {
  const res = await fetch(
    `${API_BASE_URL}/api/documents/${encodeURIComponent(documentId)}/status`,
    { cache: "no-store" },
  );
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json() as Promise<DocumentStatusResponse>;
}

export async function reprocessDocument(
  documentId: string,
  preprocessingProfile: PreprocessingProfile,
  forceOcr = true,
): Promise<DocumentExtractionResponse> {
  const res = await fetch(`${API_BASE_URL}/api/documents/reprocess`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      document_id: documentId,
      preprocessing_profile: preprocessingProfile,
      force_ocr: forceOcr,
    }),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json() as Promise<DocumentExtractionResponse>;
}

export async function reviewDocument(
  documentId: string,
  reviewedText: string,
  confirmSummary = true,
): Promise<DocumentExtractionResponse> {
  const res = await fetch(`${API_BASE_URL}/api/documents/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      document_id: documentId,
      reviewed_text: reviewedText,
      confirm_summary: confirmSummary,
    }),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json() as Promise<DocumentExtractionResponse>;
}

export async function simplifyReport(
  reportText: string,
  modelMode: ModelMode,
  numBeams = 4,
  options?: { documentId?: string; confirmReview?: boolean },
): Promise<SimplifyReportResponse> {
  const res = await fetch(`${API_BASE_URL}/api/reports/simplify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      report_text: reportText,
      model_mode: modelMode,
      num_beams: numBeams,
      document_id: options?.documentId ?? null,
      confirm_review: options?.confirmReview ?? false,
    }),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json() as Promise<SimplifyReportResponse>;
}

export async function verifyReport(
  sourceReport: string,
  simplifiedReport: string,
): Promise<VerifyReportResponse> {
  const res = await fetch(`${API_BASE_URL}/api/reports/verify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      source_report: sourceReport,
      simplified_report: simplifiedReport,
    }),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json() as Promise<VerifyReportResponse>;
}

export async function fetchResearchMetrics(): Promise<ResearchMetricsResponse> {
  const res = await fetch(`${API_BASE_URL}/api/research/metrics`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json() as Promise<ResearchMetricsResponse>;
}
