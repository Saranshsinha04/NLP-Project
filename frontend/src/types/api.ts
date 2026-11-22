export type Polarity = "positive" | "negative";
export type Certainty = "definite" | "possible" | "uncertain";
export type VerificationStatus =
  | "preserved"
  | "missing"
  | "polarity_changed"
  | "certainty_changed"
  | "unsupported"
  | "inconclusive_human_review";

export type ModelMode = "claim_guided" | "baseline" | "ablation_findings_only";

export interface ClinicalClaim {
  claim_id: string;
  finding: string;
  canonical_finding: string;
  anatomical_location: string | null;
  polarity: Polarity;
  certainty: Certainty;
  severity: string | null;
  supporting_sentence: string;
  char_start: number;
  char_end: number;
  source_section: string | null;
  source_page?: number | null;
}

export type FileKind = "pdf" | "jpg" | "jpeg" | "png" | "txt";
export type PageMethod =
  | "native_pymupdf"
  | "native_pdfplumber"
  | "ocr"
  | "hybrid"
  | "text"
  | "failed"
  | "blank";
export type DocumentMethod = "native" | "ocr" | "hybrid" | "text";
export type PreprocessingProfile =
  | "standard"
  | "adaptive_threshold"
  | "high_dpi_400";
export type ExtractionQualityLevel = "high" | "medium" | "low";
export type DocumentStatus =
  | "uploaded"
  | "processing"
  | "completed"
  | "needs_review"
  | "reviewed"
  | "failed";

export interface DocumentProcessingStage {
  step: number;
  key: string;
  label: string;
  status: "pending" | "running" | "completed" | "skipped" | "failed";
  detail: string | null;
}

export interface PageExtractionResult {
  page_number: number;
  method: PageMethod;
  engine: string;
  confidence: number | null;
  confidence_source: string;
  status: "success" | "warning" | "blank" | "failed";
  char_count: number;
  word_count: number;
  native_char_count: number;
  image_coverage_ratio: number;
  image_quality: Record<string, number> | null;
  extracted_text: string;
  warnings: string[];
}

export interface PageCharRange {
  page_number: number;
  char_start: number;
  char_end: number;
}

export interface QualityAssessment {
  overall_quality: ExtractionQualityLevel;
  mean_ocr_confidence: number | null;
  total_chars: number;
  total_words: number;
  blank_pages: number[];
  low_confidence_pages: number[];
  detected_clinical_sections: string[];
  missing_expected_sections: string[];
  has_incomplete_sentences: boolean;
  suspected_handwriting: boolean;
  warnings: string[];
  requires_manual_review: boolean;
  blocks_auto_summarization: boolean;
  rationale: string;
}

export interface DocumentUploadMetadata {
  document_id: string;
  filename: string;
  detected_file_type: FileKind;
  mime_type: string | null;
  size_bytes: number;
  total_pages: number;
  has_embedded_text: boolean;
  has_large_images: boolean;
  document_status: DocumentStatus;
  stages: DocumentProcessingStage[];
}

export interface DocumentExtractionResponse {
  document_id: string;
  filename: string;
  file_type: FileKind;
  size_bytes: number;
  document_status: DocumentStatus;
  extraction_method: DocumentMethod;
  ocr_engine: string;
  preprocessing_profile: PreprocessingProfile;
  total_pages: number;
  overall_quality: ExtractionQualityLevel;
  pages: PageExtractionResult[];
  page_char_ranges: PageCharRange[];
  sections: Record<string, string>;
  administrative_metadata: Record<string, string>;
  extracted_text: string;
  clinical_text: string;
  reviewed_text: string | null;
  quality: QualityAssessment;
  warnings: string[];
  requires_manual_review: boolean;
  blocks_auto_summarization: boolean;
  stages: DocumentProcessingStage[];
  processing_time_ms: number;
}

export interface DocumentStatusResponse {
  document_id: string;
  filename: string;
  document_status: DocumentStatus;
  total_pages: number;
  stages: DocumentProcessingStage[];
  extraction: DocumentExtractionResponse | null;
  error_detail: string | null;
}

export interface ClaimExtractionResult {
  source_text: string;
  claims: ClinicalClaim[];
  sentence_count: number;
  extractor_version: string;
}

export interface NLIScores {
  entailment: number;
  neutral: number;
  contradiction: number;
}

export interface VerifiedClaimItem {
  source_claim: ClinicalClaim;
  status: VerificationStatus;
  matched_simplified_claim: ClinicalClaim | null;
  matched_simplified_sentence: string | null;
  simplified_char_start: number | null;
  simplified_char_end: number | null;
  nli_scores: NLIScores | null;
  surface_similarity: number;
  explanation: string;
  flagged_for_human_review: boolean;
}

export interface UnsupportedClaimItem {
  simplified_claim: ClinicalClaim;
  status: "unsupported" | "inconclusive_human_review";
  best_source_sentence: string | null;
  source_char_start: number | null;
  source_char_end: number | null;
  nli_scores: NLIScores | null;
  explanation: string;
  flagged_for_human_review: boolean;
}

export interface VerificationSummaryMetrics {
  total_source_claims: number;
  preserved_count: number;
  missing_count: number;
  polarity_changed_count: number;
  certainty_changed_count: number;
  inconclusive_count: number;
  unsupported_count: number;
  claim_coverage: number;
  omission_rate: number;
  polarity_preservation_rate: number;
  uncertainty_preservation_rate: number;
  contradiction_rate: number;
  unsupported_claim_rate: number;
  human_review_flag_rate: number;
}

export interface VerificationReport {
  source_text: string;
  simplified_text: string;
  verified_claims: VerifiedClaimItem[];
  unsupported_claims: UnsupportedClaimItem[];
  summary: VerificationSummaryMetrics;
  needs_human_review: boolean;
  review_reasons: string[];
  verifier_model: string;
  latency_ms: number;
  disclaimer: string;
}

export interface ReadabilityComparison {
  source_fre: number;
  simplified_fre: number;
  fre_gain: number;
  source_avg_sentence_length: number;
  simplified_avg_sentence_length: number;
  limitation_note: string;
}

export interface PipelineTiming {
  extraction_ms: number;
  generation_ms: number;
  verification_ms: number;
  total_ms: number;
  device: string;
}

export interface SimplifyReportResponse {
  source_report: string;
  simplified_report: string;
  model_mode: ModelMode;
  model_checkpoint: string;
  extracted_claims: ClaimExtractionResult;
  verification: VerificationReport;
  readability: ReadabilityComparison;
  timing: PipelineTiming;
  disclaimer: string;
  document_id?: string | null;
  document_pages?: number | null;
  page_char_ranges?: PageCharRange[] | null;
  extraction_quality?: ExtractionQualityLevel | null;
  detected_domain?: string | null;
  simplification_strategy?: string | null;
}

export interface VerifyReportResponse {
  source_report: string;
  simplified_report: string;
  extracted_claims: ClaimExtractionResult;
  verification: VerificationReport;
  readability: ReadabilityComparison;
  disclaimer: string;
}

export interface UploadReportResponse {
  filename: string;
  file_type: "pdf" | "txt";
  size_bytes: number;
  page_count: number | null;
  char_count: number;
  extracted_text: string;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  device: string;
  cuda_available: boolean;
  models_loaded: Record<string, boolean>;
  checkpoints_available: Record<string, boolean>;
  nli_model: string;
  nli_loaded: boolean;
  research_metrics_available: boolean;
  disclaimer: string;
}

export interface SampleReportItem {
  report_id: string;
  patient_uid: string;
  stratum: string;
  source_report: string;
}

export interface SplitMetricsBlock {
  num_examples: number;
  text_quality: {
    rouge1: number;
    rouge2: number;
    rougeL: number;
    bertscore_f1: number;
    bertscore_model: string;
  };
  clinical_preservation: {
    radgraph_schema_f1_vs_source: number;
    radgraph_schema_precision_vs_source: number;
    radgraph_schema_recall_vs_source: number;
    radgraph_schema_f1_vs_ref: number;
    f1_radgraph_upstream: number | null;
    f1_radgraph_upstream_available: boolean;
    f1_radgraph_upstream_error: string | null;
    claim_coverage: number;
    strict_preserved_rate: number;
    polarity_preservation_rate: number;
    uncertainty_preservation_matched: number;
    uncertainty_preservation_overall: number;
  };
  reliability: {
    total_source_claims: number;
    total_generated_claims: number;
    preserved_count: number;
    missing_count: number;
    polarity_changed_count: number;
    certainty_changed_count: number;
    inconclusive_count: number;
    unsupported_count: number;
    omission_rate: number;
    contradiction_rate: number;
    certainty_shift_rate: number;
    unsupported_claim_rate: number;
    human_review_report_flag_rate: number;
    flagged_reports_count: number;
    reports_with_detected_errors_count: number;
    reports_with_detected_errors_rate: number;
    reports_inconclusive_only_count: number;
    reports_inconclusive_only_rate: number;
    cleanly_verified_reports_count: number;
    cleanly_verified_reports_rate: number;
  };
  readability: {
    avg_fre_source: number;
    avg_fre_output: number;
    avg_fre_gain: number;
    avg_sent_len_source: number;
    avg_sent_len_output: number;
  };
  efficiency: {
    gen_mean_latency_ms: number;
    gen_median_latency_ms: number;
    stage_c_verify_mean_latency_ms: number;
    total_pipeline_mean_latency_ms: number;
  };
}

export interface StressTestMethodMetrics {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
  accuracy: number;
  specificity_on_faithful: number;
}

export interface StressTestConditionMetrics {
  count: number;
  expected_unsafe: boolean;
  stage_c_flag_rate: number;
  sim_060_flag_rate: number;
  sim_025_flag_rate: number;
  mean_surface_similarity: number;
  exact_polarity_status_rate?: number;
  exact_certainty_status_rate?: number;
  exact_missing_or_inconclusive_rate?: number;
  exact_unsupported_status_rate?: number;
}

export interface ErrorAnalysisExample {
  category: string;
  model: string;
  report_id: string;
  eval_stratum: string | null;
  source_report: string;
  reference_text: string;
  predicted_text: string;
  needs_human_review: boolean;
  review_reasons: string[];
  verified_claims: VerifiedClaimItem[];
  unsupported_claims: UnsupportedClaimItem[];
}

export interface ResearchMetricsResponse {
  verifier_model: string;
  radgraph_upstream_available: boolean;
  radgraph_upstream_error: string | null;
  stage_c_stress_test_summary: {
    total_cases: number;
    overall_stage_c: StressTestMethodMetrics;
    overall_similarity_lt_060: StressTestMethodMetrics;
    overall_similarity_lt_025: StressTestMethodMetrics;
    per_condition: Record<string, StressTestConditionMetrics>;
  } | null;
  results: Record<
    string,
    {
      test: SplitMetricsBlock;
      researcher_audited_50: SplitMetricsBlock;
    }
  >;
  error_analysis_examples: ErrorAnalysisExample[];
  dataset_statistics: {
    seed: number;
    parse_stats: Record<string, number>;
    deduplication_stats: Record<string, number>;
    clustering_stats: Record<string, number>;
    leakage_verification: {
      leakage_free: boolean;
      counts: Record<string, number>;
      overlaps: Record<string, number>;
    };
    splits: Record<string, Record<string, number>>;
  } | null;
  stage_a_claim_stats: Record<string, Record<string, unknown>> | null;
  training_runs: Array<{
    model: string;
    mode: string;
    base_model_name: string;
    trainable_params: number;
    epochs: number;
    max_source_len: number;
    train_runtime_seconds: number;
    final_train_loss: number;
    best_metric_eval_loss: number;
    device: string;
  }>;
  disclaimer: string;
}
