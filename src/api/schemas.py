"""Pydantic v2 request and response schemas for ClaimPreserve FastAPI endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from src.claims.schema import ClaimExtractionResult
from src.documents.schemas import (
    DocumentExtractionResponse,
    DocumentProcessingStage,
    DocumentStatus,
    DocumentUploadMetadata,
    ExtractionQualityLevel,
    PageCharRange,
    PreprocessingProfile,
)
from src.verification.schema import VerificationReport


ModelMode = Literal["claim_guided", "baseline", "ablation_findings_only"]


class SimplifyReportRequest(BaseModel):
    """Input payload for full Stage A -> Stage B -> Stage C processing."""

    report_text: str = Field(min_length=5, max_length=25_000)
    model_mode: ModelMode = "claim_guided"
    num_beams: int = Field(default=4, ge=1, le=6)
    document_id: str | None = Field(default=None, max_length=64)
    confirm_review: bool = False

    @field_validator("report_text")
    @classmethod
    def _clean_report_text(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 5:
            raise ValueError("Radiology report text must contain at least 5 non-whitespace characters.")
        return cleaned


class ReadabilityComparison(BaseModel):
    """Source vs. simplified surface readability comparison with medical caveat."""

    source_fre: float
    simplified_fre: float
    fre_gain: float
    source_avg_sentence_length: float
    simplified_avg_sentence_length: float
    limitation_note: str = (
        "Flesch Reading Ease penalizes multisyllabic anatomical terminology retained "
        "for factual accuracy and should be interpreted alongside claim coverage and contradiction checks."
    )


class PipelineTiming(BaseModel):
    """Stage-by-stage wall-clock latency breakdown in milliseconds."""

    extraction_ms: float = Field(ge=0.0)
    generation_ms: float = Field(ge=0.0)
    verification_ms: float = Field(ge=0.0)
    total_ms: float = Field(ge=0.0)
    device: str


class SimplifyReportResponse(BaseModel):
    """Structured Stage A + Stage B + Stage C output returned to the web app."""

    source_report: str
    simplified_report: str
    model_mode: ModelMode
    model_checkpoint: str
    extracted_claims: ClaimExtractionResult
    verification: VerificationReport
    readability: ReadabilityComparison
    timing: PipelineTiming
    disclaimer: str
    document_id: str | None = None
    document_pages: int | None = None
    page_char_ranges: list[PageCharRange] | None = None
    extraction_quality: ExtractionQualityLevel | None = None
    detected_domain: str | None = None
    simplification_strategy: str | None = None


class UploadReportResponse(BaseModel):
    """Extracted text and metadata from a validated PDF or TXT upload."""

    filename: str
    file_type: Literal["pdf", "txt"]
    size_bytes: int = Field(ge=1)
    page_count: int | None = None
    char_count: int = Field(ge=1)
    extracted_text: str


class VerifyReportRequest(BaseModel):
    """Input payload to verify an existing simplified report against source text."""

    source_report: str = Field(min_length=5, max_length=25_000)
    simplified_report: str = Field(min_length=2, max_length=25_000)

    @field_validator("source_report")
    @classmethod
    def _clean_source(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 5:
            raise ValueError("Source radiology report must contain at least 5 characters.")
        return cleaned

    @field_validator("simplified_report")
    @classmethod
    def _clean_simplified(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Simplified report text must contain at least 2 characters.")
        return cleaned


class VerifyReportResponse(BaseModel):
    """Evidence-linked Stage C verification outcome for standalone verification."""

    source_report: str
    simplified_report: str
    extracted_claims: ClaimExtractionResult
    verification: VerificationReport
    readability: ReadabilityComparison
    disclaimer: str


class HealthResponse(BaseModel):
    """Backend readiness, hardware availability, and loaded model inventory."""

    status: Literal["ok", "degraded"]
    device: str
    cuda_available: bool
    models_loaded: dict[str, bool]
    checkpoints_available: dict[str, bool]
    nli_model: str
    nli_loaded: bool
    research_metrics_available: bool
    disclaimer: str


class SampleReportItem(BaseModel):
    """Curated public OpenI sample report item for UI demonstration."""

    report_id: str
    patient_uid: str
    stratum: str
    source_report: str


class ErrorResponse(BaseModel):
    """Standardized API error payload."""

    error: str
    detail: str
    request_id: str | None = None


class DocumentExtractRequest(BaseModel):
    """Request hybrid native + OCR extraction for a previously uploaded document."""

    document_id: str = Field(min_length=4, max_length=64)
    preprocessing_profile: PreprocessingProfile = "standard"
    force_ocr: bool = False
    background: bool = False


class DocumentReprocessRequest(BaseModel):
    """Re-run OCR extraction with alternate preprocessing or forced OCR."""

    document_id: str = Field(min_length=4, max_length=64)
    preprocessing_profile: PreprocessingProfile = "adaptive_threshold"
    force_ocr: bool = True


class DocumentReviewRequest(BaseModel):
    """Persist user-verified/edited text prior to downstream NLP simplification."""

    document_id: str = Field(min_length=4, max_length=64)
    reviewed_text: str = Field(min_length=5, max_length=50_000)
    confirm_summary: bool = True

    @field_validator("reviewed_text")
    @classmethod
    def _clean_reviewed(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 5:
            raise ValueError("Reviewed document text must contain at least 5 non-whitespace characters.")
        return cleaned


class DocumentStatusResponse(BaseModel):
    """Current 6-stage document processing status and optional completed extraction."""

    document_id: str
    filename: str
    document_status: DocumentStatus
    total_pages: int
    stages: list[DocumentProcessingStage]
    extraction: DocumentExtractionResponse | None = None
    error_detail: str | None = None
