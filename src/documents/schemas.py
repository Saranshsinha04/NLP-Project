"""Pydantic v2 schemas for hybrid PDF/image extraction, quality assurance, and page traceability."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


FileKind = Literal["pdf", "jpg", "jpeg", "png", "txt"]
PageMethod = Literal["native_pymupdf", "native_pdfplumber", "ocr", "hybrid", "text", "failed", "blank"]
DocumentMethod = Literal["native", "ocr", "hybrid", "text"]
PreprocessingProfile = Literal["standard", "adaptive_threshold", "high_dpi_400"]
ExtractionQualityLevel = Literal["high", "medium", "low"]
DocumentStatus = Literal[
    "uploaded",
    "processing",
    "completed",
    "needs_review",
    "reviewed",
    "failed",
]


class DocumentProcessingStage(BaseModel):
    """Single step in the 6-stage document ingestion tracker."""

    step: int = Field(ge=1, le=6)
    key: str
    label: str
    status: Literal["pending", "running", "completed", "skipped", "failed"] = "pending"
    detail: str | None = None


class PageExtractionResult(BaseModel):
    """Page-level extraction output, engine telemetry, and quality status."""

    page_number: int = Field(ge=1)
    method: PageMethod
    engine: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence_source: str
    status: Literal["success", "warning", "blank", "failed"]
    char_count: int = Field(ge=0)
    word_count: int = Field(ge=0)
    native_char_count: int = Field(default=0, ge=0)
    image_coverage_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    image_quality: dict[str, float] | None = None
    extracted_text: str
    warnings: list[str] = Field(default_factory=list)


class PageCharRange(BaseModel):
    """Character span of each page inside the concatenated `extracted_text` string."""

    page_number: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)


class QualityAssessment(BaseModel):
    """Document-level extraction assurance report before passing text to NLP."""

    overall_quality: ExtractionQualityLevel
    mean_ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    total_chars: int = Field(ge=0)
    total_words: int = Field(ge=0)
    blank_pages: list[int] = Field(default_factory=list)
    low_confidence_pages: list[int] = Field(default_factory=list)
    detected_clinical_sections: list[str] = Field(default_factory=list)
    missing_expected_sections: list[str] = Field(default_factory=list)
    has_incomplete_sentences: bool = False
    suspected_handwriting: bool = False
    warnings: list[str] = Field(default_factory=list)
    requires_manual_review: bool
    blocks_auto_summarization: bool
    rationale: str


class DocumentUploadMetadata(BaseModel):
    """Metadata returned immediately when a document is uploaded."""

    document_id: str
    filename: str
    detected_file_type: FileKind
    mime_type: str | None = None
    size_bytes: int = Field(ge=1)
    total_pages: int = Field(ge=1)
    has_embedded_text: bool
    has_large_images: bool
    document_status: DocumentStatus = "uploaded"
    stages: list[DocumentProcessingStage] = Field(default_factory=list)


class DocumentExtractionResponse(BaseModel):
    """Complete structured document extraction, sections, quality, and review metadata."""

    document_id: str
    filename: str
    file_type: FileKind
    size_bytes: int = Field(ge=1)
    document_status: DocumentStatus
    extraction_method: DocumentMethod
    ocr_engine: str
    preprocessing_profile: PreprocessingProfile
    total_pages: int = Field(ge=1)
    overall_quality: ExtractionQualityLevel
    pages: list[PageExtractionResult]
    page_char_ranges: list[PageCharRange]
    sections: dict[str, str]
    administrative_metadata: dict[str, str] = Field(default_factory=dict)
    extracted_text: str
    clinical_text: str
    reviewed_text: str | None = None
    quality: QualityAssessment
    warnings: list[str] = Field(default_factory=list)
    requires_manual_review: bool
    blocks_auto_summarization: bool
    stages: list[DocumentProcessingStage] = Field(default_factory=list)
    processing_time_ms: float = Field(ge=0.0)
