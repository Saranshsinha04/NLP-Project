"""Pydantic schemas for Stage C independent clinical claim verification."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.claims.schema import ClinicalClaim


VerificationStatus = Literal[
    "preserved",
    "missing",
    "polarity_changed",
    "certainty_changed",
    "unsupported",
    "inconclusive_human_review",
]

DEFAULT_VERIFICATION_DISCLAIMER = (
    "Automated verification compares extracted clinical claims and NLI consistency "
    "against the source radiology report. It is an experimental research aid—NOT "
    "a medical diagnosis or guarantee of clinical accuracy. Flagged or inconclusive "
    "statements must be reviewed by a qualified clinician."
)


class NLIScores(BaseModel):
    """Softmax probability triple from an independent NLI cross-encoder."""

    entailment: float = Field(ge=0.0, le=1.0)
    neutral: float = Field(ge=0.0, le=1.0)
    contradiction: float = Field(ge=0.0, le=1.0)


class VerifiedClaimItem(BaseModel):
    """Verification outcome for one clinical claim extracted from the source report."""

    source_claim: ClinicalClaim
    status: VerificationStatus
    matched_simplified_claim: ClinicalClaim | None = None
    matched_simplified_sentence: str | None = None
    simplified_char_start: int | None = None
    simplified_char_end: int | None = None
    nli_scores: NLIScores | None = None
    surface_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    explanation: str
    flagged_for_human_review: bool


class UnsupportedClaimItem(BaseModel):
    """Claim found in simplified output that lacks clear support in the source report."""

    simplified_claim: ClinicalClaim
    status: Literal["unsupported", "inconclusive_human_review"]
    best_source_sentence: str | None = None
    source_char_start: int | None = None
    source_char_end: int | None = None
    nli_scores: NLIScores | None = None
    explanation: str
    flagged_for_human_review: bool


class VerificationSummaryMetrics(BaseModel):
    """Aggregate report-level preservation, reliability, and abstention metrics."""

    total_source_claims: int
    preserved_count: int
    missing_count: int
    polarity_changed_count: int
    certainty_changed_count: int
    inconclusive_count: int
    unsupported_count: int
    claim_coverage: float = Field(ge=0.0, le=1.0)
    omission_rate: float = Field(ge=0.0, le=1.0)
    polarity_preservation_rate: float = Field(ge=0.0, le=1.0)
    uncertainty_preservation_rate: float = Field(ge=0.0, le=1.0)
    contradiction_rate: float = Field(ge=0.0, le=1.0)
    unsupported_claim_rate: float = Field(ge=0.0, le=1.0)
    human_review_flag_rate: float = Field(ge=0.0, le=1.0)


class VerificationReport(BaseModel):
    """Complete evidence-linked Stage C verification report."""

    source_text: str
    simplified_text: str
    verified_claims: list[VerifiedClaimItem]
    unsupported_claims: list[UnsupportedClaimItem]
    summary: VerificationSummaryMetrics
    needs_human_review: bool
    review_reasons: list[str]
    verifier_model: str
    latency_ms: float = Field(ge=0.0)
    disclaimer: str = DEFAULT_VERIFICATION_DISCLAIMER
