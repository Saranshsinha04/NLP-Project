"""Pydantic schemas for Stage A structured clinical claim extraction."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


Polarity = Literal["positive", "negative"]
Certainty = Literal["definite", "possible", "uncertain"]


class ClinicalClaim(BaseModel):
    """Atomic clinical assertion linked to its exact supporting sentence span.

    Convention for uncertain abnormalities:
      - An explicitly ruled-out finding (e.g., "No focal consolidation.") has
        `polarity="negative"` and `certainty="definite"`.
      - A hedged or unexcluded finding (e.g., "Mild cardiomegaly cannot be
        excluded.") has `polarity="positive"` and `certainty="uncertain"`.
    """

    claim_id: str
    finding: str
    canonical_finding: str
    anatomical_location: str | None = None
    polarity: Polarity
    certainty: Certainty
    severity: str | None = None
    supporting_sentence: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    source_section: str | None = None
    source_page: int | None = Field(default=None, ge=1)


class ClaimExtractionResult(BaseModel):
    """Complete structured output from Stage A clinical claim extraction."""

    source_text: str
    claims: list[ClinicalClaim]
    sentence_count: int
    extractor_version: str = "claim_extractor_v1"
