"""Post-extraction document quality classification and summarization gating."""

from __future__ import annotations

import re

from src.documents.schemas import (
    ExtractionQualityLevel,
    PageExtractionResult,
    QualityAssessment,
)
from src.documents.section_parser import ParsedReportStructure


_GARBLED_TOKEN_RE = re.compile(r"[^\w\s.,:;/%()\-+'\"?!]")


def _has_incomplete_or_garbled_text(text: str) -> bool:
    if not text.strip():
        return True
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return True

    garbled_chars = len(_GARBLED_TOKEN_RE.findall(text))
    if garbled_chars / max(1, len(text)) > 0.08:
        return True

    # Check if the final clinical body sentence ends without terminal punctuation
    last_line = lines[-1]
    if len(last_line.split()) >= 6 and last_line[-1] not in ".!?)\"'":
        return True
    return False


def assess_extraction_quality(
    pages: list[PageExtractionResult],
    parsed: ParsedReportStructure,
) -> QualityAssessment:
    """Classify extraction as HIGH, MEDIUM, or LOW with explicit human-review flags."""
    clinical_text = parsed.clinical_text.strip()
    total_chars = len(clinical_text)
    total_words = len(re.findall(r"[A-Za-z0-9]+", clinical_text))

    ocr_confs = [
        p.confidence
        for p in pages
        if p.confidence is not None and p.method in ("ocr", "hybrid") and p.status != "blank"
    ]
    mean_conf = round(sum(ocr_confs) / len(ocr_confs), 4) if ocr_confs else None

    blank_pages = [p.page_number for p in pages if p.status == "blank" or p.char_count < 15]
    low_conf_pages = [
        p.page_number
        for p in pages
        if (p.confidence is not None and p.confidence < 0.80 and p.status != "blank")
        or p.status in ("warning", "failed")
    ]

    detected_sections = list(parsed.sections.keys())
    expected_core = [sec for sec in ("findings", "impression") if sec not in detected_sections]
    incomplete = _has_incomplete_or_garbled_text(clinical_text)

    suspected_handwriting = any(
        "handwrit" in w.lower() for p in pages for w in p.warnings
    )

    warnings: list[str] = []
    for p in pages:
        for w in p.warnings:
            msg = f"Page {p.page_number}: {w}"
            if msg not in warnings:
                warnings.append(msg)

    if blank_pages:
        warnings.append(f"Blank or unreadable text detected on page(s): {blank_pages}.")
    if incomplete and total_words > 0:
        warnings.append(
            "Extracted text may contain truncated sentences or noisy characters; please review before summarizing."
        )
    if expected_core and total_words >= 15:
        warnings.append(
            f"Standard radiology section heading(s) missing ({', '.join(expected_core)}); verify section boundaries."
        )

    # Determine LOW -> MEDIUM -> HIGH strictly (never treat OCR confidence alone as proof of accuracy)
    all_pages_blank = len(blank_pages) == len(pages)
    if (
        all_pages_blank
        or total_words < 12
        or total_chars < 60
        or (mean_conf is not None and mean_conf < 0.60)
        or (not detected_sections and total_words < 20)
    ):
        level: ExtractionQualityLevel = "low"
        blocks = True
        requires_review = True
        rationale = (
            "Extraction quality is LOW (insufficient clinical text, unreadable pages, "
            "or low OCR confidence). Automatic summarization is blocked until you review "
            "and confirm or edit the text."
        )
    elif (
        bool(blank_pages)
        or bool(low_conf_pages)
        or (mean_conf is not None and mean_conf < 0.82)
        or incomplete
        or suspected_handwriting
        or (len(expected_core) == 2 and total_words >= 15)
    ):
        level = "medium"
        blocks = False
        requires_review = True
        rationale = (
            "Extraction quality is MEDIUM (moderate OCR uncertainty, partial warnings, "
            "or missing standard section markers). Note that OCR confidence does not "
            "guarantee medical accuracy; user review is recommended."
        )
    else:
        level = "high"
        blocks = False
        requires_review = False
        rationale = (
            "Extraction quality is HIGH (clean text structure and sections recovered). "
            "OCR confidence reflects character legibility only—not clinical verification."
        )

    return QualityAssessment(
        overall_quality=level,
        mean_ocr_confidence=mean_conf,
        total_chars=total_chars,
        total_words=total_words,
        blank_pages=blank_pages,
        low_confidence_pages=low_conf_pages,
        detected_clinical_sections=detected_sections,
        missing_expected_sections=expected_core,
        has_incomplete_sentences=incomplete,
        suspected_handwriting=suspected_handwriting,
        warnings=warnings,
        requires_manual_review=requires_review,
        blocks_auto_summarization=blocks,
        rationale=rationale,
    )
