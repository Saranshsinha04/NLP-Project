"""Radiology section segmentation separating clinical report sections from PHI/footers."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.documents.schemas import PageCharRange, PageExtractionResult


_DECORATIVE_LINE_RE = re.compile(r"^[\s~_=*•·\-|]{4,}$")

_BOILERPLATE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"^\s*COMPLETING\s+YOUR\s+IMAGE\s*$", re.IGNORECASE),
    re.compile(r"WWW\.[A-Z0-9.-]+\.(?:COM|ORG|NET|EDU)", re.IGNORECASE),
    re.compile(r"\(\d{3}\)\s*\d{3}[-\s]?\d{4}.*(?:Fax|\(\d{3}\))", re.IGNORECASE),
    re.compile(r"^\s*National\s+Diagnostic\s+Imaging", re.IGNORECASE),
    re.compile(r"^\s*Page\s+\d+(?:\s+of\s+\d+)?\s*$", re.IGNORECASE),
]

_SIGNATURE_FOOTER_RE = re.compile(
    r"^\s*(?:Electronically\s+Signed\s+by|Signed\s+by|Medical\s+Director|"
    r"Date\s+Report\s+Signed|Dictated\s+by|Transcribed\s+by|[A-Z]{2,3}/[A-Z]{2,3}\b|"
    r".*\bM\.?\s*D\.?\s*$)",
    re.IGNORECASE,
)

# Clinical section headers recognized at line starts (tolerate minor OCR colon quirks)
_CLINICAL_HEADER_MAP: list[tuple[str, re.Pattern[str]]] = [
    ("examination", re.compile(r"^(?:EXAM(?:INATION)?|STUDY)\s*[:\-]\s*(.*)$", re.IGNORECASE)),
    ("clinical_history", re.compile(r"^(?:CLINICAL\s+HISTORY|HISTORY)\s*[:\-]\s*(.*)$", re.IGNORECASE)),
    ("indications", re.compile(r"^(?:INDICATIONS?|REASON\s+FOR\s+(?:EXAM|STUDY))\s*[:\-]\s*(.*)$", re.IGNORECASE)),
    ("procedure", re.compile(r"^(?:PROCEDURE|TECHNIQUE|COMPARISON)\s*[:\-]\s*(.*)$", re.IGNORECASE)),
    ("findings", re.compile(r"^(?:FINDINGS?)\s*[:\-]\s*(.*)$", re.IGNORECASE)),
    ("impression", re.compile(r"^(?:IMPRESSION|CONCLUSION|ASSESSMENT)\s*[:\-]\s*(.*)$", re.IGNORECASE)),
    ("recommendations", re.compile(r"^(?:RECOMMENDATIONS?|FOLLOW[\s-]?UP)\s*[:\-]\s*(.*)$", re.IGNORECASE)),
]

_PATIENT_FIELD_RE = re.compile(
    r"\b(NAME|PATIENT\s*(?:NUMBER|ID|#)|MRN|REF\.?\s*PHYSICIAN|REFERRING|"
    r"DATE\s+OF\s+BIRTH|DOB|STUDY\s+DATE|EXAM\s+DATE|GENDER|SEX|AGE)\s*:\s*",
    re.IGNORECASE,
)

_CANONICAL_HEADER_LABELS: dict[str, str] = {
    "examination": "EXAM",
    "clinical_history": "CLINICAL HISTORY",
    "indications": "INDICATIONS",
    "procedure": "PROCEDURE",
    "findings": "FINDINGS",
    "impression": "IMPRESSION",
    "recommendations": "RECOMMENDATIONS",
}


@dataclass
class ParsedReportStructure:
    """Structured sections plus clean clinical-only text and page offsets."""

    sections: dict[str, str]
    administrative_metadata: dict[str, str]
    clinical_text: str
    full_clean_text: str
    page_char_ranges: list[PageCharRange]


def is_boilerplate_or_decorative(line: str) -> bool:
    """Identify tilde dividers, empty decoration, and institutional footer lines."""
    stripped = line.strip()
    if not stripped:
        return False
    if _DECORATIVE_LINE_RE.match(stripped):
        return True
    return any(pat.search(stripped) for pat in _BOILERPLATE_PATTERNS)


def _fix_inline_clinical_headers(text: str) -> str:
    """Normalize inline joined headers (e.g., 'EXAM: CT ... CLINICAL HISTORY: ...') onto lines."""
    text = re.sub(
        r"(?<!\n)\s+(?=(?:CLINICAL\s+HISTORY|INDICATIONS?|PROCEDURE|TECHNIQUE|"
        r"FINDINGS|IMPRESSION|RECOMMENDATIONS?)\s*:)",
        "\n",
        text,
        flags=re.IGNORECASE,
    )
    return text


def _join_paragraph_lines(raw_lines: list[str]) -> str:
    """Join soft-wrapped lines inside one section while preserving blank-line paragraphs."""
    paragraphs: list[str] = []
    current: list[str] = []
    for ln in raw_lines:
        stripped = ln.strip()
        if not stripped:
            if current:
                paragraphs.append(" ".join(current))
                current = []
        else:
            current.append(stripped)
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs).strip()


def _parse_patient_header_line(line: str) -> dict[str, str]:
    """Extract delimited administrative header fields like STUDY DATE / GENDER without leaking."""
    found: dict[str, str] = {}
    matches = list(_PATIENT_FIELD_RE.finditer(line))
    for i, m in enumerate(matches):
        key = re.sub(r"\s+", "_", m.group(1).strip().lower().replace(".", ""))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(line)
        val = re.sub(r"\s+", " ", line[start:end]).strip()
        if val:
            found[key] = val
    return found


def parse_radiology_structure(pages: list[PageExtractionResult]) -> ParsedReportStructure:
    """Segment extracted pages into clean clinical sections vs administrative metadata."""
    sections_lines: dict[str, list[str]] = {}
    admin_meta: dict[str, str] = {}
    admin_footer_lines: list[str] = []
    unmatched_body_lines: list[str] = []
    full_lines: list[str] = []

    current_section: str | None = None
    in_signature_footer = False

    cleaned_page_clinical_chunks: list[str] = []

    for page in pages:
        raw_page_text = _fix_inline_clinical_headers(page.extracted_text or "")
        lines = raw_page_text.splitlines()
        page_clinical_lines: list[str] = []

        for raw_ln in lines:
            ln = re.sub(r"[ \t]+", " ", raw_ln).strip()
            if not ln:
                if current_section is not None:
                    sections_lines[current_section].append("")
                if page_clinical_lines and page_clinical_lines[-1] != "":
                    page_clinical_lines.append("")
                continue

            if is_boilerplate_or_decorative(ln):
                admin_footer_lines.append(ln)
                continue

            # Administrative patient demographic line detection (before FINDINGS/IMPRESSION or isolated)
            if _PATIENT_FIELD_RE.search(ln) and not any(
                pat.match(ln) for _, pat in _CLINICAL_HEADER_MAP
            ):
                parsed_fields = _parse_patient_header_line(ln)
                admin_meta.update(parsed_fields)
                full_lines.append(ln)
                continue

            # Signature block & radiologist sign-off isolation
            if in_signature_footer or _SIGNATURE_FOOTER_RE.search(ln):
                # Do not swallow an actual clinical section if it appears after a mid-doc marker
                if not any(pat.match(ln) for _, pat in _CLINICAL_HEADER_MAP):
                    in_signature_footer = True
                    admin_footer_lines.append(ln)
                    full_lines.append(ln)
                    continue
                in_signature_footer = False

            # Check clinical section header
            matched_sec: str | None = None
            remainder = ""
            for sec_key, sec_re in _CLINICAL_HEADER_MAP:
                m = sec_re.match(ln)
                if m:
                    matched_sec = sec_key
                    remainder = m.group(1).strip()
                    break

            if matched_sec is not None:
                in_signature_footer = False
                current_section = matched_sec
                sections_lines.setdefault(current_section, [])
                if remainder:
                    sections_lines[current_section].append(remainder)
                if page_clinical_lines and page_clinical_lines[-1] != "":
                    page_clinical_lines.append("")
                header_fmt = f"{_CANONICAL_HEADER_LABELS[matched_sec]}: {remainder}".strip()
                page_clinical_lines.append(header_fmt)
                full_lines.append(header_fmt)
                continue

            # Regular line content
            full_lines.append(ln)
            if current_section is not None:
                sections_lines[current_section].append(ln)
                page_clinical_lines.append(ln)
            else:
                # Ignore pre-section institutional logo subtitle above patient/exam headers
                if len(ln.split()) <= 5 and not any(
                    c in ln.lower() for c in ("sinus", "lung", "heart", "chest", "normal", "impression", "finding")
                ):
                    admin_footer_lines.append(ln)
                else:
                    unmatched_body_lines.append(ln)
                    page_clinical_lines.append(ln)

        cleaned_page_clinical_chunks.append(_join_paragraph_lines(page_clinical_lines))

    sections: dict[str, str] = {}
    ordered_keys = [
        "examination",
        "clinical_history",
        "indications",
        "procedure",
        "findings",
        "impression",
        "recommendations",
    ]
    for k in ordered_keys:
        if k in sections_lines:
            joined = _join_paragraph_lines(sections_lines[k])
            if joined:
                sections[k] = joined

    if admin_footer_lines:
        admin_meta["footer_and_signatures"] = "\n".join(admin_footer_lines)

    # Assemble canonical structured clinical text while keeping page boundary ranges intact
    page_char_ranges: list[PageCharRange] = []
    cursor = 0
    non_empty_chunks: list[str] = []
    for idx, chunk in enumerate(cleaned_page_clinical_chunks):
        page_num = pages[idx].page_number
        if chunk:
            if non_empty_chunks:
                cursor += 2  # "\n\n" separator
            start = cursor
            end = start + len(chunk)
            page_char_ranges.append(
                PageCharRange(page_number=page_num, char_start=start, char_end=end)
            )
            non_empty_chunks.append(chunk)
            cursor = end
        else:
            page_char_ranges.append(
                PageCharRange(page_number=page_num, char_start=cursor, char_end=cursor)
            )

    clinical_text = "\n\n".join(non_empty_chunks).strip()
    if not clinical_text and unmatched_body_lines:
        clinical_text = _join_paragraph_lines(unmatched_body_lines)

    full_clean_text = "\n".join(full_lines).strip() or clinical_text
    return ParsedReportStructure(
        sections=sections,
        administrative_metadata=admin_meta,
        clinical_text=clinical_text,
        full_clean_text=full_clean_text,
        page_char_ranges=page_char_ranges,
    )
