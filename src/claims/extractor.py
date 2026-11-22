"""Stage A: Deterministic structured clinical claim extractor for radiology text."""

from __future__ import annotations

import re
from typing import Literal

from src.claims.ontology import (
    ANATOMICAL_LOCATION_PATTERNS,
    FINDING_ONTOLOGY,
    NEGATION_PATTERNS,
    NORMAL_STATE_KEYS,
    POSSIBLE_PATTERNS,
    SEVERITY_PATTERNS,
    UNCERTAIN_PATTERNS,
)
from src.claims.schema import Certainty, ClaimExtractionResult, ClinicalClaim, Polarity


_SECTION_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(EXAM|EXAMINATION|INDICATIONS?|COMPARISON|TECHNIQUE|PROCEDURE|HISTORY|CLINICAL HISTORY|"
    r"FINDINGS?|IMPRESSION|RECOMMENDATIONS?)\s*:\s*",
    re.IGNORECASE,
)

_NON_FINDING_SECTIONS = {
    "EXAM",
    "EXAMINATION",
    "INDICATION",
    "INDICATIONS",
    "COMPARISON",
    "TECHNIQUE",
    "PROCEDURE",
    "HISTORY",
    "CLINICAL HISTORY",
}

_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:;|\b(?:however|but|although|though|while|yet|whereas)\b)\s*"
    r"|\s+(?=(?:without|with\s+no|negative\s+for)\b)",
    re.IGNORECASE,
)

_COMPOUND_POSITIVE_BREAK_RE = re.compile(
    r",\s*(?=(?:and\s+)?(?:there\s+(?:is|are)|with\s+|showing\s+|"
    r"no|not|without|negative|otherwise|differential|which\s+may|"
    r"possibly|possible|probably|questionable)\b)",
    re.IGNORECASE,
)

_COMPILED_FINDINGS: list[tuple[str, str, re.Pattern[str]]] = []
for _key, (_label, _patterns) in FINDING_ONTOLOGY.items():
    for _pat in _patterns:
        _COMPILED_FINDINGS.append(
            (_key, _label, re.compile(r"\b" + _pat + r"\b", re.IGNORECASE))
        )
# Longest regex string first to prefer specific multi-word concepts over substrings
_COMPILED_FINDINGS.sort(key=lambda item: len(item[2].pattern), reverse=True)


def _split_sections_with_offsets(text: str) -> list[tuple[str | None, int, int]]:
    """Segment report text into (section_name, start_idx, end_idx) spans."""
    matches = list(_SECTION_HEADER_RE.finditer(text))
    if not matches:
        return [(None, 0, len(text))]

    spans: list[tuple[str | None, int, int]] = []
    if matches[0].start() > 0:
        spans.append((None, 0, matches[0].start()))

    for idx, match in enumerate(matches):
        sec_name = match.group(1).upper()
        content_start = match.end()
        content_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        spans.append((sec_name, content_start, content_end))
    return spans


def _split_sentences_with_offsets(
    text: str, region_start: int, region_end: int
) -> list[tuple[str, int, int]]:
    """Split a report region into sentences while keeping exact character spans."""
    region = text[region_start:region_end]
    if not region.strip():
        return []

    sentences: list[tuple[str, int, int]] = []
    # Split on sentence-ending punctuation followed by whitespace or end of string
    cursor = 0
    for match in re.finditer(r"(?<=[.!?])(?:\s+|$)", region):
        end_pos = match.start()
        raw_seg = region[cursor:end_pos]
        if raw_seg.strip():
            leading_ws = len(raw_seg) - len(raw_seg.lstrip())
            trailing_ws = len(raw_seg) - len(raw_seg.rstrip())
            abs_start = region_start + cursor + leading_ws
            abs_end = region_start + end_pos - trailing_ws
            sentences.append((text[abs_start:abs_end], abs_start, abs_end))
        cursor = match.end()

    if cursor < len(region):
        tail = region[cursor:]
        if tail.strip():
            leading_ws = len(tail) - len(tail.lstrip())
            trailing_ws = len(tail) - len(tail.rstrip())
            abs_start = region_start + cursor + leading_ws
            abs_end = region_start + len(region) - trailing_ws
            sentences.append((text[abs_start:abs_end], abs_start, abs_end))

    return sentences


def _split_clauses(sentence: str) -> list[str]:
    """Split sentence into assertion-homogeneous clauses."""
    primary_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    clauses: list[str] = []
    for clause in primary_clauses:
        sub = [s.strip() for s in _COMPOUND_POSITIVE_BREAK_RE.split(clause) if s.strip()]
        clauses.extend(sub)
    return clauses


def _detect_certainty_and_polarity(
    clause: str, canonical_key: str
) -> tuple[Polarity, Certainty]:
    """Determine polarity and certainty for a finding inside an isolated clause."""
    # Check pseudo-negation uncertainty cues FIRST ("cannot be excluded", etc.)
    is_uncertain = any(pat.search(clause) for pat in UNCERTAIN_PATTERNS)
    is_possible = any(pat.search(clause) for pat in POSSIBLE_PATTERNS)

    # Mask pseudo-negation phrases before checking negation triggers
    masked_clause = clause
    for pat in UNCERTAIN_PATTERNS:
        masked_clause = pat.sub(" ", masked_clause)

    has_negation = any(pat.search(masked_clause) for pat in NEGATION_PATTERNS)

    if canonical_key in NORMAL_STATE_KEYS:
        # Normal states ("lungs are clear") are positive unless explicitly negated
        if re.search(r"\b(?:not|no\s+longer|not\s+clear|abnormal)\b", masked_clause, re.IGNORECASE):
            polarity: Polarity = "negative"
        else:
            polarity = "positive"
    elif canonical_key == "no_interval_change":
        polarity = "negative"
    elif is_uncertain:
        # Per clinical schema: "Mild cardiomegaly cannot be excluded" -> positive + uncertain
        polarity = "positive"
    elif has_negation:
        polarity = "negative"
    else:
        polarity = "positive"

    if is_uncertain:
        certainty: Certainty = "uncertain"
    elif is_possible:
        certainty = "possible"
    else:
        certainty = "definite"

    return polarity, certainty


def _extract_anatomical_location(clause: str) -> str | None:
    for label, pattern in ANATOMICAL_LOCATION_PATTERNS:
        if pattern.search(clause):
            return label
    return None


def _extract_severity(clause: str) -> str | None:
    for label, pattern in SEVERITY_PATTERNS:
        if pattern.search(clause):
            return label
    return None


_MODIFIER_BOUNDARY_RE = re.compile(
    r",|\b(?:with|without|superimposed\s+on|and|or)\b",
    re.IGNORECASE,
)


def _local_modifier_segment(clause: str, start_pos: int, end_pos: int) -> str:
    """Return the local modifier phrase containing [start_pos, end_pos]."""
    seg_start = 0
    seg_end = len(clause)
    for match in _MODIFIER_BOUNDARY_RE.finditer(clause):
        if match.end() <= start_pos:
            seg_start = match.end()
        elif match.start() >= end_pos:
            seg_end = match.start()
            break
    return clause[seg_start:seg_end].strip()


def _overlaps(span: tuple[int, int], occupied: list[tuple[int, int]]) -> bool:
    s, e = span
    return any(not (e <= os_ or s >= oe) for os_, oe in occupied)


def extract_claims(source_text: str) -> ClaimExtractionResult:
    """Extract structured clinical claims from a radiology or simplified report."""
    if not source_text or not source_text.strip():
        return ClaimExtractionResult(source_text=source_text or "", claims=[], sentence_count=0)

    section_spans = _split_sections_with_offsets(source_text)
    all_claims: list[ClinicalClaim] = []
    seen_signatures: set[tuple[str, str | None, Polarity, Certainty, str | None]] = set()
    total_sentences = 0

    for sec_name, sec_start, sec_end in section_spans:
        if sec_name in _NON_FINDING_SECTIONS:
            continue

        sentences = _split_sentences_with_offsets(source_text, sec_start, sec_end)
        total_sentences += len(sentences)

        for sent_text, char_start, char_end in sentences:
            clauses = _split_clauses(sent_text)
            for clause in clauses:
                occupied_spans: list[tuple[int, int]] = []
                matched_in_clause: list[tuple[int, int, str, str, str]] = []

                for canonical_key, canonical_label, pattern in _COMPILED_FINDINGS:
                    for match in pattern.finditer(clause):
                        span = (match.start(), match.end())
                        if _overlaps(span, occupied_spans):
                            continue
                        occupied_spans.append(span)
                        matched_in_clause.append(
                            (match.start(), match.end(), canonical_key, canonical_label, match.group(0))
                        )

                matched_in_clause.sort(key=lambda item: item[0])

                for m_start, m_end, canonical_key, canonical_label, surface_text in matched_in_clause:
                    polarity, certainty = _detect_certainty_and_polarity(
                        clause, canonical_key
                    )
                    local_seg = _local_modifier_segment(clause, m_start, m_end)
                    location = _extract_anatomical_location(local_seg)
                    severity = _extract_severity(local_seg)

                    if (
                        canonical_key in ("cardiomegaly", "pericardial_effusion")
                        and location == "lungs"
                    ) or (
                        canonical_key in ("emphysema_copd", "low_lung_volumes")
                        and location == "diaphragm"
                    ):
                        location = None

                    # Clean redundant severity if already captured inside finding concept
                    if canonical_key.startswith("acute_") and severity == "acute":
                        severity = None

                    sig = (canonical_key, location, polarity, certainty, severity)
                    if sig in seen_signatures:
                        continue
                    seen_signatures.add(sig)

                    claim_idx = len(all_claims) + 1
                    all_claims.append(
                        ClinicalClaim(
                            claim_id=f"claim_{claim_idx:03d}",
                            finding=surface_text.strip(),
                            canonical_finding=canonical_label,
                            anatomical_location=location,
                            polarity=polarity,
                            certainty=certainty,
                            severity=severity,
                            supporting_sentence=sent_text,
                            char_start=char_start,
                            char_end=char_end,
                            source_section=sec_name,
                        )
                    )

    return ClaimExtractionResult(
        source_text=source_text,
        claims=all_claims,
        sentence_count=total_sentences,
    )


def format_claims_for_prompt(
    claims: list[ClinicalClaim],
    mode: Literal["full", "findings_only"] = "full",
) -> str:
    """Format extracted claims as compact structured conditioning text for Stage B."""
    if not claims:
        return "- No discrete clinical findings extracted; summarize faithfully from report text."

    lines: list[str] = []
    for c in claims:
        if mode == "findings_only":
            loc_part = f" (loc: {c.anatomical_location})" if c.anatomical_location else ""
            lines.append(f"- {c.canonical_finding}{loc_part}")
        else:
            attrs = [f"polarity: {c.polarity}", f"certainty: {c.certainty}"]
            if c.anatomical_location:
                attrs.append(f"loc: {c.anatomical_location}")
            if c.severity:
                attrs.append(f"sev: {c.severity}")
            lines.append(f"- {c.canonical_finding} [{', '.join(attrs)}]")
    return "\n".join(lines)
