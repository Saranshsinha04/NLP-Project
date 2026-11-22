"""Non-circular weak-supervision plain-language generator and readability helpers.

IMPORTANT: This module operates strictly on raw radiology sentences and the
UMLS/RadLex-grounded lexicon (`src.data.radiology_lexicon`). It MUST NOT import
or call `src.claims` so Stage B training targets remain independent of Stage A
structured claim templates.
"""

from __future__ import annotations

import re
from typing import Any

from src.data.radiology_lexicon import RADIOLOGY_PLAIN_PHRASES


_SORTED_LEXICON: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\b" + re.escape(src) + r"\b", re.IGNORECASE),
        tgt,
    )
    for src, tgt in sorted(
        RADIOLOGY_PLAIN_PHRASES.items(), key=lambda kv: len(kv[0]), reverse=True
    )
]

_NEGATION_CUE_RE = re.compile(
    r"\b(?:no|not|without|absent|free of|negative for|ruled out|clear of)\b",
    re.IGNORECASE,
)

_UNCERTAINTY_CUE_RE = re.compile(
    r"\b(?:cannot be excluded|cannot exclude|cannot be ruled out|possible|possibly|"
    r"may represent|could represent|may be|might be|probable|probably|likely|"
    r"suspicious for|suggestive of|questionable|equivocal|indeterminate|borderline)\b",
    re.IGNORECASE,
)


def split_sentences_simple(text: str) -> list[str]:
    """Split clinical prose into clean standalone sentences."""
    if not text:
        return []
    cleaned = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", cleaned)
    return [p.strip() for p in parts if p.strip()]


def _count_syllables(word: str) -> int:
    word_clean = re.sub(r"[^a-z]", "", word.lower())
    if not word_clean:
        return 0
    if len(word_clean) <= 3:
        return 1
    word_clean = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", word_clean)
    word_clean = re.sub(r"^y", "", word_clean)
    vowels = re.findall(r"[aeiouy]{1,2}", word_clean)
    return max(1, len(vowels))


def compute_flesch_reading_ease(text: str) -> float:
    """Deterministic pure-Python Flesch Reading Ease computation."""
    sentences = split_sentences_simple(text)
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
    if not words:
        return 0.0
    num_sentences = max(1, len(sentences))
    num_words = len(words)
    num_syllables = sum(_count_syllables(w) for w in words)
    score = (
        206.835
        - 1.015 * (num_words / num_sentences)
        - 84.6 * (num_syllables / num_words)
    )
    return round(score, 2)


def compute_avg_sentence_length(text: str) -> float:
    """Compute average words per sentence."""
    sentences = split_sentences_simple(text)
    words = re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", text)
    if not words:
        return 0.0
    return round(len(words) / max(1, len(sentences)), 2)


def _replace_lexicon_terms(sentence: str) -> str:
    """Apply longest-match-first phrase substitution with placeholder protection."""
    placeholders: dict[str, str] = {}
    working = sentence
    for idx, (pattern, replacement) in enumerate(_SORTED_LEXICON):
        if pattern.search(working):
            token = f"__LEX_{idx}__"
            placeholders[token] = replacement
            working = pattern.sub(token, working)
    for token, replacement in placeholders.items():
        working = working.replace(token, replacement)
    return working


def _polish_plain_sentence(sentence: str) -> str:
    """Improve readability and plain-English syntax while keeping clinical truth."""
    text = sentence.strip()
    if not text:
        return ""

    # Strip redundant numbering like "1. " or "2) "
    text = re.sub(r"^\d+[\.\)]\s*", "", text)

    # Preserve uncertainty phrases in clearer lay phrasing before lexicon swap
    text = re.sub(r"\bcannot be excluded\b", "cannot be ruled out", text, flags=re.IGNORECASE)
    text = re.sub(r"\bcannot exclude\b", "cannot rule out", text, flags=re.IGNORECASE)
    text = re.sub(r"\bmay represent\b", "may be", text, flags=re.IGNORECASE)
    text = re.sub(r"\bcould represent\b", "could be", text, flags=re.IGNORECASE)
    text = re.sub(r"\bsuggestive of\b", "which may point to", text, flags=re.IGNORECASE)
    text = re.sub(r"\bsuspicious for\b", "concerning for", text, flags=re.IGNORECASE)
    text = re.sub(r"\bconsistent with\b", "matching", text, flags=re.IGNORECASE)
    text = re.sub(r"\bcompatible with\b", "matching", text, flags=re.IGNORECASE)

    # Apply RadLex/UMLS plain-language substitutions
    text = _replace_lexicon_terms(text)

    # Expand telegraphic radiology sentence starts into plain English
    if re.match(r"^no\s+", text, flags=re.IGNORECASE):
        text = "There is " + text[0].lower() + text[1:]
    elif re.match(r"^there is no\b", text, flags=re.IGNORECASE):
        pass
    elif re.match(
        r"^(?:mild|moderate|severe|small|large|minimal|trace|subtle|chronic|acute)\b",
        text,
        flags=re.IGNORECASE,
    ) and not re.search(r"\b(?:is|are|was|were|seen|noted|present|remains|cannot|may|could)\b", text, flags=re.IGNORECASE):
        text = "There is " + text[0].lower() + text[1:]

    # Smooth redundant phrasing created by substitution
    text = re.sub(r"\b(?:the\s+)+the\b", "the", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:at\s+the\s+){2,}", "at the ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:a\s+)+a\b", "a", text, flags=re.IGNORECASE)
    text = re.sub(r"\bThere is\s+there is\b", "There is", text, flags=re.IGNORECASE)
    text = re.sub(r"\bThere is\s+no\s+no\b", "There is no", text, flags=re.IGNORECASE)
    text = re.sub(r"\bis normal\s+normal\b", "is normal", text, flags=re.IGNORECASE)
    text = re.sub(r"\blooks normal\s+normal\b", "looks normal", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(mild|moderate|marked|severe)\s+an\s+enlarged heart\b", r"a \1ly enlarged heart", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(is|are)\s+\1\b", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+is seen\b", " is seen", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return ""
    if text[-1] not in ".!?":
        text += "."
    return text[0].upper() + text[1:]


def _deduplicate_clinical_sentences(
    findings_text: str, impression_text: str
) -> list[str]:
    """Combine Findings and Impression sentences while dropping near-verbatim repeats."""
    findings_sents = split_sentences_simple(findings_text)
    impression_sents = split_sentences_simple(impression_text)

    combined: list[str] = []
    seen_norm: set[str] = set()
    for sent in findings_sents + impression_sents:
        norm = re.sub(r"[^a-z0-9\s]", "", sent.lower()).strip()
        norm = re.sub(r"\s+", " ", norm)
        if not norm or norm in seen_norm:
            continue
        # Skip generic placeholder impressions like "As above." or "See above."
        if norm in {"as above", "see above", "none", "normal"} and combined:
            continue
        seen_norm.add(norm)
        combined.append(sent)
    return combined


def generate_weak_supervision_target(
    clean_findings: str,
    clean_impression: str,
    source_report: str,
) -> dict[str, Any]:
    """Generate a non-circular weak-supervision plain-language summary and metrics."""
    raw_sentences = _deduplicate_clinical_sentences(clean_findings, clean_impression)
    if not raw_sentences:
        raw_sentences = split_sentences_simple(
            re.sub(r"\b(?:FINDINGS|IMPRESSION)\s*:\s*", "", source_report)
        )

    simplified_sentences: list[str] = []
    seen_plain: set[str] = set()
    for sent in raw_sentences:
        # Split semicolon-separated clauses into shorter, easier-to-read sentences
        clauses = [c.strip() for c in re.split(r";\s*", sent) if c.strip()]
        for clause in clauses:
            plain = _polish_plain_sentence(clause)
            plain_norm = re.sub(r"[^a-z0-9\s]", "", plain.lower()).strip()
            if plain and plain_norm not in seen_plain:
                seen_plain.add(plain_norm)
                simplified_sentences.append(plain)

    target_text = " ".join(simplified_sentences).strip()
    fre_source = compute_flesch_reading_ease(source_report)
    fre_target = compute_flesch_reading_ease(target_text)
    neg_src = len(_NEGATION_CUE_RE.findall(source_report))
    neg_tgt = len(_NEGATION_CUE_RE.findall(target_text))
    unc_src = len(_UNCERTAINTY_CUE_RE.findall(source_report))
    unc_tgt = len(_UNCERTAINTY_CUE_RE.findall(target_text))

    return {
        "target_text": target_text,
        "target_provenance": "weak_supervision_v1",
        "fre_source": fre_source,
        "fre_target": fre_target,
        "fre_delta": round(fre_target - fre_source, 2),
        "avg_sent_len_source": compute_avg_sentence_length(source_report),
        "avg_sent_len_target": compute_avg_sentence_length(target_text),
        "negation_cues_source": neg_src,
        "negation_cues_target": neg_tgt,
        "uncertainty_cues_source": unc_src,
        "uncertainty_cues_target": unc_tgt,
    }
