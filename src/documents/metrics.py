"""OCR evaluation metrics: Character Error Rate (CER), Word Error Rate (WER), and clinical recall."""

from __future__ import annotations

import re
from typing import Iterable


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    """Compute exact Wagner-Fischer Levenshtein edit distance."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def _normalize_for_eval(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def compute_cer(hypothesis: str, reference: str) -> float:
    """Compute Character Error Rate (edit distance / len(reference))."""
    ref_norm = _normalize_for_eval(reference)
    hyp_norm = _normalize_for_eval(hypothesis)
    if not ref_norm:
        return 0.0 if not hyp_norm else 1.0
    dist = _levenshtein(hyp_norm, ref_norm)
    return round(dist / len(ref_norm), 4)


def compute_wer(hypothesis: str, reference: str) -> float:
    """Compute Word Error Rate (word edit distance / len(reference_words))."""
    ref_words = _normalize_for_eval(reference).lower().split()
    hyp_words = _normalize_for_eval(hypothesis).lower().split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    dist = _levenshtein(hyp_words, ref_words)
    return round(dist / len(ref_words), 4)


def evaluate_required_clinical_phrases(
    extracted_text: str,
    required_patterns: Iterable[tuple[str, str]],
) -> dict[str, object]:
    """Verify preservation of key medical concepts, measurements, and polarity cues."""
    low = re.sub(r"\s+", " ", extracted_text).strip().lower()
    matched: list[str] = []
    missed: list[str] = []
    for label, pattern in required_patterns:
        if re.search(pattern, low, re.IGNORECASE):
            matched.append(label)
        else:
            missed.append(label)
    total = len(matched) + len(missed)
    return {
        "matched_count": len(matched),
        "total_required": total,
        "recall_rate": round(len(matched) / max(1, total), 4),
        "matched": matched,
        "missed": missed,
    }
