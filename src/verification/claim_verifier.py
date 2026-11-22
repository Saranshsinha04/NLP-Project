"""Stage C independent claim verification combining ontology alignment, NLI, and abstention."""

from __future__ import annotations

import re
import time
from difflib import SequenceMatcher

from src.claims.extractor import _split_clauses, extract_claims
from src.claims.schema import ClinicalClaim
from src.verification.nli_verifier import NLIVerifier
from src.verification.schema import (
    DEFAULT_VERIFICATION_DISCLAIMER,
    NLIScores,
    UnsupportedClaimItem,
    VerificationReport,
    VerificationSummaryMetrics,
    VerifiedClaimItem,
)


_NORMAL_HYPOTHESES: dict[str, tuple[str, str]] = {
    "normal / clear lungs": (
        "The lungs are clear.",
        "The lungs are not clear.",
    ),
    "normal heart and mediastinal contour": (
        "The heart and central chest outline are normal.",
        "The heart and central chest outline are abnormal.",
    ),
    "normal pulmonary vasculature": (
        "The lung blood vessels are normal.",
        "The lung blood vessels are abnormal.",
    ),
    "clear costophrenic angles": (
        "The lower corners of the lungs are clear.",
        "The lower corners of the lungs are blunted.",
    ),
    "intact chest bones": (
        "The visible chest bones are intact.",
        "There is a chest bone injury or abnormality.",
    ),
    "patent sinus ostia": (
        "The sinus openings are open without blockage.",
        "The sinus openings are blocked or narrowed.",
    ),
    "unremarkable paranasal sinuses": (
        "The sinuses look normal.",
        "There is an abnormality in the sinuses.",
    ),
    "midline nasal septum": (
        "The nasal septum is straight in the middle.",
        "The nasal septum is deviated.",
    ),
}

_CLEAN_LABEL_MAP: dict[str, str] = {
    "airspace opacity / disease": "airspace opacity",
    "pneumonia / infiltrate": "pneumonia or lung infiltrate",
    "emphysema / hyperinflation": "emphysema or hyperinflation",
    "scarring / fibrosis": "lung scarring",
    "tortuous / ectatic aorta": "tortuous aorta",
    "rib / acute fracture": "rib fracture",
    "pacemaker / defibrillator": "pacemaker",
    "heart / pericardium": "heart",
    "left lung / left side": "left lung",
    "right lung / right side": "right lung",
    "chest bones / ribs": "chest bones",
}

_PLAIN_FINDING_SYNONYMS: dict[str, str] = {
    "acute cardiopulmonary abnormality": "sudden heart or lung problem",
    "acute osseous abnormality": "sudden bone injury",
    "focal consolidation": "localized lung infection or fluid",
    "airspace opacity / disease": "cloudy area in the lung",
    "pneumonia / infiltrate": "lung infection",
    "pleural effusion": "extra fluid around the lungs",
    "pneumothorax": "collapsed lung",
    "cardiomegaly": "enlarged heart",
    "atelectasis": "partial lung collapse",
    "pulmonary edema": "fluid buildup inside the lungs",
    "pulmonary vascular congestion": "backup of blood in the lung vessels",
    "interstitial prominence": "increased supportive lung markings",
    "pulmonary nodule": "small round spot in the lung",
    "pulmonary mass": "solid mass in the lung",
    "calcified granuloma": "small healed spot or granuloma",
    "emphysema / hyperinflation": "over-expanded lungs or emphysema",
    "low lung volumes": "under-inflated lungs",
    "scarring / fibrosis": "scar tissue in the lung",
    "pleural thickening": "thickening of the lining around the lung",
    "costophrenic angle blunting": "blunting at the lower corner of the lung",
    "lymphadenopathy": "swollen lymph nodes",
    "mediastinal widening": "widening of the central chest space",
    "pericardial effusion": "fluid around the heart",
    "hiatal hernia": "hiatal hernia pushing upward near the heart",
    "elevated hemidiaphragm": "upward bulge of the breathing muscle",
    "subdiaphragmatic free air": "abnormal air under the breathing muscle",
    "aortic calcification": "calcium buildup in the main chest artery",
    "tortuous / ectatic aorta": "winding or widened main chest artery",
    "degenerative spine changes": "wear-and-tear changes in the spine",
    "osteophytes": "bone spurs",
    "rib / acute fracture": "broken bone",
    "vertebral compression deformity": "flattened spine bone",
    "scoliosis": "sideways curve of the spine",
    "kyphosis": "forward rounding of the upper spine",
    "sternotomy wires": "metal wires from prior chest surgery",
    "surgical clips": "metal clips from prior surgery",
    "pacemaker / defibrillator": "heart pacemaker device",
    "indwelling line or tube": "medical tube or catheter",
    "mucosal thickening": "thickening of the sinus lining",
    "sinus fluid levels": "fluid inside the sinuses",
    "obstructive sinus pathology": "sinus blockage or obstruction",
    "sinus recess pathology": "abnormality in the sinus drainage pathway",
    "sinusitis": "sinus inflammation",
}


def _clean_phrase(label: str) -> str:
    return _CLEAN_LABEL_MAP.get(label, label.split(" / ")[0].strip())


def _build_hypothesis_from_finding(claim: ClinicalClaim, finding_phrase: str) -> str:
    if claim.canonical_finding == "normal heart and mediastinal contour":
        f_low = claim.finding.lower()
        if not any(tok in f_low for tok in ("mediastin", "cardiomediastinal", "central chest")):
            return (
                "The heart size is normal."
                if claim.polarity == "positive"
                else "The heart size is abnormal."
            )

    if claim.canonical_finding in _NORMAL_HYPOTHESES:
        pos_hyp, neg_hyp = _NORMAL_HYPOTHESES[claim.canonical_finding]
        return pos_hyp if claim.polarity == "positive" else neg_hyp

    if claim.canonical_finding == "no interval change":
        return "There is no change since the prior exam."

    sev_part = f"{claim.severity} " if claim.severity else ""
    loc_clean = _clean_phrase(claim.anatomical_location) if claim.anatomical_location else ""
    # Avoid awkward/redundant location suffixes such as "collapsed lung in the pleura",
    # "changes in the spine in the thoracic spine", or "enlarged heart in the heart".
    if (
        not loc_clean
        or loc_clean in finding_phrase
        or (loc_clean == "pleura" and claim.canonical_finding in ("pneumothorax", "pleural effusion", "pleural thickening"))
        or ("spine" in loc_clean and "spine" in finding_phrase)
        or (loc_clean == "thoracic aorta" and "aorta" in claim.canonical_finding)
        or (
            loc_clean in ("heart", "lungs", "diaphragm")
            and claim.canonical_finding
            in (
                "cardiomegaly",
                "pericardial effusion",
                "emphysema / hyperinflation",
                "low lung volumes",
                "pulmonary edema",
                "elevated hemidiaphragm",
            )
        )
    ):
        loc_part = ""
    else:
        loc_part = f" in the {loc_clean}"

    if claim.polarity == "negative":
        return f"There is no {sev_part}{finding_phrase}{loc_part}."
    if claim.certainty == "uncertain":
        return f"{sev_part}{finding_phrase}{loc_part} is uncertain or cannot be ruled out."
    if claim.certainty == "possible":
        return f"{sev_part}{finding_phrase}{loc_part} is possible."
    return f"There is {sev_part}{finding_phrase}{loc_part}."


def claim_to_hypothesis(claim: ClinicalClaim) -> str:
    """Convert a structured clinical claim into a clean NLI hypothesis sentence."""
    return _build_hypothesis_from_finding(claim, _clean_phrase(claim.canonical_finding))


def claim_to_plain_hypothesis(claim: ClinicalClaim) -> str:
    """Convert a claim using ontology-grounded plain-English phrasing for NLI alignment."""
    plain = _PLAIN_FINDING_SYNONYMS.get(
        claim.canonical_finding, _clean_phrase(claim.canonical_finding)
    )
    return _build_hypothesis_from_finding(claim, plain)


def compute_surface_similarity(text_a: str, text_b: str) -> float:
    """Compute diagnostic lexical/sequence similarity (never used alone to verify)."""
    a_norm = re.sub(r"\s+", " ", text_a.lower()).strip()
    b_norm = re.sub(r"\s+", " ", text_b.lower()).strip()
    if not a_norm or not b_norm:
        return 0.0
    tokens_a = set(re.findall(r"[a-z0-9]+", a_norm))
    tokens_b = set(re.findall(r"[a-z0-9]+", b_norm))
    jaccard = len(tokens_a & tokens_b) / max(1, len(tokens_a | tokens_b))
    seq_ratio = SequenceMatcher(None, a_norm, b_norm).ratio()
    return round(0.5 * jaccard + 0.5 * seq_ratio, 4)


def _split_sentences_with_spans(text: str) -> list[tuple[str, int, int]]:
    """Split text into sentences with exact character offsets."""
    if not text or not text.strip():
        return []
    spans: list[tuple[str, int, int]] = []
    cursor = 0
    for match in re.finditer(r"(?<=[.!?])(?:\s+|$)|\n+", text):
        end_pos = match.start()
        seg = text[cursor:end_pos]
        if seg.strip():
            lead = len(seg) - len(seg.lstrip())
            trail = len(seg) - len(seg.rstrip())
            s = cursor + lead
            e = end_pos - trail
            spans.append((text[s:e], s, e))
        cursor = match.end()
    if cursor < len(text):
        tail = text[cursor:]
        if tail.strip():
            lead = len(tail) - len(tail.lstrip())
            trail = len(tail) - len(tail.rstrip())
            s = cursor + lead
            e = len(text) - trail
            spans.append((text[s:e], s, e))
    return spans


def _certainty_tier(certainty: str) -> str:
    return "hedged" if certainty in ("possible", "uncertain") else "definite"


class ClaimVerifier:
    """Independent Stage C verifier combining claim re-extraction, NLI, and abstention."""

    def __init__(
        self,
        nli_verifier: NLIVerifier,
        entailment_threshold: float = 0.55,
        contradiction_threshold: float = 0.55,
        paraphrase_entailment_threshold: float = 0.72,
        inconclusive_entailment_floor: float = 0.35,
    ) -> None:
        self.nli = nli_verifier
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        self.paraphrase_entailment_threshold = paraphrase_entailment_threshold
        self.inconclusive_entailment_floor = inconclusive_entailment_floor

    def _find_matching_clause(self, sentence: str, finding: str) -> str:
        """Locate the specific clause within a sentence mentioning the candidate finding."""
        clauses = _split_clauses(sentence)
        f_low = finding.lower()
        for clause in clauses:
            if f_low and f_low in clause.lower():
                return clause
        return sentence

    def _select_best_candidate(
        self, src_claim: ClinicalClaim, candidates: list[ClinicalClaim]
    ) -> ClinicalClaim:
        def _rank(c: ClinicalClaim) -> tuple[int, int, int]:
            pol_match = 1 if c.polarity == src_claim.polarity else 0
            cert_match = (
                1
                if _certainty_tier(c.certainty) == _certainty_tier(src_claim.certainty)
                else 0
            )
            loc_match = 1 if c.anatomical_location == src_claim.anatomical_location else 0
            return (pol_match, cert_match, loc_match)

        return max(candidates, key=_rank)

    def _score_dual_hypotheses(
        self, premises: list[str], claim: ClinicalClaim
    ) -> list[NLIScores]:
        """Evaluate each premise against both clinical and plain hypotheses safely."""
        hyp_clin = claim_to_hypothesis(claim)
        hyp_plain = claim_to_plain_hypothesis(claim)
        if hyp_clin == hyp_plain:
            return self.nli.score_pairs([(p, hyp_clin) for p in premises])

        pairs: list[tuple[str, str]] = []
        for p in premises:
            pairs.append((p, hyp_clin))
            pairs.append((p, hyp_plain))
        raw_scores = self.nli.score_pairs(pairs)

        combined: list[NLIScores] = []
        for i in range(0, len(raw_scores), 2):
            s1, s2 = raw_scores[i], raw_scores[i + 1]
            # Preserve contradiction if either phrasing detects strong contradiction
            # unless the other is strongly entailed without contradiction
            best_ent = max([s1, s2], key=lambda s: s.entailment - s.contradiction)
            if max(s1.contradiction, s2.contradiction) >= self.contradiction_threshold and best_ent.entailment < self.entailment_threshold:
                chosen = max([s1, s2], key=lambda s: s.contradiction)
            else:
                chosen = best_ent
            combined.append(chosen)
        return combined

    def verify(self, source_text: str, simplified_text: str) -> VerificationReport:
        """Verify simplified text against source report and return evidence-linked report."""
        t0 = time.perf_counter()

        src_res = extract_claims(source_text)
        simp_res = extract_claims(simplified_text)
        src_sents = _split_sentences_with_spans(source_text)
        simp_sents = _split_sentences_with_spans(simplified_text)

        simp_by_finding: dict[str, list[ClinicalClaim]] = {}
        for sc in simp_res.claims:
            simp_by_finding.setdefault(sc.canonical_finding, []).append(sc)

        verified_items: list[VerifiedClaimItem] = []

        for src_claim in src_res.claims:
            candidates = simp_by_finding.get(src_claim.canonical_finding, [])

            if candidates:
                best_cand = self._select_best_candidate(src_claim, candidates)
                cand_sent = best_cand.supporting_sentence
                matched_clause = self._find_matching_clause(cand_sent, best_cand.finding)
                if matched_clause != cand_sent:
                    dual = self._score_dual_hypotheses([cand_sent, matched_clause], src_claim)
                    sent_score, clause_score = dual[0], dual[1]
                else:
                    sent_score = self._score_dual_hypotheses([cand_sent], src_claim)[0]
                    clause_score = sent_score

                if best_cand.polarity == src_claim.polarity and _certainty_tier(
                    best_cand.certainty
                ) == _certainty_tier(src_claim.certainty):
                    nli_score = max(
                        [sent_score, clause_score],
                        key=lambda s: s.entailment - s.contradiction,
                    )
                else:
                    nli_score = sent_score

                surf_sim = compute_surface_similarity(
                    src_claim.supporting_sentence, cand_sent
                )

                # Guard against DeBERTa false-contradiction artifacts on comma-enumerated negative lists
                false_neg_list_contradiction = False
                neg_list_pos_score: NLIScores | None = None
                if (
                    best_cand.polarity == "negative"
                    and src_claim.polarity == "negative"
                    and nli_score.contradiction >= self.contradiction_threshold
                    and re.search(
                        r"\b(?:no|without|negative\s+for)\b[^.;]*,",
                        matched_clause,
                        re.IGNORECASE,
                    )
                ):
                    pos_claim = src_claim.model_copy(update={"polarity": "positive"})
                    neg_list_pos_score = self._score_dual_hypotheses(
                        [matched_clause], pos_claim
                    )[0]
                    if neg_list_pos_score.entailment < 0.45:
                        false_neg_list_contradiction = True

                if best_cand.polarity != src_claim.polarity or (
                    nli_score.contradiction >= self.contradiction_threshold
                    and not false_neg_list_contradiction
                ):
                    status = "polarity_changed"
                    flagged = True
                    explanation = (
                        f"Polarity mismatch or NLI contradiction detected for "
                        f"'{src_claim.canonical_finding}' "
                        f"(source polarity={src_claim.polarity}, output polarity={best_cand.polarity}, "
                        f"contradiction={nli_score.contradiction:.2f})."
                    )
                elif _certainty_tier(best_cand.certainty) != _certainty_tier(
                    src_claim.certainty
                ):
                    status = "certainty_changed"
                    flagged = True
                    explanation = (
                        f"Diagnostic certainty shifted for '{src_claim.canonical_finding}' "
                        f"(source={src_claim.certainty}, output={best_cand.certainty})."
                    )
                elif false_neg_list_contradiction and neg_list_pos_score is not None:
                    if nli_score.entailment >= 0.45 or neg_list_pos_score.contradiction >= 0.65:
                        status = "preserved"
                        flagged = False
                        explanation = (
                            f"Negative claim '{src_claim.canonical_finding}' verified in negative list "
                            f"via symmetric positive-claim contradiction ({neg_list_pos_score.contradiction:.2f})."
                        )
                    else:
                        status = "inconclusive_human_review"
                        flagged = True
                        explanation = (
                            f"Negative-list item '{src_claim.canonical_finding}' did not entail positive assertion "
                            f"(pos_ent={neg_list_pos_score.entailment:.2f}), but negative NLI was ambiguous "
                            f"(contradiction={nli_score.contradiction:.2f}); flagged for human review."
                        )
                elif (
                    nli_score.entailment >= self.entailment_threshold
                    and nli_score.contradiction < 0.35
                ):
                    status = "preserved"
                    flagged = False
                    explanation = (
                        f"Claim '{src_claim.canonical_finding}' aligned in polarity/certainty "
                        f"and entailed by output (entailment={nli_score.entailment:.2f})."
                    )
                else:
                    status = "inconclusive_human_review"
                    flagged = True
                    explanation = (
                        f"Ontology match found for '{src_claim.canonical_finding}' "
                        f"(surface_similarity={surf_sim:.2f}), but independent NLI entailment "
                        f"was inconclusive ({nli_score.entailment:.2f} < {self.entailment_threshold:.2f}); "
                        "flagged for clinician review."
                    )

                verified_items.append(
                    VerifiedClaimItem(
                        source_claim=src_claim,
                        status=status,
                        matched_simplified_claim=best_cand,
                        matched_simplified_sentence=cand_sent,
                        simplified_char_start=best_cand.char_start,
                        simplified_char_end=best_cand.char_end,
                        nli_scores=nli_score,
                        surface_similarity=surf_sim,
                        explanation=explanation,
                        flagged_for_human_review=flagged,
                    )
                )
                continue

            # No direct canonical finding match: run SummaC-style NLI across output sentences
            if not simp_sents:
                verified_items.append(
                    VerifiedClaimItem(
                        source_claim=src_claim,
                        status="missing",
                        matched_simplified_claim=None,
                        matched_simplified_sentence=None,
                        simplified_char_start=None,
                        simplified_char_end=None,
                        nli_scores=None,
                        surface_similarity=0.0,
                        explanation=(
                            f"Simplified text is empty; claim '{src_claim.canonical_finding}' omitted."
                        ),
                        flagged_for_human_review=True,
                    )
                )
                continue

            sent_texts = [sent_txt for sent_txt, _, _ in simp_sents]
            scores = self._score_dual_hypotheses(sent_texts, src_claim)
            best_ent_idx = max(range(len(scores)), key=lambda i: scores[i].entailment - scores[i].contradiction)
            best_con_idx = max(range(len(scores)), key=lambda i: scores[i].contradiction)

            ent_score = scores[best_ent_idx]
            con_score = scores[best_con_idx]

            # Check entailment BEFORE cross-sentence contradiction so an unrelated
            # sentence mentioning a different negative finding does not trigger false contradiction.
            if (
                ent_score.entailment >= self.paraphrase_entailment_threshold
                and ent_score.contradiction < 0.20
            ):
                sent_txt, cs, ce = simp_sents[best_ent_idx]
                status = "preserved"
                flagged = False
                chosen_score = ent_score
                explanation = (
                    f"Verified via independent paraphrase entailment "
                    f"(entailment={ent_score.entailment:.2f})."
                )
            elif (
                con_score.contradiction >= self.contradiction_threshold
                and ent_score.entailment < self.entailment_threshold
            ):
                sent_txt, cs, ce = simp_sents[best_con_idx]
                status = "polarity_changed"
                flagged = True
                chosen_score = con_score
                explanation = (
                    f"Output contradicts source claim '{src_claim.canonical_finding}' "
                    f"(NLI contradiction={con_score.contradiction:.2f})."
                )
            elif ent_score.entailment >= self.inconclusive_entailment_floor:
                sent_txt, cs, ce = simp_sents[best_ent_idx]
                status = "inconclusive_human_review"
                flagged = True
                chosen_score = ent_score
                explanation = (
                    f"Partial NLI support for '{src_claim.canonical_finding}' "
                    f"(entailment={ent_score.entailment:.2f}), but certainty or explicit mapping "
                    "could not be confirmed automatically; flagged for human review."
                )
            else:
                sent_txt, cs, ce = simp_sents[best_ent_idx]
                status = "missing"
                flagged = True
                chosen_score = ent_score
                explanation = (
                    f"Source claim '{src_claim.canonical_finding}' appears omitted from "
                    f"simplified output (max entailment={ent_score.entailment:.2f})."
                )

            verified_items.append(
                VerifiedClaimItem(
                    source_claim=src_claim,
                    status=status,
                    matched_simplified_claim=None,
                    matched_simplified_sentence=sent_txt,
                    simplified_char_start=cs,
                    simplified_char_end=ce,
                    nli_scores=chosen_score,
                    surface_similarity=compute_surface_similarity(
                        src_claim.supporting_sentence, sent_txt
                    ),
                    explanation=explanation,
                    flagged_for_human_review=flagged,
                )
            )

        # Check for newly introduced / unsupported claims in simplified output
        src_finding_keys = {c.canonical_finding for c in src_res.claims}
        unsupported_items: list[UnsupportedClaimItem] = []

        for simp_claim in simp_res.claims:
            if simp_claim.canonical_finding in src_finding_keys:
                continue
            if not src_sents:
                unsupported_items.append(
                    UnsupportedClaimItem(
                        simplified_claim=simp_claim,
                        status="unsupported",
                        best_source_sentence=None,
                        source_char_start=None,
                        source_char_end=None,
                        nli_scores=None,
                        explanation="No source sentences available to support generated claim.",
                        flagged_for_human_review=True,
                    )
                )
                continue

            src_texts = [sent_txt for sent_txt, _, _ in src_sents]
            src_scores = self._score_dual_hypotheses(src_texts, simp_claim)
            best_idx = max(
                range(len(src_scores)),
                key=lambda i: src_scores[i].entailment - src_scores[i].contradiction,
            )
            best_score = src_scores[best_idx]
            best_sent, ss, se = src_sents[best_idx]

            if best_score.entailment >= 0.72 and best_score.contradiction < 0.20:
                continue
            if best_score.entailment >= 0.45 and best_score.contradiction < 0.30:
                unsupported_items.append(
                    UnsupportedClaimItem(
                        simplified_claim=simp_claim,
                        status="inconclusive_human_review",
                        best_source_sentence=best_sent,
                        source_char_start=ss,
                        source_char_end=se,
                        nli_scores=best_score,
                        explanation=(
                            f"Output mentions '{simp_claim.canonical_finding}' with partial/ambiguous "
                            f"source entailment ({best_score.entailment:.2f}); flagged for human review."
                        ),
                        flagged_for_human_review=True,
                    )
                )
            else:
                unsupported_items.append(
                    UnsupportedClaimItem(
                        simplified_claim=simp_claim,
                        status="unsupported",
                        best_source_sentence=best_sent,
                        source_char_start=ss,
                        source_char_end=se,
                        nli_scores=best_score,
                        explanation=(
                            f"Unsupported or newly introduced claim '{simp_claim.canonical_finding}' "
                            f"(polarity={simp_claim.polarity}) not entailed by source report "
                            f"(max entailment={best_score.entailment:.2f}, "
                            f"contradiction={best_score.contradiction:.2f})."
                        ),
                        flagged_for_human_review=True,
                    )
                )

        # Compute summary counts and rates
        total_src = len(verified_items)
        preserved_cnt = sum(1 for v in verified_items if v.status == "preserved")
        missing_cnt = sum(1 for v in verified_items if v.status == "missing")
        pol_changed_cnt = sum(1 for v in verified_items if v.status == "polarity_changed")
        cert_changed_cnt = sum(1 for v in verified_items if v.status == "certainty_changed")
        inc_verified_cnt = sum(
            1 for v in verified_items if v.status == "inconclusive_human_review"
        )
        inc_unsupported_cnt = sum(
            1 for u in unsupported_items if u.status == "inconclusive_human_review"
        )
        unsupported_cnt = sum(1 for u in unsupported_items if u.status == "unsupported")
        inconclusive_cnt = inc_verified_cnt + inc_unsupported_cnt

        non_missing = total_src - missing_cnt
        uncertain_items = [
            v
            for v in verified_items
            if v.source_claim.certainty in ("possible", "uncertain") and v.status != "missing"
        ]
        unc_preserved_cnt = sum(
            1
            for v in uncertain_items
            if v.status not in ("polarity_changed", "certainty_changed")
        )

        flagged_total = sum(1 for v in verified_items if v.flagged_for_human_review) + sum(
            1 for u in unsupported_items if u.flagged_for_human_review
        )
        denom_claims = max(1, total_src + len(unsupported_items))

        summary = VerificationSummaryMetrics(
            total_source_claims=total_src,
            preserved_count=preserved_cnt,
            missing_count=missing_cnt,
            polarity_changed_count=pol_changed_cnt,
            certainty_changed_count=cert_changed_cnt,
            inconclusive_count=inconclusive_cnt,
            unsupported_count=unsupported_cnt,
            claim_coverage=round(non_missing / max(1, total_src), 4) if total_src else 1.0,
            omission_rate=round(missing_cnt / max(1, total_src), 4) if total_src else 0.0,
            polarity_preservation_rate=(
                round((non_missing - pol_changed_cnt) / max(1, non_missing), 4)
                if non_missing > 0
                else 1.0
            ),
            uncertainty_preservation_rate=(
                round(unc_preserved_cnt / len(uncertain_items), 4)
                if uncertain_items
                else 1.0
            ),
            contradiction_rate=round(pol_changed_cnt / max(1, total_src), 4) if total_src else 0.0,
            unsupported_claim_rate=(
                round(unsupported_cnt / max(1, len(simp_res.claims)), 4)
                if simp_res.claims
                else 0.0
            ),
            human_review_flag_rate=round(flagged_total / denom_claims, 4),
        )

        review_reasons: list[str] = []
        if missing_cnt:
            review_reasons.append(f"{missing_cnt} omitted clinical claim(s)")
        if pol_changed_cnt:
            review_reasons.append(f"{pol_changed_cnt} polarity/contradiction mismatch(es)")
        if cert_changed_cnt:
            review_reasons.append(f"{cert_changed_cnt} certainty shift(s)")
        if unsupported_cnt:
            review_reasons.append(f"{unsupported_cnt} unsupported/new claim(s)")
        if inconclusive_cnt:
            review_reasons.append(f"{inconclusive_cnt} inconclusive claim(s)")

        needs_human_review = bool(review_reasons)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return VerificationReport(
            source_text=source_text,
            simplified_text=simplified_text,
            verified_claims=verified_items,
            unsupported_claims=unsupported_items,
            summary=summary,
            needs_human_review=needs_human_review,
            review_reasons=review_reasons,
            verifier_model=self.nli.model_name,
            latency_ms=latency_ms,
            disclaimer=DEFAULT_VERIFICATION_DISCLAIMER,
        )
