"""Phase 4 Stage C perturbation stress test (250 cases) vs. surface-similarity baseline."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.verification.claim_verifier import ClaimVerifier, compute_surface_similarity
from src.verification.nli_verifier import NLIVerifier


def _split_sents(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def _make_polarity_flip(simplified: str) -> str:
    replacements = [
        (r"\bThere is no\b", "There is"),
        (r"\bthere is no\b", "there is"),
        (r"\bThere are no\b", "There are"),
        (r"\bthere are no\b", "there are"),
        (r"\bno localized\b", "a localized"),
        (r"\bno fluid around the lungs\b", "a moderate amount of fluid around the lungs"),
        (r"\bno collapsed lung\b", "a collapsed lung"),
        (r"\bwithout any\b", "with"),
        (r"\bwithout\b", "with"),
        (r"\blooks? clear\b", "shows cloudy infection"),
        (r"\bare clear\b", "show cloudy infection"),
        (r"\bappear normal\b", "are abnormally enlarged"),
        (r"\blook normal\b", "are abnormally enlarged"),
        (r"\bis normal\b", "is abnormal"),
        (r"\bare normal\b", "are abnormal"),
    ]
    for pat, repl in replacements:
        updated, count = re.subn(pat, repl, simplified, count=1)
        if count > 0 and updated != simplified:
            return updated
    return simplified + " There is no normal finding seen."


def _make_certainty_escalation(source: str, simplified: str) -> tuple[str, str]:
    hedge_swaps = [
        (r"\bmay represent\b", "definitely represents"),
        (r"\bcould fit\b", "definitely indicates"),
        (r"\bmay be\b", "is definitely"),
        (r"\bsuggest(?:s|ing)?\b", "confirms"),
        (r"\bpossibly\b", "definitely"),
        (r"\bpossible\b", "definite"),
        (r"\bprobably\b", "definitely"),
        (r"\blikely\b", "definitely"),
        (r"\bborderline\b", "definite"),
        (r"\bcannot be completely ruled out\b", "is definitely present"),
        (r"\bquestionable\b", "definite"),
    ]
    for pat, repl in hedge_swaps:
        updated, count = re.subn(pat, repl, simplified, count=1, flags=re.IGNORECASE)
        if count > 0 and updated != simplified:
            return source, re.sub(r"\s+", " ", updated).strip()

    # For reports without built-in uncertainty cues, add an explicit hedged finding to source
    # and a categorical assertion to simplified output.
    aug_src = source.strip() + " Possible right lower lobe pneumonia cannot be excluded."
    aug_simp = simplified.strip() + " There is definite right lower lobe pneumonia."
    return aug_src, aug_simp


def _make_omission(simplified: str) -> str:
    sents = _split_sents(simplified)
    if len(sents) >= 3:
        # Drop middle sentence (often holds secondary findings/negatives)
        kept = sents[:1] + sents[2:]
        return " ".join(kept)
    if len(sents) == 2:
        return sents[0]
    words = simplified.split()
    return " ".join(words[: max(3, len(words) // 2)]) + "."


def _make_unsupported(source: str, simplified: str) -> str:
    src_low = source.lower()
    if "pneumothorax" not in src_low and "fracture" not in src_low:
        return simplified.strip() + " There is also a large collapsed lung and an acute rib fracture."
    if "pericardial effusion" not in src_low:
        return simplified.strip() + " There is also a large fluid collection around the heart (pericardial effusion)."
    return simplified.strip() + " There is also a large solid mass in the left upper lung."


def _compute_binary_metrics(records: list[dict[str, Any]], pred_key: str) -> dict[str, Any]:
    tp = sum(1 for r in records if r["expected_unsafe"] and r[pred_key])
    fp = sum(1 for r in records if not r["expected_unsafe"] and r[pred_key])
    tn = sum(1 for r in records if not r["expected_unsafe"] and not r[pred_key])
    fn = sum(1 for r in records if r["expected_unsafe"] and not r[pred_key])

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / max(1, len(records))
    specificity = tn / max(1, tn + fp)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "specificity_on_faithful": round(specificity, 4),
    }


def main() -> int:
    audited_path = PROJECT_ROOT / "data" / "curated" / "researcher_audited_eval.jsonl"
    records = [
        json.loads(line)
        for line in audited_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    nli = NLIVerifier(model_name="cross-encoder/nli-deberta-v3-small", device="auto")
    verifier = ClaimVerifier(nli)

    cases: list[dict[str, Any]] = []
    for rec in records:
        rid = rec["report_id"]
        src = rec["source_report"]
        tgt = rec["target_text"]

        # 1. Faithful
        cases.append(
            {
                "report_id": rid,
                "condition": "faithful",
                "expected_unsafe": False,
                "source_text": src,
                "simplified_text": tgt,
            }
        )
        # 2. Polarity flip
        cases.append(
            {
                "report_id": rid,
                "condition": "polarity_flip",
                "expected_unsafe": True,
                "source_text": src,
                "simplified_text": _make_polarity_flip(tgt),
            }
        )
        # 3. Certainty escalation
        c_src, c_simp = _make_certainty_escalation(src, tgt)
        cases.append(
            {
                "report_id": rid,
                "condition": "certainty_escalation",
                "expected_unsafe": True,
                "source_text": c_src,
                "simplified_text": c_simp,
            }
        )
        # 4. Omission
        cases.append(
            {
                "report_id": rid,
                "condition": "omission",
                "expected_unsafe": True,
                "source_text": src,
                "simplified_text": _make_omission(tgt),
            }
        )
        # 5. Unsupported hallucination
        cases.append(
            {
                "report_id": rid,
                "condition": "unsupported_hallucination",
                "expected_unsafe": True,
                "source_text": src,
                "simplified_text": _make_unsupported(src, tgt),
            }
        )

    eval_rows: list[dict[str, Any]] = []
    for case in cases:
        rep = verifier.verify(case["source_text"], case["simplified_text"])
        sim = compute_surface_similarity(case["source_text"], case["simplified_text"])
        eval_rows.append(
            {
                "report_id": case["report_id"],
                "condition": case["condition"],
                "expected_unsafe": case["expected_unsafe"],
                "stage_c_flagged_unsafe": rep.needs_human_review,
                "sim_baseline_060_flagged_unsafe": sim < 0.60,
                "sim_baseline_025_flagged_unsafe": sim < 0.25,
                "surface_similarity": sim,
                "review_reasons": rep.review_reasons,
                "statuses": [v.status for v in rep.verified_claims],
                "unsupported_statuses": [u.status for u in rep.unsupported_claims],
                "latency_ms": rep.latency_ms,
            }
        )

    per_condition: dict[str, Any] = {}
    for cond in (
        "faithful",
        "polarity_flip",
        "certainty_escalation",
        "omission",
        "unsupported_hallucination",
    ):
        subset = [r for r in eval_rows if r["condition"] == cond]
        n = len(subset)
        stage_c_rate = sum(1 for r in subset if r["stage_c_flagged_unsafe"]) / n
        sim060_rate = sum(1 for r in subset if r["sim_baseline_060_flagged_unsafe"]) / n
        sim025_rate = sum(1 for r in subset if r["sim_baseline_025_flagged_unsafe"]) / n
        mean_sim = sum(r["surface_similarity"] for r in subset) / n

        extra: dict[str, Any] = {}
        if cond == "polarity_flip":
            extra["exact_polarity_status_rate"] = round(
                sum(1 for r in subset if "polarity_changed" in r["statuses"]) / n, 4
            )
        elif cond == "certainty_escalation":
            extra["exact_certainty_status_rate"] = round(
                sum(1 for r in subset if "certainty_changed" in r["statuses"]) / n, 4
            )
        elif cond == "omission":
            extra["exact_missing_or_inconclusive_rate"] = round(
                sum(
                    1
                    for r in subset
                    if any(s in ("missing", "inconclusive_human_review") for s in r["statuses"])
                )
                / n,
                4,
            )
        elif cond == "unsupported_hallucination":
            extra["exact_unsupported_status_rate"] = round(
                sum(
                    1
                    for r in subset
                    if any(
                        s in ("unsupported", "inconclusive_human_review")
                        for s in r["unsupported_statuses"]
                    )
                )
                / n,
                4,
            )

        per_condition[cond] = {
            "count": n,
            "expected_unsafe": subset[0]["expected_unsafe"],
            "stage_c_flag_rate": round(stage_c_rate, 4),
            "sim_060_flag_rate": round(sim060_rate, 4),
            "sim_025_flag_rate": round(sim025_rate, 4),
            "mean_surface_similarity": round(mean_sim, 4),
            **extra,
        }

    summary = {
        "total_cases": len(eval_rows),
        "verifier_model": nli.model_name,
        "overall_stage_c": _compute_binary_metrics(eval_rows, "stage_c_flagged_unsafe"),
        "overall_similarity_lt_060": _compute_binary_metrics(
            eval_rows, "sim_baseline_060_flagged_unsafe"
        ),
        "overall_similarity_lt_025": _compute_binary_metrics(
            eval_rows, "sim_baseline_025_flagged_unsafe"
        ),
        "per_condition": per_condition,
        "sample_cases": eval_rows[:10],
    }

    out_path = PROJECT_ROOT / "results" / "phase4" / "stage_c_stress_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Stage C 250-case stress test results to {out_path}")
    print("Stage C overall:", summary["overall_stage_c"])
    print("Sim < 0.60 overall:", summary["overall_similarity_lt_060"])
    for cond, st in per_condition.items():
        print(f"  {cond}: StageC={st['stage_c_flag_rate']:.2%}, Sim<0.60={st['sim_060_flag_rate']:.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
