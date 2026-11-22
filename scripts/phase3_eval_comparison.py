"""Phase 3 controlled 4-model evaluation: zero-shot, baseline FT, findings-only ablation, and claim-guided FT."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import torch
from bert_score import score as bert_score_fn
from rouge_score import rouge_scorer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.claims.extractor import extract_claims
from src.data.weak_supervision import (
    compute_avg_sentence_length,
    compute_flesch_reading_ease,
)
from src.models.inference import SimplifierModel


QUALITATIVE_IDS = ["340", "1702", "1952", "2430", "867"]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _compute_clinical_metrics(
    sources: list[str], predictions: list[str]
) -> dict[str, Any]:
    """Compute Stage A claim preservation, polarity flip, negative recall, and uncertainty metrics."""
    total_src_claims = 0
    covered_claims = 0
    matched_for_polarity = 0
    polarity_preserved = 0
    polarity_flip_count = 0

    negative_total = 0
    negative_recalled = 0

    total_uncertain_src = 0
    uncertain_matched = 0
    uncertainty_preserved = 0

    for src, pred in zip(sources, predictions):
        src_claims = extract_claims(src).claims
        pred_claims = extract_claims(pred).claims
        pred_by_finding: dict[str, list[Any]] = {}
        for pc in pred_claims:
            pred_by_finding.setdefault(pc.canonical_finding, []).append(pc)

        for sc in src_claims:
            total_src_claims += 1
            is_neg_src = sc.polarity == "negative"
            if is_neg_src:
                negative_total += 1
            is_uncertain_src = sc.certainty in ("possible", "uncertain")
            if is_uncertain_src:
                total_uncertain_src += 1

            candidates = pred_by_finding.get(sc.canonical_finding, [])
            if candidates:
                covered_claims += 1
                matched_for_polarity += 1
                if any(pc.polarity == sc.polarity for pc in candidates):
                    polarity_preserved += 1
                    if is_neg_src:
                        negative_recalled += 1
                else:
                    polarity_flip_count += 1

                if is_uncertain_src:
                    uncertain_matched += 1
                    if any(pc.certainty in ("possible", "uncertain") for pc in candidates):
                        uncertainty_preserved += 1

    coverage = covered_claims / max(1, total_src_claims)
    return {
        "total_source_claims": total_src_claims,
        "covered_source_claims": covered_claims,
        "claim_coverage": round(coverage, 4),
        "omission_rate": round(1.0 - coverage, 4),
        "polarity_preservation_on_matched": round(
            polarity_preserved / max(1, matched_for_polarity), 4
        ),
        "polarity_flip_count": polarity_flip_count,
        "negative_finding_total": negative_total,
        "negative_finding_recalled_as_negative": negative_recalled,
        "negative_finding_recall": round(
            negative_recalled / max(1, negative_total), 4
        ),
        "total_uncertain_source_claims": total_uncertain_src,
        "uncertain_source_claims_matched": uncertain_matched,
        "uncertainty_preservation_on_matched": round(
            uncertainty_preserved / max(1, uncertain_matched), 4
        )
        if uncertain_matched > 0
        else 0.0,
        "uncertainty_preservation_overall": round(
            uncertainty_preserved / max(1, total_uncertain_src), 4
        )
        if total_uncertain_src > 0
        else 0.0,
    }


def _evaluate_predictions(
    records: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    bert_model_type: str = "roberta-large",
) -> dict[str, Any]:
    pred_by_id = {row["report_id"]: row for row in pred_rows}
    ordered_preds = [pred_by_id[rec["report_id"]] for rec in records]

    sources = [r["source_report"] for r in records]
    refs = [r["target_text"] for r in records]
    preds = [p["predicted_text"] for p in ordered_preds]
    latencies = [float(p["latency_ms"]) for p in ordered_preds]

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1_list, r2_list, rl_list = [], [], []
    for ref, pred in zip(refs, preds):
        scores = scorer.score(ref, pred)
        r1_list.append(scores["rouge1"].fmeasure)
        r2_list.append(scores["rouge2"].fmeasure)
        rl_list.append(scores["rougeL"].fmeasure)

    _, _, f1_tensor = bert_score_fn(
        preds,
        refs,
        model_type=bert_model_type,
        lang="en",
        verbose=False,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    fre_src = [compute_flesch_reading_ease(s) for s in sources]
    fre_pred = [compute_flesch_reading_ease(p) for p in preds]
    asl_src = [compute_avg_sentence_length(s) for s in sources]
    asl_pred = [compute_avg_sentence_length(p) for p in preds]

    return {
        "num_examples": len(records),
        "rouge1": round(statistics.mean(r1_list), 4),
        "rouge2": round(statistics.mean(r2_list), 4),
        "rougeL": round(statistics.mean(rl_list), 4),
        "bertscore_f1": round(float(f1_tensor.mean().item()), 4),
        "bertscore_model": bert_model_type,
        "avg_fre_source": round(statistics.mean(fre_src), 2),
        "avg_fre_output": round(statistics.mean(fre_pred), 2),
        "avg_fre_gain": round(statistics.mean(fre_pred) - statistics.mean(fre_src), 2),
        "avg_sent_len_source": round(statistics.mean(asl_src), 2),
        "avg_sent_len_output": round(statistics.mean(asl_pred), 2),
        "mean_latency_ms": round(statistics.mean(latencies), 2),
        "median_latency_ms": round(statistics.median(latencies), 2),
        "preliminary_claim_metrics": _compute_clinical_metrics(sources, preds),
    }


def _generate_split_predictions(
    ckpt_dir: Path,
    mode: str,
    records: list[dict[str, Any]],
    claims_lookup: dict[str, dict[str, Any]],
    batch_size: int,
) -> list[dict[str, Any]]:
    simplifier = SimplifierModel(
        ckpt_dir, device="auto", max_source_len=640, max_new_tokens=256
    )
    claim_field = (
        "claims_text_findings_only"
        if mode == "ablation_findings_only"
        else "claims_text_full"
    )
    batch_items = [
        {
            "report_id": rec["report_id"],
            "source_report": rec["source_report"],
            "claims_text": claims_lookup[rec["report_id"]][claim_field],
        }
        for rec in records
    ]
    preds = simplifier.simplify_batch(
        batch_items, mode=mode, batch_size=batch_size, num_beams=4
    )
    out_rows = [
        {
            "report_id": rec["report_id"],
            "source_report": rec["source_report"],
            "target_text": rec["target_text"],
            "target_provenance": rec["target_provenance"],
            "predicted_text": pred["simplified_text"],
            "latency_ms": pred["latency_ms"],
        }
        for rec, pred in zip(records, preds)
    ]
    del simplifier
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate all 4 Phase 3 models cleanly.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--phase2-dir", type=Path, default=PROJECT_ROOT / "results" / "phase2"
    )
    parser.add_argument(
        "--results-dir", type=Path, default=PROJECT_ROOT / "results" / "phase3"
    )
    args = parser.parse_args()

    test_records = _load_jsonl(PROJECT_ROOT / "data" / "processed" / "test.jsonl")
    audited_records = _load_jsonl(
        PROJECT_ROOT / "data" / "curated" / "researcher_audited_eval.jsonl"
    )
    claims_test = {
        r["report_id"]: r
        for r in _load_jsonl(PROJECT_ROOT / "data" / "processed" / "claims_test.jsonl")
    }
    claims_audited = {
        r["report_id"]: r
        for r in _load_jsonl(
            PROJECT_ROOT / "data" / "processed" / "claims_researcher_audited_50.jsonl"
        )
    }

    # Generate predictions for the two new Phase 3 models
    phase3_specs = [
        (
            "ablation_findings_only_flan_t5",
            "ablation_findings_only",
            PROJECT_ROOT / "checkpoints" / "ablation_findings_only_flan_t5",
            "ablation_findings_only",
        ),
        (
            "proposed_claim_guided_flan_t5",
            "claim_guided",
            PROJECT_ROOT / "checkpoints" / "claim_guided_flan_t5",
            "claim_guided",
        ),
    ]

    all_preds: dict[str, dict[str, list[dict[str, Any]]]] = {
        "zero_shot_flan_t5": {
            "test": _load_jsonl(args.phase2_dir / "zero_shot_test_predictions.jsonl"),
            "researcher_audited_50": _load_jsonl(
                args.phase2_dir / "zero_shot_audited_predictions.jsonl"
            ),
        },
        "baseline_ft_flan_t5": {
            "test": _load_jsonl(args.phase2_dir / "baseline_ft_test_predictions.jsonl"),
            "researcher_audited_50": _load_jsonl(
                args.phase2_dir / "baseline_ft_audited_predictions.jsonl"
            ),
        },
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    for model_label, mode, ckpt_dir, file_prefix in phase3_specs:
        test_preds = _generate_split_predictions(
            ckpt_dir, mode, test_records, claims_test, batch_size=args.batch_size
        )
        _write_jsonl(
            args.results_dir / f"{file_prefix}_test_predictions.jsonl", test_preds
        )

        audited_preds = _generate_split_predictions(
            ckpt_dir, mode, audited_records, claims_audited, batch_size=args.batch_size
        )
        _write_jsonl(
            args.results_dir / f"{file_prefix}_audited_predictions.jsonl", audited_preds
        )

        all_preds[model_label] = {
            "test": test_preds,
            "researcher_audited_50": audited_preds,
        }

    eval_sets = {
        "test": test_records,
        "researcher_audited_50": audited_records,
    }
    model_order = [
        "zero_shot_flan_t5",
        "baseline_ft_flan_t5",
        "ablation_findings_only_flan_t5",
        "proposed_claim_guided_flan_t5",
    ]

    summary: dict[str, Any] = {
        "note": (
            "Unified Phase 3 comparison scoring Phase 2 saved predictions and Phase 3 "
            "generated predictions identically. Independent Stage C NLI verification is Phase 4."
        ),
        "results": {},
    }
    csv_rows: list[dict[str, Any]] = []

    for model_label in model_order:
        summary["results"][model_label] = {}
        for split_label, records in eval_sets.items():
            metrics = _evaluate_predictions(
                records, all_preds[model_label][split_label]
            )
            summary["results"][model_label][split_label] = metrics
            cm = metrics["preliminary_claim_metrics"]
            csv_rows.append(
                {
                    "model": model_label,
                    "eval_split": split_label,
                    "num_examples": metrics["num_examples"],
                    "rouge1": metrics["rouge1"],
                    "rouge2": metrics["rouge2"],
                    "rougeL": metrics["rougeL"],
                    "bertscore_f1": metrics["bertscore_f1"],
                    "claim_coverage": cm["claim_coverage"],
                    "omission_rate": cm["omission_rate"],
                    "polarity_preservation": cm["polarity_preservation_on_matched"],
                    "polarity_flip_count": cm["polarity_flip_count"],
                    "negative_finding_recall": cm["negative_finding_recall"],
                    "uncertainty_preservation_matched": cm[
                        "uncertainty_preservation_on_matched"
                    ],
                    "uncertainty_preservation_overall": cm[
                        "uncertainty_preservation_overall"
                    ],
                    "avg_fre_source": metrics["avg_fre_source"],
                    "avg_fre_output": metrics["avg_fre_output"],
                    "avg_sent_len_output": metrics["avg_sent_len_output"],
                    "mean_latency_ms": metrics["mean_latency_ms"],
                }
            )

    (args.results_dir / "phase3_comparison_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (args.results_dir / "phase3_comparison_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Save side-by-side qualitative examples on researcher_audited_50
    audited_by_id = {r["report_id"]: r for r in audited_records}
    preds_by_model_id = {
        m: {r["report_id"]: r["predicted_text"] for r in all_preds[m]["researcher_audited_50"]}
        for m in model_order
    }
    qualitative = []
    for rid in QUALITATIVE_IDS:
        if rid in audited_by_id:
            rec = audited_by_id[rid]
            qualitative.append(
                {
                    "report_id": rid,
                    "eval_stratum": rec.get("eval_stratum"),
                    "source_report": rec["source_report"],
                    "audited_reference": rec["target_text"],
                    "claims_text_full": claims_audited[rid]["claims_text_full"],
                    "predictions": {m: preds_by_model_id[m][rid] for m in model_order},
                }
            )
    (args.results_dir / "phase3_qualitative_examples.json").write_text(
        json.dumps(qualitative, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Saved Phase 3 4-model comparison metrics and qualitative examples.")
    for row in csv_rows:
        print(
            f"  {row['model']} [{row['eval_split']}]: "
            f"R1={row['rouge1']:.4f} RL={row['rougeL']:.4f} BS={row['bertscore_f1']:.4f} "
            f"Cov={row['claim_coverage']:.4f} NegRec={row['negative_finding_recall']:.4f} "
            f"Pol={row['polarity_preservation']:.4f} (flips={row['polarity_flip_count']}) "
            f"UncM={row['uncertainty_preservation_matched']:.4f} "
            f"UncAll={row['uncertainty_preservation_overall']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
