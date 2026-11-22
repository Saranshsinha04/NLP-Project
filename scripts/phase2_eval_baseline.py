"""Evaluate zero-shot FLAN-T5 vs. baseline fine-tuned FLAN-T5 on Phase 2 sets."""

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


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")


def _compute_preliminary_claim_metrics(
    sources: list[str], predictions: list[str]
) -> dict[str, Any]:
    """Compare Stage A clinical claims extracted from source vs output text.

    Note: This is a Phase 2 preliminary lexical/ontology check; Phase 4 adds
    the independent Stage C NLI contradiction & unsupported claim verifier.
    """
    total_src_claims = 0
    covered_claims = 0
    matched_for_polarity = 0
    polarity_preserved = 0
    uncertain_src_matched = 0
    uncertainty_preserved = 0
    total_uncertain_src = 0

    for src, pred in zip(sources, predictions):
        src_claims = extract_claims(src).claims
        pred_claims = extract_claims(pred).claims
        pred_by_finding: dict[str, list[Any]] = {}
        for pc in pred_claims:
            pred_by_finding.setdefault(pc.canonical_finding, []).append(pc)

        for sc in src_claims:
            total_src_claims += 1
            is_uncertain_src = sc.certainty in ("possible", "uncertain")
            if is_uncertain_src:
                total_uncertain_src += 1

            candidates = pred_by_finding.get(sc.canonical_finding, [])
            if candidates:
                covered_claims += 1
                matched_for_polarity += 1
                if any(pc.polarity == sc.polarity for pc in candidates):
                    polarity_preserved += 1
                if is_uncertain_src:
                    uncertain_src_matched += 1
                    if any(pc.certainty in ("possible", "uncertain") for pc in candidates):
                        uncertainty_preserved += 1

    coverage = covered_claims / max(1, total_src_claims)
    omission_rate = 1.0 - coverage
    pol_pres = polarity_preserved / max(1, matched_for_polarity)
    unc_pres_matched = (
        uncertainty_preserved / uncertain_src_matched
        if uncertain_src_matched > 0
        else 0.0
    )
    unc_pres_all = (
        uncertainty_preserved / total_uncertain_src
        if total_uncertain_src > 0
        else 0.0
    )

    return {
        "total_source_claims": total_src_claims,
        "covered_source_claims": covered_claims,
        "claim_coverage": round(coverage, 4),
        "omission_rate": round(omission_rate, 4),
        "polarity_preservation_on_matched": round(pol_pres, 4),
        "total_uncertain_source_claims": total_uncertain_src,
        "uncertain_source_claims_matched": uncertain_src_matched,
        "uncertainty_preservation_on_matched": round(unc_pres_matched, 4),
        "uncertainty_preservation_overall": round(unc_pres_all, 4),
    }


def _evaluate_predictions(
    records: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    bert_model_type: str = "roberta-large",
) -> dict[str, Any]:
    sources = [r["source_report"] for r in records]
    refs = [r["target_text"] for r in records]
    preds = [p["simplified_text"] for p in predictions]
    latencies = [p["latency_ms"] for p in predictions]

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
    bert_f1 = float(f1_tensor.mean().item())

    fre_src = [compute_flesch_reading_ease(s) for s in sources]
    fre_pred = [compute_flesch_reading_ease(p) for p in preds]
    asl_src = [compute_avg_sentence_length(s) for s in sources]
    asl_pred = [compute_avg_sentence_length(p) for p in preds]

    claim_metrics = _compute_preliminary_claim_metrics(sources, preds)

    return {
        "num_examples": len(records),
        "rouge1": round(statistics.mean(r1_list), 4),
        "rouge2": round(statistics.mean(r2_list), 4),
        "rougeL": round(statistics.mean(rl_list), 4),
        "bertscore_f1": round(bert_f1, 4),
        "bertscore_model": bert_model_type,
        "avg_fre_source": round(statistics.mean(fre_src), 2),
        "avg_fre_output": round(statistics.mean(fre_pred), 2),
        "avg_fre_gain": round(statistics.mean(fre_pred) - statistics.mean(fre_src), 2),
        "avg_sent_len_source": round(statistics.mean(asl_src), 2),
        "avg_sent_len_output": round(statistics.mean(asl_pred), 2),
        "mean_latency_ms": round(statistics.mean(latencies), 2),
        "median_latency_ms": round(statistics.median(latencies), 2),
        "preliminary_claim_metrics": claim_metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Phase 2 baseline vs zero-shot.")
    parser.add_argument("--base-model", default="google/flan-t5-base")
    parser.add_argument(
        "--baseline-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "baseline_flan_t5",
    )
    parser.add_argument(
        "--test-file", type=Path, default=PROJECT_ROOT / "data" / "processed" / "test.jsonl"
    )
    parser.add_argument(
        "--audited-file",
        type=Path,
        default=PROJECT_ROOT / "data" / "curated" / "researcher_audited_eval.jsonl",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=PROJECT_ROOT / "results" / "phase2"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    test_records = _load_jsonl(args.test_file)
    audited_records = _load_jsonl(args.audited_file)

    eval_sets = {
        "test": test_records,
        "researcher_audited_50": audited_records,
    }
    models = {
        "zero_shot_flan_t5": args.base_model,
        "baseline_ft_flan_t5": args.baseline_checkpoint,
    }

    summary: dict[str, Any] = {
        "note": (
            "Preliminary claim metrics use Stage A extractor matching; "
            "independent Stage C NLI verification is added in Phase 4."
        ),
        "results": {},
    }
    csv_rows: list[dict[str, Any]] = []

    for model_label, model_ref in models.items():
        simplifier = SimplifierModel(model_ref, device="auto", max_source_len=512, max_new_tokens=192)
        summary["results"][model_label] = {}

        for split_label, records in eval_sets.items():
            preds = simplifier.simplify_batch(
                records, mode="baseline", batch_size=args.batch_size, num_beams=4
            )
            pred_out_rows = []
            for rec, pred in zip(records, preds):
                pred_out_rows.append(
                    {
                        "report_id": rec["report_id"],
                        "source_report": rec["source_report"],
                        "target_text": rec["target_text"],
                        "target_provenance": rec["target_provenance"],
                        "predicted_text": pred["simplified_text"],
                        "latency_ms": pred["latency_ms"],
                    }
                )
            pred_file_tag = "test" if split_label == "test" else "audited"
            pred_prefix = "zero_shot" if model_label == "zero_shot_flan_t5" else "baseline_ft"
            _write_jsonl(
                args.results_dir / f"{pred_prefix}_{pred_file_tag}_predictions.jsonl",
                pred_out_rows,
            )

            metrics = _evaluate_predictions(records, preds)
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
                    "uncertainty_preservation_matched": cm["uncertainty_preservation_on_matched"],
                    "avg_fre_source": metrics["avg_fre_source"],
                    "avg_fre_output": metrics["avg_fre_output"],
                    "avg_sent_len_output": metrics["avg_sent_len_output"],
                    "mean_latency_ms": metrics["mean_latency_ms"],
                }
            )

        del simplifier
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.results_dir / "phase2_baseline_metrics.json"
    csv_path = args.results_dir / "phase2_baseline_metrics.csv"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Saved Phase 2 evaluation metrics to {json_path} and {csv_path}")
    for row in csv_rows:
        print(
            f"  {row['model']} [{row['eval_split']}]: "
            f"R1={row['rouge1']:.4f} RL={row['rougeL']:.4f} BS={row['bertscore_f1']:.4f} "
            f"Cov={row['claim_coverage']:.4f} Pol={row['polarity_preservation']:.4f} "
            f"Unc={row['uncertainty_preservation_matched']:.4f} FRE={row['avg_fre_output']:.1f} "
            f"Lat={row['mean_latency_ms']:.1f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
