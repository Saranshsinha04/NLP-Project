"""Phase 4 complete evaluation: Stage C verification, RadGraph-schema F1, error analysis, and charts."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Configure local matplotlib cache before importing pyplot
_MPL_CACHE = PROJECT_ROOT / "results" / "phase4" / ".mplcache"
_MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from bert_score import score as bert_score_fn
from rouge_score import rouge_scorer

from src.claims.extractor import extract_claims
from src.data.weak_supervision import (
    compute_avg_sentence_length,
    compute_flesch_reading_ease,
)
from src.evaluation.radgraph_eval import RadGraphEvaluator
from src.verification.claim_verifier import ClaimVerifier
from src.verification.nli_verifier import NLIVerifier


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _evaluate_model_split(
    records: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    verifier: ClaimVerifier,
    rg_eval: RadGraphEvaluator,
    bert_model_type: str = "roberta-large",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pred_by_id = {row["report_id"]: row for row in pred_rows}
    ordered_preds = [pred_by_id[rec["report_id"]] for rec in records]

    sources = [r["source_report"] for r in records]
    refs = [r["target_text"] for r in records]
    preds = [p["predicted_text"] for p in ordered_preds]
    gen_latencies = [float(p["latency_ms"]) for p in ordered_preds]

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

    rg_vs_source = rg_eval.score_corpus(preds, sources)
    rg_vs_ref = rg_eval.score_corpus(preds, refs)

    fre_src = [compute_flesch_reading_ease(s) for s in sources]
    fre_pred = [compute_flesch_reading_ease(p) for p in preds]
    asl_src = [compute_avg_sentence_length(s) for s in sources]
    asl_pred = [compute_avg_sentence_length(p) for p in preds]

    # Run independent Stage C verification on every prediction
    total_src_claims = 0
    preserved_cnt = 0
    missing_cnt = 0
    pol_changed_cnt = 0
    cert_changed_cnt = 0
    inconclusive_cnt = 0
    unsupported_cnt = 0
    total_pred_claims = 0

    uncertain_src_total = 0
    uncertain_src_non_missing = 0
    uncertain_src_preserved = 0

    flagged_reports = 0
    reports_with_detected_errors = 0
    reports_inconclusive_only = 0
    cleanly_verified_reports = 0

    verify_latencies: list[float] = []
    report_details: list[dict[str, Any]] = []

    for rec, pred_txt in zip(records, preds):
        rep = verifier.verify(rec["source_report"], pred_txt)
        verify_latencies.append(rep.latency_ms)

        s = rep.summary
        total_src_claims += s.total_source_claims
        preserved_cnt += s.preserved_count
        missing_cnt += s.missing_count
        pol_changed_cnt += s.polarity_changed_count
        cert_changed_cnt += s.certainty_changed_count
        inconclusive_cnt += s.inconclusive_count
        unsupported_cnt += s.unsupported_count
        total_pred_claims += len(extract_claims(pred_txt).claims)

        for v in rep.verified_claims:
            if v.source_claim.certainty in ("possible", "uncertain"):
                uncertain_src_total += 1
                if v.status != "missing":
                    uncertain_src_non_missing += 1
                    if v.status == "preserved":
                        uncertain_src_preserved += 1

        has_hard_error = (
            s.missing_count > 0
            or s.polarity_changed_count > 0
            or s.certainty_changed_count > 0
            or s.unsupported_count > 0
        )
        if rep.needs_human_review:
            flagged_reports += 1
            if has_hard_error:
                reports_with_detected_errors += 1
            elif s.inconclusive_count > 0:
                reports_inconclusive_only += 1
        else:
            cleanly_verified_reports += 1

        report_details.append(
            {
                "report_id": rec["report_id"],
                "eval_stratum": rec.get("eval_stratum"),
                "source_report": rec["source_report"],
                "reference_text": rec["target_text"],
                "predicted_text": pred_txt,
                "verification_report": rep.model_dump(),
            }
        )

    non_missing = total_src_claims - missing_cnt
    coverage = non_missing / max(1, total_src_claims)
    omission_rate = missing_cnt / max(1, total_src_claims)
    pol_pres = (non_missing - pol_changed_cnt) / max(1, non_missing)
    contradiction_rate = pol_changed_cnt / max(1, total_src_claims)
    cert_shift_rate = cert_changed_cnt / max(1, total_src_claims)
    unc_pres_matched = (
        uncertain_src_preserved / uncertain_src_non_missing
        if uncertain_src_non_missing > 0
        else 0.0
    )
    unc_pres_overall = (
        uncertain_src_preserved / uncertain_src_total
        if uncertain_src_total > 0
        else 0.0
    )
    unsupported_rate = unsupported_cnt / max(1, total_pred_claims)
    n_examples = len(records)

    metrics = {
        "num_examples": n_examples,
        "text_quality": {
            "rouge1": round(statistics.mean(r1_list), 4),
            "rouge2": round(statistics.mean(r2_list), 4),
            "rougeL": round(statistics.mean(rl_list), 4),
            "bertscore_f1": round(float(f1_tensor.mean().item()), 4),
            "bertscore_model": bert_model_type,
        },
        "clinical_preservation": {
            "radgraph_schema_f1_vs_source": rg_vs_source["radgraph_schema_f1"],
            "radgraph_schema_precision_vs_source": rg_vs_source[
                "radgraph_schema_precision"
            ],
            "radgraph_schema_recall_vs_source": rg_vs_source["radgraph_schema_recall"],
            "radgraph_schema_f1_vs_ref": rg_vs_ref["radgraph_schema_f1"],
            "f1_radgraph_upstream": rg_vs_source["f1_radgraph_upstream"],
            "f1_radgraph_upstream_available": rg_vs_source[
                "f1_radgraph_upstream_available"
            ],
            "f1_radgraph_upstream_error": rg_vs_source["f1_radgraph_upstream_error"],
            "claim_coverage": round(coverage, 4),
            "strict_preserved_rate": round(
                preserved_cnt / max(1, total_src_claims), 4
            ),
            "polarity_preservation_rate": round(pol_pres, 4),
            "uncertainty_preservation_matched": round(unc_pres_matched, 4),
            "uncertainty_preservation_overall": round(unc_pres_overall, 4),
        },
        "reliability": {
            "total_source_claims": total_src_claims,
            "total_generated_claims": total_pred_claims,
            "preserved_count": preserved_cnt,
            "missing_count": missing_cnt,
            "polarity_changed_count": pol_changed_cnt,
            "certainty_changed_count": cert_changed_cnt,
            "inconclusive_count": inconclusive_cnt,
            "unsupported_count": unsupported_cnt,
            "omission_rate": round(omission_rate, 4),
            "contradiction_rate": round(contradiction_rate, 4),
            "certainty_shift_rate": round(cert_shift_rate, 4),
            "unsupported_claim_rate": round(unsupported_rate, 4),
            "human_review_report_flag_rate": round(flagged_reports / n_examples, 4),
            "flagged_reports_count": flagged_reports,
            "reports_with_detected_errors_count": reports_with_detected_errors,
            "reports_with_detected_errors_rate": round(
                reports_with_detected_errors / n_examples, 4
            ),
            "reports_inconclusive_only_count": reports_inconclusive_only,
            "reports_inconclusive_only_rate": round(
                reports_inconclusive_only / n_examples, 4
            ),
            "cleanly_verified_reports_count": cleanly_verified_reports,
            "cleanly_verified_reports_rate": round(
                cleanly_verified_reports / n_examples, 4
            ),
        },
        "readability": {
            "avg_fre_source": round(statistics.mean(fre_src), 2),
            "avg_fre_output": round(statistics.mean(fre_pred), 2),
            "avg_fre_gain": round(
                statistics.mean(fre_pred) - statistics.mean(fre_src), 2
            ),
            "avg_sent_len_source": round(statistics.mean(asl_src), 2),
            "avg_sent_len_output": round(statistics.mean(asl_pred), 2),
        },
        "efficiency": {
            "gen_mean_latency_ms": round(statistics.mean(gen_latencies), 2),
            "gen_median_latency_ms": round(statistics.median(gen_latencies), 2),
            "stage_c_verify_mean_latency_ms": round(
                statistics.mean(verify_latencies), 2
            ),
            "total_pipeline_mean_latency_ms": round(
                statistics.mean(gen_latencies) + statistics.mean(verify_latencies), 2
            ),
        },
    }
    return metrics, report_details


def _generate_charts(
    summary: dict[str, Any], stress_test_path: Path, figures_dir: Path
) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.size": 10,
        }
    )

    models = [
        ("zero_shot_flan_t5", "Zero-Shot"),
        ("baseline_ft_flan_t5", "Baseline FT"),
        ("ablation_findings_only_flan_t5", "Findings-Only"),
        ("proposed_claim_guided_flan_t5", "Claim-Guided"),
    ]
    colors = ["#94A3B8", "#2563EB", "#0EA5E9", "#0D9488"]
    saved_paths: list[str] = []

    def _grouped_bar(
        metric_specs: list[tuple[str, list[float]]],
        title: str,
        ylabel: str,
        out_name: str,
        ylim: tuple[float, float] | None = None,
    ) -> None:
        n_groups = len(metric_specs)
        n_bars = len(models)
        width = 0.19
        x = list(range(n_groups))

        fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
        for m_idx, (_, m_label) in enumerate(models):
            offsets = [xi + (m_idx - (n_bars - 1) / 2) * width for xi in x]
            vals = [spec[1][m_idx] for spec in metric_specs]
            bars = ax.bar(offsets, vals, width=width, label=m_label, color=colors[m_idx])
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.2f}" if (ylim and ylim[1] <= 1.2) else f"{h:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([spec[0] for spec in metric_specs])
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=12, fontweight="bold", color="#0F172A")
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        out_file = figures_dir / out_name
        fig.savefig(out_file)
        plt.close(fig)
        saved_paths.append(str(out_file))

    res = summary["results"]
    split_key = "test"

    # 1. Clinical preservation on test (n=313)
    _grouped_bar(
        [
            ("Claim Coverage", [res[m][split_key]["clinical_preservation"]["claim_coverage"] for m, _ in models]),
            ("Polarity Pres.", [res[m][split_key]["clinical_preservation"]["polarity_preservation_rate"] for m, _ in models]),
            ("Uncertainty Pres.", [res[m][split_key]["clinical_preservation"]["uncertainty_preservation_matched"] for m, _ in models]),
            ("RadGraph-Schema F1", [res[m][split_key]["clinical_preservation"]["radgraph_schema_f1_vs_source"] for m, _ in models]),
        ],
        title="Clinical Preservation Metrics on Held-Out Test Split (n=313, Stage C Audited)",
        ylabel="Score (0–1, Higher is Better)",
        out_name="model_comparison_clinical.png",
        ylim=(0.0, 1.12),
    )

    # 2. Reliability error rates on test (n=313)
    _grouped_bar(
        [
            ("Omission Rate", [res[m][split_key]["reliability"]["omission_rate"] for m, _ in models]),
            ("Contradiction Rate", [res[m][split_key]["reliability"]["contradiction_rate"] for m, _ in models]),
            ("Certainty Shift", [res[m][split_key]["reliability"]["certainty_shift_rate"] for m, _ in models]),
            ("Unsupported Rate", [res[m][split_key]["reliability"]["unsupported_claim_rate"] for m, _ in models]),
        ],
        title="Reliability Failure Rates on Held-Out Test Split (n=313, Lower is Better)",
        ylabel="Rate (0–1)",
        out_name="reliability_error_rates.png",
        ylim=(0.0, 0.80),
    )

    # 3. Text quality & readability on researcher_audited_50
    _grouped_bar(
        [
            ("ROUGE-1", [res[m]["researcher_audited_50"]["text_quality"]["rouge1"] for m, _ in models]),
            ("ROUGE-L", [res[m]["researcher_audited_50"]["text_quality"]["rougeL"] for m, _ in models]),
            ("BERTScore F1", [res[m]["researcher_audited_50"]["text_quality"]["bertscore_f1"] for m, _ in models]),
            ("FRE / 100", [res[m]["researcher_audited_50"]["readability"]["avg_fre_output"] / 100.0 for m, _ in models]),
        ],
        title="Text Quality & Normalized Readability on Researcher-Audited Eval Set (n=50)",
        ylabel="Score (FRE divided by 100)",
        out_name="model_comparison_text_and_readability.png",
        ylim=(-0.10, 1.08),
    )

    # 4. Stage C perturbation stress test vs surface similarity baselines
    if stress_test_path.is_file():
        st = json.loads(stress_test_path.read_text(encoding="utf-8"))["per_condition"]
        conds = [
            ("faithful", "Faithful\n(FP Rate ↓)"),
            ("polarity_flip", "Polarity Flip\n(Catch ↑)"),
            ("certainty_escalation", "Certainty Esc.\n(Catch ↑)"),
            ("omission", "Omission\n(Catch ↑)"),
            ("unsupported_hallucination", "Unsupported\n(Catch ↑)"),
        ]
        x = list(range(len(conds)))
        width = 0.26
        fig, ax = plt.subplots(figsize=(10.2, 4.9), dpi=160)
        sc_vals = [st[k]["stage_c_flag_rate"] for k, _ in conds]
        sim060_vals = [st[k]["sim_060_flag_rate"] for k, _ in conds]
        sim025_vals = [st[k]["sim_025_flag_rate"] for k, _ in conds]

        b1 = ax.bar([i - width for i in x], sc_vals, width=width, label="Stage C Verifier (Claim + NLI)", color="#0D9488")
        b2 = ax.bar(x, sim060_vals, width=width, label="Surface Similarity (<0.60)", color="#94A3B8")
        b3 = ax.bar([i + width for i in x], sim025_vals, width=width, label="Surface Similarity (<0.25)", color="#64748B")
        for bar in list(b1) + list(b2) + list(b3):
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in conds])
        ax.set_ylabel("Flagged Unsafe Rate (0–1)")
        ax.set_ylim(0.0, 1.24)
        ax.set_title("Stage C Verification vs. Surface Similarity on 250 Perturbation Cases", pad=12, fontweight="bold", color="#0F172A")
        ax.legend(loc="upper center", ncol=3, fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")
        fig.tight_layout()
        out_file = figures_dir / "stage_c_stress_test_comparison.png"
        fig.savefig(out_file)
        plt.close(fig)
        saved_paths.append(str(out_file))

    return saved_paths


def _select_error_analysis_examples(
    details_by_model: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Extract real illustrative error and verification examples from audited predictions."""
    examples: list[dict[str, Any]] = []
    used_tags: set[tuple[str, str]] = set()

    def _add(category: str, model_name: str, item: dict[str, Any]) -> None:
        key = (category, item["report_id"])
        if key in used_tags:
            return
        used_tags.add(key)
        examples.append(
            {
                "category": category,
                "model": model_name,
                "report_id": item["report_id"],
                "eval_stratum": item.get("eval_stratum"),
                "source_report": item["source_report"],
                "reference_text": item["reference_text"],
                "predicted_text": item["predicted_text"],
                "needs_human_review": item["verification_report"]["needs_human_review"],
                "review_reasons": item["verification_report"]["review_reasons"],
                "verified_claims": item["verification_report"]["verified_claims"],
                "unsupported_claims": item["verification_report"]["unsupported_claims"],
            }
        )

    # 1. Known critical failures on baseline/proposed audited predictions (e.g. 1702, 2430)
    for model_name in ("baseline_ft_flan_t5", "proposed_claim_guided_flan_t5"):
        by_id = {d["report_id"]: d for d in details_by_model[model_name]}
        if "1702" in by_id:
            _add("polarity_flip_caught_by_stage_c", model_name, by_id["1702"])
        if "2430" in by_id:
            _add("unsupported_or_anatomical_distortion_caught", model_name, by_id["2430"])

    # 2. First certainty shift, omission, inconclusive review, and clean pass on proposed model
    for item in details_by_model["proposed_claim_guided_flan_t5"]:
        statuses = {v["status"] for v in item["verification_report"]["verified_claims"]}
        if "certainty_changed" in statuses and len([e for e in examples if e["category"] == "certainty_shift_caught"]) < 1:
            _add("certainty_shift_caught", "proposed_claim_guided_flan_t5", item)
        if "missing" in statuses and len([e for e in examples if e["category"] == "omission_caught"]) < 1:
            _add("omission_caught", "proposed_claim_guided_flan_t5", item)
        if "inconclusive_human_review" in statuses and len([e for e in examples if e["category"] == "inconclusive_flagged_for_human_review"]) < 1:
            _add("inconclusive_flagged_for_human_review", "proposed_claim_guided_flan_t5", item)
        if not item["verification_report"]["needs_human_review"] and len([e for e in examples if e["category"] == "cleanly_verified_output"]) < 1:
            _add("cleanly_verified_output", "proposed_claim_guided_flan_t5", item)

    return examples


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full Phase 4 evaluation.")
    parser.add_argument(
        "--results-dir", type=Path, default=PROJECT_ROOT / "results" / "phase4"
    )
    args = parser.parse_args()

    smoke_path = args.results_dir / "phase4_runtime_smoke.json"
    try_rg_upstream = False
    if smoke_path.is_file():
        smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
        try_rg_upstream = bool(smoke.get("radgraph_smoke", {}).get("radgraph_runtime_compatible"))

    nli = NLIVerifier(model_name="cross-encoder/nli-deberta-v3-small", device="auto")
    rg_eval = RadGraphEvaluator(try_upstream=try_rg_upstream)
    if not try_rg_upstream and smoke_path.is_file():
        rg_eval.upstream_error = json.loads(smoke_path.read_text(encoding="utf-8"))["radgraph_smoke"]["error"]
    verifier = ClaimVerifier(nli)

    test_records = _load_jsonl(PROJECT_ROOT / "data" / "processed" / "test.jsonl")
    audited_records = _load_jsonl(
        PROJECT_ROOT / "data" / "curated" / "researcher_audited_eval.jsonl"
    )

    pred_files = {
        "zero_shot_flan_t5": {
            "test": PROJECT_ROOT / "results" / "phase2" / "zero_shot_test_predictions.jsonl",
            "researcher_audited_50": PROJECT_ROOT / "results" / "phase2" / "zero_shot_audited_predictions.jsonl",
        },
        "baseline_ft_flan_t5": {
            "test": PROJECT_ROOT / "results" / "phase2" / "baseline_ft_test_predictions.jsonl",
            "researcher_audited_50": PROJECT_ROOT / "results" / "phase2" / "baseline_ft_audited_predictions.jsonl",
        },
        "ablation_findings_only_flan_t5": {
            "test": PROJECT_ROOT / "results" / "phase3" / "ablation_findings_only_test_predictions.jsonl",
            "researcher_audited_50": PROJECT_ROOT / "results" / "phase3" / "ablation_findings_only_audited_predictions.jsonl",
        },
        "proposed_claim_guided_flan_t5": {
            "test": PROJECT_ROOT / "results" / "phase3" / "claim_guided_test_predictions.jsonl",
            "researcher_audited_50": PROJECT_ROOT / "results" / "phase3" / "claim_guided_audited_predictions.jsonl",
        },
    }

    eval_sets = {"test": test_records, "researcher_audited_50": audited_records}
    stress_test_path = args.results_dir / "stage_c_stress_test.json"
    stress_test_summary: dict[str, Any] | None = None
    if stress_test_path.is_file():
        st_raw = json.loads(stress_test_path.read_text(encoding="utf-8"))
        stress_test_summary = {
            "total_cases": st_raw.get("total_cases"),
            "overall_stage_c": st_raw.get("overall_stage_c"),
            "overall_similarity_lt_060": st_raw.get("overall_similarity_lt_060"),
            "overall_similarity_lt_025": st_raw.get("overall_similarity_lt_025"),
            "per_condition": st_raw.get("per_condition"),
        }

    summary: dict[str, Any] = {
        "verifier_model": nli.model_name,
        "radgraph_upstream_available": rg_eval.upstream_available,
        "radgraph_upstream_error": rg_eval.upstream_error,
        "stage_c_stress_test_summary": stress_test_summary,
        "results": {},
    }
    csv_rows: list[dict[str, Any]] = []
    audited_details_by_model: dict[str, list[dict[str, Any]]] = {}

    for model_label, split_paths in pred_files.items():
        summary["results"][model_label] = {}
        for split_label, records in eval_sets.items():
            pred_rows = _load_jsonl(split_paths[split_label])
            metrics, details = _evaluate_model_split(
                records, pred_rows, verifier, rg_eval
            )
            summary["results"][model_label][split_label] = metrics
            if split_label == "researcher_audited_50":
                audited_details_by_model[model_label] = details

            tq = metrics["text_quality"]
            cp = metrics["clinical_preservation"]
            rl = metrics["reliability"]
            rd = metrics["readability"]
            ef = metrics["efficiency"]
            csv_rows.append(
                {
                    "model": model_label,
                    "eval_split": split_label,
                    "num_examples": metrics["num_examples"],
                    "rouge1": tq["rouge1"],
                    "rouge2": tq["rouge2"],
                    "rougeL": tq["rougeL"],
                    "bertscore_f1": tq["bertscore_f1"],
                    "radgraph_schema_f1_vs_source": cp["radgraph_schema_f1_vs_source"],
                    "radgraph_schema_f1_vs_ref": cp["radgraph_schema_f1_vs_ref"],
                    "claim_coverage": cp["claim_coverage"],
                    "strict_preserved_rate": cp["strict_preserved_rate"],
                    "polarity_preservation_rate": cp["polarity_preservation_rate"],
                    "uncertainty_preservation_matched": cp["uncertainty_preservation_matched"],
                    "uncertainty_preservation_overall": cp["uncertainty_preservation_overall"],
                    "omission_rate": rl["omission_rate"],
                    "contradiction_rate": rl["contradiction_rate"],
                    "certainty_shift_rate": rl["certainty_shift_rate"],
                    "unsupported_claim_rate": rl["unsupported_claim_rate"],
                    "human_review_report_flag_rate": rl["human_review_report_flag_rate"],
                    "reports_with_detected_errors_rate": rl["reports_with_detected_errors_rate"],
                    "reports_inconclusive_only_rate": rl["reports_inconclusive_only_rate"],
                    "cleanly_verified_reports_rate": rl["cleanly_verified_reports_rate"],
                    "avg_fre_source": rd["avg_fre_source"],
                    "avg_fre_output": rd["avg_fre_output"],
                    "avg_sent_len_output": rd["avg_sent_len_output"],
                    "gen_mean_latency_ms": ef["gen_mean_latency_ms"],
                    "stage_c_verify_mean_latency_ms": ef["stage_c_verify_mean_latency_ms"],
                }
            )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "phase4_full_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (args.results_dir / "phase4_full_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    error_examples = _select_error_analysis_examples(audited_details_by_model)
    (args.results_dir / "phase4_error_analysis_examples.json").write_text(
        json.dumps(error_examples, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    chart_paths = _generate_charts(
        summary,
        stress_test_path,
        args.results_dir / "figures",
    )
    print(f"Saved Phase 4 full metrics, {len(error_examples)} error analysis examples, and {len(chart_paths)} charts.")
    for row in csv_rows:
        print(
            f"  {row['model']} [{row['eval_split']}]: "
            f"Cov={row['claim_coverage']:.4f} Strict={row['strict_preserved_rate']:.4f} "
            f"Pol={row['polarity_preservation_rate']:.4f} Contr={row['contradiction_rate']:.4f} "
            f"Unsup={row['unsupported_claim_rate']:.4f} UncM={row['uncertainty_preservation_matched']:.4f} "
            f"RG_F1={row['radgraph_schema_f1_vs_source']:.4f} "
            f"Flagged={row['human_review_report_flag_rate']:.4f} Clean={row['cleanly_verified_reports_rate']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
