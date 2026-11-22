"""Phase 3 tests: compact claim prompt ordering, ablation/claim-guided checkpoints, and comparison outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.claims.extractor import extract_claims, format_claims_for_prompt
from src.models.prompts import build_claim_guided_prompt


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_compact_prompt_format_and_report_first_ordering() -> None:
    """Verify report precedes structured claims and compact formatting avoids bloat."""
    report = "FINDINGS: No focal consolidation. Mild cardiomegaly cannot be excluded."
    res = extract_claims(report)

    full_claims = format_claims_for_prompt(res.claims, mode="full")
    only_claims = format_claims_for_prompt(res.claims, mode="findings_only")

    assert "polarity: negative" in full_claims
    assert "certainty: uncertain" in full_claims
    assert "sev: mild" in full_claims
    assert "unspecified" not in full_claims

    assert "polarity:" not in only_claims
    assert "certainty:" not in only_claims

    prompt_full = build_claim_guided_prompt(report, full_claims, mode="full")
    assert prompt_full.index("Radiology Report:") < prompt_full.index(
        "Structured Clinical Claims to Preserve:"
    )

    prompt_only = build_claim_guided_prompt(report, only_claims, mode="findings_only")
    assert prompt_only.index("Radiology Report:") < prompt_only.index(
        "Clinical Findings Checklist:"
    )


def test_phase3_checkpoints_load_and_generate() -> None:
    """Verify both ablation and claim-guided checkpoints load and produce outputs."""
    from src.models.inference import SimplifierModel

    sample = "FINDINGS: No focal consolidation, pleural effusion, or pneumothorax. Mild cardiomegaly cannot be excluded."
    for ckpt_name, mode in (
        ("ablation_findings_only_flan_t5", "ablation_findings_only"),
        ("claim_guided_flan_t5", "claim_guided"),
    ):
        ckpt_dir = PROJECT_ROOT / "checkpoints" / ckpt_name
        assert ckpt_dir.is_dir(), f"Missing Phase 3 checkpoint: {ckpt_dir}"
        simplifier = SimplifierModel(
            ckpt_dir, device="auto", max_source_len=640, max_new_tokens=128
        )
        out = simplifier.simplify_report(sample, mode=mode)
        assert len(out["simplified_text"]) > 10
        assert out["latency_ms"] > 0.0
        assert "Radiology Report:" in out["prompt"]


def test_phase3_comparison_metrics_and_documentation() -> None:
    """Verify Phase 3 4-model comparison metrics, qualitative artifact, and docs."""
    metrics_json = PROJECT_ROOT / "results" / "phase3" / "phase3_comparison_metrics.json"
    metrics_csv = PROJECT_ROOT / "results" / "phase3" / "phase3_comparison_metrics.csv"
    qual_json = PROJECT_ROOT / "results" / "phase3" / "phase3_qualitative_examples.json"
    doc_path = PROJECT_ROOT / "docs" / "claim_guided_methodology.md"

    assert metrics_json.is_file()
    assert metrics_csv.is_file()
    assert qual_json.is_file()
    assert doc_path.is_file() and doc_path.stat().st_size > 500

    data = json.loads(metrics_json.read_text(encoding="utf-8"))
    expected_models = (
        "zero_shot_flan_t5",
        "baseline_ft_flan_t5",
        "ablation_findings_only_flan_t5",
        "proposed_claim_guided_flan_t5",
    )
    for model_key in expected_models:
        assert model_key in data["results"]
        for split_key in ("test", "researcher_audited_50"):
            block = data["results"][model_key][split_key]
            assert 0.0 <= block["rouge1"] <= 1.0
            assert 0.0 <= block["rougeL"] <= 1.0
            assert 0.0 <= block["bertscore_f1"] <= 1.0
            cm = block["preliminary_claim_metrics"]
            assert 0.0 <= cm["claim_coverage"] <= 1.0
            assert 0.0 <= cm["polarity_preservation_on_matched"] <= 1.0
            assert 0.0 <= cm["uncertainty_preservation_on_matched"] <= 1.0

    with metrics_csv.open("r", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 8

    qual_rows = json.loads(qual_json.read_text(encoding="utf-8"))
    assert len(qual_rows) >= 4
