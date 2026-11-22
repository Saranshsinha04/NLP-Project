"""Phase 4 tests: Stage A boundary fixes, independent Stage C NLI verification, and evaluation outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.claims.extractor import extract_claims
from src.evaluation.radgraph_eval import RadGraphEvaluator, compute_radgraph_schema_f1
from src.verification.claim_verifier import ClaimVerifier
from src.verification.nli_verifier import NLIVerifier
from src.verification.schema import DEFAULT_VERIFICATION_DISCLAIMER


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def verifier() -> ClaimVerifier:
    nli = NLIVerifier(model_name="cross-encoder/nli-deberta-v3-small", device="auto")
    return ClaimVerifier(nli)


def test_stage_a_clause_and_modifier_regressions() -> None:
    """Verify Stage A fixes for comma-clause negation, differential cues, and modifier scoping."""
    # Report 340 IMPRESSION & comma-separated negatives
    res_340 = extract_claims(
        "No focal alveolar consolidation, no definite pleural effusion seen.\n"
        "IMPRESSION: Cardiomegaly, no acute pulmonary findings"
    )
    by_key_340 = {c.canonical_finding: c for c in res_340.claims}
    assert by_key_340["focal consolidation"].polarity == "negative"
    assert by_key_340["pleural effusion"].polarity == "negative"
    assert by_key_340["cardiomegaly"].polarity == "positive"
    assert by_key_340["cardiomegaly"].certainty == "definite"

    # Report 867 differential diagnosis cue
    res_867 = extract_claims(
        "IMPRESSION: Bilateral hilar fullness may indicate pulmonary hypertension "
        "and clinical correlation is recommended, differential diagnosis reactive lymphadenopathy, metastatic disease."
    )
    lymph = [c for c in res_867.claims if c.canonical_finding == "lymphadenopathy"]
    assert len(lymph) == 1
    assert lymph[0].polarity == "positive"
    assert lymph[0].certainty == "uncertain"

    # Report 3905 post-positive "without" boundary
    res_3905 = extract_claims("Stable cardiomegaly without acute cardiopulmonary abnormality.")
    by_key_3905 = {c.canonical_finding: c for c in res_3905.claims}
    assert by_key_3905["cardiomegaly"].polarity == "positive"
    assert by_key_3905["cardiomegaly"].severity is None
    assert by_key_3905["cardiomegaly"].anatomical_location is None
    assert by_key_3905["acute cardiopulmonary abnormality"].polarity == "negative"

    # Report 124 severity scoping across "with"
    res_124 = extract_claims("Large left pleural effusion with minimal residual left lung aeration.")
    assert len(res_124.claims) == 1
    assert res_124.claims[0].canonical_finding == "pleural effusion"
    assert res_124.claims[0].severity == "large"
    assert res_124.claims[0].anatomical_location == "left lung / left side"

    # Report 925 anatomical/severity isolation across "with" and "superimposed on"
    res_925 = extract_claims(
        "Cardiomegaly with pulmonary edema superimposed on chronic interstitial lung changes."
    )
    by_key_925 = {c.canonical_finding: c for c in res_925.claims}
    assert by_key_925["cardiomegaly"].severity is None
    assert by_key_925["cardiomegaly"].anatomical_location is None
    assert by_key_925["pulmonary edema"].severity is None

    # Report 2223 extremity exclusion
    res_2223 = extract_claims("There are midfoot degenerative changes and plantar calcaneal enthesophyte.")
    assert all(c.canonical_finding != "degenerative spine changes" for c in res_2223.claims)


def test_stage_c_all_six_statuses_and_abstention_policy(verifier: ClaimVerifier) -> None:
    """Test real DeBERTa-v3 NLI Stage C verifier across all 6 statuses and abstention rules."""
    # 1. Preserved (including comma-enumerated negative list)
    rep_clean = verifier.verify(
        "FINDINGS: No focal consolidation or pleural effusion. Lungs are clear.",
        "There is no localized consolidation or fluid around the lungs. The lungs look clear.",
    )
    assert rep_clean.summary.preserved_count == 3
    assert not rep_clean.needs_human_review
    assert rep_clean.disclaimer == DEFAULT_VERIFICATION_DISCLAIMER
    assert all(v.status == "preserved" for v in rep_clean.verified_claims)

    # 2. Missing (omission)
    rep_miss = verifier.verify(
        "FINDINGS: Lungs are clear. Moderate cardiomegaly.",
        "The lungs look clear.",
    )
    miss_items = [v for v in rep_miss.verified_claims if v.source_claim.canonical_finding == "cardiomegaly"]
    assert len(miss_items) == 1
    assert miss_items[0].status == "missing"
    assert rep_miss.needs_human_review is True

    # 3. Polarity changed
    rep_pol = verifier.verify(
        "FINDINGS: No pleural effusion or pneumothorax.",
        "There is fluid around the lungs and a collapsed lung.",
    )
    pol_statuses = {v.status for v in rep_pol.verified_claims}
    assert "polarity_changed" in pol_statuses
    assert rep_pol.summary.polarity_changed_count == 2
    assert rep_pol.needs_human_review is True

    # 4. Certainty changed (escalation)
    rep_cert = verifier.verify(
        "FINDINGS: Mild cardiomegaly cannot be excluded.",
        "There is mild cardiomegaly.",
    )
    assert len(rep_cert.verified_claims) == 1
    assert rep_cert.verified_claims[0].status == "certainty_changed"
    assert rep_cert.needs_human_review is True

    # 5. Unsupported hallucination with source character offsets
    simp_unsup = "The lungs look clear. There is also a large collapsed lung."
    rep_unsup = verifier.verify("FINDINGS: Lungs are clear.", simp_unsup)
    assert len(rep_unsup.unsupported_claims) >= 1
    uc = rep_unsup.unsupported_claims[0]
    assert uc.status == "unsupported"
    assert uc.source_char_start is not None and uc.source_char_end is not None
    assert "Lungs are clear." in (uc.best_source_sentence or "")
    assert rep_unsup.needs_human_review is True

    # 6. High surface similarity does NOT auto-verify when NLI fails (inconclusive abstention)
    src_2430 = "Osteopenia and deformities, degenerative changes and scoliosis are present in the thoracic spine."
    bad_2430 = "Osteopenia and deformities, wear-and-tear changes and scoliosis are present in the upper part of the upper lung."
    rep_abst = verifier.verify(src_2430, bad_2430)
    scol = [v for v in rep_abst.verified_claims if v.source_claim.canonical_finding == "scoliosis"][0]
    assert scol.surface_similarity > 0.55
    assert scol.status == "inconclusive_human_review"
    assert scol.flagged_for_human_review is True
    assert scol.simplified_char_start is not None and scol.simplified_char_end is not None
    assert bad_2430[scol.simplified_char_start : scol.simplified_char_end] == scol.matched_simplified_sentence
    assert rep_abst.needs_human_review is True


def test_radgraph_schema_f1_evaluator() -> None:
    """Verify deterministic RadGraph-schema F1 behavior and evaluator contract."""
    identical = compute_radgraph_schema_f1(
        ["No focal consolidation. Cardiomegaly."],
        ["No focal consolidation. Cardiomegaly."],
    )
    assert identical["radgraph_schema_f1"] == 1.0

    pol_flipped = compute_radgraph_schema_f1(
        ["Focal consolidation present."],
        ["No focal consolidation."],
    )
    assert pol_flipped["radgraph_schema_f1"] == 0.0

    rg = RadGraphEvaluator(try_upstream=False)
    scored = rg.score_corpus(["The lungs look clear."], ["Lungs are clear."])
    assert scored["radgraph_schema_f1"] == 1.0
    assert scored["f1_radgraph_upstream_available"] is False


def test_phase4_deliverables_and_metrics_artifacts() -> None:
    """Check existence and schema validity of all Phase 4 artifacts and visualizations."""
    phase4_dir = PROJECT_ROOT / "results" / "phase4"
    smoke_path = phase4_dir / "phase4_runtime_smoke.json"
    stress_path = phase4_dir / "stage_c_stress_test.json"
    metrics_json = phase4_dir / "phase4_full_metrics.json"
    metrics_csv = phase4_dir / "phase4_full_metrics.csv"
    err_json = phase4_dir / "phase4_error_analysis_examples.json"
    doc_path = PROJECT_ROOT / "docs" / "evaluation_and_error_analysis.md"

    for p in (smoke_path, stress_path, metrics_json, metrics_csv, err_json, doc_path):
        assert p.is_file() and p.stat().st_size > 100, f"Missing or empty Phase 4 artifact: {p}"

    figures_dir = phase4_dir / "figures"
    for png_name in (
        "model_comparison_clinical.png",
        "reliability_error_rates.png",
        "model_comparison_text_and_readability.png",
        "stage_c_stress_test_comparison.png",
    ):
        png_path = figures_dir / png_name
        assert png_path.is_file() and png_path.stat().st_size > 10000, f"Missing chart: {png_path}"

    stress = json.loads(stress_path.read_text(encoding="utf-8"))
    assert stress["total_cases"] == 250
    assert stress["overall_stage_c"]["specificity_on_faithful"] > stress["overall_similarity_lt_060"]["specificity_on_faithful"]
    assert stress["overall_stage_c"]["specificity_on_faithful"] > stress["overall_similarity_lt_025"]["specificity_on_faithful"]

    full = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert full["verifier_model"] == "cross-encoder/nli-deberta-v3-small"
    for model_key in (
        "zero_shot_flan_t5",
        "baseline_ft_flan_t5",
        "ablation_findings_only_flan_t5",
        "proposed_claim_guided_flan_t5",
    ):
        assert model_key in full["results"]
        for split_key in ("test", "researcher_audited_50"):
            block = full["results"][model_key][split_key]
            for metric_name in (
                "claim_coverage",
                "polarity_preservation_rate",
                "uncertainty_preservation_matched",
                "radgraph_schema_f1_vs_source",
            ):
                val = block["clinical_preservation"][metric_name]
                assert 0.0 <= val <= 1.0

    with metrics_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8

    examples = json.loads(err_json.read_text(encoding="utf-8"))
    assert len(examples) >= 5
