"""Phase 2 verification tests: dataset anti-leakage, non-circularity, Stage A claims, and baseline."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from src.claims.extractor import extract_claims, format_claims_for_prompt
from src.claims.schema import ClaimExtractionResult
from src.data.dedup_and_split import verify_no_leakage
from src.data.weak_supervision import (
    compute_flesch_reading_ease,
    generate_weak_supervision_target,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# ---------------------------------------------------------------------------
# 1. Non-circularity & Dataset Anti-Leakage Tests
# ---------------------------------------------------------------------------


def test_weak_supervision_does_not_import_claims() -> None:
    """Verify Stage B weak supervision never imports Stage A claim extraction."""
    ws_path = PROJECT_ROOT / "src" / "data" / "weak_supervision.py"
    lex_path = PROJECT_ROOT / "src" / "data" / "radiology_lexicon.py"
    for path in (ws_path, lex_path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("src.claims"), (
                        f"Circular import found in {path}: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("src.claims"), (
                    f"Circular import found in {path}: {node.module}"
                )


def test_dataset_splits_leakage_free_and_provenance() -> None:
    """Verify train/val/test splits exist, are leakage-free, and preserve provenance."""
    train = _load_jsonl(PROJECT_ROOT / "data" / "processed" / "train.jsonl")
    val = _load_jsonl(PROJECT_ROOT / "data" / "processed" / "val.jsonl")
    test = _load_jsonl(PROJECT_ROOT / "data" / "processed" / "test.jsonl")

    assert len(train) > 100
    assert len(val) > 10
    assert len(test) > 10

    leakage = verify_no_leakage(train, val, test)
    assert leakage["leakage_free"] is True

    for split_name, rows in (("train", train), ("val", val), ("test", test)):
        for row in rows[:50]:
            assert row["split"] == split_name
            assert row["target_provenance"] == "weak_supervision_v1"
            assert row["source_report"]
            assert row["target_text"]


def test_researcher_audited_eval_subset_strictly_in_test_split() -> None:
    """Verify all 50 researcher-audited evaluation reports belong strictly to test."""
    train_ids = {r["report_id"] for r in _load_jsonl(PROJECT_ROOT / "data" / "processed" / "train.jsonl")}
    val_ids = {r["report_id"] for r in _load_jsonl(PROJECT_ROOT / "data" / "processed" / "val.jsonl")}
    test_ids = {r["report_id"] for r in _load_jsonl(PROJECT_ROOT / "data" / "processed" / "test.jsonl")}

    audited_path = PROJECT_ROOT / "data" / "curated" / "researcher_audited_eval.jsonl"
    assert audited_path.is_file()
    audited = _load_jsonl(audited_path)
    assert len(audited) == 50

    audited_ids = {r["report_id"] for r in audited}
    assert len(audited_ids) == 50
    assert audited_ids.issubset(test_ids)
    assert not (audited_ids & train_ids)
    assert not (audited_ids & val_ids)

    for row in audited:
        assert row["target_provenance"] == "researcher_audited_v1"
        assert row["target_text"]
        assert row["audit_notes"]


def test_weak_supervision_preserves_negation_and_improves_readability() -> None:
    """Verify weak supervision turns dense report jargon into simpler text safely."""
    res = generate_weak_supervision_target(
        clean_findings="No focal consolidation, pleural effusion, or pneumothorax. Mild cardiomegaly cannot be excluded.",
        clean_impression="Mild cardiomegaly cannot be excluded.",
        source_report="FINDINGS: No focal consolidation, pleural effusion, or pneumothorax. Mild cardiomegaly cannot be excluded.\nIMPRESSION: Mild cardiomegaly cannot be excluded.",
    )
    tgt = res["target_text"].lower()
    assert "no " in tgt
    assert "cannot be ruled out" in tgt
    assert "enlarged heart" in tgt
    assert compute_flesch_reading_ease(res["target_text"]) > res["fre_source"]


# ---------------------------------------------------------------------------
# 2. Stage A Clinical Claim Extractor Unit Tests (20+ clinical cases)
# ---------------------------------------------------------------------------


def test_stage_a_prompt_example_negative_and_uncertain() -> None:
    text = "No focal consolidation. Mild cardiomegaly cannot be excluded."
    res = extract_claims(text)
    assert len(res.claims) == 2

    c1, c2 = res.claims
    assert c1.canonical_finding == "focal consolidation"
    assert c1.polarity == "negative"
    assert c1.certainty == "definite"
    assert text[c1.char_start : c1.char_end] == c1.supporting_sentence

    assert c2.canonical_finding == "cardiomegaly"
    assert c2.polarity == "positive"
    assert c2.certainty == "uncertain"
    assert c2.severity == "mild"
    assert text[c2.char_start : c2.char_end] == c2.supporting_sentence


def test_stage_a_compound_shared_negation() -> None:
    text = "No focal consolidation, pleural effusion, or pneumothorax."
    res = extract_claims(text)
    found = {c.canonical_finding: c for c in res.claims}
    assert {"focal consolidation", "pleural effusion", "pneumothorax"}.issubset(found.keys())
    for key in ("focal consolidation", "pleural effusion", "pneumothorax"):
        assert found[key].polarity == "negative"
        assert found[key].certainty == "definite"


def test_stage_a_contrastive_clause_scope_boundary() -> None:
    text = "No pleural effusion, although mild bibasilar atelectasis may be present."
    res = extract_claims(text)
    by_name = {c.canonical_finding: c for c in res.claims}
    assert by_name["pleural effusion"].polarity == "negative"
    assert by_name["pleural effusion"].certainty == "definite"

    assert by_name["atelectasis"].polarity == "positive"
    assert by_name["atelectasis"].certainty == "possible"
    assert by_name["atelectasis"].severity == "mild"
    assert by_name["atelectasis"].anatomical_location == "bilateral lung bases"


@pytest.mark.parametrize(
    ("sentence", "expected_finding", "expected_polarity", "expected_certainty", "expected_loc", "expected_sev"),
    [
        ("Right lower lobe pneumonia.", "pneumonia / infiltrate", "positive", "definite", "right lower lobe", None),
        ("Small left pleural effusion.", "pleural effusion", "positive", "definite", "left lung / left side", "small"),
        ("Moderate pulmonary edema is seen.", "pulmonary edema", "positive", "definite", "lungs", "moderate"),
        ("Severe thoracic spine degenerative changes.", "degenerative spine changes", "positive", "definite", "thoracic spine", "severe"),
        ("Mild-to-moderate cardiomegaly.", "cardiomegaly", "positive", "definite", None, "mild-to-moderate"),
        ("Trace bilateral pleural effusions.", "pleural effusion", "positive", "definite", "bilateral", "minimal"),
        ("Possible left upper lobe nodule.", "pulmonary nodule", "positive", "possible", "left upper lobe", None),
        ("Airspace opacity in the lingula may represent infection.", "airspace opacity / disease", "positive", "possible", "lingula", None),
        ("Borderline enlargement of the heart.", "cardiomegaly", "positive", "uncertain", "heart / pericardium", None),
        ("Equivocal hilar lymphadenopathy.", "lymphadenopathy", "positive", "uncertain", "perihilar", None),
        ("Calcified granuloma in the right upper lobe.", "calcified granuloma", "positive", "definite", "right upper lobe", None),
        ("Aortic atherosclerotic calcification and tortuous thoracic aorta.", "aortic calcification", "positive", "definite", "thoracic aorta", None),
        ("Median sternotomy wires are intact.", "sternotomy wires", "positive", "definite", "chest bones / ribs", None),
        ("Left-sided pacemaker is in satisfactory position.", "pacemaker / defibrillator", "positive", "definite", "left lung / left side", None),
        ("Negative for acute cardiopulmonary abnormality.", "acute cardiopulmonary abnormality", "negative", "definite", None, None),
        ("Free of subdiaphragmatic free air.", "subdiaphragmatic free air", "negative", "definite", "diaphragm", None),
        ("Without acute rib fracture.", "rib / acute fracture", "negative", "definite", "chest bones / ribs", None),
        ("Lungs are clear bilaterally.", "normal / clear lungs", "positive", "definite", "bilateral", None),
        ("Cardiomediastinal silhouette is within normal limits.", "normal heart and mediastinal contour", "positive", "definite", "heart / pericardium", None),
        ("Osseous structures are intact.", "intact chest bones", "positive", "definite", "chest bones / ribs", None),
    ],
)
def test_stage_a_parametrized_clinical_cases(
    sentence: str,
    expected_finding: str,
    expected_polarity: str,
    expected_certainty: str,
    expected_loc: str | None,
    expected_sev: str | None,
) -> None:
    res = extract_claims(sentence)
    matches = [c for c in res.claims if c.canonical_finding == expected_finding]
    assert matches, f"Expected {expected_finding} in {res.claims}"
    claim = matches[0]
    assert claim.polarity == expected_polarity
    assert claim.certainty == expected_certainty
    if expected_loc is not None:
        assert claim.anatomical_location == expected_loc
    if expected_sev is not None:
        assert claim.severity == expected_sev
    assert sentence[claim.char_start : claim.char_end] == claim.supporting_sentence


def test_stage_a_sections_dedup_serialization_and_formatting() -> None:
    report = (
        "INDICATION: Cough and pneumonia rule out.\n"
        "COMPARISON: Chest x-ray from prior visit.\n"
        "FINDINGS: Lungs are clear. No pneumothorax. Mild cardiomegaly cannot be excluded.\n"
        "IMPRESSION: Mild cardiomegaly cannot be excluded. No pneumothorax."
    )
    res = extract_claims(report)
    # Must ignore INDICATION ("pneumonia") and deduplicate repeated IMPRESSION claims
    findings_set = {c.canonical_finding for c in res.claims}
    assert "pneumonia / infiltrate" not in findings_set
    assert len(res.claims) == 3

    for c in res.claims:
        assert report[c.char_start : c.char_end] == c.supporting_sentence

    # Pydantic JSON round-trip
    raw_json = res.model_dump_json()
    reloaded = ClaimExtractionResult.model_validate_json(raw_json)
    assert len(reloaded.claims) == 3

    full_txt = format_claims_for_prompt(res.claims, mode="full")
    only_txt = format_claims_for_prompt(res.claims, mode="findings_only")
    assert "polarity:" in full_txt and "certainty:" in full_txt
    assert "polarity:" not in only_txt and "certainty:" not in only_txt


# ---------------------------------------------------------------------------
# 3. Baseline Checkpoint & Phase 2 Metrics Artifacts Tests
# ---------------------------------------------------------------------------


def test_baseline_checkpoint_and_metrics_exist_and_generate() -> None:
    """Verify baseline checkpoint loads and Phase 2 metrics JSON/CSV are valid."""
    from src.models.inference import SimplifierModel

    ckpt_dir = PROJECT_ROOT / "checkpoints" / "baseline_flan_t5"
    metrics_json = PROJECT_ROOT / "results" / "phase2" / "phase2_baseline_metrics.json"
    metrics_csv = PROJECT_ROOT / "results" / "phase2" / "phase2_baseline_metrics.csv"

    assert ckpt_dir.is_dir(), f"Missing baseline checkpoint dir: {ckpt_dir}"
    assert metrics_json.is_file(), f"Missing metrics JSON: {metrics_json}"
    assert metrics_csv.is_file(), f"Missing metrics CSV: {metrics_csv}"

    metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
    for model_key in ("zero_shot_flan_t5", "baseline_ft_flan_t5"):
        assert model_key in metrics["results"]
        for split_key in ("test", "researcher_audited_50"):
            block = metrics["results"][model_key][split_key]
            assert 0.0 <= block["rouge1"] <= 1.0
            assert 0.0 <= block["rougeL"] <= 1.0
            assert 0.0 <= block["bertscore_f1"] <= 1.0
            assert block["mean_latency_ms"] > 0.0

    simplifier = SimplifierModel(ckpt_dir, device="auto", max_source_len=512, max_new_tokens=96)
    out = simplifier.simplify_report(
        "FINDINGS: No focal consolidation. Mild cardiomegaly cannot be excluded.",
        mode="baseline",
    )
    assert len(out["simplified_text"]) > 10
    assert out["latency_ms"] > 0.0
