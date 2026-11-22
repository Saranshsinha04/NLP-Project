"""Unit and FastAPI integration tests for ClaimPreserve Hybrid PDF/Image OCR Pipeline."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from src.api.config import APISettings
from src.api.main import create_app
from src.api.service import ClaimPreserveService
from src.claims.extractor import extract_claims
from src.data.weak_supervision import compute_flesch_reading_ease
from src.documents.metrics import (
    compute_cer,
    compute_wer,
    evaluate_required_clinical_phrases,
)
from src.documents.pipeline import HybridDocumentPipeline
from src.documents.validation import DocumentValidationError, validate_document_upload
from src.models.plain_english import (
    detect_clinical_domain,
    has_cross_domain_hallucination,
    simplify_to_everyday_english,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CT_SINUS_PDF = PROJECT_ROOT / "tests" / "fixtures" / "CT-Sinus-Without-Contrast.pdf"

CT_SINUS_REFERENCE = """EXAM: CT SINUS W/O CONTRAST

CLINICAL HISTORY: Sinusitis

INDICATIONS: Sinusitis.

PROCEDURE: Thin slice axial images through the paranasal sinuses were obtained and reconstructed in the coronal and sagittal planes.

FINDINGS: The maxillary sinuses show no mucosal thickening or fluid levels. The ostia appear bilaterally patent without obstruction or narrowing. The uncinate processes appear unremarkable.

Bilaterally the ethmoid air cells are unremarkable.

The anterior recess region shows no pathology. The frontal sinuses appear unremarkable and there is no disease in the hiatus semi-lunaris.

The posterior recess shows no pathology. The sphenoid sinuses are unremarkable.

The nasal cavity shows a midline nasal septum. The turbinates are unremarkable.

IMPRESSION: Unremarkable CT evaluation of the paranasal sinuses. No obstructive pathology is seen."""

CT_SINUS_REQUIRED = [
    ("ct_sinus_wo_contrast", r"ct\s*sinus.*contrast"),
    ("clinical_history_sinusitis", r"sinusitis"),
    ("maxillary_no_thickening_fluid", r"maxillary\s+sinuses.*no\s+mucosal\s+thickening.*fluid\s+levels"),
    ("ostia_patent", r"ostia.*patent.*(?:obstruction|narrowing)"),
    ("ethmoid_unremarkable", r"ethmoid\s+air\s+cells.*unremarkable"),
    ("frontal_unremarkable", r"frontal\s+sinuses.*unremarkable"),
    ("sphenoid_unremarkable", r"sphenoid\s+sinuses.*unremarkable"),
    ("midline_septum", r"midline\s+nasal\s+septum"),
    ("no_obstructive_pathology", r"no\s*obstructive\s+pathology"),
]


def _load_font(size: int = 34) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _render_scan_png_bytes(lines: list[str], width: int = 1750, height: int = 950) -> bytes:
    img = Image.new("L", (width, height), color=252)
    draw = ImageDraw.Draw(img)
    font = _load_font(34)
    y = 90
    for ln in lines:
        if ln == "":
            y += 28
            continue
        draw.text((90, y), ln, fill=18, font=font)
        y += 56
    arr = np.array(img, dtype=np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


def _make_digital_pdf(lines: list[str]) -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    y = 72
    for ln in lines:
        page.insert_text((54, y), ln, fontsize=11, fontname="helv")
        y += 18
    return doc.tobytes()


def _make_scanned_pdf(pages_lines: list[list[str]]) -> bytes:
    doc = fitz.open()
    for p_lines in pages_lines:
        png = _render_scan_png_bytes(p_lines)
        page = doc.new_page(width=612, height=792)
        page.insert_image(fitz.Rect(36, 36, 576, 756), stream=png)
    return doc.tobytes()


def _make_mixed_hybrid_pdf(page1_lines: list[str], page2_scan_lines: list[str]) -> bytes:
    doc = fitz.open()
    p1 = doc.new_page(width=612, height=792)
    y = 72
    for ln in page1_lines:
        p1.insert_text((54, y), ln, fontsize=11, fontname="helv")
        y += 18
    p2 = doc.new_page(width=612, height=792)
    p2.insert_image(fitz.Rect(36, 36, 576, 756), stream=_render_scan_png_bytes(page2_scan_lines))
    return doc.tobytes()


def _make_blank_pdf() -> bytes:
    doc = fitz.open()
    doc.new_page(width=612, height=792)
    return doc.tobytes()


def test_upload_magic_byte_validation_and_limits() -> None:
    pdf_kind, name = validate_document_upload("scan.pdf", "application/pdf", b"%PDF-1.4\n...", 1024)
    assert pdf_kind == "pdf" and name == "scan.pdf"

    png_kind, _ = validate_document_upload("photo.png", "image/png", b"\x89PNG\r\n\x1a\nxxxx", 1024)
    assert png_kind == "png"

    jpg_kind, _ = validate_document_upload("photo.jpg", "image/jpeg", b"\xff\xd8\xff\xe0xxxx", 1024)
    assert jpg_kind == "jpg"

    # Reject spoofed headers
    with pytest.raises(DocumentValidationError) as exc_pdf:
        validate_document_upload("fake.pdf", "application/pdf", b"not-a-pdf", 1024)
    assert exc_pdf.value.error == "invalid_pdf_header"

    with pytest.raises(DocumentValidationError) as exc_png:
        validate_document_upload("fake.png", "image/png", b"JFIF-fake", 1024)
    assert exc_png.value.error == "invalid_png_signature"

    with pytest.raises(DocumentValidationError) as exc_txt:
        validate_document_upload("binary.txt", "text/plain", b"%PDF-1.7\nspoof", 1024)
    assert exc_txt.value.error == "binary_in_txt"

    with pytest.raises(DocumentValidationError) as exc_big:
        validate_document_upload("big.txt", "text/plain", b"A" * 200, 100)
    assert exc_big.value.status_code == 413


def test_ct_sinus_real_scanned_pdf_extraction_and_claims() -> None:
    assert CT_SINUS_PDF.is_file()
    pipeline = HybridDocumentPipeline()
    res = pipeline.process_document(
        document_id="test_ct_sinus",
        filename=CT_SINUS_PDF.name,
        file_type="pdf",
        raw_bytes=CT_SINUS_PDF.read_bytes(),
    )
    assert res.total_pages == 1
    assert res.extraction_method == "ocr"
    assert res.pages[0].confidence is not None and res.pages[0].confidence >= 0.80
    for expected_sec in ("examination", "clinical_history", "indications", "procedure", "findings", "impression"):
        assert expected_sec in res.sections, f"Missing section: {expected_sec}"
    assert "AAeon" not in res.sections.get("impression", "")
    assert "footer_and_signatures" in res.administrative_metadata

    recall = evaluate_required_clinical_phrases(res.extracted_text, CT_SINUS_REQUIRED)
    assert recall["matched_count"] == 9, f"Missed phrases: {recall['missed']}"
    assert compute_cer(res.extracted_text, CT_SINUS_REFERENCE) <= 0.03
    assert compute_wer(res.extracted_text, CT_SINUS_REFERENCE) <= 0.12

    claims_res = extract_claims(res.extracted_text)
    keys = {(c.canonical_finding, c.polarity) for c in claims_res.claims}
    assert ("mucosal thickening", "negative") in keys
    assert ("sinus fluid levels", "negative") in keys
    assert ("patent sinus ostia", "positive") in keys
    assert ("midline nasal septum", "positive") in keys
    assert ("obstructive sinus pathology", "negative") in keys


def test_digital_native_pdf_extraction_high_quality() -> None:
    lines = [
        "EXAM: CHEST RADIOGRAPH",
        "CLINICAL HISTORY: Cough evaluated on 2026-10-14.",
        "FINDINGS: There is a 1.4 cm right upper lobe nodule.",
        "Mild cardiomegaly cannot be excluded. No pleural effusion is seen.",
        "IMPRESSION: 1.4 cm right upper lobe nodule; no pleural effusion.",
    ]
    pipeline = HybridDocumentPipeline()
    res = pipeline.process_document("test_dig", "dig.pdf", "pdf", _make_digital_pdf(lines))
    assert res.extraction_method == "native"
    assert res.overall_quality == "high"
    assert res.blocks_auto_summarization is False
    assert res.pages[0].method == "native_pymupdf"
    assert "1.4 cm" in res.extracted_text
    assert "2026-10-14" in res.extracted_text
    assert compute_cer(res.extracted_text, "\n\n".join(lines)) == 0.0
    assert compute_wer(res.extracted_text, "\n\n".join(lines)) == 0.0


def test_mixed_hybrid_multipage_and_page_traceability() -> None:
    p1_lines = [
        "EXAM: CHEST CT COMPARISON STUDY",
        "FINDINGS: Small left pleural effusion is present.",
        "The lungs remain otherwise well expanded.",
    ]
    p2_lines = [
        "IMPRESSION: Mild cardiomegaly without pneumothorax.",
    ]
    pipeline = HybridDocumentPipeline()
    res = pipeline.process_document(
        "test_mix",
        "mixed.pdf",
        "pdf",
        _make_mixed_hybrid_pdf(p1_lines, p2_lines),
    )
    assert res.total_pages == 2
    assert res.extraction_method == "hybrid"
    assert res.pages[0].method == "native_pymupdf"
    assert res.pages[1].method == "ocr"
    assert len(res.page_char_ranges) == 2

    # Verify ClaimPreserveService page-traceability mapper on extracted claims
    from src.documents.schemas import DocumentUploadMetadata
    from src.documents.store import StoredDocumentRecord

    rec = StoredDocumentRecord(
        document_id="test_mix",
        filename="mixed.pdf",
        file_type="pdf",
        mime_type="application/pdf",
        raw_bytes=b"",
        metadata=DocumentUploadMetadata(
            document_id="test_mix",
            filename="mixed.pdf",
            detected_file_type="pdf",
            mime_type="application/pdf",
            size_bytes=100,
            total_pages=2,
            has_embedded_text=True,
            has_large_images=True,
        ),
        extraction=res,
    )
    claims = extract_claims(res.extracted_text).claims
    ClaimPreserveService._attach_source_pages(claims, rec, res.extracted_text)
    pages_by_finding = {c.canonical_finding: c.source_page for c in claims}
    assert pages_by_finding.get("pleural effusion") == 1
    assert pages_by_finding.get("cardiomegaly") == 2


def test_blank_and_corrupted_pdfs_quality_gate() -> None:
    pipeline = HybridDocumentPipeline()
    blank_res = pipeline.process_document("test_blank", "blank.pdf", "pdf", _make_blank_pdf())
    assert blank_res.overall_quality == "low"
    assert blank_res.blocks_auto_summarization is True
    assert blank_res.requires_manual_review is True
    assert blank_res.quality.blank_pages == [1]

    with pytest.raises(DocumentValidationError) as exc:
        pipeline.inspect_bytes(b"%PDF-1.4\ncorrupted-garbage", "pdf")
    assert exc.value.error == "corrupted_pdf"


@pytest.fixture(scope="module")
def client() -> TestClient:
    app = create_app(settings=APISettings())
    with TestClient(app) as tc:
        yield tc


def test_api_document_upload_extract_review_and_reprocess(client: TestClient) -> None:
    up_res = client.post(
        "/api/documents/upload",
        files={"file": (CT_SINUS_PDF.name, CT_SINUS_PDF.read_bytes(), "application/pdf")},
    )
    assert up_res.status_code == 200
    up_data = up_res.json()
    doc_id = up_data["document_id"]
    assert up_data["detected_file_type"] == "pdf"
    assert up_data["total_pages"] == 1

    ext_res = client.post(
        "/api/documents/extract",
        json={"document_id": doc_id, "preprocessing_profile": "standard", "background": False},
    )
    assert ext_res.status_code == 200
    ext_data = ext_res.json()
    assert ext_data["extraction_method"] == "ocr"
    assert "findings" in ext_data["sections"]
    assert "impression" in ext_data["sections"]
    assert len(ext_data["stages"]) == 6

    st_res = client.get(f"/api/documents/{doc_id}/status")
    assert st_res.status_code == 200
    assert st_res.json()["extraction"]["document_id"] == doc_id

    rev_res = client.post(
        "/api/documents/review",
        json={"document_id": doc_id, "reviewed_text": ext_data["extracted_text"], "confirm_summary": True},
    )
    assert rev_res.status_code == 200
    assert rev_res.json()["document_status"] == "reviewed"
    assert rev_res.json()["blocks_auto_summarization"] is False

    rep_res = client.post(
        "/api/documents/reprocess",
        json={"document_id": doc_id, "preprocessing_profile": "adaptive_threshold", "force_ocr": True},
    )
    assert rep_res.status_code == 200
    assert rep_res.json()["preprocessing_profile"] == "adaptive_threshold"


def test_api_low_quality_gate_blocks_until_reviewed_and_preserves_page(client: TestClient) -> None:
    blank_up = client.post(
        "/api/documents/upload",
        files={"file": ("blank.pdf", _make_blank_pdf(), "application/pdf")},
    )
    assert blank_up.status_code == 200
    doc_id = blank_up.json()["document_id"]

    blank_ext = client.post(
        "/api/documents/extract",
        json={"document_id": doc_id, "background": False},
    )
    assert blank_ext.status_code == 200
    assert blank_ext.json()["overall_quality"] == "low"
    assert blank_ext.json()["blocks_auto_summarization"] is True

    # Summarization must be blocked (HTTP 409) until reviewed
    blocked = client.post(
        "/api/reports/simplify",
        json={
            "report_text": "FINDINGS: Lungs are clear. No pleural effusion.",
            "model_mode": "claim_guided",
            "document_id": doc_id,
            "confirm_review": False,
        },
    )
    assert blocked.status_code == 409
    assert blocked.json()["error"] == "extraction_review_required"

    # Confirm user review
    reviewed_text = "FINDINGS: Lungs are clear. No pleural effusion.\nIMPRESSION: Normal chest radiograph."
    rev = client.post(
        "/api/documents/review",
        json={"document_id": doc_id, "reviewed_text": reviewed_text, "confirm_summary": True},
    )
    assert rev.status_code == 200

    # Now simplification succeeds and carries page traceability
    ok_res = client.post(
        "/api/reports/simplify",
        json={
            "report_text": reviewed_text,
            "model_mode": "claim_guided",
            "document_id": doc_id,
        },
    )
    assert ok_res.status_code == 200
    ok_data = ok_res.json()
    assert ok_data["document_id"] == doc_id
    assert len(ok_data["extracted_claims"]["claims"]) >= 2
    assert all(c["source_page"] == 1 for c in ok_data["extracted_claims"]["claims"])
    assert all(
        v["source_claim"]["source_page"] == 1
        for v in ok_data["verification"]["verified_claims"]
    )


def test_api_image_background_extraction_and_legacy_scanned_upload(client: TestClient) -> None:
    png_bytes = _render_scan_png_bytes(
        [
            "FINDINGS: Lungs are clear. No pleural effusion.",
            "IMPRESSION: No acute cardiopulmonary disease.",
        ]
    )
    up = client.post(
        "/api/documents/upload",
        files={"file": ("report_photo.png", png_bytes, "image/png")},
    )
    assert up.status_code == 200
    doc_id = up.json()["document_id"]

    bg = client.post(
        "/api/documents/extract",
        json={"document_id": doc_id, "background": True},
    )
    assert bg.status_code == 202

    ext_data = None
    for _ in range(40):
        st = client.get(f"/api/documents/{doc_id}/status")
        assert st.status_code == 200
        body = st.json()
        if body["extraction"] is not None:
            ext_data = body["extraction"]
            break
        time.sleep(0.25)

    assert ext_data is not None
    assert "pleural effusion" in ext_data["extracted_text"].lower()

    # Legacy /api/reports/upload should also now recover scanned PDFs via hybrid fallback
    leg = client.post(
        "/api/reports/upload",
        files={"file": (CT_SINUS_PDF.name, CT_SINUS_PDF.read_bytes(), "application/pdf")},
    )
    assert leg.status_code == 200
    assert "paranasal sinuses" in leg.json()["extracted_text"].lower()


def test_plain_english_sinus_ct_no_cross_domain_hallucination() -> None:
    pipeline = HybridDocumentPipeline()
    res = pipeline.process_document(
        "test_ct_plain",
        CT_SINUS_PDF.name,
        "pdf",
        CT_SINUS_PDF.read_bytes(),
    )
    domain = detect_clinical_domain(res.extracted_text)
    assert domain == "sinus_ent"
    out = simplify_to_everyday_english(res.extracted_text, domain=domain)
    plain = out["simplified_text"]
    assert has_cross_domain_hallucination(res.extracted_text, plain, domain) is False
    low = plain.lower()
    for forbidden in ("around the lungs", "chest artery", "breathing muscle", "theorems", "partial collapse", "coronal and sagittal planes"):
        assert forbidden not in low
    assert "cheek sinuses" in low
    assert "forehead sinuses" in low
    assert "no blockage" in low
    assert compute_flesch_reading_ease(plain) > compute_flesch_reading_ease(res.extracted_text)


def test_api_ct_sinus_end_to_end_plain_english_and_verification(client: TestClient) -> None:
    up = client.post(
        "/api/documents/upload",
        files={"file": (CT_SINUS_PDF.name, CT_SINUS_PDF.read_bytes(), "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["document_id"]

    ext = client.post(
        "/api/documents/extract",
        json={"document_id": doc_id, "background": False},
    )
    assert ext.status_code == 200
    extracted_text = ext.json()["extracted_text"]

    simp = client.post(
        "/api/reports/simplify",
        json={
            "report_text": extracted_text,
            "model_mode": "claim_guided",
            "document_id": doc_id,
        },
    )
    assert simp.status_code == 200
    data = simp.json()
    assert data["detected_domain"] == "sinus_ent"
    assert data["simplification_strategy"].startswith("domain_guarded_plain_english")
    low = data["simplified_report"].lower()
    for forbidden in ("around the lungs", "chest artery", "breathing muscle", "theorems", "partial collapse"):
        assert forbidden not in low
    summary = data["verification"]["summary"]
    assert summary["polarity_changed_count"] == 0
    assert summary["unsupported_count"] == 0
    assert summary["preserved_count"] == summary["total_source_claims"]
    assert data["verification"]["needs_human_review"] is False

