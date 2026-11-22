"""Benchmark ClaimPreserve's Hybrid PDF + Local OCR Pipeline across real and synthetic test suites.

Evaluates:
1. Real regression PDF: tests/fixtures/CT-Sinus-Without-Contrast.pdf (CER, WER, 9/9 clinical recall)
2. Digitally generated native PDF (measurements, dates, polarity, uncertainty)
3. Clean scanned image-based PDF
4. Multi-page (2-page) scanned PDF with page traceability spans
5. Mixed digital + scanned 2-page hybrid PDF
6. Low-resolution compressed JPEG medical report
7. Degraded skewed & low-contrast noisy PNG medical report
8. Blank unreadable PDF verifying LOW-quality summarization block

Outputs structured JSON metrics to results/ocr/ocr_benchmark_results.json (never logs PHI).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.documents.metrics import (  # noqa: E402
    compute_cer,
    compute_wer,
    evaluate_required_clinical_phrases,
)
from src.documents.pipeline import HybridDocumentPipeline  # noqa: E402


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
        p = Path(candidate)
        if p.is_file():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def _render_text_image_bgr(
    lines: list[str],
    width: int = 1750,
    height: int = 1100,
    font_size: int = 34,
    bg_color: int = 252,
    fg_color: int = 18,
) -> np.ndarray:
    img = Image.new("L", (width, height), color=bg_color)
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)
    y = 90
    for ln in lines:
        if ln == "":
            y += int(font_size * 0.8)
            continue
        draw.text((90, y), ln, fill=fg_color, font=font)
        y += int(font_size * 1.65)
    gray = np.array(img, dtype=np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _image_to_pdf_page(doc: fitz.Document, img_bgr: np.ndarray, width_pt: float = 612, height_pt: float = 792) -> None:
    ok, encoded = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("Failed to encode synthetic benchmark image.")
    page = doc.new_page(width=width_pt, height=height_pt)
    page.insert_image(fitz.Rect(36, 36, width_pt - 36, height_pt - 36), stream=encoded.tobytes())


def _build_digital_pdf(lines: list[str]) -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    y = 72
    for ln in lines:
        if not ln:
            y += 14
            continue
        page.insert_text((54, y), ln, fontsize=11, fontname="helv")
        y += 18
    return doc.tobytes()


def _build_scanned_pdf_from_pages(pages_lines: list[list[str]]) -> bytes:
    doc = fitz.open()
    for p_lines in pages_lines:
        img = _render_text_image_bgr(p_lines)
        _image_to_pdf_page(doc, img)
    return doc.tobytes()


def _build_mixed_hybrid_pdf(page1_native_lines: list[str], page2_scan_lines: list[str]) -> bytes:
    doc = fitz.open()
    p1 = doc.new_page(width=612, height=792)
    y = 72
    for ln in page1_native_lines:
        if not ln:
            y += 14
            continue
        p1.insert_text((54, y), ln, fontsize=11, fontname="helv")
        y += 18
    p2_img = _render_text_image_bgr(page2_scan_lines)
    _image_to_pdf_page(doc, p2_img)
    return doc.tobytes()


def _build_blank_pdf() -> bytes:
    doc = fitz.open()
    doc.new_page(width=612, height=792)
    return doc.tobytes()


def run_benchmark() -> dict[str, Any]:
    pipeline = HybridDocumentPipeline()
    cases: list[dict[str, Any]] = []

    # 1. Real scanned CT Sinus regression PDF
    ct_path = PROJECT_ROOT / "tests" / "fixtures" / "CT-Sinus-Without-Contrast.pdf"
    ct_bytes = ct_path.read_bytes()
    ct_res = pipeline.process_document("bench_ct_sinus", ct_path.name, "pdf", ct_bytes)
    cases.append(
        {
            "case_id": "1_real_ct_sinus_scanned_pdf",
            "format": "pdf",
            "extraction_method": ct_res.extraction_method,
            "ocr_engine": ct_res.ocr_engine,
            "overall_quality": ct_res.overall_quality,
            "mean_ocr_confidence": ct_res.quality.mean_ocr_confidence,
            "total_pages": ct_res.total_pages,
            "sections_detected": list(ct_res.sections.keys()),
            "cer": compute_cer(ct_res.extracted_text, CT_SINUS_REFERENCE),
            "wer": compute_wer(ct_res.extracted_text, CT_SINUS_REFERENCE),
            "clinical_recall": evaluate_required_clinical_phrases(
                ct_res.extracted_text, CT_SINUS_REQUIRED
            ),
            "processing_time_ms": ct_res.processing_time_ms,
        }
    )

    # 2. Digitally generated PDF (native extraction + measurements + uncertainty)
    dig_lines = [
        "EXAM: CHEST RADIOGRAPH TWO VIEWS",
        "CLINICAL HISTORY: Dyspnea evaluated on 2026-10-14.",
        "FINDINGS: There is a 1.4 cm right upper lobe nodule.",
        "Mild cardiomegaly cannot be excluded. No pleural effusion is seen.",
        "IMPRESSION: 1.4 cm right upper lobe nodule; no pleural effusion.",
    ]
    dig_ref = "\n\n".join(dig_lines)
    dig_res = pipeline.process_document(
        "bench_digital_pdf", "digital_cxr.pdf", "pdf", _build_digital_pdf(dig_lines)
    )
    cases.append(
        {
            "case_id": "2_digital_native_pdf",
            "format": "pdf",
            "extraction_method": dig_res.extraction_method,
            "ocr_engine": dig_res.ocr_engine,
            "overall_quality": dig_res.overall_quality,
            "mean_ocr_confidence": dig_res.quality.mean_ocr_confidence,
            "total_pages": dig_res.total_pages,
            "sections_detected": list(dig_res.sections.keys()),
            "cer": compute_cer(dig_res.extracted_text, dig_ref),
            "wer": compute_wer(dig_res.extracted_text, dig_ref),
            "clinical_recall": evaluate_required_clinical_phrases(
                dig_res.extracted_text,
                [
                    ("date_2026_10_14", r"2026-10-14"),
                    ("measurement_1_4_cm", r"1\.4\s*cm"),
                    ("uncertainty_cue", r"cannot\s+be\s+excluded"),
                    ("negative_effusion", r"no\s+pleural\s+effusion"),
                ],
            ),
            "processing_time_ms": dig_res.processing_time_ms,
        }
    )

    # 3. Clean scanned PDF
    scan_lines = [
        "EXAM: CT CHEST WITH CONTRAST",
        "",
        "CLINICAL HISTORY: Follow-up evaluated 2025-11-08.",
        "",
        "FINDINGS: A 2.3 cm left lower lobe mass is suspicious for malignancy. No pneumothorax is seen.",
        "",
        "IMPRESSION: 2.3 cm left lower lobe lesion; no pneumothorax.",
    ]
    scan_ref = "\n\n".join([ln for ln in scan_lines if ln])
    scan_res = pipeline.process_document(
        "bench_scanned_pdf",
        "scanned_ct.pdf",
        "pdf",
        _build_scanned_pdf_from_pages([scan_lines]),
    )
    cases.append(
        {
            "case_id": "3_scanned_image_pdf",
            "format": "pdf",
            "extraction_method": scan_res.extraction_method,
            "ocr_engine": scan_res.ocr_engine,
            "overall_quality": scan_res.overall_quality,
            "mean_ocr_confidence": scan_res.quality.mean_ocr_confidence,
            "total_pages": scan_res.total_pages,
            "sections_detected": list(scan_res.sections.keys()),
            "cer": compute_cer(scan_res.extracted_text, scan_ref),
            "wer": compute_wer(scan_res.extracted_text, scan_ref),
            "clinical_recall": evaluate_required_clinical_phrases(
                scan_res.extracted_text,
                [
                    ("date_2025_11_08", r"2025-11-08"),
                    ("measurement_2_3_cm", r"2\.3\s*cm"),
                    ("uncertainty_suspicious", r"suspicious\s+for"),
                    ("negative_pneumothorax", r"no\s+pneumothorax"),
                ],
            ),
            "processing_time_ms": scan_res.processing_time_ms,
        }
    )

    # 4. Multi-page (2-page) scanned PDF
    mp_p1 = [
        "EXAM: CT ABDOMEN WITHOUT CONTRAST",
        "",
        "FINDINGS: The liver is normal in size. There is a 0.8 cm simple renal cyst.",
    ]
    mp_p2 = [
        "IMPRESSION: 0.8 cm simple renal cyst. No acute intra-abdominal abnormality.",
    ]
    mp_ref = "\n\n".join(mp_p1 + mp_p2)
    mp_res = pipeline.process_document(
        "bench_multipage_pdf",
        "multipage_scan.pdf",
        "pdf",
        _build_scanned_pdf_from_pages([mp_p1, mp_p2]),
    )
    cases.append(
        {
            "case_id": "4_multipage_scanned_pdf",
            "format": "pdf",
            "extraction_method": mp_res.extraction_method,
            "ocr_engine": mp_res.ocr_engine,
            "overall_quality": mp_res.overall_quality,
            "mean_ocr_confidence": mp_res.quality.mean_ocr_confidence,
            "total_pages": mp_res.total_pages,
            "page_char_ranges": [r.model_dump() for r in mp_res.page_char_ranges],
            "sections_detected": list(mp_res.sections.keys()),
            "cer": compute_cer(mp_res.extracted_text, mp_ref),
            "wer": compute_wer(mp_res.extracted_text, mp_ref),
            "clinical_recall": evaluate_required_clinical_phrases(
                mp_res.extracted_text,
                [
                    ("measurement_0_8_cm", r"0\.8\s*cm"),
                    ("renal_cyst", r"renal\s+cyst"),
                    ("negative_abnormality", r"no\s+acute\s+intra[\s-]?abdominal"),
                ],
            ),
            "processing_time_ms": mp_res.processing_time_ms,
        }
    )

    # 5. Mixed digital + scanned hybrid PDF
    mix_p1 = [
        "EXAM: CHEST CT COMPARISON",
        "FINDINGS: Right lower lobe consolidation has resolved since 2026-01-12.",
    ]
    mix_p2 = [
        "IMPRESSION: Resolved right lower lobe consolidation. No pleural effusion.",
    ]
    mix_ref = "\n\n".join(mix_p1 + mix_p2)
    mix_res = pipeline.process_document(
        "bench_hybrid_pdf",
        "mixed_hybrid.pdf",
        "pdf",
        _build_mixed_hybrid_pdf(mix_p1, mix_p2),
    )
    cases.append(
        {
            "case_id": "5_mixed_digital_and_scanned_hybrid_pdf",
            "format": "pdf",
            "extraction_method": mix_res.extraction_method,
            "page_methods": [p.method for p in mix_res.pages],
            "ocr_engine": mix_res.ocr_engine,
            "overall_quality": mix_res.overall_quality,
            "mean_ocr_confidence": mix_res.quality.mean_ocr_confidence,
            "total_pages": mix_res.total_pages,
            "sections_detected": list(mix_res.sections.keys()),
            "cer": compute_cer(mix_res.extracted_text, mix_ref),
            "wer": compute_wer(mix_res.extracted_text, mix_ref),
            "clinical_recall": evaluate_required_clinical_phrases(
                mix_res.extracted_text,
                [
                    ("date_2026_01_12", r"2026-01-12"),
                    ("resolved_consolidation", r"resolved"),
                    ("no_effusion", r"no\s+pleural\s+effusion"),
                ],
            ),
            "processing_time_ms": mix_res.processing_time_ms,
        }
    )

    # 6. Low-resolution JPEG image
    lowres_lines = [
        "FINDINGS: Lungs are hyperinflated.",
        "No focal consolidation or pneumothorax.",
        "IMPRESSION: Mild hyperinflation without acute cardiopulmonary process.",
    ]
    lowres_ref = "\n\n".join(lowres_lines)
    hi_img = _render_text_image_bgr(lowres_lines, width=1500, height=750, font_size=34)
    small_img = cv2.resize(hi_img, (750, 375), interpolation=cv2.INTER_AREA)
    ok_jpg, jpg_buf = cv2.imencode(".jpg", small_img, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
    assert ok_jpg
    jpg_res = pipeline.process_document("bench_lowres_jpg", "lowres_phone.jpg", "jpg", jpg_buf.tobytes())
    cases.append(
        {
            "case_id": "6_low_resolution_jpeg",
            "format": "jpg",
            "extraction_method": jpg_res.extraction_method,
            "ocr_engine": jpg_res.ocr_engine,
            "overall_quality": jpg_res.overall_quality,
            "mean_ocr_confidence": jpg_res.quality.mean_ocr_confidence,
            "warnings": jpg_res.warnings,
            "cer": compute_cer(jpg_res.extracted_text, lowres_ref),
            "wer": compute_wer(jpg_res.extracted_text, lowres_ref),
            "clinical_recall": evaluate_required_clinical_phrases(
                jpg_res.extracted_text,
                [
                    ("hyperinflated", r"hyperinflat"),
                    ("no_consolidation", r"no\s+focal\s+consolidation"),
                ],
            ),
            "processing_time_ms": jpg_res.processing_time_ms,
        }
    )

    # 7. Degraded skewed + low-contrast noisy PNG
    deg_lines = [
        "FINDINGS: Heart size is mildly enlarged.",
        "No large pleural effusion is seen.",
        "IMPRESSION: Mild cardiomegaly without acute edema.",
    ]
    deg_ref = "\n\n".join(deg_lines)
    deg_img = _render_text_image_bgr(deg_lines, width=1650, height=850, font_size=36, bg_color=185, fg_color=90)
    h, w = deg_img.shape[:2]
    rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 3.2, 1.0)
    deg_img = cv2.warpAffine(deg_img, rot, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(185, 185, 185))
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 8, size=deg_img.shape).astype(np.int16)
    deg_img = np.clip(deg_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    ok_png, png_buf = cv2.imencode(".png", deg_img)
    assert ok_png
    deg_res = pipeline.process_document("bench_degraded_png", "degraded_scan.png", "png", png_buf.tobytes())
    cases.append(
        {
            "case_id": "7_degraded_skewed_noisy_png",
            "format": "png",
            "extraction_method": deg_res.extraction_method,
            "ocr_engine": deg_res.ocr_engine,
            "overall_quality": deg_res.overall_quality,
            "mean_ocr_confidence": deg_res.quality.mean_ocr_confidence,
            "warnings": deg_res.warnings,
            "cer": compute_cer(deg_res.extracted_text, deg_ref),
            "wer": compute_wer(deg_res.extracted_text, deg_ref),
            "clinical_recall": evaluate_required_clinical_phrases(
                deg_res.extracted_text,
                [
                    ("mild_cardiomegaly", r"mildly\s+enlarged|mild\s+cardiomegaly"),
                    ("no_effusion", r"no\s+large\s+pleural\s+effusion"),
                ],
            ),
            "processing_time_ms": deg_res.processing_time_ms,
        }
    )

    # 8. Blank unreadable PDF -> LOW quality & summarization gate
    blank_res = pipeline.process_document("bench_blank_pdf", "blank.pdf", "pdf", _build_blank_pdf())
    cases.append(
        {
            "case_id": "8_blank_unreadable_pdf_gate",
            "format": "pdf",
            "extraction_method": blank_res.extraction_method,
            "overall_quality": blank_res.overall_quality,
            "blocks_auto_summarization": blank_res.blocks_auto_summarization,
            "requires_manual_review": blank_res.requires_manual_review,
            "blank_pages": blank_res.quality.blank_pages,
            "warnings": blank_res.warnings,
            "processing_time_ms": blank_res.processing_time_ms,
        }
    )

    summary = {
        "pipeline_engine": "Hybrid PyMuPDF + pdfplumber fallback + RapidOCR (PP-OCR ONNX) + optional Tesseract fallback",
        "total_cases": len(cases),
        "real_ct_sinus_cer": cases[0]["cer"],
        "real_ct_sinus_wer": cases[0]["wer"],
        "real_ct_sinus_clinical_recall": cases[0]["clinical_recall"]["recall_rate"],
        "low_quality_gate_triggered": cases[-1]["blocks_auto_summarization"],
        "cases": cases,
    }

    out_dir = PROJECT_ROOT / "results" / "ocr"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ocr_benchmark_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote OCR benchmark results -> {out_path}")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_benchmark()
