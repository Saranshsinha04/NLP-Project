"""Hybrid page-level PDF text extraction and local OCR document pipeline."""

from __future__ import annotations

import io
import logging
import re
import time
from typing import Callable

import cv2
import numpy as np
import pymupdf as fitz

from src.documents.ocr_engine import OCREngineManager
from src.documents.quality_assessor import assess_extraction_quality
from src.documents.schemas import (
    DocumentExtractionResponse,
    DocumentMethod,
    DocumentProcessingStage,
    DocumentStatus,
    FileKind,
    PageExtractionResult,
    PreprocessingProfile,
)
from src.documents.section_parser import (
    is_boilerplate_or_decorative,
    parse_radiology_structure,
)
from src.documents.store import default_processing_stages
from src.documents.validation import DocumentValidationError


logger = logging.getLogger("ClaimPreserveDocumentPipeline")

StageCallback = Callable[[int, str, str | None], None]


def _normalize_text(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _count_substantive_chars(text: str) -> int:
    """Count alphanumeric characters outside boilerplate footer/tilde lines."""
    lines = [
        ln
        for ln in text.splitlines()
        if ln.strip() and not is_boilerplate_or_decorative(ln)
    ]
    joined = "\n".join(lines)
    return len(re.sub(r"[^A-Za-z0-9]", "", joined))


def _page_image_coverage(page: fitz.Page) -> float:
    """Compute unique raster image bbox coverage ratio on a PyMuPDF PDF page."""
    rect = page.rect
    page_area = max(1.0, float(rect.width * rect.height))
    seen_rects: list[tuple[float, float, float, float]] = []
    covered = 0.0
    for info in page.get_image_info(xrefs=True):
        bbox = info.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        x0 = max(float(rect.x0), float(bbox[0]))
        y0 = max(float(rect.y0), float(bbox[1]))
        x1 = min(float(rect.x1), float(bbox[2]))
        y1 = min(float(rect.y1), float(bbox[3]))
        if x1 <= x0 or y1 <= y0:
            continue
        rounded = (round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1))
        if rounded in seen_rects:
            continue
        seen_rects.append(rounded)
        covered += (x1 - x0) * (y1 - y0)
    return round(min(1.0, covered / page_area), 4)


def _extract_native_pdfplumber_fallback(raw_bytes: bytes, page_index: int) -> str:
    """Optional pdfplumber fallback if PyMuPDF native text extraction misses a page."""
    try:
        import pdfplumber  # noqa: PLC0415

        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            if page_index < len(pdf.pages):
                return (pdf.pages[page_index].extract_text() or "").strip()
    except Exception:  # noqa: BLE001
        return ""
    return ""


def _render_fitz_page_bgr(page: fitz.Page, dpi: int = 300) -> np.ndarray:
    """Render a PDF page to an RGB->BGR numpy array at the requested DPI."""
    scale = float(dpi) / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    if pix.n == 1:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


class HybridDocumentPipeline:
    """Inspects PDFs/images per page, routes native vs OCR cleanly, and scores quality."""

    def __init__(self, ocr_manager: OCREngineManager | None = None) -> None:
        self.ocr = ocr_manager or OCREngineManager()

    def inspect_bytes(
        self, raw_bytes: bytes, file_type: FileKind
    ) -> tuple[int, bool, bool]:
        """Inspect page count, embedded text presence, and large raster scan presence."""
        if file_type == "txt":
            return 1, True, False
        if file_type in {"jpg", "jpeg", "png"}:
            arr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if arr is None or arr.size == 0:
                raise DocumentValidationError(
                    status_code=400,
                    error="corrupted_image",
                    detail=f"Could not decode {file_type.upper()} image file.",
                )
            return 1, False, True

        try:
            doc = fitz.open(stream=raw_bytes, filetype="pdf")
        except Exception as exc:  # noqa: BLE001
            raise DocumentValidationError(
                status_code=400,
                error="corrupted_pdf",
                detail=f"Could not open PDF document: {type(exc).__name__}",
            ) from exc

        try:
            if doc.is_encrypted:
                raise DocumentValidationError(
                    status_code=400,
                    error="encrypted_pdf",
                    detail="Password-protected PDF files cannot be inspected automatically.",
                )
            total_pages = len(doc)
            if total_pages == 0:
                raise DocumentValidationError(
                    status_code=400,
                    error="empty_pdf",
                    detail="PDF contains 0 pages.",
                )
            has_text = False
            has_large_img = False
            for page in doc:
                if _count_substantive_chars(page.get_text("text") or "") >= 40:
                    has_text = True
                if _page_image_coverage(page) >= 0.15:
                    has_large_img = True
            return total_pages, has_text, has_large_img
        finally:
            doc.close()

    def process_document(
        self,
        document_id: str,
        filename: str,
        file_type: FileKind,
        raw_bytes: bytes,
        profile: PreprocessingProfile = "standard",
        force_ocr: bool = False,
        on_stage: StageCallback | None = None,
    ) -> DocumentExtractionResponse:
        """Execute full 6-stage document inspection, hybrid extraction, section parsing, and QA."""
        t0 = time.perf_counter()
        stages: list[DocumentProcessingStage] = default_processing_stages()

        def _stage(step: int, status: str, detail: str | None = None) -> None:
            for s in stages:
                if s.step == step:
                    s.status = status  # type: ignore[assignment]
                    if detail is not None:
                        s.detail = detail
                    break
            if on_stage is not None:
                on_stage(step, status, detail)

        # Stage 1: Reading document
        _stage(1, "running", f"Reading {filename} ({len(raw_bytes)} bytes)")
        _stage(1, "completed", f"Loaded {file_type.upper()} document ({len(raw_bytes)} bytes)")

        # Stage 2: Inspecting structure
        _stage(2, "running", "Analyzing pages and embedded content")
        total_pages, _, _ = self.inspect_bytes(raw_bytes, file_type)
        _stage(2, "completed", f"Detected {total_pages} page(s)")

        pages: list[PageExtractionResult] = []
        used_engines: set[str] = set()
        used_native = False
        used_ocr = False

        if file_type == "txt":
            _stage(3, "running", "Decoding plain-text document")
            try:
                decoded = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                decoded = raw_bytes.decode("latin-1")
            cleaned = _normalize_text(decoded)
            _stage(3, "completed", f"Extracted {len(cleaned)} text characters")
            _stage(4, "skipped", "Plain-text input does not require OCR")
            words = len(re.findall(r"[A-Za-z0-9]+", cleaned))
            pages.append(
                PageExtractionResult(
                    page_number=1,
                    method="text",
                    engine="utf8_text_decoder",
                    confidence=None,
                    confidence_source="direct_plain_text",
                    status="success" if cleaned else "blank",
                    char_count=len(cleaned),
                    word_count=words,
                    native_char_count=len(cleaned),
                    image_coverage_ratio=0.0,
                    extracted_text=cleaned,
                    warnings=[] if cleaned else ["Uploaded text file is empty."],
                )
            )
            doc_method: DocumentMethod = "text"

        elif file_type in {"jpg", "jpeg", "png"}:
            _stage(3, "skipped", f"Image upload ({file_type.upper()}) has no embedded PDF text")
            _stage(4, "running", f"Running local OCR ({profile})")
            img_bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise DocumentValidationError(
                    status_code=400,
                    error="corrupted_image",
                    detail="Unable to decode uploaded image.",
                )
            ocr_out = self.ocr.run_ocr(img_bgr, profile=profile, allow_fallback=True)
            used_ocr = True
            used_engines.add(ocr_out.engine)
            cleaned = _normalize_text(ocr_out.text)
            words = len(re.findall(r"[A-Za-z0-9]+", cleaned))
            status = (
                "blank"
                if words < 5
                else ("warning" if (ocr_out.confidence or 0.0) < 0.78 or ocr_out.warnings else "success")
            )
            pages.append(
                PageExtractionResult(
                    page_number=1,
                    method="ocr",
                    engine=ocr_out.engine,
                    confidence=ocr_out.confidence,
                    confidence_source=ocr_out.confidence_source,
                    status=status,  # type: ignore[arg-type]
                    char_count=len(cleaned),
                    word_count=words,
                    native_char_count=0,
                    image_coverage_ratio=1.0,
                    image_quality=ocr_out.image_quality,
                    extracted_text=cleaned,
                    warnings=ocr_out.warnings,
                )
            )
            _stage(4, "completed", f"OCR recovered {words} words ({ocr_out.engine})")
            doc_method = "ocr"

        else:
            # Hybrid PDF page-by-page handling (PyMuPDF native -> pdfplumber fallback -> 300/400 DPI OCR)
            _stage(3, "running", f"Inspecting {total_pages} PDF page(s) for selectable text")
            doc = fitz.open(stream=raw_bytes, filetype="pdf")
            page_plans: list[tuple[int, str, float, int]] = []
            try:
                for idx in range(len(doc)):
                    page = doc[idx]
                    native_raw = _normalize_text(page.get_text("text") or "")
                    native_engine = "native_pymupdf"
                    if not native_raw:
                        fb = _extract_native_pdfplumber_fallback(raw_bytes, idx)
                        if fb:
                            native_raw = _normalize_text(fb)
                            native_engine = "native_pdfplumber"
                    sub_chars = _count_substantive_chars(native_raw)
                    img_cov = _page_image_coverage(page)
                    cid_noise = len(re.findall(r"\ufffd|\(cid:\d+\)", native_raw))
                    page_plans.append((idx, native_raw, img_cov, sub_chars, native_engine, cid_noise))  # type: ignore[arg-type]

                ocr_needed_count = 0
                native_kept_count = 0
                for p_info in page_plans:
                    _, _, img_cov, sub_chars, _, cid_noise = p_info  # type: ignore[misc]
                    needs_ocr = (
                        force_ocr
                        or sub_chars < 60
                        or (img_cov >= 0.15 and sub_chars < 350)
                        or cid_noise >= 5
                    )
                    if needs_ocr:
                        ocr_needed_count += 1
                    else:
                        native_kept_count += 1

                _stage(
                    3,
                    "completed",
                    f"{native_kept_count} native page(s), {ocr_needed_count} page(s) queued for OCR",
                )

                if ocr_needed_count > 0:
                    _stage(4, "running", f"Running local OCR on {ocr_needed_count} PDF page(s)")
                else:
                    _stage(4, "skipped", "All pages contained complete native digital text")

                dpi = 400 if profile == "high_dpi_400" else 300
                for p_info in page_plans:
                    idx, native_raw, img_cov, sub_chars, native_engine, cid_noise = p_info  # type: ignore[misc]
                    page_num = idx + 1
                    needs_ocr = (
                        force_ocr
                        or sub_chars < 60
                        or (img_cov >= 0.15 and sub_chars < 350)
                        or cid_noise >= 5
                    )
                    if not needs_ocr:
                        used_native = True
                        used_engines.add(native_engine)
                        words = len(re.findall(r"[A-Za-z0-9]+", native_raw))
                        pages.append(
                            PageExtractionResult(
                                page_number=page_num,
                                method="native_pdfplumber"
                                if native_engine == "native_pdfplumber"
                                else "native_pymupdf",
                                engine=native_engine,
                                confidence=None,
                                confidence_source="native_embedded_pdf_text",
                                status="success" if words >= 5 else "blank",
                                char_count=len(native_raw),
                                word_count=words,
                                native_char_count=len(native_raw),
                                image_coverage_ratio=img_cov,
                                extracted_text=native_raw,
                                warnings=[],
                            )
                        )
                    else:
                        rendered_bgr = _render_fitz_page_bgr(doc[idx], dpi=dpi)
                        ocr_out = self.ocr.run_ocr(rendered_bgr, profile=profile, allow_fallback=True)
                        used_ocr = True
                        used_engines.add(ocr_out.engine)
                        cleaned = _normalize_text(ocr_out.text)
                        words = len(re.findall(r"[A-Za-z0-9]+", cleaned))
                        page_warnings = list(ocr_out.warnings)
                        if sub_chars == 0 and len(native_raw) > 20:
                            page_warnings.append(
                                f"Embedded PDF text ({len(native_raw)} chars) was decorative/boilerplate only; recovered report via {dpi} DPI OCR."
                            )
                        status = (
                            "blank"
                            if words < 5
                            else (
                                "warning"
                                if (ocr_out.confidence or 0.0) < 0.78 or cid_noise >= 5
                                else "success"
                            )
                        )
                        pages.append(
                            PageExtractionResult(
                                page_number=page_num,
                                method="ocr",
                                engine=ocr_out.engine,
                                confidence=ocr_out.confidence,
                                confidence_source=ocr_out.confidence_source,
                                status=status,  # type: ignore[arg-type]
                                char_count=len(cleaned),
                                word_count=words,
                                native_char_count=len(native_raw),
                                image_coverage_ratio=img_cov,
                                image_quality=ocr_out.image_quality,
                                extracted_text=cleaned,
                                warnings=page_warnings,
                            )
                        )
                if ocr_needed_count > 0:
                    _stage(4, "completed", f"Completed OCR on {ocr_needed_count} page(s)")
            finally:
                doc.close()

            if used_native and used_ocr:
                doc_method = "hybrid"
            elif used_ocr:
                doc_method = "ocr"
            else:
                doc_method = "native"

        # Stage 5: Parse sections + assess extraction quality
        _stage(5, "running", "Segmenting report sections and scoring extraction quality")
        parsed = parse_radiology_structure(pages)
        quality = assess_extraction_quality(pages, parsed)
        _stage(
            5,
            "completed",
            f"Quality classified as {quality.overall_quality.upper()} ({quality.total_words} clinical words)",
        )

        # Stage 6: Ready / gated for NLP
        if quality.blocks_auto_summarization:
            _stage(
                6,
                "completed",
                "LOW extraction quality: summarization blocked pending user review",
            )
            doc_status: DocumentStatus = "needs_review"
        elif quality.requires_manual_review:
            _stage(
                6,
                "completed",
                "MEDIUM extraction quality: ready for user review before NLP",
            )
            doc_status = "needs_review"
        else:
            _stage(6, "completed", "Report text and structure ready for ClaimPreserve NLP")
            doc_status = "completed"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        engine_label = ", ".join(sorted(used_engines)) if used_engines else "native_only"

        # Structured logging WITHOUT PHI or text contents
        logger.info(
            "doc_id=%s file_type=%s pages=%s method=%s engine=%s quality=%s blocks=%s elapsed_ms=%.2f",
            document_id,
            file_type,
            total_pages,
            doc_method,
            engine_label,
            quality.overall_quality,
            quality.blocks_auto_summarization,
            elapsed_ms,
        )

        return DocumentExtractionResponse(
            document_id=document_id,
            filename=filename,
            file_type=file_type,
            size_bytes=len(raw_bytes),
            document_status=doc_status,
            extraction_method=doc_method,
            ocr_engine=engine_label,
            preprocessing_profile=profile,
            total_pages=total_pages,
            overall_quality=quality.overall_quality,
            pages=pages,
            page_char_ranges=parsed.page_char_ranges,
            sections=parsed.sections,
            administrative_metadata=parsed.administrative_metadata,
            extracted_text=parsed.clinical_text or parsed.full_clean_text,
            clinical_text=parsed.clinical_text,
            reviewed_text=None,
            quality=quality,
            warnings=quality.warnings,
            requires_manual_review=quality.requires_manual_review,
            blocks_auto_summarization=quality.blocks_auto_summarization,
            stages=stages,
            processing_time_ms=elapsed_ms,
        )
