"""Safe in-memory validation and text extraction for PDF and TXT radiology uploads."""

from __future__ import annotations

import io
import re
from pathlib import Path

from pypdf import PdfReader

from src.api.schemas import UploadReportResponse
from src.documents.pipeline import HybridDocumentPipeline
from src.documents.section_parser import is_boilerplate_or_decorative


ALLOWED_EXTENSIONS = {".pdf", ".txt"}


class DocumentUploadError(Exception):
    """Typed upload validation/parsing failure mapped to HTTP responses."""

    def __init__(self, status_code: int, error: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.error = error
        self.detail = detail


def _normalize_extracted_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+\n", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def extract_text_from_upload(
    filename: str | None,
    content_type: str | None,
    raw_bytes: bytes,
    max_bytes: int,
) -> UploadReportResponse:
    """Validate file type, magic bytes, and size, then extract plain report text."""
    safe_name = Path(filename or "uploaded_report").name
    ext = Path(safe_name).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentUploadError(
            status_code=400,
            error="unsupported_file_type",
            detail=(
                f"Only .pdf and .txt files are supported (received '{safe_name}'"
                f"{f', content-type={content_type}' if content_type else ''})."
            ),
        )

    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        raise DocumentUploadError(
            status_code=400,
            error="empty_file",
            detail="Uploaded file is empty (0 bytes).",
        )

    if size_bytes > max_bytes:
        limit_mb = round(max_bytes / (1024 * 1024), 2)
        raise DocumentUploadError(
            status_code=413,
            error="file_too_large",
            detail=f"Uploaded file ({size_bytes} bytes) exceeds maximum limit of {limit_mb} MB.",
        )

    if ext == ".pdf":
        if not raw_bytes.startswith(b"%PDF-"):
            raise DocumentUploadError(
                status_code=400,
                error="invalid_pdf_header",
                detail="File has a .pdf extension but lacks a valid %PDF- file header.",
            )
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            if reader.is_encrypted:
                raise DocumentUploadError(
                    status_code=400,
                    error="encrypted_pdf",
                    detail="Password-protected PDF files cannot be processed automatically.",
                )
            page_count = len(reader.pages)
            page_texts: list[str] = []
            for page in reader.pages:
                extracted = (page.extract_text() or "").strip()
                if extracted:
                    page_texts.append(extracted)
        except DocumentUploadError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise DocumentUploadError(
                status_code=400,
                error="corrupted_pdf",
                detail=f"Could not parse PDF document: {type(exc).__name__}: {exc}",
            ) from exc

        combined = _normalize_extracted_text("\n\n".join(page_texts))
        substantive_lines = [
            ln
            for ln in combined.splitlines()
            if ln.strip() and not is_boilerplate_or_decorative(ln)
        ]
        if not combined or not substantive_lines:
            ocr_result = HybridDocumentPipeline().process_document(
                document_id="legacy-pdf-upload",
                filename=safe_name,
                file_type="pdf",
                raw_bytes=raw_bytes,
            )
            combined = ocr_result.extracted_text.strip()
        if not combined:
            raise DocumentUploadError(
                status_code=422,
                error="empty_pdf_text",
                detail=(
                    "No selectable or OCR-readable text could be extracted from this PDF. "
                    "Please inspect the document quality or enter text manually."
                ),
            )
        return UploadReportResponse(
            filename=safe_name,
            file_type="pdf",
            size_bytes=size_bytes,
            page_count=page_count,
            char_count=len(combined),
            extracted_text=combined,
        )

    # Plain-text (.txt) handling
    if b"\x00" in raw_bytes:
        raise DocumentUploadError(
            status_code=400,
            error="binary_in_txt",
            detail="Binary null bytes detected inside .txt upload.",
        )

    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1")

    combined = _normalize_extracted_text(decoded)
    if not combined:
        raise DocumentUploadError(
            status_code=422,
            error="blank_text_file",
            detail="Uploaded .txt file contains only whitespace.",
        )

    return UploadReportResponse(
        filename=safe_name,
        file_type="txt",
        size_bytes=size_bytes,
        page_count=None,
        char_count=len(combined),
        extracted_text=combined,
    )
