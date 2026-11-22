"""Content-based upload validation using magic bytes and strict size bounds."""

from __future__ import annotations

from pathlib import Path

from src.documents.schemas import FileKind


ALLOWED_DOCUMENT_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png", ".txt"}

_DISALLOWED_TEXT_PREFIXES = (
    b"%PDF-",
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"MZ",
    b"PK\x03\x04",
    b"\x7fELF",
    b"GIF8",
)


class DocumentValidationError(Exception):
    """Typed file validation error mapped cleanly to FastAPI HTTP codes."""

    def __init__(self, status_code: int, error: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.error = error
        self.detail = detail


def validate_document_upload(
    filename: str | None,
    content_type: str | None,
    raw_bytes: bytes,
    max_bytes: int,
    allow_images: bool = True,
) -> tuple[FileKind, str]:
    """Validate file size, extension, and actual magic-byte file signature."""
    safe_name = Path(filename or "uploaded_document").name
    ext = Path(safe_name).suffix.lower()

    allowed = ALLOWED_DOCUMENT_EXTENSIONS if allow_images else {".pdf", ".txt"}
    if ext not in allowed:
        supported_label = ", ".join(sorted(allowed))
        raise DocumentValidationError(
            status_code=400,
            error="unsupported_file_type",
            detail=(
                f"Unsupported file type for '{safe_name}'. Supported formats: {supported_label}"
                f"{f' (content-type={content_type})' if content_type else ''}."
            ),
        )

    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        raise DocumentValidationError(
            status_code=400,
            error="empty_file",
            detail="Uploaded file is empty (0 bytes).",
        )

    if size_bytes > max_bytes:
        limit_mb = round(max_bytes / (1024 * 1024), 2)
        raise DocumentValidationError(
            status_code=413,
            error="file_too_large",
            detail=f"Uploaded file ({size_bytes} bytes) exceeds maximum limit of {limit_mb} MB.",
        )

    # Check actual magic bytes regardless of extension
    if ext == ".pdf":
        if not raw_bytes.lstrip().startswith(b"%PDF-"):
            raise DocumentValidationError(
                status_code=400,
                error="invalid_pdf_header",
                detail="File is labeled .pdf but does not begin with a valid %PDF- signature.",
            )
        return "pdf", safe_name

    if ext == ".png":
        if not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise DocumentValidationError(
                status_code=400,
                error="invalid_png_signature",
                detail="File is labeled .png but lacks a valid PNG binary signature.",
            )
        return "png", safe_name

    if ext in {".jpg", ".jpeg"}:
        if not raw_bytes.startswith(b"\xff\xd8\xff"):
            raise DocumentValidationError(
                status_code=400,
                error="invalid_jpeg_signature",
                detail=f"File is labeled {ext} but lacks a valid JPEG binary signature.",
            )
        return ("jpeg" if ext == ".jpeg" else "jpg"), safe_name

    # Plain-text validation (.txt)
    if b"\x00" in raw_bytes or any(raw_bytes.startswith(sig) for sig in _DISALLOWED_TEXT_PREFIXES):
        raise DocumentValidationError(
            status_code=400,
            error="binary_in_txt",
            detail="File content does not match plain UTF-8/ASCII text.",
        )
    return "txt", safe_name
