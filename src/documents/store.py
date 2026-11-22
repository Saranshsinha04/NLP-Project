"""Thread-safe in-memory session store for uploaded/extracted documents (no PHI logged)."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field

from src.documents.schemas import (
    DocumentExtractionResponse,
    DocumentProcessingStage,
    DocumentUploadMetadata,
    FileKind,
)


def default_processing_stages() -> list[DocumentProcessingStage]:
    """Create the 6-stage document ingestion progress checklist."""
    return [
        DocumentProcessingStage(step=1, key="reading_document", label="Reading document"),
        DocumentProcessingStage(step=2, key="inspecting_structure", label="Inspecting PDF structure"),
        DocumentProcessingStage(step=3, key="extracting_native", label="Extracting embedded text"),
        DocumentProcessingStage(step=4, key="running_ocr", label="Running OCR where required"),
        DocumentProcessingStage(step=5, key="checking_quality", label="Checking extraction quality"),
        DocumentProcessingStage(step=6, key="preparing_nlp", label="Preparing report for NLP processing"),
    ]


@dataclass
class StoredDocumentRecord:
    """Bounded in-memory record holding raw document bytes and extraction state."""

    document_id: str
    filename: str
    file_type: FileKind
    mime_type: str | None
    raw_bytes: bytes
    metadata: DocumentUploadMetadata
    stages: list[DocumentProcessingStage] = field(default_factory=default_processing_stages)
    extraction: DocumentExtractionResponse | None = None
    error_detail: str | None = None


class DocumentStore:
    """Thread-safe FIFO-bounded document store."""

    def __init__(self, max_items: int = 50) -> None:
        self._max_items = max_items
        self._lock = threading.Lock()
        self._items: OrderedDict[str, StoredDocumentRecord] = OrderedDict()

    def put(self, record: StoredDocumentRecord) -> None:
        with self._lock:
            self._items[record.document_id] = record
            self._items.move_to_end(record.document_id)
            while len(self._items) > self._max_items:
                self._items.popitem(last=False)

    def get(self, document_id: str) -> StoredDocumentRecord | None:
        with self._lock:
            return self._items.get(document_id)

    def update_stage(
        self,
        document_id: str,
        step: int,
        status: str,
        detail: str | None = None,
    ) -> None:
        with self._lock:
            rec = self._items.get(document_id)
            if rec is None:
                return
            for st in rec.stages:
                if st.step == step:
                    st.status = status  # type: ignore[assignment]
                    if detail is not None:
                        st.detail = detail
                    break
            rec.metadata.stages = [s.model_copy() for s in rec.stages]
            if rec.extraction is not None:
                rec.extraction.stages = [s.model_copy() for s in rec.stages]

    def set_extraction(
        self, document_id: str, extraction: DocumentExtractionResponse
    ) -> None:
        with self._lock:
            rec = self._items.get(document_id)
            if rec is None:
                return
            rec.extraction = extraction
            rec.metadata.document_status = extraction.document_status
            rec.metadata.stages = [s.model_copy() for s in extraction.stages]
            rec.error_detail = None

    def set_error(self, document_id: str, detail: str) -> None:
        with self._lock:
            rec = self._items.get(document_id)
            if rec is None:
                return
            rec.metadata.document_status = "failed"
            rec.error_detail = detail

    def count(self) -> int:
        with self._lock:
            return len(self._items)
