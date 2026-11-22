"""FastAPI application entrypoint for ClaimPreserve."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.config import APISettings
from src.api.document_parser import DocumentUploadError, extract_text_from_upload
from src.api.schemas import (
    DocumentExtractRequest,
    DocumentReprocessRequest,
    DocumentReviewRequest,
    DocumentStatusResponse,
    ErrorResponse,
    HealthResponse,
    SampleReportItem,
    SimplifyReportRequest,
    SimplifyReportResponse,
    UploadReportResponse,
    VerifyReportRequest,
    VerifyReportResponse,
)
from src.api.service import ClaimPreserveService, DocumentGateError
from src.documents.schemas import DocumentExtractionResponse, DocumentUploadMetadata
from src.documents.validation import DocumentValidationError


def _configure_logging() -> logging.Logger:
    logger = logging.getLogger("ClaimPreserveAPI")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


logger = _configure_logging()


def create_app(
    settings: APISettings | None = None,
    service: ClaimPreserveService | None = None,
) -> FastAPI:
    """Construct configured FastAPI app with CORS, logging, and error handlers."""
    cfg = settings or APISettings()
    svc = service or ClaimPreserveService(cfg)

    app = FastAPI(
        title="ClaimPreserve API",
        description=(
            "Explainable radiology report simplification and independent NLI claim "
            "verification research API. Not for clinical diagnosis."
        ),
        version="0.5.0",
    )
    app.state.settings = cfg
    app.state.service = svc

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.parsed_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def structured_request_logging(request: Request, call_next: Any) -> Any:
        req_id = uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "request_id=%s method=%s path=%s status=%s elapsed_ms=%.2f",
            req_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @app.exception_handler(DocumentUploadError)
    async def handle_upload_error(request: Request, exc: DocumentUploadError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        payload = ErrorResponse(error=exc.error, detail=exc.detail, request_id=req_id)
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(DocumentValidationError)
    async def handle_document_validation_error(
        request: Request, exc: DocumentValidationError
    ) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        payload = ErrorResponse(error=exc.error, detail=exc.detail, request_id=req_id)
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(DocumentGateError)
    async def handle_document_gate_error(
        request: Request, exc: DocumentGateError
    ) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        payload = ErrorResponse(error=exc.error, detail=exc.detail, request_id=req_id)
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        first = exc.errors()[0] if exc.errors() else {"msg": "Validation error"}
        detail = "; ".join(f"{'.'.join(str(p) for p in err.get('loc', []))}: {err.get('msg')}" for err in exc.errors()) or str(first)
        payload = ErrorResponse(error="validation_error", detail=detail, request_id=req_id)
        return JSONResponse(status_code=422, content=payload.model_dump())

    @app.exception_handler(FileNotFoundError)
    async def handle_missing_artifact(
        request: Request, exc: FileNotFoundError
    ) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        payload = ErrorResponse(
            error="artifact_unavailable",
            detail=str(exc),
            request_id=req_id,
        )
        return JSONResponse(status_code=503, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        logger.exception("Unhandled error request_id=%s: %s", req_id, exc)
        payload = ErrorResponse(
            error="internal_server_error",
            detail="An unexpected processing error occurred.",
            request_id=req_id,
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

    @app.get("/api/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        return svc.get_health()

    @app.get("/api/research/metrics", tags=["Research"])
    def research_metrics() -> dict[str, Any]:
        return svc.get_research_metrics()

    @app.get("/api/reports/samples", response_model=list[SampleReportItem], tags=["Reports"])
    def sample_reports() -> list[SampleReportItem]:
        return svc.get_sample_reports()

    @app.post("/api/documents/upload", response_model=DocumentUploadMetadata, tags=["Documents"])
    async def upload_document(file: UploadFile = File(...)) -> DocumentUploadMetadata:
        raw_bytes = await file.read()
        return await run_in_threadpool(
            svc.upload_document,
            file.filename,
            file.content_type,
            raw_bytes,
        )

    @app.post(
        "/api/documents/extract",
        response_model=DocumentExtractionResponse | DocumentStatusResponse,
        tags=["Documents"],
    )
    async def extract_document(
        payload: DocumentExtractRequest,
        background_tasks: BackgroundTasks,
    ) -> DocumentExtractionResponse | JSONResponse:
        if payload.background:
            status_snapshot = svc.get_document_status(payload.document_id)
            rec = svc.document_store.get(payload.document_id)
            if rec is not None:
                rec.metadata.document_status = "processing"
                status_snapshot.document_status = "processing"
            background_tasks.add_task(svc.extract_document_background, payload)
            return JSONResponse(status_code=202, content=status_snapshot.model_dump())
        return await run_in_threadpool(svc.extract_document, payload)

    @app.post(
        "/api/documents/reprocess",
        response_model=DocumentExtractionResponse,
        tags=["Documents"],
    )
    async def reprocess_document(
        payload: DocumentReprocessRequest,
    ) -> DocumentExtractionResponse:
        return await run_in_threadpool(svc.reprocess_document, payload)

    @app.post(
        "/api/documents/review",
        response_model=DocumentExtractionResponse,
        tags=["Documents"],
    )
    async def review_document(payload: DocumentReviewRequest) -> DocumentExtractionResponse:
        return await run_in_threadpool(svc.review_document, payload)

    @app.get(
        "/api/documents/{document_id}/status",
        response_model=DocumentStatusResponse,
        tags=["Documents"],
    )
    def document_status(document_id: str) -> DocumentStatusResponse:
        return svc.get_document_status(document_id)

    @app.post("/api/reports/upload", response_model=UploadReportResponse, tags=["Reports"])
    async def upload_report(file: UploadFile = File(...)) -> UploadReportResponse:
        raw_bytes = await file.read()
        return await run_in_threadpool(
            extract_text_from_upload,
            file.filename,
            file.content_type,
            raw_bytes,
            cfg.max_upload_bytes,
        )

    @app.post("/api/reports/simplify", response_model=SimplifyReportResponse, tags=["Reports"])
    async def simplify_report(payload: SimplifyReportRequest) -> SimplifyReportResponse:
        return await run_in_threadpool(svc.simplify_and_verify, payload)

    @app.post("/api/reports/verify", response_model=VerifyReportResponse, tags=["Reports"])
    async def verify_report(payload: VerifyReportRequest) -> VerifyReportResponse:
        return await run_in_threadpool(svc.verify_existing, payload)

    return app


app = create_app()
