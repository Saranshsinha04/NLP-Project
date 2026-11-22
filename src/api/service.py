"""Thread-safe model inference, Stage A/C verification, and research metrics service."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import torch

from src.api.config import APISettings
from src.api.schemas import (
    DocumentExtractRequest,
    DocumentReprocessRequest,
    DocumentReviewRequest,
    DocumentStatusResponse,
    HealthResponse,
    ModelMode,
    PipelineTiming,
    ReadabilityComparison,
    SampleReportItem,
    SimplifyReportRequest,
    SimplifyReportResponse,
    VerifyReportRequest,
    VerifyReportResponse,
)
from src.claims.extractor import extract_claims, format_claims_for_prompt
from src.claims.schema import ClinicalClaim
from src.data.weak_supervision import (
    compute_avg_sentence_length,
    compute_flesch_reading_ease,
)
from src.documents.pipeline import HybridDocumentPipeline
from src.documents.schemas import (
    DocumentExtractionResponse,
    DocumentUploadMetadata,
    PageCharRange,
    PageExtractionResult,
    PreprocessingProfile,
)
from src.documents.section_parser import parse_radiology_structure
from src.documents.store import (
    DocumentStore,
    StoredDocumentRecord,
    default_processing_stages,
)
from src.documents.validation import validate_document_upload
from src.models.inference import SimplifierModel
from src.models.plain_english import (
    detect_clinical_domain,
    has_cross_domain_hallucination,
    polish_everyday_english,
    simplify_to_everyday_english,
)
from src.verification.claim_verifier import ClaimVerifier
from src.verification.nli_verifier import NLIVerifier
from src.verification.schema import DEFAULT_VERIFICATION_DISCLAIMER


logger = logging.getLogger("ClaimPreserveAPI")


class DocumentGateError(Exception):
    """Typed HTTP error for document lookup or low-quality summarization gating."""

    def __init__(self, status_code: int, error: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.error = error
        self.detail = detail


class ClaimPreserveService:
    """Manages lazy model loading, serialized GPU execution, document OCR, and research outputs."""

    def __init__(self, settings: APISettings | None = None) -> None:
        self.settings = settings or APISettings()
        self._lock = threading.Lock()
        self._simplifiers: dict[ModelMode, SimplifierModel] = {}
        self._nli_verifier: NLIVerifier | None = None
        self._claim_verifier: ClaimVerifier | None = None
        self.document_store = DocumentStore(max_items=50)
        self.document_pipeline = HybridDocumentPipeline()

    def _effective_device_label(self) -> str:
        if self.settings.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.settings.device

    def _get_simplifier(self, mode: ModelMode) -> SimplifierModel:
        with self._lock:
            if mode in self._simplifiers:
                return self._simplifiers[mode]

            ckpt_path = self.settings.checkpoint_paths[mode]
            if not ckpt_path.is_dir():
                raise FileNotFoundError(
                    f"Checkpoint directory for mode '{mode}' not found: {ckpt_path}"
                )

            max_src = 512 if mode == "baseline" else 640
            logger.info("Loading Stage B checkpoint mode=%s path=%s", mode, ckpt_path)
            model = SimplifierModel(
                checkpoint_or_model=ckpt_path,
                device=self.settings.device,
                max_source_len=max_src,
                max_new_tokens=220,
            )
            self._simplifiers[mode] = model
            return model

    def _get_claim_verifier(self) -> ClaimVerifier:
        with self._lock:
            if self._claim_verifier is not None:
                return self._claim_verifier

            logger.info("Loading Stage C NLI model=%s", self.settings.nli_model)
            try:
                nli = NLIVerifier(
                    model_name=self.settings.nli_model,
                    device=self.settings.device,
                    local_files_only=True,
                )
            except (OSError, ValueError):
                logger.info(
                    "NLI model not found in local cache with local_files_only=True; retrying default resolution."
                )
                nli = NLIVerifier(
                    model_name=self.settings.nli_model,
                    device=self.settings.device,
                    local_files_only=False,
                )
            self._nli_verifier = nli
            self._claim_verifier = ClaimVerifier(nli)
            return self._claim_verifier

    @staticmethod
    def _compute_readability(source_text: str, simplified_text: str) -> ReadabilityComparison:
        src_fre = compute_flesch_reading_ease(source_text)
        simp_fre = compute_flesch_reading_ease(simplified_text)
        src_asl = compute_avg_sentence_length(source_text)
        simp_asl = compute_avg_sentence_length(simplified_text)
        return ReadabilityComparison(
            source_fre=src_fre,
            simplified_fre=simp_fre,
            fre_gain=round(simp_fre - src_fre, 2),
            source_avg_sentence_length=src_asl,
            simplified_avg_sentence_length=simp_asl,
        )

    @staticmethod
    def _attach_source_pages(
        claims: list[ClinicalClaim],
        doc_rec: StoredDocumentRecord | None,
        report_text: str,
    ) -> None:
        """Map extracted clinical claims back to original PDF/image page numbers."""
        if doc_rec is None or doc_rec.extraction is None:
            return
        extraction = doc_rec.extraction
        exact_match = report_text.strip() == (extraction.extracted_text or "").strip()
        ranges = extraction.page_char_ranges
        normalized_pages = [
            (p.page_number, re.sub(r"\s+", " ", (p.extracted_text or "").lower()))
            for p in extraction.pages
        ]

        for claim in claims:
            assigned_page: int | None = None
            if exact_match and ranges:
                for pr in ranges:
                    if pr.char_start <= claim.char_start < max(pr.char_end, pr.char_start + 1):
                        assigned_page = pr.page_number
                        break
            if assigned_page is None and claim.supporting_sentence:
                needle = re.sub(r"\s+", " ", claim.supporting_sentence.strip().lower())
                for page_num, page_norm in normalized_pages:
                    if needle and needle in page_norm:
                        assigned_page = page_num
                        break
                if assigned_page is None:
                    needle_tokens = {tok for tok in re.findall(r"[a-z0-9]{3,}", needle)}
                    best_score = 0.0
                    for page_num, page_norm in normalized_pages:
                        if not needle_tokens or not page_norm:
                            continue
                        page_tokens = set(re.findall(r"[a-z0-9]{3,}", page_norm))
                        score = len(needle_tokens & page_tokens) / max(1, len(needle_tokens))
                        if score >= 0.50 and score > best_score:
                            best_score = score
                            assigned_page = page_num
            if assigned_page is None and extraction.total_pages == 1:
                assigned_page = 1
            claim.source_page = assigned_page

    def upload_document(
        self,
        filename: str | None,
        content_type: str | None,
        raw_bytes: bytes,
    ) -> DocumentUploadMetadata:
        """Validate uploaded PDF/image/TXT bytes, inspect pages, and register in DocumentStore."""
        file_kind, safe_name = validate_document_upload(
            filename=filename,
            content_type=content_type,
            raw_bytes=raw_bytes,
            max_bytes=self.settings.max_document_upload_bytes,
            allow_images=True,
        )
        total_pages, has_text, has_large_img = self.document_pipeline.inspect_bytes(
            raw_bytes, file_kind
        )
        doc_id = f"doc_{uuid.uuid4().hex[:12]}"
        stages = default_processing_stages()
        stages[0].status = "completed"
        stages[0].detail = f"Validated {file_kind.upper()} file ({len(raw_bytes)} bytes)"
        stages[1].status = "completed"
        stages[1].detail = f"Detected {total_pages} page(s)"

        metadata = DocumentUploadMetadata(
            document_id=doc_id,
            filename=safe_name,
            detected_file_type=file_kind,
            mime_type=content_type,
            size_bytes=len(raw_bytes),
            total_pages=total_pages,
            has_embedded_text=has_text,
            has_large_images=has_large_img,
            document_status="uploaded",
            stages=stages,
        )
        self.document_store.put(
            StoredDocumentRecord(
                document_id=doc_id,
                filename=safe_name,
                file_type=file_kind,
                mime_type=content_type,
                raw_bytes=raw_bytes,
                metadata=metadata,
                stages=[s.model_copy() for s in stages],
            )
        )
        logger.info(
            "document_uploaded doc_id=%s file_type=%s pages=%s size_bytes=%s",
            doc_id,
            file_kind,
            total_pages,
            len(raw_bytes),
        )
        return metadata

    def extract_document(
        self,
        req: DocumentExtractRequest,
        *,
        force_ocr: bool | None = None,
        profile: PreprocessingProfile | None = None,
    ) -> DocumentExtractionResponse:
        """Execute hybrid native/OCR extraction on an uploaded document."""
        rec = self.document_store.get(req.document_id)
        if rec is None:
            raise DocumentGateError(
                status_code=404,
                error="document_not_found",
                detail=f"Document '{req.document_id}' was not found or expired.",
            )
        rec.metadata.document_status = "processing"
        rec.stages = default_processing_stages()
        eff_profile = profile or req.preprocessing_profile
        eff_force = req.force_ocr if force_ocr is None else force_ocr

        def _on_stage(step: int, status: str, detail: str | None) -> None:
            self.document_store.update_stage(rec.document_id, step, status, detail)

        try:
            extraction = self.document_pipeline.process_document(
                document_id=rec.document_id,
                filename=rec.filename,
                file_type=rec.file_type,
                raw_bytes=rec.raw_bytes,
                profile=eff_profile,
                force_ocr=eff_force,
                on_stage=_on_stage,
            )
            self.document_store.set_extraction(rec.document_id, extraction)
            return extraction
        except Exception as exc:  # noqa: BLE001
            self.document_store.set_error(rec.document_id, f"{type(exc).__name__}: {exc}")
            raise

    def extract_document_background(self, req: DocumentExtractRequest) -> None:
        """Background-task wrapper for non-blocking OCR extraction."""
        try:
            self.extract_document(req)
        except Exception as exc:  # noqa: BLE001
            logger.warning("background_extract_failed doc_id=%s err=%s", req.document_id, type(exc).__name__)

    def reprocess_document(self, req: DocumentReprocessRequest) -> DocumentExtractionResponse:
        """Re-run OCR extraction using alternate preprocessing or forced OCR."""
        return self.extract_document(
            DocumentExtractRequest(
                document_id=req.document_id,
                preprocessing_profile=req.preprocessing_profile,
                force_ocr=req.force_ocr,
            )
        )

    def review_document(self, req: DocumentReviewRequest) -> DocumentExtractionResponse:
        """Save user-reviewed/edited extracted text and lift any low-quality summarization block."""
        rec = self.document_store.get(req.document_id)
        if rec is None:
            raise DocumentGateError(
                status_code=404,
                error="document_not_found",
                detail=f"Document '{req.document_id}' was not found or expired.",
            )
        if rec.extraction is None:
            raise DocumentGateError(
                status_code=409,
                error="extraction_not_ready",
                detail="Document extraction has not completed yet.",
            )

        pseudo_page = [
            PageExtractionResult(
                page_number=1,
                method="text",
                engine="manual_review",
                confidence=None,
                confidence_source="user_confirmed_edit",
                status="success",
                char_count=len(req.reviewed_text),
                word_count=len(re.findall(r"[A-Za-z0-9]+", req.reviewed_text)),
                native_char_count=len(req.reviewed_text),
                extracted_text=req.reviewed_text,
            )
        ]
        reparsed = parse_radiology_structure(pseudo_page)

        updated = rec.extraction.model_copy(deep=True)
        updated.reviewed_text = req.reviewed_text
        updated.extracted_text = req.reviewed_text
        updated.clinical_text = reparsed.clinical_text or req.reviewed_text
        updated.sections = reparsed.sections
        updated.document_status = "reviewed"
        updated.requires_manual_review = False
        updated.blocks_auto_summarization = False
        if updated.total_pages == 1:
            updated.page_char_ranges = [
                PageCharRange(page_number=1, char_start=0, char_end=len(req.reviewed_text))
            ]

        self.document_store.set_extraction(rec.document_id, updated)
        logger.info(
            "document_reviewed doc_id=%s reviewed_chars=%s sections=%s",
            rec.document_id,
            len(req.reviewed_text),
            list(updated.sections.keys()),
        )
        return updated

    def get_document_status(self, document_id: str) -> DocumentStatusResponse:
        """Return live 6-stage document ingestion progress and extraction result if ready."""
        rec = self.document_store.get(document_id)
        if rec is None:
            raise DocumentGateError(
                status_code=404,
                error="document_not_found",
                detail=f"Document '{document_id}' was not found or expired.",
            )
        return DocumentStatusResponse(
            document_id=rec.document_id,
            filename=rec.filename,
            document_status=rec.metadata.document_status,
            total_pages=rec.metadata.total_pages,
            stages=[s.model_copy() for s in rec.stages],
            extraction=rec.extraction,
            error_detail=rec.error_detail,
        )

    def simplify_and_verify(self, req: SimplifyReportRequest) -> SimplifyReportResponse:
        """Run Stage A extraction, Stage B generation, and Stage C independent verification."""
        doc_rec = self.document_store.get(req.document_id) if req.document_id else None
        if req.document_id and doc_rec is None:
            raise DocumentGateError(
                status_code=404,
                error="document_not_found",
                detail=f"Document '{req.document_id}' was not found or expired.",
            )
        if doc_rec is not None and doc_rec.extraction is not None:
            ext = doc_rec.extraction
            if (
                ext.blocks_auto_summarization
                and ext.document_status != "reviewed"
                and not req.confirm_review
            ):
                raise DocumentGateError(
                    status_code=409,
                    error="extraction_review_required",
                    detail=(
                        "Document extraction quality is LOW. Automatic summarization is blocked "
                        "until you review, edit, or explicitly confirm the extracted text."
                    ),
                )

        t_start = time.perf_counter()

        # Stage A
        t_ext0 = time.perf_counter()
        extracted = extract_claims(req.report_text)
        self._attach_source_pages(extracted.claims, doc_rec, req.report_text)
        extraction_ms = round((time.perf_counter() - t_ext0) * 1000.0, 2)

        claims_text: str | None = None
        if req.model_mode == "claim_guided":
            claims_text = format_claims_for_prompt(extracted.claims, mode="full")
        elif req.model_mode == "ablation_findings_only":
            claims_text = format_claims_for_prompt(extracted.claims, mode="findings_only")

        # Stage B + Stage C serialized on GPU lock to protect 4 GB VRAM budget
        detected_domain = detect_clinical_domain(req.report_text)
        verifier = self._get_claim_verifier()
        used_checkpoint = str(self.settings.checkpoint_paths[req.model_mode])

        if detected_domain == "chest_xray":
            simplifier = self._get_simplifier(req.model_mode)
            with self._lock:
                gen_out = simplifier.simplify_report(
                    req.report_text,
                    mode=req.model_mode,
                    claims_text=claims_text,
                    num_beams=req.num_beams,
                )
            simplified_text = polish_everyday_english(gen_out["simplified_text"])
            if has_cross_domain_hallucination(req.report_text, simplified_text, detected_domain):
                fallback_out = simplify_to_everyday_english(req.report_text, domain=detected_domain)
                simplified_text = fallback_out["simplified_text"]
                simplification_strategy = (
                    f"domain_fallback_plain_english ({detected_domain}; guarded after seq2seq hallucination check)"
                )
            else:
                simplification_strategy = f"flan_t5_{req.model_mode}_plain_english"
            with self._lock:
                verification = verifier.verify(req.report_text, simplified_text)
        else:
            # Guard non-chest scans against OpenI chest-X-ray-only FLAN-T5 hallucination
            gen_raw = simplify_to_everyday_english(req.report_text, domain=detected_domain)
            simplified_text = gen_raw["simplified_text"]
            gen_out = {
                "simplified_text": simplified_text,
                "latency_ms": gen_raw["latency_ms"],
                "device": self._effective_device_label(),
            }
            used_checkpoint = "domain_guarded_plain_english"
            simplification_strategy = (
                f"domain_guarded_plain_english ({detected_domain}; CXR FLAN-T5 bypassed to prevent cross-organ hallucination)"
            )
            with self._lock:
                verification = verifier.verify(req.report_text, simplified_text)

        # Propagate page traceability to Stage C source claims as well
        self._attach_source_pages(
            [item.source_claim for item in verification.verified_claims],
            doc_rec,
            req.report_text,
        )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        readability = self._compute_readability(req.report_text, simplified_text)
        timing = PipelineTiming(
            extraction_ms=extraction_ms,
            generation_ms=float(gen_out["latency_ms"]),
            verification_ms=float(verification.latency_ms),
            total_ms=total_ms,
            device=str(gen_out["device"]),
        )

        return SimplifyReportResponse(
            source_report=req.report_text,
            simplified_report=simplified_text,
            model_mode=req.model_mode,
            model_checkpoint=used_checkpoint,
            extracted_claims=extracted,
            verification=verification,
            readability=readability,
            timing=timing,
            disclaimer=DEFAULT_VERIFICATION_DISCLAIMER,
            document_id=doc_rec.document_id if doc_rec else None,
            document_pages=doc_rec.extraction.total_pages if doc_rec and doc_rec.extraction else None,
            page_char_ranges=(
                doc_rec.extraction.page_char_ranges if doc_rec and doc_rec.extraction else None
            ),
            extraction_quality=(
                doc_rec.extraction.overall_quality if doc_rec and doc_rec.extraction else None
            ),
            detected_domain=detected_domain,
            simplification_strategy=simplification_strategy,
        )

    def verify_existing(self, req: VerifyReportRequest) -> VerifyReportResponse:
        """Verify an existing simplified report against its original source text."""
        extracted = extract_claims(req.source_report)
        verifier = self._get_claim_verifier()
        with self._lock:
            verification = verifier.verify(req.source_report, req.simplified_report)
        readability = self._compute_readability(req.source_report, req.simplified_report)
        return VerifyReportResponse(
            source_report=req.source_report,
            simplified_report=req.simplified_report,
            extracted_claims=extracted,
            verification=verification,
            readability=readability,
            disclaimer=DEFAULT_VERIFICATION_DISCLAIMER,
        )

    def get_health(self) -> HealthResponse:
        ckpt_paths = self.settings.checkpoint_paths
        checkpoints_available = {mode: path.is_dir() for mode, path in ckpt_paths.items()}
        models_loaded = {mode: (mode in self._simplifiers) for mode in ckpt_paths}
        metrics_file = self.settings.results_path / "phase4" / "phase4_full_metrics.json"
        metrics_ok = metrics_file.is_file()
        all_ok = all(checkpoints_available.values()) and metrics_ok
        return HealthResponse(
            status="ok" if all_ok else "degraded",
            device=self._effective_device_label(),
            cuda_available=torch.cuda.is_available(),
            models_loaded=models_loaded,
            checkpoints_available=checkpoints_available,
            nli_model=self.settings.nli_model,
            nli_loaded=self._claim_verifier is not None,
            research_metrics_available=metrics_ok,
            disclaimer=DEFAULT_VERIFICATION_DISCLAIMER,
        )

    @staticmethod
    def _read_json(path: Path) -> Any:
        if not path.is_file():
            raise FileNotFoundError(f"Required research artifact not found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def get_research_metrics(self) -> dict[str, Any]:
        """Load actual Phase 2–4 evaluation metrics, stress test, dataset stats, and error examples."""
        results_dir = self.settings.results_path
        full_metrics = self._read_json(results_dir / "phase4" / "phase4_full_metrics.json")

        stress_path = results_dir / "phase4" / "stage_c_stress_test.json"
        stress_summary = full_metrics.get("stage_c_stress_test_summary")
        if stress_summary is None and stress_path.is_file():
            raw_st = self._read_json(stress_path)
            stress_summary = {
                "total_cases": raw_st.get("total_cases"),
                "overall_stage_c": raw_st.get("overall_stage_c"),
                "overall_similarity_lt_060": raw_st.get("overall_similarity_lt_060"),
                "overall_similarity_lt_025": raw_st.get("overall_similarity_lt_025"),
                "per_condition": raw_st.get("per_condition"),
            }

        err_path = results_dir / "phase4" / "phase4_error_analysis_examples.json"
        error_examples = self._read_json(err_path) if err_path.is_file() else []

        ds_path = results_dir / "phase2" / "dataset_statistics.json"
        dataset_stats = self._read_json(ds_path) if ds_path.is_file() else None

        claims_path = results_dir / "phase2" / "stage_a_claim_stats.json"
        claim_stats = self._read_json(claims_path) if claims_path.is_file() else None

        training_runs: list[dict[str, Any]] = []
        for label, hist_rel in (
            ("baseline_ft_flan_t5", Path("phase2") / "baseline_training_history.json"),
            ("ablation_findings_only_flan_t5", Path("phase3") / "ablation_findings_only_training_history.json"),
            ("proposed_claim_guided_flan_t5", Path("phase3") / "claim_guided_training_history.json"),
        ):
            hist_file = results_dir / hist_rel
            if hist_file.is_file():
                hist = self._read_json(hist_file)
                training_runs.append(
                    {
                        "model": label,
                        "mode": hist.get("mode"),
                        "base_model_name": hist.get("base_model_name"),
                        "trainable_params": hist.get("trainable_params"),
                        "epochs": hist.get("epochs"),
                        "max_source_len": hist.get("max_source_len"),
                        "train_runtime_seconds": hist.get("train_runtime_seconds"),
                        "final_train_loss": hist.get("final_train_loss"),
                        "best_metric_eval_loss": hist.get("best_metric_eval_loss"),
                        "device": hist.get("device"),
                    }
                )

        return {
            "verifier_model": full_metrics.get("verifier_model"),
            "radgraph_upstream_available": full_metrics.get("radgraph_upstream_available"),
            "radgraph_upstream_error": full_metrics.get("radgraph_upstream_error"),
            "stage_c_stress_test_summary": stress_summary,
            "results": full_metrics.get("results"),
            "error_analysis_examples": error_examples,
            "dataset_statistics": dataset_stats,
            "stage_a_claim_stats": claim_stats,
            "training_runs": training_runs,
            "disclaimer": DEFAULT_VERIFICATION_DISCLAIMER,
        }

    def get_sample_reports(self) -> list[SampleReportItem]:
        """Return curated public OpenI sample radiology reports for demonstration."""
        sample_file = self.settings.data_path / "curated" / "sample_reports.json"
        raw = self._read_json(sample_file)
        return [
            SampleReportItem(
                report_id=str(item["report_id"]),
                patient_uid=str(item["patient_uid"]),
                stratum=str(item["stratum"]),
                source_report=str(item["source_report"]),
            )
            for item in raw
        ]
