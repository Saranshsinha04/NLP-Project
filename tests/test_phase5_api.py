"""Phase 5 backend unit and FastAPI integration tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.config import APISettings
from src.api.main import create_app
from src.verification.schema import DEFAULT_VERIFICATION_DISCLAIMER


def _build_minimal_pdf(text: str) -> bytes:
    """Create a minimal spec-valid single-page PDF containing selectable ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 11 Tf 50 750 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_start = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(buf)


@pytest.fixture(scope="module")
def client() -> TestClient:
    app = create_app(settings=APISettings())
    with TestClient(app) as tc:
        yield tc


def test_health_and_research_and_samples_endpoints(client: TestClient) -> None:
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert "X-Request-ID" in health_res.headers
    health = health_res.json()
    assert health["status"] == "ok"
    assert health["checkpoints_available"]["claim_guided"] is True
    assert health["checkpoints_available"]["baseline"] is True
    assert health["checkpoints_available"]["ablation_findings_only"] is True
    assert health["research_metrics_available"] is True
    assert health["disclaimer"] == DEFAULT_VERIFICATION_DISCLAIMER

    samples_res = client.get("/api/reports/samples")
    assert samples_res.status_code == 200
    samples = samples_res.json()
    assert isinstance(samples, list) and len(samples) >= 5
    assert {"report_id", "patient_uid", "stratum", "source_report"} <= set(samples[0].keys())

    metrics_res = client.get("/api/research/metrics")
    assert metrics_res.status_code == 200
    metrics = metrics_res.json()
    for model_key in (
        "zero_shot_flan_t5",
        "baseline_ft_flan_t5",
        "ablation_findings_only_flan_t5",
        "proposed_claim_guided_flan_t5",
    ):
        assert model_key in metrics["results"]
    assert metrics["stage_c_stress_test_summary"]["total_cases"] == 250
    assert len(metrics["error_analysis_examples"]) >= 5
    assert metrics["dataset_statistics"]["leakage_verification"]["leakage_free"] is True
    assert len(metrics["training_runs"]) == 3


def test_upload_endpoint_validation_and_parsing(client: TestClient) -> None:
    # 1. Valid .txt
    txt_res = client.post(
        "/api/reports/upload",
        files={"file": ("report.txt", b"FINDINGS: Lungs are clear.\r\n\r\nNo effusion.", "text/plain")},
    )
    assert txt_res.status_code == 200
    txt_data = txt_res.json()
    assert txt_data["file_type"] == "txt"
    assert txt_data["page_count"] is None
    assert "Lungs are clear." in txt_data["extracted_text"]

    # 2. Valid in-memory .pdf
    pdf_bytes = _build_minimal_pdf("FINDINGS: Lungs are clear. No pleural effusion.")
    pdf_res = client.post(
        "/api/reports/upload",
        files={"file": ("cxr.pdf", pdf_bytes, "application/pdf")},
    )
    assert pdf_res.status_code == 200
    pdf_data = pdf_res.json()
    assert pdf_data["file_type"] == "pdf"
    assert pdf_data["page_count"] == 1
    assert "Lungs are clear" in pdf_data["extracted_text"]

    # 3. Invalid extension -> 400
    bad_ext = client.post(
        "/api/reports/upload",
        files={"file": ("report.docx", b"fake", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400
    assert bad_ext.json()["error"] == "unsupported_file_type"

    # 4. Empty file -> 400
    empty_res = client.post(
        "/api/reports/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty_res.status_code == 400
    assert empty_res.json()["error"] == "empty_file"

    # 5. Oversized >5 MB -> 413
    oversized_bytes = b"A" * (5 * 1024 * 1024 + 16)
    big_res = client.post(
        "/api/reports/upload",
        files={"file": ("huge.txt", oversized_bytes, "text/plain")},
    )
    assert big_res.status_code == 413
    assert big_res.json()["error"] == "file_too_large"

    # 6. Corrupted PDF -> 400
    bad_pdf = client.post(
        "/api/reports/upload",
        files={"file": ("broken.pdf", b"%PDF-1.4\ncorrupted-garbage", "application/pdf")},
    )
    assert bad_pdf.status_code == 400

    # 7. Whitespace-only .txt -> 422
    blank_txt = client.post(
        "/api/reports/upload",
        files={"file": ("blank.txt", b"   \n\t  ", "text/plain")},
    )
    assert blank_txt.status_code == 422


def test_verify_endpoint_statuses_and_validation(client: TestClient) -> None:
    # 1. Cleanly preserved
    ok_res = client.post(
        "/api/reports/verify",
        json={
            "source_report": "FINDINGS: No focal consolidation or pleural effusion. Lungs are clear.",
            "simplified_report": "There is no localized consolidation or fluid around the lungs. The lungs look clear.",
        },
    )
    assert ok_res.status_code == 200
    ok_data = ok_res.json()
    assert ok_data["verification"]["needs_human_review"] is False
    assert ok_data["verification"]["summary"]["preserved_count"] == 3

    # 2. Polarity flip
    pol_res = client.post(
        "/api/reports/verify",
        json={
            "source_report": "FINDINGS: No pleural effusion.",
            "simplified_report": "There is fluid around the lungs.",
        },
    )
    assert pol_res.status_code == 200
    pol_data = pol_res.json()
    assert pol_data["verification"]["needs_human_review"] is True
    assert pol_data["verification"]["summary"]["polarity_changed_count"] == 1

    # 3. Certainty escalation
    cert_res = client.post(
        "/api/reports/verify",
        json={
            "source_report": "FINDINGS: Mild cardiomegaly cannot be excluded.",
            "simplified_report": "There is mild cardiomegaly.",
        },
    )
    assert cert_res.status_code == 200
    cert_data = cert_res.json()
    assert cert_data["verification"]["needs_human_review"] is True
    assert cert_data["verification"]["summary"]["certainty_changed_count"] == 1

    # 4. Unsupported claim hallucination
    unsup_res = client.post(
        "/api/reports/verify",
        json={
            "source_report": "FINDINGS: Lungs are clear.",
            "simplified_report": "The lungs look clear. There is also a large collapsed lung.",
        },
    )
    assert unsup_res.status_code == 200
    unsup_data = unsup_res.json()
    assert unsup_data["verification"]["needs_human_review"] is True
    assert unsup_data["verification"]["summary"]["unsupported_count"] >= 1

    # 5. Invalid empty input -> 422
    bad_res = client.post(
        "/api/reports/verify",
        json={"source_report": "  ", "simplified_report": ""},
    )
    assert bad_res.status_code == 422


def test_simplify_endpoint_end_to_end_claim_guided_and_baseline(client: TestClient) -> None:
    sample_report = (
        "FINDINGS: Heart size moderately enlarged. No focal alveolar consolidation, "
        "pleural effusion, or pneumothorax. Mild cardiomegaly cannot be excluded.\n"
        "IMPRESSION: No acute cardiopulmonary abnormality."
    )
    for mode in ("claim_guided", "baseline"):
        res = client.post(
            "/api/reports/simplify",
            json={"report_text": sample_report, "model_mode": mode, "num_beams": 4},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["model_mode"] == mode
        assert len(data["simplified_report"]) > 15
        assert len(data["extracted_claims"]["claims"]) >= 4
        assert data["verification"]["verifier_model"] == "cross-encoder/nli-deberta-v3-small"
        assert data["readability"]["limitation_note"]
        assert data["timing"]["generation_ms"] > 0.0
        assert data["timing"]["verification_ms"] > 0.0
        assert data["timing"]["total_ms"] >= data["timing"]["generation_ms"]
        assert data["disclaimer"] == DEFAULT_VERIFICATION_DISCLAIMER
