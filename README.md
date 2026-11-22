# ClaimPreserve — Explainable Radiology Report Simplification

**ClaimPreserve** is an explainable clinical NLP research system investigating whether explicit **clinical claim extraction**, **claim-guided sequence-to-sequence fine-tuning**, and **independent post-generation NLI verification** reduce information loss, uncertainty distortion, and unsupported statements in patient-facing radiology report simplification compared with conventional fine-tuned summarization models.

> **Clinical & Research Safety Disclaimer:** ClaimPreserve is an experimental NLP research prototype—**not** a medical device, clinical decision tool, or diagnostic guarantee. Automated verification audits linguistic and structured claim consistency against the source radiology report and flags discrepancies or inconclusive statements for human clinician review.

---

## Research Question

> *Does explicitly extracting, preserving, and verifying clinical claims during radiology report simplification reduce information loss, uncertainty distortion, and unsupported statements compared with conventional fine-tuned summarization models?*

```mermaid
flowchart LR
    A["Original Radiology Report"] --> S1["Stage A: Clinical Claim Extractor (JSON + Char Spans)"]
    A --> S2["Stage B: Fine-Tuned FLAN-T5-Small (Baseline vs Ablation vs Claim-Guided)"]
    S1 -->|"Canonical Finding, Anatomy, Polarity, Certainty, Severity"| S2
    S2 --> O["Patient-Friendly Simplified Report"]
    S1 --> S3["Stage C: Independent Verifier (DeBERTa-v3 NLI + Abstention)"]
    O -->|"Independent Re-Extraction & Evidence Matching"| S3
    S3 --> R["Evidence-Linked Verification Report & Human Review Flags"]
```

---

## One-Step Docker Stack (Recommended Deployment)

The entire ClaimPreserve stack (**FastAPI backend + fine-tuned Stage B/C models + Next.js clinical frontend**) runs in a single command using [docker-compose.yml](docker-compose.yml).

### Prerequisites
- Docker Engine / Docker Desktop with Docker Compose v2+ (`docker compose`)
- Local trained checkpoints under `checkpoints/` (`baseline_flan_t5`, `ablation_findings_only_flan_t5`, `claim_guided_flan_t5`) and evaluation artifacts under `results/`
- *(First run only)* Network access to cache `cross-encoder/nli-deberta-v3-small` into the persistent `claimpreserve_hf_cache` Docker volume (`~550 MB`)

### Run Everything in One Step

**Windows (PowerShell):**
```powershell
.\start.ps1
```

**Linux / macOS (POSIX shell):**
```sh
./start.sh
```

**Direct Docker Compose (CPU default — works out of the box):**
```bash
docker compose up --build
```

**With NVIDIA CUDA GPU Acceleration:**
```bash
# Direct Compose:
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build

# Or via launcher scripts:
.\start.ps1 -Gpu
./start.sh --gpu
```

**Stop the Stack:**
```bash
docker compose down
```

Once healthy:
- **Web Interface:** `http://localhost:3000`
- **FastAPI Swagger Docs:** `http://localhost:8000/docs`
- **Backend Health Endpoint:** `http://localhost:8000/api/health`

*(Optional build customization: override `NEXT_PUBLIC_API_URL` if hosting the backend on another host, e.g. `NEXT_PUBLIC_API_URL=http://my-host:8000 docker compose up --build`.)*

---

## Local Non-Docker Development Setup

If running natively without Docker (e.g., on Windows with Python 3.13 + Node.js 22):

```powershell
# 1. Configure environment
copy .env.example .env

# 2. Activate virtual environment (or create and install requirements.txt)
.\.venv\Scripts\Activate.ps1

# 3. Start FastAPI backend
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# 4. In another terminal, install & launch Next.js frontend
npm --prefix frontend install
npm --prefix frontend run dev
```

*(Note: GPU training uses PyTorch CUDA FP32; see [Hardware & Environment Feasibility](docs/hardware_feasibility.md).)*

---

## Web Application & Backend API Overview

### Four Frontend Pages ([frontend/src/app/](frontend/src/app/))
1. **Report Simplification & Document Review (`/`)**:
   - Drag-and-drop or select **digital PDFs, scanned PDFs, mixed PDFs, photographed medical reports (`.jpg`, `.jpeg`, `.png`), or `.txt` files** (up to `15 MB`, validated by magic bytes) — or paste radiology text directly / load curated OpenI samples.
   - Live **6-stage Document Processing Tracker**: Reading document → Inspecting PDF structure → Extracting embedded text → Running OCR where required → Checking extraction quality → Preparing report for NLP processing.
   - **Extracted Text Review Screen**: Inspects quality classification (`HIGH` / `MEDIUM` / `LOW`), extraction warnings, per-page OCR metadata, separated clinical sections vs. isolated administrative/signature blocks, editable extracted text, **Reprocess Document** (standard / adaptive binarization / 400 DPI), and **Confirm and Generate Summary** (automatically blocks `LOW`-quality extraction until reviewed/edited/confirmed; explicitly notes OCR confidence ≠ medical accuracy).
2. **Simplified Results (`/results`)**:
   - **A. Simple Explanation**: Plain-language summary, extracted document quality badge, latency breakdown, Flesch Reading Ease & sentence-length comparison with medical readability caveats, and an interactive **Re-verify Custom Edit** drawer (`POST /api/reports/verify`).
   - **B. Important Clinical Claims**: Structured table of finding, anatomical location, polarity, certainty, severity, source supporting sentence, and **original document `Page N` traceability badge**.
   - **C. Verification Results**: Summary counters and evidence-linked audit items (`preserved`, `missing`, `polarity_changed`, `certainty_changed`, `unsupported`, `inconclusive_human_review`) with DeBERTa NLI probabilities, page badges, and clinician-review alert banners.
3. **Original vs Simplified (`/compare`)**: Side-by-side traceability view linking every extracted or unsupported claim directly to highlighted exact character offsets (`char_start`–`char_end`, `simplified_char_start`–`simplified_char_end`) and original PDF page numbers (`Page N`).
4. **Research Dashboard (`/research`)**: Dynamically visualizes live Phase 4 experimental results from `GET /api/research/metrics` across `test` (`n = 313`) and `researcher_audited_50` (`n = 50`), including the 250-case perturbation stress test, model comparison tables, latency benchmarks, and qualitative error analysis examples.

### FastAPI Endpoints ([src/api/main.py](src/api/main.py))
| Method & Route | Description |
| :--- | :--- |
| `POST /api/documents/upload` | Validates PDF, JPG, JPEG, PNG, and TXT uploads (`max 15 MB`) using magic-byte signatures and inspects page structure. |
| `POST /api/documents/extract` | Runs hybrid native (`PyMuPDF` + `pdfplumber`) + local OCR (`RapidOCR PP-OCR` ONNX + optional `Tesseract`) extraction synchronously or in a FastAPI `BackgroundTasks` worker (`background=true` → `202`). |
| `POST /api/documents/reprocess` | Re-runs page OCR with selectable preprocessing (`standard`, `adaptive_threshold`, `high_dpi_400`) and forced OCR. |
| `POST /api/documents/review` | Saves user-verified/edited extracted text, re-segments clinical sections, and lifts `LOW`-quality summarization blocks. |
| `GET /api/documents/{document_id}/status` | Returns real-time 6-stage ingestion progress and completed extraction output without logging PHI. |
| `POST /api/reports/simplify` | Runs Stage A claim extraction, Stage B FLAN-T5 simplification, Stage C NLI verification, and page traceability mapping (`HTTP 409` if linked to unreviewed `LOW`-quality extraction). |
| `POST /api/reports/upload` | Legacy `.pdf` / `.txt` upload endpoint (`max 5 MB`), upgraded with transparent hybrid OCR fallback for scanned PDFs. |
| `POST /api/reports/verify` | Audits any custom `(source_report, simplified_report)` pair via Stage A + Stage C. |
| `GET /api/health` | Reports API readiness, CUDA status, available checkpoints, loaded NLI verifier, and research metrics status. |
| `GET /api/research/metrics` | Serves actual Phase 2–4 JSON evaluation results, stress test benchmarks, dataset stats, and error examples. |
| `GET /api/reports/samples` | Returns curated public OpenI sample radiology reports (`data/curated/sample_reports.json`). |

---

## Hybrid PDF Extraction & Local OCR Architecture ([src/documents/](src/documents/))

ClaimPreserve routes every uploaded page independently so digital pages preserve exact selectable text while scanned/photographed pages undergo OpenCV preprocessing and local CPU ONNX OCR (**no external cloud OCR calls, no PHI logged**):

1. **Page Inspection (`src/documents/pipeline.py`)**: Inspects per-page substantive embedded characters, raster image coverage ratios, and font encoding artifacts (`\ufffd` / `(cid:*)`). Scanned PDFs with decorative or boilerplate-only text layers (e.g., vendor headers/tildes over a scanned image) automatically route to 300/400 DPI rasterization + OCR.
2. **Preprocessing & Selective Enhancement (`src/documents/preprocessing.py`)**: Grayscale normalization, upscaling for `< 900 px` phone images, automatic skew estimation and rotation correction (for tilts `>= 2.2°`), selective CLAHE contrast boost / bilateral denoising for dim/blurry images, and optional adaptive binarization.
3. **Local OCR Engine Selection Rationale (`src/documents/ocr_engine.py`)**: Uses **`rapidocr-onnxruntime`** (PP-OCR ONNX models, `~12.3 MB`, offline CPU inference) with whitespace word-gap chunking for wide medical lines and line-confidence provenance, plus automatic fallback to adaptive thresholding and **`pytesseract`** (when `tesseract` binary is available, e.g., inside `Dockerfile.backend`). This avoids heavy TensorFlow/Paddle framework conflicts on Python 3.13 while remaining 100% local.
4. **Medical Section Segmentation & QA Gate (`src/documents/section_parser.py`, `quality_assessor.py`)**: Separates clinical sections (`examination`, `clinical_history`, `indications`, `procedure`, `findings`, `impression`, `recommendations`) from hospital headers/footers and physician signatures, classifies document extraction as `HIGH`, `MEDIUM`, or `LOW`, and enforces an `HTTP 409` summarization block on unreviewed `LOW`-quality extractions.
5. **Multi-Domain Plain-English Simplifier & Cross-Organ Guard (`src/models/plain_english.py`)**: Automatically detects the scan domain (`chest_xray`, `sinus_ent`, `neuro`, `abdomen_pelvis`, `msk_spine`, `general`). Chest X-rays use fine-tuned Stage B FLAN-T5 models followed by everyday-English readability smoothing and cross-domain hallucination checks, while non-chest exams route through the multi-organ everyday-English translator (filtering technical acquisition jargon) and Stage C NLI verification so OpenI chest-X-ray weights never fabricate thoracic findings on sinus, brain, or abdominal scans.

### Verified OCR Benchmark Results ([`results/ocr/ocr_benchmark_results.json`](results/ocr/ocr_benchmark_results.json))
| Benchmark Case | Method / Engine | Quality | Mean OCR Conf. | CER ↓ | WER ↓ | Clinical Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Real Regression PDF (`CT-Sinus-Without-Contrast.pdf`)** | `ocr` (`rapidocr_ppocr`) | `medium` | `0.8674` | `0.0023` | `0.0169` | **`9 / 9 (100%)`** |
| **Digital Native PDF (Measurements / Uncertainty)** | `native` (`native_pymupdf`) | `high` | — | `0.0000` | `0.0000` | **`4 / 4 (100%)`** |
| **Scanned Image PDF** | `ocr` (`rapidocr_ppocr`) | `high` | `0.8700` | `0.0043` | `0.0571` | `3 / 4 (75%)` |
| **Multi-Page Scanned PDF (2 Pages)** | `ocr` (`rapidocr_ppocr`) | `high` | `0.8708` | `0.0000` | `0.0000` | **`3 / 3 (100%)`** |
| **Mixed Digital + Scanned Hybrid PDF (2 Pages)** | `hybrid` (`native_pymupdf, rapidocr_ppocr_adaptive_fallback`) | `high` | `0.8859` | `0.0000` | `0.0000` | **`3 / 3 (100%)`** |
| **Low-Resolution JPEG Photo (`750x375` upscaled)** | `ocr` (`rapidocr_ppocr`) | `medium` | `0.8905` | `0.0000` | `0.0000` | **`2 / 2 (100%)`** |
| **Degraded / Skewed (`3.2°`) / Noisy Low-Contrast PNG** | `ocr` (`rapidocr_ppocr`) | `medium` | `0.8818` | `0.0000` | `0.0000` | **`2 / 2 (100%)`** |
| **Blank / Unreadable PDF Gate Check** | `ocr` (`none`) | `low` (`blocked`) | — | — | — | `blocks_auto_summarization = true` |

---

## Dataset, Leakage Prevention & Reproducible Pipeline

- **Corpus:** OpenI / IU X-Ray (`3,955` XMLs parsed → `3,927` usable reports → `3,128` exact unique → `3,112` semantic clusters).
- **Zero-Leakage Splitting:** Patient/cluster-grouped `train = 2,502`, `val = 313`, `test = 313` (`0` report, patient, exact-hash, or near-duplicate cluster overlap across splits), plus a stratified `50`-report `researcher_audited_v1` subset strictly inside `test`.
- **Reproducible Experiment Commands:**
  ```powershell
  python scripts/phase1_hardware_check.py
  python scripts/phase1_dataset_feasibility.py
  python scripts/phase2_prepare_dataset.py
  python scripts/phase2_extract_claims.py
  python scripts/phase2_build_audited_eval.py
  python src/models/train_simplifier.py --mode baseline --model-name google/flan-t5-small --output-dir checkpoints/baseline_flan_t5 --history-path results/phase2/baseline_training_history.json --max-source-len 512 --batch-size 4 --grad-accum 4 --lr 2e-4
  python src/models/train_simplifier.py --mode ablation_findings_only --model-name google/flan-t5-small --claims-train-file data/processed/claims_train.jsonl --claims-val-file data/processed/claims_val.jsonl --output-dir checkpoints/ablation_findings_only_flan_t5 --history-path results/phase3/ablation_findings_only_training_history.json --max-source-len 640 --batch-size 4 --grad-accum 4 --lr 2e-4
  python src/models/train_simplifier.py --mode claim_guided --model-name google/flan-t5-small --claims-train-file data/processed/claims_train.jsonl --claims-val-file data/processed/claims_val.jsonl --output-dir checkpoints/claim_guided_flan_t5 --history-path results/phase3/claim_guided_training_history.json --max-source-len 640 --batch-size 4 --grad-accum 4 --lr 2e-4
  python scripts/phase4_verifier_stress_test.py
  python scripts/phase4_full_evaluation.py
  ```

---

## Key Experimental Results (Verified Phase 4 Outputs)

### 1. Held-Out Test Split (`n = 313`, `1,504` source claims)
| Model Configuration | ROUGE-L | BERTScore F1 | RG-Schema F1 | Claim Cov. | Strict Pres. | Pol. Pres. | Unc. Pres. | Contradiction | Unsup. Rate | Flagged / Clean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot_flan_t5` | `0.2199` | `0.8670` | `0.4139` | `0.6835` | `0.3178` | `0.5846` | `0.5224` | `0.2839` | **`0.0000`** | `87.86% / 12.14%` |
| `baseline_ft_flan_t5` | `0.8934` | `0.9788` | `0.5618` | **`0.9987`** | **`0.8338`** | `0.9194` | **`0.7455`** | `0.0805` | `0.0163` | **`46.65% / 53.35%`** |
| `ablation_findings_only_flan_t5` | `0.8969` | `0.9799` | `0.5506` | `0.9980` | `0.8185` | `0.9174` | `0.7273` | `0.0824` | `0.0092` | `48.24% / 51.76%` |
| `proposed_claim_guided_flan_t5` | **`0.8989`** | **`0.9807`** | **`0.5629`** | **`0.9987`** | `0.8152` | **`0.9214`** | `0.6545` | **`0.0785`** | `0.0200` | `50.48% / 49.52%` |

### 2. Stage C Verifier 250-Case Perturbation Stress Test vs. Surface Similarity
| Verifier / Heuristic | Precision | Recall | F1 | Accuracy | Specificity on Faithful (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage C Verifier (Claim + DeBERTa NLI)** | **`0.9158`** | `0.8700` | **`0.8923`** | **`0.8320`** | **`0.6800`** |
| Surface Similarity (`< 0.60`) | `0.8000` | `1.0000` | `0.8889` | `0.8000` | `0.0000` |
| Surface Similarity (`< 0.25`) | `0.7991` | `0.8950` | `0.8443` | `0.7360` | `0.1000` |

**Core Research Finding:** At `77M` parameters (`flan-t5-small`), claim-guided fine-tuning achieves the lowest validation loss (`0.0551` vs `0.0621`), highest ROUGE-L (`0.8989`), highest BERTScore (`0.9807`), highest `radgraph_schema_f1_vs_source` (`0.5629`), and highest polarity preservation (`0.9214`), **yet trails baseline fine-tuning on matched uncertainty preservation (`0.6545` vs `0.7455`)**—demonstrating honestly that input-side claim prompting alone cannot guarantee clinical safety (`46.65%–50.48%` of test reports still trigger Stage C flags for contradictions, certainty shifts, unsupported claims, or low-entailment ambiguity). **Independent Stage C NLI verification and human-review abstention remain mandatory safeguards** (see [Evaluation & Error Analysis](docs/evaluation_and_error_analysis.md)).

*(Compatibility note: upstream `radgraph==0.1.18` fails under `transformers==5.24.0` with `AttributeError: BertTokenizer has no attribute encode_plus`, so ClaimPreserve evaluates structural entities using deterministic `radgraph_schema_f1`.)*

---

## Testing & Verification

```powershell
# Phase 1–4, Phase 6 & OCR unit suite
$env:HF_HUB_OFFLINE='1'; .\.venv\Scripts\python.exe -m pytest -v tests\test_phase1_environment.py tests\test_phase2_data_and_claims.py tests\test_phase3_claim_guided.py tests\test_phase4_verification.py tests\test_phase6_deployment.py tests\test_ocr_pipeline.py -k "not test_api"

# Phase 5 & OCR FastAPI integration suite
$env:HF_HUB_OFFLINE='1'; .\.venv\Scripts\python.exe -m pytest -v tests\test_phase5_api.py tests\test_ocr_pipeline.py -k "test_phase5 or test_api"

# Hybrid OCR multi-scenario benchmark (outputs results/ocr/ocr_benchmark_results.json)
.\.venv\Scripts\python.exe scripts\evaluate_ocr_benchmark.py

# Frontend typecheck & production build
npm --prefix frontend run typecheck
npm --prefix frontend run build
```

---

## Research Deliverables & Documentation Index

- [Research Problem Statement](docs/research_problem_statement.md)
- [Literature Review & Novelty Validation](docs/literature_review.md)
- [Dataset Feasibility & Provenance Protocol](docs/dataset_feasibility.md)
- [Hardware & Environment Feasibility](docs/hardware_feasibility.md)
- [Dataset Documentation](docs/dataset_documentation.md)
- [Claim-Guided Methodology & Phase 3 Ablation](docs/claim_guided_methodology.md)
- [Phase 4 Evaluation & Error Analysis](docs/evaluation_and_error_analysis.md)
