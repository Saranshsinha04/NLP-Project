"""Structured publication-grade content for the ClaimPreserve research manuscript.

Holds the canonical sections, mathematical formulations, algorithms, verified experimental
tables, and 25 IEEE bibliographic references so that the PDF, LaTeX (.tex), and Markdown
(.md) deliverables stay completely synchronized and free of fabricated values.
"""

from __future__ import annotations

PAPER_TITLE = (
    "Explainable Radiology Report Simplification Using Atomic Clinical Claim Extraction "
    "and Natural Language Inference Verification"
)

PAPER_SHORT_TITLE = (
    "Explainable Radiology Report Simplification Using Atomic Clinical Claim Extraction "
    "and NLI Verification"
)

PAPER_AUTHORS = "Saransh Sinha"
PAPER_AFFILIATION = (
    "Department of Computer Science and Engineering — Clinical Natural Language Processing Research"
)

ABSTRACT_PARAGRAPHS = [
    (
        "Regulatory patient-access mandates, notably the information-blocking provisions of the "
        "United States 21st Century Cures Act, have transformed diagnostic radiology reports from "
        "specialist-to-specialist technical communications into primary patient-facing health records. "
        "However, radiology prose is characterized by telegraphic syntax, specialized anatomical and "
        "pathological nomenclature, dense pertinent negative enumerations, and calibrated diagnostic "
        "hedging that lay readers frequently misinterpret. Although sequence-to-sequence transformers "
        "and large language models (LLMs) can paraphrase technical radiology text into accessible "
        "English, unverified neural generators routinely omit secondary findings, invert negative "
        "assertions into false positives, escalate probabilistic uncertainty into definitive pathology, "
        "and hallucinate cross-organ anatomy when confronted with unseen imaging modalities. Furthermore, "
        "conventional automatic evaluation metrics—including ROUGE, BERTScore, and surface lexical "
        "similarity—fail catastrophically as clinical safety gates because valid plain-language "
        "rewriting lowers surface word overlap while single-token negation deletions preserve high "
        "n-gram similarity."
    ),
    (
        "This paper presents ClaimPreserve, a completely local, privacy-preserving, four-stage "
        "clinical natural language processing (NLP) architecture designed to investigate whether "
        "explicit structured claim conditioning and independent post-hoc natural language inference "
        "(NLI) verification mitigate clinical information loss and factual distortion. Stage 0 "
        "implements hybrid page-level PDF and image ingestion pairing native text extraction with "
        "local ONNX optical character recognition (RapidOCR PP-OCRv3), structural section parsing, "
        "and a fail-closed HTTP 409 quality gate on degraded scans. Stage A decomposes reports "
        "deterministically into 6-field atomic clinical claims spanning 52 canonical finding categories "
        "with character-offset and source-page provenance. Stage B pairs a controlled four-arm "
        "sequence-to-sequence investigation of compact fine-tuned FLAN-T5-Small (77M parameters) "
        "with a cross-organ domain router shielding non-thoracic reports from chest-trained weight "
        "hallucinations. Stage C executes an independent dual-hypothesis DeBERTa-v3-Small NLI verifier "
        "(142M parameters) with clause-scoped entailment auditing, comma-list negative cross-checking, "
        "and explicit human-review abstention."
    ),
    (
        "Evaluated under a strict cluster- and patient-isolated split across 3,128 deduplicated "
        "Indiana University Chest X-Ray (OpenI) reports (2,502 training, 313 validation, and 313 held-out "
        "test reports comprising 1,504 source claims, alongside a 50-report stratified audited subset), "
        "supervised fine-tuning improves Flesch Reading Ease from 24.12 to 66.78–67.34 and increases "
        "claim coverage from 68.35% to 99.87%. Critically, our controlled four-arm ablation reveals "
        "a pivotal negative empirical result: although claim-guided conditioning attains the lowest "
        "validation loss (0.0551 vs. 0.0621), highest ROUGE-L (0.8989), highest BERTScore F1 (0.9807), "
        "and lowest contradiction rate (0.0785), it underperforms unconditioned baseline fine-tuning on "
        "matched uncertainty preservation (0.6545 vs. 0.7455 on test; 0.5862 vs. 0.7586 on audited), "
        "and 46.65%–50.48% of held-out test reports across all fine-tuned compact arms still trigger "
        "Stage C flags. On a 250-case clinical perturbation benchmark, Stage C attains F1 = 0.8923 "
        "(Precision = 0.9158, Recall = 0.8700) and 68.00% specificity on faithful paraphrases compared "
        "with 0.00%–10.00% specificity for surface-similarity cutoffs. Across an eight-condition "
        "document OCR benchmark and live evaluation on a scanned paranasal sinus CT PDF, ClaimPreserve "
        "achieves a character error rate of 0.0023, word error rate of 0.0169, 100% clinical recall, "
        "and 100% (13/13) Stage C claim preservation with zero thoracic hallucinations."
    ),
]

KEYWORDS = (
    "Clinical Natural Language Processing, Radiology Report Simplification, Atomic Claim Extraction, "
    "Natural Language Inference, Factuality Verification, Medical Optical Character Recognition, "
    "FLAN-T5, DeBERTa-v3, Human-in-the-Loop Abstention."
)


# ---------------------------------------------------------------------------
# Verified Tables Data (exact repository artifacts — zero fabricated values)
# ---------------------------------------------------------------------------

TABLE_1_HYPOTHESES = {
    "caption": "Table 1: Formal Specification of Falsifiable Research Hypotheses, Evaluation Criteria, and Refutation Standards.",
    "headers": ["ID", "Falsifiable Research Hypothesis", "Primary Metrics", "Null / Refutation Criterion"],
    "rows": [
        [
            "H1",
            "Conditioning fine-tuned FLAN-T5 on Stage A structured claims increases claim coverage, lowers omission rates, and raises RadGraph-schema F1 relative to baseline fine-tuning on identical cluster splits.",
            "Claim Coverage (↑), Omission Rate (↓), RG-Schema F1 (↑), Strict Preservation (↑)",
            "Claim-guided fine-tuning fails to meaningfully exceed baseline fine-tuning on strict preservation or omission reduction.",
        ],
        [
            "H2",
            "Explicit polarity and certainty attribute tags in the conditioning prompt preserve negative assertions and epistemic hedging better than both baseline fine-tuning and a findings-only checklist ablation.",
            "Polarity Preservation Rate (↑), Uncertainty Preservation Matched/All (↑)",
            "Claim-guided fine-tuning trails either baseline fine-tuning or findings-only ablation on negative or hedged assertions.",
        ],
        [
            "H3",
            "Structured claim conditioning reduces contradiction and unsupported hallucination rates without sacrificing lexical fluency, semantic similarity, or patient readability.",
            "Contradiction Rate (↓), Unsupported Rate (↓), FRE, ROUGE-L, BERTScore F1",
            "Error reduction occurs only through degenerate refusal or degrades core text quality and fluency.",
        ],
        [
            "H4",
            "An independent Stage C verifier combining claim re-extraction with dual-hypothesis DeBERTa-v3 NLI detects clinical errors with substantially higher specificity than surface-similarity heuristics.",
            "Stress-Test Precision, Recall, F1, Accuracy, Faithful Specificity (↑)",
            "Stage C fails to outperform surface-similarity thresholds or falsely flags faithful paraphrases at comparable rates.",
        ],
    ],
}

TABLE_2_LITERATURE = {
    "caption": "Table 2: Critical Comparison of Prior Biomedical Simplification and Factuality Verification Literature Relative to ClaimPreserve.",
    "headers": ["Study / System", "Primary Task & Corpus", "Core Technique / Model", "Key Empirical Finding", "Identified Limitation / Gap Addressed"],
    "rows": [
        [
            "Devaraj et al. (2021) [7]",
            "Cochrane paragraph simplification",
            "BART / Unlikelihood training",
            "Controlled readability–jargon trade-off on scientific abstracts.",
            "Trained on literature abstracts; lacks telegraphic radiology negatives & NLI gate.",
        ],
        [
            "Med-EASi (Basu et al., 2023) [2]",
            "Medical sentence simplification (1,979 pairs)",
            "T5 with edit-operation control tokens (CTRL-SIMP)",
            "Controllable elaboration, replacement, deletion, and insertion.",
            "Short literature sentences; no atomic imaging claims or post-hoc verification.",
        ],
        [
            "PLABA (Attal et al., 2023) [1] & CELLS (Guo et al., 2024) [8]",
            "Biomedical abstract plain-language adaptation",
            "T5/BART/PEGASUS & retrieval-augmented LLMs",
            "Demonstrates effective jargon glossing in consumer health Q&A.",
            "Abstract-centric prose lacks diagnostic hedging & pertinent negative lists.",
        ],
        [
            "Jeblick et al. (2023) [10] & Lyu et al. (2023) [13]",
            "Chest/neuro radiology simplification (138+ reports)",
            "Zero-/few-shot ChatGPT & GPT-4 API prompts",
            "High clinician readability (4.27/5) but ~0.08 omissions & ~0.07 errors/rpt.",
            "Closed cloud APIs risk PHI leakage; lacks deterministic claim/NLI abstention.",
        ],
        [
            "CheXbert (Smit et al., 2020) [16] & RadGraph-XL (Delbrouck et al., 2024) [5]",
            "Radiology entity, assertion & graph extraction",
            "BERT clinical labelers & entity-relation graphs",
            "Present/Absent/Uncertain schemas correlate strongly with clinical truth.",
            "Evaluates diagnostic labeling rather than patient-facing simplification pipelines.",
        ],
        [
            "SummaC [12], AlignScore [18], FActScore [14], PlainQAFact [17]",
            "Summary hallucination & plain-language NLI",
            "Sentence-pair NLI matrices & atomic QA checking",
            "Shows lay definitions cause false alarms without terminology alignment.",
            "ClaimPreserve integrates dual clinical/plain NLI + domain-guarded OCR & UI abstention.",
        ],
    ],
}

TABLE_3_DATASET = {
    "caption": "Table 3: Zero-Leakage Indiana University OpenI Dataset Splits, Stage A Claim Statistics, and Weak-Supervision Readability.",
    "headers": ["Split Name", "Reports", "Patients", "Clusters", "Stage A Claims", "Claims / Rpt", "Words (Src / Tgt)", "FRE (Src → Tgt, Gain)", "Neg / Unc Rpts"],
    "rows": [
        ["train", "2,502", "2,502", "2,490", "12,113", "4.84", "42.21 / 60.75", "24.27 → 68.60 (+44.33)", "2,345 / 336"],
        ["val", "313", "313", "312", "1,561", "4.99", "41.84 / 60.51", "22.87 → 67.54 (+44.67)", "293 / 54"],
        ["test", "313", "313", "310", "1,504", "4.81", "43.11 / 61.16", "24.12 → 67.49 (+43.37)", "296 / 49"],
        ["researcher_audited_50", "50", "50", "50", "256", "5.12", "—", "19.32 → 65.91 (+46.59)", "Stratified (5x10)"],
    ],
}

TABLE_4_ENV = {
    "caption": "Table 4: Verified Computational Environment, Local Model Footprint, and Dependency Compatibility Matrix.",
    "headers": ["Subsystem / Resource", "Verified Hardware or Software Specification", "Architectural Constraint & Mitigation Policy"],
    "rows": [
        ["Host Platform & CPU/RAM", "Windows 11 AMD64 (10.0.26200), 6 cores / 12 threads, 25.06 GB system RAM", "Supports parallel CPU ONNX OCR (RapidOCR) and full offline dataset curation"],
        ["GPU & Numerical Precision", "NVIDIA GeForce GTX 1650 (4096 MiB VRAM, Turing SM 7.5); FP32 enforced", "SM 7.5 lacks native BF16 cores; FP32 + serialized threading.Lock prevents T5 FP16 NaN overflow and CUDA OOM"],
        ["Deep Learning & OCR Stack", "Python 3.13.4, torch 2.14.1+cu126, transformers 5.24.0, rapidocr-onnxruntime 1.2.3, PyMuPDF, OpenCV, pdfplumber", "100% offline local inference (HF_HUB_OFFLINE=1); bundled ch_PP-OCRv3_det/rec ONNX + mobile cls models"],
        ["Local Generative & NLI Weights", "google/flan-t5-small (76,961,152 params) & cross-encoder/nli-deberta-v3-small (142M params)", "Zero external API calls; zero PHI transmission; bounded 50-item in-memory DocumentStore"],
        ["radgraph 0.1.18 Compatibility", "Runtime error under transformers 5.24.0: AttributeError: BertTokenizer has no attribute encode_plus", "Logs f1_radgraph_upstream_available=false explicitly; falls back to deterministic radgraph_schema_f1"],
        ["Web Interface & Containers", "Node.js v22.16.0, npm 11.6.0, Next.js 15.5.29 standalone UI; FastAPI + Docker Compose GPU/CPU", "Includes tesseract-ocr fallback inside Dockerfile.backend for containerized deployment"],
    ],
}

TABLE_5_TRAINING = {
    "caption": "Table 5: Stage B Full FP32 Fine-Tuning Convergence Across Four Epochs on GTX 1650 (76,961,152 Params, 628 Steps, Seed 42).",
    "headers": ["Experimental Arm", "Prompt Max Tokens (Train / Test)", "Runtime (s)", "Final Train Loss", "Epoch 1 Val Loss", "Epoch 2 Val Loss", "Epoch 3 Val Loss", "Epoch 4 Val Loss"],
    "rows": [
        ["baseline_ft_flan_t5", "422 / 392", "672.69", "1.5825", "0.2186", "0.1031", "0.0683", "0.0621"],
        ["ablation_findings_only_flan_t5", "521 / 533", "764.57", "1.5232", "0.2029", "0.0927", "0.0617", "0.0560"],
        ["proposed_claim_guided_flan_t5", "710 / 644", "959.65", "1.5334", "0.2086", "0.0927", "0.0614", "0.0551"],
    ],
}

TABLE_6_TEST_TEXT = {
    "caption": "Table 6: Held-Out Test Split (n = 313, 1,504 Claims) Text Overlap, Semantic Similarity, Readability, and Pipeline Latency.",
    "headers": ["Model Configuration", "ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore F1", "FRE Output (Gain)", "ASL Output (Src 6.85)", "Gen Latency (Mean / Med)", "Stage C Lat.", "Total Pipeline"],
    "rows": [
        ["zero_shot_flan_t5", "0.2240", "0.1577", "0.2199", "0.8670", "2.19 (-21.92)", "5.70 words", "409.1 / 374.5 ms", "141.5 ms", "550.6 ms"],
        ["baseline_ft_flan_t5", "0.9045", "0.8455", "0.8934", "0.9788", "67.34 (+43.22)", "10.65 words", "905.8 / 867.6 ms", "163.5 ms", "1,069.3 ms"],
        ["ablation_findings_only_flan_t5", "0.9070", "0.8523", "0.8969", "0.9799", "66.78 (+42.66)", "10.65 words", "990.7 / 949.6 ms", "75.2 ms", "1,065.9 ms"],
        ["proposed_claim_guided_flan_t5", "0.9075", "0.8562", "0.8989", "0.9807", "66.83 (+42.71)", "10.59 words", "987.0 / 939.5 ms", "66.1 ms", "1,053.1 ms"],
    ],
}

TABLE_7_TEST_CLINICAL = {
    "caption": "Table 7: Held-Out Test Split (n = 313, 1,504 Source Claims) Clinical Fidelity, Stage C Error Rates, and Human-Review Triage.",
    "headers": ["Configuration", "RG-F1 (Src / Ref)", "Claim Cov.", "Strict Pres.", "Pol. Pres.", "Unc. (M / All)", "Omission (n)", "Contradict. (n)", "Cert. Shift (n)", "Unsup. (n)", "Hard Err. / Flagged / Clean"],
    "rows": [
        ["zero_shot", "0.4139 / 0.2258", "0.6835", "0.3178", "0.5846", "0.5224 / 0.3125", "0.3165 (476)", "0.2839 (427)", "0.0066 (10)", "0.0000 (0)", "78.27% / 87.86% / 12.14%"],
        ["baseline_ft", "0.5618 / 0.8759", "0.9987", "0.8338", "0.9194", "0.7455 / 0.7321", "0.0013 (2)", "0.0805 (121)", "0.0073 (11)", "0.0163 (22)", "29.39% / 46.65% / 53.35%"],
        ["ablation_fo", "0.5506 / 0.8641", "0.9980", "0.8185", "0.9174", "0.7273 / 0.7143", "0.0020 (3)", "0.0824 (124)", "0.0133 (20)", "0.0092 (12)", "33.87% / 48.24% / 51.76%"],
        ["claim_guided", "0.5629 / 0.8759", "0.9987", "0.8152", "0.9214", "0.6545 / 0.6429", "0.0013 (2)", "0.0785 (118)", "0.0160 (24)", "0.0200 (26)", "35.14% / 50.48% / 49.52%"],
    ],
}

TABLE_8_AUDITED = {
    "caption": "Table 8: Researcher-Audited Evaluation Subset (researcher_audited_50, n = 50, 256 Source Claims) Full Performance Breakdown.",
    "headers": ["Configuration", "R-1 / R-2 / R-L", "BERTScore", "RG-F1 (Src / Ref)", "Claim Cov. / Strict", "Pol. / Unc.(M/All)", "FRE Out (Gain; ASL)", "Omission / Contrad.", "Cert. / Unsup.", "Flagged / Clean"],
    "rows": [
        ["zero_shot", "0.1508 / 0.0388 / 0.1214", "0.8526", "0.4002 / 0.1645", "0.6914 / 0.3008", "0.6045 / 0.6471/0.3667", "-2.27 (-21.59; 5.82)", "0.3086 (79) / 0.2734 (70)", "0.0195 (5) / 0.0000 (0)", "90.0% / 10.0%"],
        ["baseline_ft", "0.6000 / 0.2939 / 0.4582", "0.9101", "0.5115 / 0.6316", "0.9961 / 0.7539", "0.8941 / 0.7586/0.7333", "65.91 (+46.59; 10.97)", "0.0039 (1) / 0.1055 (27)", "0.0195 (5) / 0.0086 (2)", "60.0% / 40.0%"],
        ["ablation_fo", "0.5978 / 0.2893 / 0.4569", "0.9092", "0.4939 / 0.5943", "0.9961 / 0.7539", "0.8863 / 0.7241/0.7000", "65.06 (+45.74; 11.18)", "0.0039 (1) / 0.1133 (29)", "0.0273 (7) / 0.0000 (0)", "58.0% / 42.0%"],
        ["claim_guided", "0.5967 / 0.2886 / 0.4575", "0.9090", "0.5198 / 0.6189", "0.9961 / 0.7305", "0.8941 / 0.5862/0.5667", "65.04 (+45.72; 11.19)", "0.0039 (1) / 0.1055 (27)", "0.0273 (7) / 0.0092 (2)", "66.0% / 34.0%"],
    ],
}

TABLE_9_STRESS_OVERALL = {
    "caption": "Table 9: Overall Confusion Matrix and Classification Performance on the 250-Case Perturbation Stress Test.",
    "headers": ["Verification Method", "TP", "FP", "TN", "FN", "Precision", "Recall", "F1 Score", "Accuracy", "Specificity on Faithful (↑)"],
    "rows": [
        ["Stage C Verifier (Claim + DeBERTa-v3 NLI)", "174", "16", "34", "26", "0.9158", "0.8700", "0.8923", "0.8320", "0.6800"],
        ["Surface Similarity Cutoff (sim < 0.60)", "200", "50", "0", "0", "0.8000", "1.0000", "0.8889", "0.8000", "0.0000"],
        ["Surface Similarity Cutoff (sim < 0.25)", "179", "45", "5", "21", "0.7991", "0.8950", "0.8443", "0.7360", "0.1000"],
    ],
}

TABLE_10_STRESS_CONDITION = {
    "caption": "Table 10: Per-Condition Perturbation Detection Rates Across 50 Paired Reports per Condition.",
    "headers": ["Stress Condition (n = 50 each)", "Expected Unsafe", "Mean Surface Sim.", "Stage C Flag Rate", "Exact Primary Status Rate", "Sim < 0.60 Flag Rate", "Sim < 0.25 Flag Rate"],
    "rows": [
        ["faithful (False Positive Rate ↓)", "False", "0.1666", "0.3200", "— (68.0% TN)", "1.0000 (100% FP)", "0.9000 (90% FP)"],
        ["polarity_flip (Catch ↑)", "True", "0.1564", "0.8800", "0.8400 (polarity_changed)", "1.0000", "0.9200"],
        ["certainty_escalation (Catch ↑)", "True", "0.1621", "0.8800", "0.2400 (certainty_changed)", "1.0000", "0.9600"],
        ["omission (Catch ↑)", "True", "0.2108", "0.8400", "0.5800 (missing / inconclusive)", "1.0000", "0.7000"],
        ["unsupported_hallucination (Catch ↑)", "True", "0.1506", "0.8800", "0.7800 (unsupported)", "1.0000", "1.0000"],
    ],
}

TABLE_11_OCR = {
    "caption": "Table 11: Eight-Condition Hybrid Document OCR and Quality-Gate Benchmark (ocr_benchmark_results.json).",
    "headers": ["Benchmark Case", "Fmt", "Method & Engine", "Quality", "Mean Conf.", "CER (↓)", "WER (↓)", "Clinical Recall", "Latency"],
    "rows": [
        ["1. Real CT Sinus (CT-Sinus-Without-Contrast.pdf)", "PDF", "ocr (rapidocr_ppocr)", "medium", "0.8674", "0.0023", "0.0169", "9 / 9 (100%)", "10,811.7 ms"],
        ["2. Digital Native PDF", "PDF", "native (native_pymupdf)", "high", "—", "0.0000", "0.0000", "4 / 4 (100%)", "7.2 ms"],
        ["3. Clean Scanned Image PDF", "PDF", "ocr (rapidocr_ppocr)", "high", "0.8700", "0.0043", "0.0571", "3 / 4 (75%)", "5,312.8 ms"],
        ["4. Multi-Page Scanned PDF (2 Pages)", "PDF", "ocr (rapidocr_ppocr)", "high", "0.8708", "0.0000", "0.0000", "3 / 3 (100%)", "10,902.5 ms"],
        ["5. Mixed Digital + Scanned Hybrid PDF (2p)", "PDF", "hybrid (pymupdf + rapidocr_adaptive)", "high", "0.8859", "0.0000", "0.0000", "3 / 3 (100%)", "6,182.8 ms"],
        ["6. Low-Resolution JPEG (750x375 upscaled)", "JPG", "ocr (rapidocr_ppocr)", "medium", "0.8905", "0.0000", "0.0000", "2 / 2 (100%)", "1,432.4 ms"],
        ["7. Degraded Skewed (-3.18 deg) Noisy PNG", "PNG", "ocr (rapidocr_ppocr)", "medium", "0.8818", "0.0000", "0.0000", "2 / 2 (100%)", "1,672.9 ms"],
        ["8. Blank Unreadable PDF Quality Gate", "PDF", "ocr (none)", "low", "0.0000", "—", "—", "blocks_auto = true", "225.1 ms"],
    ],
}

TABLE_12_VERDICTS = {
    "caption": "Table 12: Empirical Synthesis of Falsifiable Hypotheses H1–H4 Against Phase 4 Experimental Outcomes.",
    "headers": ["Hypothesis", "Empirical Verdict", "Quantitative Evidence and Root-Cause Determination"],
    "rows": [
        [
            "H1 (Claim Coverage & Structural Fidelity)",
            "Mixed / Refuted on Strict Preservation",
            "Claim-guided matches Baseline FT on coverage (0.9987 test; 0.9961 audited) and omission (0.0013 / 0.0039), marginally leads on ROUGE-L (0.8989), BERTScore (0.9807), and Source RG-F1 (0.5629), but trails on Strict Preservation (0.8152 vs. 0.8338).",
        ],
        [
            "H2 (Polarity & Uncertainty Preservation)",
            "Supported on Polarity, Refuted on Uncertainty",
            "Claim-guided leads marginally on Polarity Preservation (0.9214 vs. 0.9194 Baseline FT) and Contradiction Rate (0.0785), yet falls markedly below Baseline FT on Matched Uncertainty (0.6545 vs. 0.7455 test; 0.5862 vs. 0.7586 audited).",
        ],
        [
            "H3 (Contradiction & Unsupported Reduction)",
            "Partially Supported / Mixed Trade-Off",
            "Fluency (ROUGE-L 0.8989) and readability (FRE 66.83) remain strong and Contradiction Rate edges down (0.0785 vs. 0.0805), yet Unsupported Rate (0.0200 vs. 0.0163) and Certainty Shift Rate (0.0160 vs. 0.0073) increase slightly.",
        ],
        [
            "H4 (Independent Stage C Verification)",
            "Strongly Supported",
            "Achieves F1 = 0.8923, Precision = 0.9158, Recall = 0.8700, and 68.00% Faithful Specificity (vs. 0.00%–10.00% for lexical cutoffs), intercepting hard or inconclusive clinical risks in 46.65%–50.48% of held-out test reports.",
        ],
    ],
}

TABLE_13_SOFTWARE = {
    "caption": "Table 13: Automated Software Verification, OCR Pipeline, and Deployment Artifact Matrix.",
    "headers": ["Verification Suite", "Scope Verified", "Execution Status", "Notes"],
    "rows": [
        ["Phase 1–4 & 6 Unit Suites (pytest)", "Hardware/config invariants, zero-leakage deduplication, AST isolation, Stage A claims, prompt parity, Stage C NLI logic, Docker configs", "51 passed in 81.22s", "Verified offline under HF_HUB_OFFLINE=1"],
        ["Hybrid OCR & Domain Guard (pytest)", "Magic-byte limits, CT Sinus 300 DPI OCR, native digital & mixed hybrid traceability, blank HTTP 409 gate, cross-organ guard", "6 passed in 62.58s", "Non-API tests verified directly (4 API TestClient tests deselected)"],
        ["Offline Benchmark & Stress Suites", "8-case OCR benchmark (ocr_benchmark_results.json) & 250-case Stage C stress test (stage_c_stress_test.json)", "Artifacts verified on disk", "Real CT Sinus CER = 0.0023, 9/9 recall; Stress F1 = 0.8923"],
        ["Service Architecture & Build Assets", "FastAPI service (src/api/main.py), Next.js 15 frontend (frontend/), Dockerfile.{backend,frontend}, compose configs", "Active daemons on ports 8000 / 3000", "Zero persistent DB; ephemeral FIFO DocumentStore (max_items=50)"],
    ],
}

IEEE_REFERENCES = [
    ("[1]", 'K. Attal, B. Ondov, and D. Demner-Fushman, "A dataset for plain language adaptation of biomedical abstracts," <i>Scientific Data</i>, vol. 10, no. 1, p. 497, 2023.'),
    ("[2]", 'C. Basu, R. Vasu, M. Yasunaga, and Q. Yang, "Med-EASi: Finely annotated dataset and models for controllable simplification of medical texts," in <i>Proc. AAAI Conf. Artif. Intell.</i>, vol. 37, no. 11, pp. 12548–12556, 2023.'),
    ("[3]", 'H. W. Chung, L. Hou, S. Longpre, B. Zoph, Y. Tay, W. Fedus, et al., "Scaling instruction-finetuned language models," <i>J. Mach. Learn. Res.</i>, vol. 25, no. 70, pp. 1–53, 2024.'),
    ("[4]", 'J.-B. Delbrouck, P. Chambon, C. Bluethgen, E. Tsai, O. Almusa, and C. Langlotz, "Improving the factual correctness of radiology report generation with semantic rewards," in <i>Findings Assoc. Comput. Linguistics: EMNLP 2022</i>, pp. 4348–4360, 2022.'),
    ("[5]", 'J.-B. Delbrouck, P. Chambon, Z. Chen, M. Varma, A. Johnston, L. Blankemeier, et al., "RadGraph-XL: A large-scale expert-annotated dataset for entity and relation extraction from radiology reports," in <i>Findings Assoc. Comput. Linguistics: ACL 2024</i>, pp. 12902–12915, 2024.'),
    ("[6]", 'D. Demner-Fushman, M. D. Kohli, M. B. Rosenman, S. E. Shooshan, L. Rodriguez, S. Antani, G. R. Thoma, and C. J. McDonald, "Preparing a collection of radiology examinations for distribution and retrieval," <i>J. Am. Med. Inform. Assoc.</i>, vol. 23, no. 2, pp. 304–310, 2016.'),
    ("[7]", 'A. Devaraj, I. Marshall, B. Wallace, and J. J. Li, "Paragraph-level simplification of medical texts," in <i>Proc. Conf. North Am. Chapter Assoc. Comput. Linguistics (NAACL-HLT)</i>, pp. 4972–4984, 2021.'),
    ("[8]", 'Y. Guo, W. Qiu, G. Leroy, S. Wang, and T. Cohen, "Retrieval augmentation of large language models for lay language generation," <i>J. Biomed. Inform.</i>, vol. 149, p. 104580, 2024.'),
    ("[9]", 'S. Jain, A. Agrawal, A. Saporta, S. Q. H. Truong, D. N. Duong, T. Bui, et al., "RadGraph: Extracting clinical entities and relations from radiology reports," in <i>Proc. Adv. Neural Inf. Process. Syst. (NeurIPS Datasets and Benchmarks)</i>, 2021.'),
    ("[10]", 'K. Jeblick, B. Schachtner, J. Dexl, A. Mittermeier, A. T. Stuber, J. Topalis, et al., "ChatGPT makes medicine easy to swallow: An exploratory case study on simplified radiology reports," <i>Eur. Radiol.</i>, vol. 34, pp. 2817–2825, 2024 (online 2023).'),
    ("[11]", 'A. E. W. Johnson, T. J. Pollard, S. J. Berkowitz, N. R. Greenbaum, M. P. Lungren, C.-Y. Deng, R. G. Mark, and S. Horng, "MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports," <i>Scientific Data</i>, vol. 6, p. 317, 2019.'),
    ("[12]", 'P. Laban, T. Schnabel, P. N. Bennett, and M. A. Hearst, "SummaC: Re-visiting NLI-based models for inconsistency detection in summarization," <i>Trans. Assoc. Comput. Linguistics</i>, vol. 10, pp. 163–177, 2022.'),
    ("[13]", 'Q. Lyu, J. Tan, M. E. Zapadka, J. Ponnatapura, C. Niu, K. J. Myers, C. T. Whitlow, and G. Wang, "Translating radiology reports into plain language using ChatGPT and GPT-4 with prompt learning: results, limitations, and potential," <i>Vis. Comput. Ind. Biomed. Art</i>, vol. 6, no. 1, p. 9, 2023.'),
    ("[14]", 'S. Min, K. Krishna, X. Lyu, M. Lewis, W.-t. Yih, P. W. Koh, M. Iyyer, L. Zettlemoyer, and H. Hajishirzi, "FActScore: Fine-grained atomic evaluation of factual precision in long form text generation," in <i>Proc. Conf. Empirical Methods Nat. Lang. Process. (EMNLP)</i>, pp. 12076–12100, 2023.'),
    ("[15]", 'S. Ostmeier, J. Xu, Z. Chen, M. Varma, L. Blankemeier, C. Bluethgen, et al., "GREEN: Generative radiology report evaluation and error notation," in <i>Findings Assoc. Comput. Linguistics: EMNLP 2024</i>, pp. 374–390, 2024.'),
    ("[16]", 'A. Smit, S. Jain, P. Rajpurkar, A. Pareek, A. Y. Ng, and M. P. Lungren, "Combining automatic labelers and expert annotations for accurate radiology report labeling using BERT," in <i>Proc. Conf. Empirical Methods Nat. Lang. Process. (EMNLP)</i>, pp. 1500–1519, 2020.'),
    ("[17]", 'Z. You and Y. Guo, "PlainQAFact: Retrieval-augmented factual consistency evaluation metric for biomedical plain language summarization," in <i>Proc. ACL BioNLP Workshop</i>, 2025.'),
    ("[18]", 'Y. Zha, Y. Yang, R. Li, and Z. Hu, "AlignScore: Evaluating factual consistency with a unified alignment function," in <i>Proc. Annu. Meet. Assoc. Comput. Linguistics (ACL)</i>, pp. 11328–11348, 2023.'),
    ("[19]", 'W. W. Chapman, W. Bridewell, P. Hanbury, G. F. Cooper, and B. G. Buchanan, "A simple algorithm for identifying negated findings and diseases in discharge summaries," <i>J. Biomed. Inform.</i>, vol. 34, no. 5, pp. 301–310, 2001.'),
    ("[20]", 'J. Irvin, P. Rajpurkar, M. Ko, Y. Yu, S. Ciurea-Ilcus, C. Chute, et al., "CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison," in <i>Proc. AAAI Conf. Artif. Intell.</i>, vol. 33, pp. 590–597, 2019.'),
    ("[21]", 'C.-Y. Lin, "ROUGE: A package for automatic evaluation of summaries," in <i>Proc. ACL Workshop Text Summarization Branches Out</i>, pp. 74–81, 2004.'),
    ("[22]", 'T. Zhang, V. Kishore, F. Wu, K. Q. Weinberger, and Y. Artzi, "BERTScore: Evaluating text generation with BERT," in <i>Proc. Int. Conf. Learn. Representations (ICLR)</i>, 2020.'),
    ("[23]", 'P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing," in <i>Proc. Int. Conf. Learn. Representations (ICLR)</i>, 2023.'),
    ("[24]", 'C. Li, W. Liu, R. Guo, X. Yin, K. Jiang, Y. Du, et al., "PP-OCRv3: More attempts for the improvement of ultra lightweight OCR system," <i>arXiv preprint arXiv:2206.03001</i>, 2022.'),
    ("[25]", 'R. Flesch, "A new readability yardstick," <i>J. Appl. Psychol.</i>, vol. 32, no. 3, pp. 221–233, 1948.'),
    ("[26]", 'C. Raffel, N. Shazeer, A. Roberts, K. Lee, S. Narang, M. Matena, Y. Zhou, W. Li, and P. J. Liu, "Exploring the limits of transfer learning with a unified text-to-text transformer," <i>J. Mach. Learn. Res.</i>, vol. 21, no. 140, pp. 1–67, 2020.'),
    ("[27]", 'E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen, "LoRA: Low-rank adaptation of large language models," in <i>Proc. Int. Conf. Learn. Representations (ICLR)</i>, 2022.'),
]
