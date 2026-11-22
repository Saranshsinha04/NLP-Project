# Research Problem Statement — ClaimPreserve

## 1. Background and Motivation

Under patient transparency mandates such as the U.S. 21st Century Cures Act, patients routinely read unedited diagnostic radiology reports in electronic health portals before consulting a clinician. Radiology reports are written by radiologists for referring physicians and rely on compressed syntax, specialized anatomical and pathological terminology (*e.g.*, "perihilar interstitial prominence," "bibasilar atelectasis," "costophrenic angle blunting"), hedged uncertainty expressions (*e.g.*, "cannot be excluded," "may represent," "likely"), and clinically crucial pertinent negatives (*e.g.*, "no acute cardiopulmonary process," "no pneumothorax").

Conventional sequence-to-sequence text simplification models—and prompt-driven general language models—frequently alter clinical meaning while pursuing surface fluency. Three failure modes create direct patient-communication hazards:

1. **Clinical Information Loss (Omission):** Dropping secondary findings, anatomical qualifiers, or severity modifiers (*e.g.*, omitting "mild" or "left lower lobe").
2. **Polarity and Certainty Distortion:** Converting hedged uncertainty into categorical statements (*e.g.*, rewriting "mild cardiomegaly cannot be excluded" as "you have an enlarged heart") or inverting/dropping negation cues.
3. **Unsupported Claims (Hallucination / Extrapolation):** Introducing new diagnoses, causes, or follow-up instructions not entailed by the original radiology report.

Furthermore, automated lexical and embedding similarity metrics (such as ROUGE and BERTScore) reward surface overlap and semantic relatedness even when a single flipped negation token reverses clinical meaning. Relying on similarity thresholds alone creates a false sense of verification.

---

## 2. Core Research Question

> **Research Question:** Does explicitly extracting, preserving, and verifying clinical claims during radiology report simplification reduce information loss, uncertainty distortion, and unsupported statements compared with conventional fine-tuned summarization models?

### Operational Sub-Questions

- **RQ1 (Claim Conditioning):** Does conditioning a fine-tuned FLAN-T5 sequence-to-sequence generator on structured clinical claims (finding, anatomical location, polarity, certainty, severity) improve clinical claim coverage and reduce omissions relative to conventional end-to-end fine-tuning on identical data splits?
- **RQ2 (Uncertainty & Polarity Fidelity):** Do explicit polarity (`positive` / `negative`) and certainty (`definite` / `possible` / `uncertain`) tags in the conditioning representation reduce certainty shifts and negation errors compared with both unconditioned fine-tuning and a findings-only ablation?
- **RQ3 (Independent Post-Generation Verification & Abstention):** Can an independent Stage C verification pipeline—combining structured claim comparison and Natural Language Inference (NLI)—detect unsupported statements, contradictions, and certainty mismatches without falsely certifying high surface-similarity outputs as medically verified?

---

## 3. Falsifiable Hypotheses

| ID | Hypothesis | Primary Evaluation Metrics | Null / Refutation Criterion |
| :--- | :--- | :--- | :--- |
| **H1** | Claim-guided FLAN-T5 fine-tuning achieves higher clinical claim coverage and lower omission rate than conventional fine-tuned FLAN-T5 on held-out IU X-Ray reports. | Claim Coverage (↑), Omission Rate (↓), RadGraph-schema F1 (↑) | No statistically meaningful improvement over baseline fine-tuning on the same patient-level test split. |
| **H2** | Explicit `polarity` and `certainty` conditioning preserves diagnostic uncertainty and negative findings better than both unconditioned fine-tuning and an ablation conditioned only on finding names. | Polarity Preservation (↑), Uncertainty Preservation (↑) | Claim-guided model does not outperform baseline or findings-only ablation on negative and uncertain claims. |
| **H3** | Claim-guided generation lowers unsupported claim and contradiction rates without degrading readability or text-generation quality. | Unsupported Claim Rate (↓), Contradiction Rate (↓), Flesch Reading Ease, ROUGE-L, BERTScore | Reduction in errors occurs only by refusing simplification (minimal readability gain) or degrades core fidelity. |
| **H4** | An independent Stage C claim + NLI verifier surfaces genuine discrepancies and inconclusive cases for human review with substantially higher error sensitivity than a surface similarity heuristic alone. | Error Detection Precision/Recall on audited/perturbed pairs, Abstention Calibration | Independent verifier fails to outperform similarity-based scoring at flagging polarity, certainty, or hallucination errors. |

---

## 4. Three-Stage System Architecture

```mermaid
flowchart LR
    A["Original Radiology Report"] --> S1["Stage A: Clinical Claim Extraction (Structured JSON)"]
    A --> S2["Stage B: FLAN-T5 Simplifier (Baseline vs. Claim-Guided)"]
    S1 -->|"Finding, Anatomy, Polarity, Certainty, Severity, Evidence"| S2
    S2 --> O["Patient-Friendly Simplified Report"]
    S1 --> S3["Stage C: Independent Claim + NLI Verifier"]
    O -->|"Independent Re-Extraction"| S3
    S3 --> R["Evidence-Linked Verification Report + Human Review Flags"]
```

### Stage Responsibilities

- **Stage A (Clinical Claim Extraction):** Extracts atomic clinical claims from the original report into structured JSON (`finding`, `anatomical_location`, `polarity`, `certainty`, `severity`, `supporting_sentence`).
- **Stage B (Claim-Guided Simplification):** Trains and evaluates compact, locally runnable sequence-to-sequence models (`google/flan-t5-small` / `google/flan-t5-base`) in five controlled configurations:
  1. Zero-shot FLAN-T5 prompt baseline.
  2. Conventional fine-tuned FLAN-T5 (report text → simplified text).
  3. Ablation: findings-only conditioned FLAN-T5 (omitting polarity, certainty, and severity tags).
  4. Proposed: claim-guided fine-tuned FLAN-T5 (report text + full Stage A structured claims → simplified text).
  5. Proposed full pipeline: claim-guided FLAN-T5 + Stage C independent verification and human-review flagging.
- **Stage C (Independent Verification):** Independently parses the generated plain-language text and compares claims against Stage A outputs using deterministic clinical attribute checks paired with an independent pretrained NLI cross-encoder (`cross-encoder/nli-deberta-v3-small`). Outputs an evidence-linked verification table (`preserved`, `missing`, `polarity_changed`, `certainty_changed`, `unsupported`, `inconclusive_human_review`).

---

## 5. Scope, Clinical Safety Boundaries, and Research Ethics

- **Not a Diagnostic or Clinical Decision Tool:** ClaimPreserve does not diagnose disease, interpret raw medical images, or replace physician counseling. All UI pages and API responses display an explicit research disclaimer.
- **No External LLM API Substitution:** All simplification and verification experiments execute locally using inspectable open-weight models (`FLAN-T5`, `DeBERTa-v3 NLI`) to preserve reproducibility and patient-privacy realism.
- **No Fabricated Targets or Results:** Dataset provenance is tracked per sample. Weakly supervised training targets are explicitly separated from researcher-audited evaluation items, and `IMPRESSION` sections are never falsely equated with patient-friendly plain language.
- **Abstention Over Overconfidence:** High embedding similarity or ROUGE scores never trigger an automated "medically verified" badge. Ambiguous, conflicting, or low-confidence claim alignments are explicitly flagged for human review.
- **Leakage Prevention:** Exact/near-duplicate deduplication and train/validation/test splitting are enforced strictly at the patient/report UID level prior to any training or target auditing.
