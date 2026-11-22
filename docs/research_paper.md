# ClaimPreserve: Explainable Radiology Report Simplification via Atomic Clinical Claim Conditioning, Hybrid Document OCR, and Abstention-Capable NLI Verification

**Authors:** ClaimPreserve Research Team  
**Repository & Reproducible Stack:** Local Open-Weight Clinical NLP System (`google/flan-t5-small`, `cross-encoder/nli-deberta-v3-small`, `RapidOCR PP-OCR ONNX`)

---

## Abstract

Patient access mandates such as the U.S. 21st Century Cures Act allow patients to read diagnostic radiology reports directly in electronic health portals, often before speaking with a physician. While sequence-to-sequence transformers and large language models can translate specialized radiological terminology into readable prose, they frequently omit secondary findings, distort diagnostic uncertainty (*e.g.*, turning *"cannot be excluded"* into a definite diagnosis), invert pertinent negatives (*e.g.*, flipping *"no pleural effusion"* to *"fluid is present"*), or hallucinate cross-organ anatomy when applied outside their training domain. Furthermore, standard lexical and embedding similarity metrics (ROUGE, BERTScore, cosine similarity) fail as safety gates because plain-language rewriting intentionally lowers surface word overlap.

We present **ClaimPreserve**, an end-to-end, locally deployable clinical NLP system for explainable radiology report simplification and verification. ClaimPreserve integrates: (0) a **Hybrid PDF/Image Ingestion and Local OCR Pipeline** with extraction quality gating (`HIGH` / `MEDIUM` / `LOW`, enforcing an `HTTP 409` block on unreadable scans); (1) **Stage A Atomic Clinical Claim Extraction**, decomposing reports into structured 6-field clinical assertions (`finding`, `anatomical_location`, `polarity`, `certainty`, `severity`, `supporting_sentence` + `source_page`); (2) **Stage B Domain-Guarded Simplification**, combining controlled sequence-to-sequence `FLAN-T5-Small` (`77M`) fine-tuning on Indiana University Chest X-Ray (OpenI) reports with a cross-organ domain router for non-thoracic studies; and (3) **Stage C Independent Verification**, an abstention-capable natural language inference audit (`DeBERTa-v3 NLI`) that verifies every source claim against the simplified output and links each claim to exact source character spans and PDF pages.

In a leak-free patient- and cluster-grouped evaluation across `3,128` deduplicated OpenI reports (`2,502` train, `313` validation, `313` test, plus a `50`-report stratified audited subset), fine-tuning improves Flesch Reading Ease by `+42.66` to `+43.22` points (`24.12 → 66.78–67.34`) and reaches `99.87%` claim coverage. Crucially, our controlled 4-arm ablation (**Zero-Shot** vs. **Baseline Fine-Tuned** vs. **Findings-Only Ablation** vs. **Claim-Guided Fine-Tuned**) reveals an important negative finding: while claim-guided conditioning achieves the lowest validation loss (`0.0551` vs. `0.0621`), highest ROUGE-L (`0.8989`), highest BERTScore F1 (`0.9807`), highest RadGraph-schema F1 (`0.5629`), and lowest contradiction rate (`0.0785`), **it underperforms unconditioned baseline fine-tuning on matched uncertainty preservation (`0.6545` vs. `0.7455`), and `46.65%–50.48%` of test reports across all fine-tuned compact models still require human review**. On a 250-case clinical perturbation benchmark, our independent Stage C verifier achieves `F1 = 0.8923` (`Precision = 0.9158`, `Recall = 0.8700`) and `68.0%` specificity on faithful translations—outperforming surface-similarity cutoffs (`0.0%–10.0%` specificity) by `58–68` percentage points. On real scanned radiology documents (`CT-Sinus-Without-Contrast.pdf`), the hybrid OCR + domain-guarded pipeline achieves `CER = 0.0023`, `WER = 0.0169`, `100%` (`9/9`) clinical phrase recall, and `100%` (`13/13`) Stage C claim preservation with zero thoracic hallucinations.

**Keywords:** Radiology Report Simplification, Clinical Claim Extraction, Natural Language Inference, Factuality Verification, Medical OCR, FLAN-T5, DeBERTa-v3, Abstention.

---

## 1. Introduction

Diagnostic radiology reports are written for physician-to-physician communication. They employ dense telegraphic syntax, anatomical and pathological jargon (*e.g.*, *"perihilar interstitial prominence," "costophrenic angle blunting," "hiatus semilunaris"*), calibrated diagnostic hedging (*e.g.*, *"cannot be excluded," "suspicious for"*), and high densities of pertinent negatives (*e.g.*, *"no pneumothorax or pleural effusion"*). When patients access these reports directly through patient portals, comprehension barriers frequently lead to anxiety and misinterpretation.

Recent studies applying generative language models to radiology report simplification (Jeblick et al., 2023; Lyu et al., 2023) demonstrate strong fluency but document three recurring clinical safety hazards:
1. **Omission of Secondary Findings and Modifiers:** Dropping anatomical locations, severity qualifiers, or secondary observations.
2. **Polarity and Uncertainty Distortion:** Flipping negative findings into positive assertions or escalating hedged possibilities into definitive diagnoses.
3. **Extrapolation and Cross-Domain Hallucination:** Inventing unsupported clinical claims or—when compact fine-tuned models encounter out-of-domain imaging modalities—hallucinating training-domain anatomy (*e.g.*, mapping paranasal sinus CT findings onto lungs, pleura, or the thoracic aorta).

Compounding these generation hazards is a critical **input and evaluation gap**:
- **Input Vulnerability:** Real-world patient uploads are frequently scanned PDFs or smartphone photographs containing vendor headers, decorative rules, or physician signatures rather than clean electronic text.
- **Verification Fallacy:** Standard surface-overlap metrics (ROUGE, BLEU) and embedding/lexical similarity thresholds cannot certify clinical safety. A single deleted `"no"` leaves lexical overlap above `90%` while reversing diagnosis; conversely, faithful plain-language rewrites (*e.g.*, translating *"cardiomegaly"* to *"an enlarged heart"*) naturally exhibit low lexical similarity (`mean = 0.1666`).

### 1.1 Research Questions and Falsifiable Hypotheses

We investigate the following primary research question:
> **Core Research Question:** *Does explicitly extracting, preserving, and verifying clinical claims during radiology report simplification reduce information loss, uncertainty distortion, and unsupported statements compared with conventional fine-tuned summarization models?*

We formalize four falsifiable hypotheses (`H1–H4`):
- **H1 (Claim Coverage & Structural Fidelity):** Conditioning a fine-tuned `FLAN-T5` generator on structured Stage A clinical claims improves claim coverage, lowers omission rates, and raises RadGraph-schema F1 compared with unconditioned baseline fine-tuning on identical patient splits.
- **H2 (Polarity & Uncertainty Preservation):** Explicit `polarity` and `certainty` tags in the conditioning prompt preserve negative findings and diagnostic uncertainty better than both unconditioned fine-tuning and a findings-only ablation.
- **H3 (Hallucination & Contradiction Reduction):** Claim-guided conditioning lowers unsupported claim and contradiction rates without degrading readability (Flesch Reading Ease) or fluency (ROUGE-L, BERTScore).
- **H4 (Independent Stage C Verification vs. Surface Similarity):** An independent Stage C verifier combining structured claim re-extraction with clause-scoped DeBERTa-v3 NLI detects clinical errors (polarity flips, certainty shifts, omissions, hallucinations) and abstains safely with substantially higher specificity than surface-similarity heuristics.

### 1.2 Summary of Contributions
1. **Hybrid Document OCR & Clinical Quality Gate:** A modular ingestion pipeline combining PyMuPDF (`pdfplumber` fallback), 300/400 DPI OpenCV preprocessing, and local ONNX OCR (`RapidOCR` with aspect-aware whitespace word-gap chunking + optional `Tesseract` fallback) that segments clinical sections from PHI/footers and blocks automatic summarization (`HTTP 409`) on `LOW`-quality scans.
2. **Dual-Role Atomic Clinical Claims with Page Traceability:** A 6-field clinical claim representation (`finding`, `anatomical_location`, `polarity`, `certainty`, `severity`, `supporting_sentence` + `source_page`) serving simultaneously as generation conditioning (Stage B) and auditable evidence spans (Stage C).
3. **Controlled 4-Arm Seq2Seq Ablation & Honest Negative Finding:** Empirical proof on zero-leakage OpenI splits that input-side claim conditioning at `77M` parameters improves validation loss (`0.0551`), ROUGE-L (`0.8989`), BERTScore (`0.9807`), and polarity preservation (`0.9214`), yet **trails baseline fine-tuning on uncertainty preservation (`0.6545` vs. `0.7455`)** and leaves `~47%–50%` of reports requiring human review—demonstrating why post-hoc verification is essential.
4. **Domain-Guarded Everyday English & Independent Stage C NLI Verifier:** A cross-organ domain router preventing chest-X-ray-trained weights from hallucinating thoracic organs on non-chest reports, paired with a clause-scoped `DeBERTa-v3` NLI verifier validated on a 250-case perturbation benchmark (`F1 = 0.8923`, `Specificity = 0.6800`).

---

## 2. Related Work

### 2.1 Biomedical and Radiology Text Simplification
Biomedical simplification corpora such as Cochrane paragraph simplification (Devaraj et al., 2021), **Med-EASi** (Basu et al., 2023), **PLABA** (Attal et al., 2023), and **CELLS** (Guo et al., 2024) established controllable encoder–decoder benchmarks (`BART`, `T5`, `FLAN-T5`; Chung et al., 2024) for scientific abstracts and consumer health text. However, diagnostic radiology reports differ fundamentally from scientific abstracts due to telegraphic syntax, dense pertinent negatives, and anatomic laterality. Studies evaluating proprietary LLMs on radiology reports (Jeblick et al., 2023; Lyu et al., 2023) confirm high readability but emphasize privacy barriers (transmitting PHI to external cloud APIs) and unverified omissions or hallucinations.

### 2.2 Radiology Information Extraction and Factuality Metrics
Domain-specific extractors such as **CheXbert** (Smit et al., 2020) and **RadGraph / RadGraph-XL** (Jain et al., 2021; Delbrouck et al., 2022, 2024) model clinical assertions across presence, absence, and uncertainty (`OBS-DP`, `OBS-DA`, `OBS-U`). For general summarization verification, **SummaC** (Laban et al., 2022), **AlignScore** (Zha et al., 2023), and **FActScore** (Min et al., 2023) decompose text into atomic units verified via NLI. Recently, **PlainQAFact** (You & Guo, 2025) showed that medical plain-language translations often trigger false hallucination alarms in literal NLI checkers unless benign lexical definitions (*e.g.*, *"pleural effusion"* $\leftrightarrow$ *"extra fluid around the lungs"*) are aligned with clinical ontology synonyms. ClaimPreserve bridges these threads by pairing dual-hypothesis ontology-grounded NLI (`claim_to_hypothesis` and `claim_to_plain_hypothesis`) with explicit abstention.

---

## 3. Dataset Construction and Anti-Leakage Protocol

### 3.1 Corpus Provenance and Filtering
We use the publicly available **Indiana University Chest X-Ray (OpenI) XML Collection** (`NLMCXR_reports.tgz`; Demner-Fushman et al., *JAMIA* 2016). All `3,955` raw XML files were parsed using `defusedxml`:
- `0` XML parse errors occurred.
- `28` records lacking usable `FINDINGS` and `IMPRESSION` text (`< 15` characters or `< 3` alphabetic tokens) were excluded, yielding **`3,927` usable reports**.
- De-identification placeholders (`XXXX`, `"dated XXXX"`) were cleaned while preserving raw original columns.

### 3.2 Two-Stage Deduplication and Cluster-Grouped Splitting
Radiology corpora contain high rates of identical normal templates and multi-encounter patients. To guarantee zero train–test leakage:
1. **Exact Normalized Deduplication:** SHA-256 hashing over lowercased, punctuation-stripped text collapsed `799` exact duplicates (`3,927 → 3,128` unique reports).
2. **Near-Duplicate & Patient-UID Union-Find Clustering:** Word 3-gram Jaccard similarity ($\ge 0.90$) merged `17` near-duplicate pairs across `13` multi-report clusters, producing **`3,112` independent clusters**.
3. **Deterministic 80/10/10 Split (`seed = 42`):** Partitioned strictly at the cluster level:

| Split | Reports | Unique Patients | Unique Clusters | Stage A Claims | Avg Claims / Report | Avg Source Words | Avg Target Words | Avg FRE (Src $\to$ Tgt) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `train` | `2,502` | `2,502` | `2,490` | `12,113` | `4.84` | `42.21` | `60.75` | `24.27 → 68.60` (`+44.33`) |
| `val` | `313` | `313` | `312` | `1,561` | `4.99` | `41.84` | `60.51` | `22.87 → 67.54` (`+44.67`) |
| `test` | `313` | `313` | `310` | `1,504` | `4.81` | `43.11` | `61.16` | `24.12 → 67.49` (`+43.37`) |
| `researcher_audited_50`* | `50` | `50` | `50` | `256` | `5.12` | — | — | `19.32 → 65.91` (`+46.59`) |

*\*`researcher_audited_50` is a stratified 50-report subset strictly inside `test` (`10` reports each across `uncertain_hedged`, `devices_chronic_degenerative`, `graded_severity`, `definite_positive`, and `normal`), individually rewritten into natural plain English.*

Automated verification (`verify_no_leakage`) confirmed **`0` overlap** across `(train, val)`, `(train, test)`, and `(val, test)` on `report_id`, `patient_uid`, `exact_hash`, and `cluster_id`.

### 3.3 Non-Circular Weak Supervision
Because radiology `IMPRESSION` sections are compressed clinical summaries rather than lay explanations, training targets (`target_provenance = "weak_supervision_v1"`) were constructed using a UMLS/RadLex-grounded plain-language lexicon (`src/data/radiology_lexicon.py`, `src/data/weak_supervision.py`). To prevent methodological circularity, an Abstract Syntax Tree (AST) unit test enforces that the weak-supervision generator **never imports or calls the Stage A claim extractor (`src.claims`)**.

---

## 4. System Architecture and Methodology

### 4.1 Stage 0: Hybrid PDF/Image Ingestion, Local OCR, and Quality Assurance
When a user uploads a document (`.pdf`, `.jpg`, `.jpeg`, `.png`, `.txt`, up to `15 MB`), `HybridDocumentPipeline` validates magic-byte signatures and inspects each page $p \in \{1, \dots, P\}$:
1. **Substantive Native Text & Image Coverage Check:** Extracts selectable text via PyMuPDF (`pdfplumber` fallback), strips decorative rules/boilerplate footers, counts substantive alphanumeric characters $C_{\text{sub}}(p)$, computes unique raster bounding-box area ratio $R_{\text{img}}(p)$, and counts font-encoding noise tokens $N_{\text{cid}}(p)$.
2. **Page-Level Routing Rule:** A page is routed to 300 DPI (or 400 DPI) rasterization and local OCR if and only if:
   $$\text{NeedsOCR}(p) = \text{force\_ocr} \;\lor\; \big(C_{\text{sub}}(p) < 60\big) \;\lor\; \big(R_{\text{img}}(p) \ge 0.15 \land C_{\text{sub}}(p) < 350\big) \;\lor\; \big(N_{\text{cid}}(p) \ge 5\big)$$
   This detects scanned PDFs wrapped in digital vendor headers/footers (such as `CT-Sinus-Without-Contrast.pdf`, where `pypdf` extracts `396` boilerplate characters and `0` clinical text while $R_{\text{img}}(1) = 0.371$) as well as mixed digital-and-scanned multi-page PDFs.
3. **Selective Preprocessing & Aspect-Aware Chunked RapidOCR:** Pages routed to OCR undergo grayscale conversion, $<900\text{ px}$ bicubic upscaling, and automatic deskewing (for skew angles $2.2^\circ \le |\theta| \le 15.0^\circ$). To prevent aggressive filtering from degrading crisp scans, CLAHE contrast enhancement and bilateral denoising trigger selectively on dim or blurry inputs. Because `RapidOCR` (`PP-OCR` ONNX recognizer input shape $3 \times 48 \times 320$) horizontally compresses wide full-page text lines, `_recognize_box_chunked` splits detected text boxes wider than $\max(280, \min(360, \lfloor 7.6 \cdot h \rfloor))$ at the rightmost inter-word whitespace column gap ($\ge \max(6, \lfloor 0.17 \cdot h \rfloor)\text{ px}$) with $8\text{ px}$ border replication padding. Low-confidence pages ($< 0.78$) automatically retry adaptive-threshold binarization and optional `pytesseract` fallback.
4. **Section Segmentation & Extraction Quality Gate:** `parse_radiology_structure` segments clinical headers (`examination`, `clinical_history`, `indications`, `procedure`, `findings`, `impression`, `recommendations`) while isolating patient demographics, hospital footers, and low-confidence signature scribbles. `assess_extraction_quality` classifies documents into `HIGH`, `MEDIUM`, or `LOW` (`blocks_auto_summarization = True` when blank, $<12$ clinical words, $<60$ chars, or mean OCR confidence $<0.60$), enforcing an `HTTP 409` gate before NLP summarization.

### 4.2 Stage A: Deterministic Clinical Claim Extraction
`extract_claims` (`src/claims/extractor.py`) segments clinical findings sections (`FINDINGS`, `IMPRESSION`, `RECOMMENDATIONS`) into sentences and splits compound sentences at clause boundaries (`;`, contrastive conjunctions, and post-positive negation boundaries `without`, `with no`, `negative for`). Matched concepts across our radiology ontology emit structured `ClinicalClaim` records:
$$c_i = \big(\text{finding},\; \text{canonical\_finding},\; \text{location},\; \text{polarity} \in \{\text{pos}, \text{neg}\},\; \text{certainty} \in \{\text{definite}, \text{possible}, \text{uncertain}\},\; \text{severity},\; s_i,\; [\text{char\_start}, \text{char\_end}],\; \text{source\_page}\big)$$
Modifier search is localized around the matched finding span (`_local_modifier_segment`) to prevent cross-clause negation or anatomical bleed.

### 4.3 Stage B: Controlled Seq2Seq Conditioning & Multi-Domain Guarding
For in-domain chest radiographs (`detect_clinical_domain(x) == "chest_xray"`), we compare four `google/flan-t5-small` (`76,961,152` parameters) configurations trained under identical hyperparameters (`4` epochs, effective batch size `16` via `batch_size=4, grad_accum=4`, $\text{lr} = 2 \times 10^{-4}$, linear warmup `10%`, weight decay `0.01`, FP32 on CUDA, beam search `num_beams = 4`, `no_repeat_ngram_size = 3`):
1. **Zero-Shot (`zero_shot_flan_t5`):** Pretrained weights with instruction prompt.
2. **Baseline Fine-Tuned (`baseline_ft_flan_t5`):** Report-only prompt (`max_source_len = 512`).
3. **Findings-Only Ablation (`ablation_findings_only_flan_t5`):** Report-first prompt followed by `- canonical_finding (loc: ...)` checklist, omitting polarity, certainty, and severity (`max_source_len = 640`).
4. **Proposed Claim-Guided (`proposed_claim_guided_flan_t5`):** Report-first prompt followed by full structured claim tuples `- canonical_finding [polarity: ..., certainty: ..., loc: ..., sev: ...]` (`max_source_len = 640`). Ordering the report before the claims guarantees `0%` truncation of report `IMPRESSION` text.

**Multi-Domain Cross-Organ Hallucination Guard (`src/models/plain_english.py`):** Because compact seq2seq models fine-tuned exclusively on chest X-rays memorize thoracic surface priors, applying them directly to non-thoracic scans (*e.g.*, Paranasal Sinus CT) causes severe cross-organ hallucination (*e.g.*, translating *"maxillary sinuses"* as *"lining around the lungs"* or *"nasal septum"* as *"main chest artery"*). `detect_clinical_domain` classifies incoming reports into `chest_xray`, `sinus_ent`, `neuro`, `abdomen_pelvis`, `msk_spine`, or `general`. In-domain chest X-rays run through the selected fine-tuned `FLAN-T5` checkpoint followed by `polish_everyday_english` and `has_cross_domain_hallucination`; non-chest reports route through `simplify_to_everyday_english`, which filters raw acquisition protocol boilerplate (*e.g.*, *"Thin slice axial images... reconstructed in the coronal and sagittal planes"*) and translates multi-organ findings into structured everyday English (`Exam Overview`, `Overall Summary`, `Detailed Findings`) before Stage C verification.

### 4.4 Stage C: Independent Dual-Hypothesis NLI Verification & Abstention
Stage C (`ClaimVerifier` backed by `cross-encoder/nli-deberta-v3-small`) audits the simplified text $Y$ against source report $X$ independently of the generator:
1. For each source claim $c_i \in \text{StageA}(X)$, Stage C constructs both a clinical hypothesis $h_{\text{clin}}(c_i)$ and a plain-English ontology hypothesis $h_{\text{plain}}(c_i)$ encoding polarity, certainty tier (`definite` vs. `hedged`), anatomy, and severity.
2. When a simplified claim in $\text{StageA}(Y)$ matches $c_i$'s canonical concept, Stage C compares polarity and certainty attributes and scores $(s_Y, h)$ and clause-isolated $(c_Y, h)$ with `DeBERTa-v3 NLI` ($P_{\text{entail}}, P_{\text{neutral}}, P_{\text{contradict}}$):
   - Polarity inversion or $P_{\text{contradict}} \ge 0.55$ (with positive-hypothesis cross-check on comma-enumerated negative lists) $\to$ `polarity_changed`.
   - Hedged source claim (`possible`/`uncertain`) rewritten as `definite` $\to$ `certainty_changed`.
   - Matched attributes with $\max(P_{\text{entail}}) \ge 0.55$ $\to$ `preserved`; otherwise $\to$ `inconclusive_human_review`.
3. Source claims without direct concept matches in $\text{StageA}(Y)$ undergo SummaC-style sentence-level paraphrase NLI across all simplified sentences $s_Y \in Y$: $\max P_{\text{entail}} \ge 0.72 \to \text{preserved}$; $0.35 \le \max P_{\text{entail}} < 0.72 \to \text{inconclusive\_human\_review}$; $< 0.35 \to \text{missing}$.
4. Any claim extracted from $Y$ whose concept is absent from $\text{StageA}(X)$ is tested against all source sentences $s_X \in X$; unentailed claims are flagged as `unsupported`.
5. **Strict Abstention Policy:** Surface lexical similarity (`compute_surface_similarity`) is logged purely for diagnostics and **never** overrides low NLI entailment. Any report containing $\ge 1$ non-`preserved` or unsupported claim triggers `needs_human_review = True`.

---

## 5. Experimental Results

### 5.1 Stage B Training Convergence
All three fine-tuned `google/flan-t5-small` models converged cleanly over `4` epochs (`628` steps) on a single 4 GB NVIDIA GeForce GTX 1650 GPU:

| Model Variant | Trainable Params | Runtime (s) | Final Train Loss | Epoch 1 Val Loss | Epoch 2 Val Loss | Epoch 3 Val Loss | Epoch 4 Best Val Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_ft_flan_t5` | `76,961,152` | `672.69` | `1.5825` | `0.2186` | `0.1031` | `0.0683` | `0.0621` |
| `ablation_findings_only_flan_t5` | `76,961,152` | `764.57` | `1.5232` | `0.2029` | `0.0927` | `0.0617` | `0.0560` |
| `proposed_claim_guided_flan_t5` | `76,961,152` | `959.65` | `1.5334` | `0.2086` | `0.0927` | `0.0614` | **`0.0551`** |

### 5.2 Main Quantitative Comparison (`test`, $n = 313$, $1,504$ Claims; `audited_50`, $n = 50$, $256$ Claims)

#### Table 1: Held-Out Test Split (`test`, $n = 313$)
| Model Configuration | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | RG-Schema F1 (Src / Ref) | Claim Cov. (↑) | Strict Pres. (↑) | Pol. Pres. (↑) | Unc. Pres. (M / All) | FRE ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot_flan_t5` | `0.2240` | `0.1577` | `0.2199` | `0.8670` | `0.4139 / 0.2258` | `0.6835` | `0.3178` | `0.5846` | `0.5224 / 0.3125` | `2.19` (`-21.92`) |
| `baseline_ft_flan_t5` | `0.9045` | `0.8455` | `0.8934` | `0.9788` | `0.5618` / **`0.8759`** | **`0.9987`** | **`0.8338`** | `0.9194` | **`0.7455 / 0.7321`** | **`67.34`** (`+43.22`) |
| `ablation_findings_only_flan_t5` | `0.9070` | `0.8523` | `0.8969` | `0.9799` | `0.5506 / 0.8641` | `0.9980` | `0.8185` | `0.9174` | `0.7273 / 0.7143` | `66.78` (`+42.66`) |
| `proposed_claim_guided_flan_t5` | **`0.9075`** | **`0.8562`** | **`0.8989`** | **`0.9807`** | **`0.5629` / `0.8759`** | **`0.9987`** | `0.8152` | **`0.9214`** | `0.6545 / 0.6429` | `66.83` (`+42.71`) |

#### Table 2: Stage C Reliability & Clinical Error Triage (`test`, $n = 313$)
| Model Configuration | Omission Rate (↓) | Contradiction Rate (↓) | Certainty Shift Rate (↓) | Unsupported Rate (↓) | Hard Error Reports | Inconclusive-Only Reports | Total Flagged Reports | Cleanly Verified Reports |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot_flan_t5` | `0.3165` (`476`) | `0.2839` (`427`) | **`0.0066`** (`10`) | **`0.0000`** (`0`) | `245` (`78.27%`) | `30` (`9.58%`) | `275` (`87.86%`) | `38` (`12.14%`) |
| `baseline_ft_flan_t5` | **`0.0013`** (`2`) | `0.0805` (`121`) | `0.0073` (`11`) | `0.0163` (`22`) | **`92`** (`29.39%`) | `54` (`17.25%`) | **`146`** (`46.65%`) | **`167`** (`53.35%`) |
| `ablation_findings_only_flan_t5` | `0.0020` (`3`) | `0.0824` (`124`) | `0.0133` (`20`) | `0.0092` (`12`) | `106` (`33.87%`) | `45` (`14.38%`) | `151` (`48.24%`) | `162` (`51.76%`) |
| `proposed_claim_guided_flan_t5` | **`0.0013`** (`2`) | **`0.0785`** (`118`) | `0.0160` (`24`) | `0.0200` (`26`) | `110` (`35.14%`) | `48` (`15.34%`) | `158` (`50.48%`) | `155` (`49.52%`) |

#### Table 3: Researcher-Audited Evaluation Subset (`researcher_audited_50`, $n = 50$)
| Model Configuration | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | RG-Schema F1 (Src / Ref) | Claim Cov. | Strict Pres. | Pol. Pres. | Unc. Pres. (M / All) | Flagged / Clean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot_flan_t5` | `0.1508` | `0.0388` | `0.1214` | `0.8526` | `0.4002 / 0.1645` | `0.6914` | `0.3008` | `0.6045` | `0.6471 / 0.3667` | `90.0% / 10.0%` |
| `baseline_ft_flan_t5` | **`0.6000`** | **`0.2939`** | **`0.4582`** | **`0.9101`** | `0.5115` / **`0.6316`** | **`0.9961`** | **`0.7539`** | **`0.8941`** | **`0.7586 / 0.7333`** | `60.0% / 40.0%` |
| `ablation_findings_only_flan_t5` | `0.5978` | `0.2893` | `0.4569` | `0.9092` | `0.4939 / 0.5943` | **`0.9961`** | **`0.7539`** | `0.8863` | `0.7241 / 0.7000` | **`58.0% / 42.0%`** |
| `proposed_claim_guided_flan_t5` | `0.5967` | `0.2886` | `0.4575` | `0.9090` | **`0.5198`** `/ 0.6189` | **`0.9961`** | `0.7305` | **`0.8941`** | `0.5862 / 0.5667` | `66.0% / 34.0%` |

### 5.3 Stage C Verifier 250-Case Perturbation Stress Test
We evaluated `ClaimVerifier` on `250` controlled test pairs (`50` unperturbed `faithful` pairs and `50` each of `polarity_flip`, `certainty_escalation`, `omission`, and `unsupported_hallucination`):

| Verification Method | TP | FP | TN | FN | Precision (↑) | Recall (↑) | F1 (↑) | Accuracy (↑) | Specificity on Faithful (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage C Verifier (Claim + DeBERTa NLI)** | `174` | `16` | `34` | `26` | **`0.9158`** | `0.8700` | **`0.8923`** | **`0.8320`** | **`0.6800`** |
| Surface Similarity Cutoff (`sim < 0.60`) | `200` | `50` | `0` | `0` | `0.8000` | `1.0000` | `0.8889` | `0.8000` | `0.0000` |
| Surface Similarity Cutoff (`sim < 0.25`) | `179` | `45` | `5` | `21` | `0.7991` | `0.8950` | `0.8443` | `0.7360` | `0.1000` |

Because faithful plain-English rewrites have a mean surface similarity of only `0.1666`, naive similarity thresholds flag `90%–100%` of faithful translations as errors (`0%–10%` specificity). Stage C improves faithful specificity to **`68.0%`** while catching **`88.0%`** of polarity flips, **`88.0%`** of certainty escalations, **`84.0%`** of sentence omissions, and **`88.0%`** of unsupported hallucinations.

### 5.4 Hybrid Document OCR & Multi-Domain Plain-English Benchmark
Evaluating `HybridDocumentPipeline` across `8` document conditions (`results/ocr/ocr_benchmark_results.json`):

| Benchmark Case | Format | Method / Engine | Quality | Mean OCR Conf. | CER (↓) | WER (↓) | Clinical Phrase Recall | Latency (ms) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| **1. Real Scanned CT Sinus (`CT-Sinus-Without-Contrast.pdf`)** | PDF | `ocr` (`rapidocr_ppocr`) | `medium` | `0.8674` | **`0.0023`** | **`0.0169`** | **`9 / 9 (100%)`** | `10,811.7` |
| **2. Digital Native PDF (Measurements / Hedging)** | PDF | `native` (`native_pymupdf`) | `high` | — | **`0.0000`** | **`0.0000`** | **`4 / 4 (100%)`** | `7.2` |
| **3. Clean Scanned PDF** | PDF | `ocr` (`rapidocr_ppocr`) | `high` | `0.8700` | `0.0043` | `0.0571` | `3 / 4 (75%)` | `5,312.8` |
| **4. Multi-Page Scanned PDF (2 Pages)** | PDF | `ocr` (`rapidocr_ppocr`) | `high` | `0.8708` | **`0.0000`** | **`0.0000`** | **`3 / 3 (100%)`** | `10,902.5` |
| **5. Mixed Digital + Scanned Hybrid PDF (2 Pages)** | PDF | `hybrid` (`pymupdf + rapidocr`) | `high` | `0.8859` | **`0.0000`** | **`0.0000`** | **`3 / 3 (100%)`** | `6,182.8` |
| **6. Low-Resolution JPEG Photo (`750x375` upscaled)** | JPG | `ocr` (`rapidocr_ppocr`) | `medium` | `0.8905` | **`0.0000`** | **`0.0000`** | **`2 / 2 (100%)`** | `1,432.4` |
| **7. Degraded Skewed (`3.2°`) Noisy Low-Contrast PNG** | PNG | `ocr` (`rapidocr_ppocr`) | `medium` | `0.8818` | **`0.0000`** | **`0.0000`** | **`2 / 2 (100%)`** | `1,672.9` |
| **8. Blank Unreadable PDF Gate Check** | PDF | `ocr` (`none`) | `low` | — | — | — | `blocks_auto_summarization = true` | `225.1` |

When the extracted text of `CT-Sinus-Without-Contrast.pdf` is passed to `/api/reports/simplify`, the domain guard (`detected_domain = "sinus_ent"`) bypasses the chest-X-ray FLAN-T5 weights, filters raw coronal/sagittal reconstruction protocol text, increases Flesch Reading Ease from `19.04 → 31.29` (`+12.25`), eliminates all thoracic hallucinations, and achieves **`13 / 13 (100%)` Stage C NLI claim preservation** (`entailment = 0.97–1.00`, `0` contradictions, `0` unsupported claims).

---

## 6. Discussion and Hypothesis Verdicts

1. **Verdict on H1 & H3 (Partially Supported / Mixed):** Claim-guided fine-tuning achieves the lowest validation loss (`0.0551`), highest ROUGE-L (`0.8989`), highest BERTScore F1 (`0.9807`), highest RadGraph-schema F1 against source reports (`0.5629` on `test`, `0.5198` on `audited_50`), and lowest contradiction rate (`0.0785`), while matching baseline fine-tuning at `99.87%` claim coverage. However, strict preservation (`0.8152` vs. `0.8338`) and unsupported claim rates (`0.0200` vs. `0.0163`) show no advantage over baseline fine-tuning.
2. **Verdict on H2 (Supported on Polarity, Refuted on Uncertainty):** While explicit claim conditioning yields the highest polarity preservation (`0.9214`), it **underperforms both baseline fine-tuning (`0.7455`) and findings-only ablation (`0.7273`) on matched uncertainty preservation (`0.6545`)**. Error analysis reveals that doubling encoder prompt length with structured claim lists dilutes attention over subtle hedging phrases (*e.g.*, *"differential diagnosis," "borderline"*) in a compact `77M`-parameter encoder when training targets are shared across arms.
3. **Verdict on H4 (Strongly Supported — Core Takeaway):** Across all fine-tuned `77M` variants, **`46.65%–50.48%` of held-out test reports still exhibit at least one clinical discrepancy or low-entailment ambiguity** (such as multi-item negation list drops in Report `1702` or anatomical confusions in Report `2430`). Input-side prompting or fine-tuning alone cannot guarantee clinical safety; independent post-hoc verification (Stage C) and human-review abstention are mandatory.

---

## 7. Limitations and Ethical Considerations

1. **Weakly Supervised Training Targets & Non-Radiologist Evaluation Subset:** Training pairs were generated via rule-based UMLS/RadLex weak supervision, and `researcher_audited_50` was audited by the research team rather than board-certified radiologists. Clinical fidelity metrics are therefore always computed directly against the authentic source report.
2. **Ontology Coverage & Subtle Hedging:** Stage A's rule ontology covers `46` core thoracic and paranasal sinus concepts; findings outside the ontology rely on sentence-level paraphrase NLI (`12%–16%` false-negative rate on synthetic out-of-ontology omissions in the stress test).
3. **Compact Seq2Seq Capacity & Domain Scope:** The neural Stage B checkpoints (`google/flan-t5-small`, `77M`) are trained solely on chest radiographs; non-chest domains currently rely on the deterministic multi-organ plain-English rewriter (`src/models/plain_english.py`) until multi-modality neural checkpoints are trained.
4. **Non-Diagnostic Research Boundary:** ClaimPreserve is an explainable NLP research prototype, not a cleared medical device. Every API response and UI view displays an explicit clinical boundary disclaimer and abstains whenever OCR quality is `LOW` or Stage C NLI entailment is inconclusive.

---

## 8. Conclusion

We introduced **ClaimPreserve**, an end-to-end framework uniting hybrid document OCR with quality gating, atomic clinical claim extraction, domain-guarded plain-English simplification, and independent DeBERTa-v3 NLI verification. Through rigorous zero-leakage ablation on `3,128` OpenI radiology reports and a 250-case perturbation stress test, we demonstrated both the strengths and the exact failure boundaries of claim-conditioned compact seq2seq models—proving that trustworthy patient-facing medical simplification requires an independent, evidence-linked verification and abstention loop from document ingestion through final explanation.

---

## References

1. Attal, K., Ondov, B., & Demner-Fushman, D. (2023). A dataset for plain language adaptation of biomedical abstracts (PLABA). *Scientific Data*, 10(1), 497.
2. Basu, C., et al. (2023). Med-EASi: Finely annotated dataset and models for controllable simplification of medical texts. *Proceedings of AAAI 2023*.
3. Chung, H. W., et al. (2024). Scaling instruction-finetuned language models (FLAN-T5). *Journal of Machine Learning Research*, 25(70), 1–53.
4. Delbrouck, J.-B., et al. (2022). Improving the factual correctness of radiology report generation with semantic rewards (F1-RadGraph). *Findings of EMNLP 2022*.
5. Delbrouck, J.-B., et al. (2024). RadGraph-XL: A large-scale expert-annotated dataset for entity and relation extraction from radiology reports. *Findings of ACL 2024*.
6. Demner-Fushman, D., et al. (2016). Preparing a collection of radiology examinations for distribution and retrieval (IU X-Ray / OpenI). *Journal of the American Medical Informatics Association (JAMIA)*, 23(2), 304–310.
7. Devaraj, A., et al. (2021). Paragraph-level simplification of medical texts. *Proceedings of NAACL-HLT 2021*.
8. Guo, Y., et al. (2024). Retrieval augmentation of large language models for lay language generation (CELLS). *Journal of Biomedical Informatics*, 149, 104580.
9. Jain, S., et al. (2021). RadGraph: Extracting clinical entities and relations from radiology reports. *NeurIPS 2021 Datasets and Benchmarks*.
10. Jeblick, K., et al. (2023). ChatGPT makes medicine easy to swallow: An exploratory case study on simplified radiology reports. *European Radiology*, 34, 2817–2825.
11. Laban, P., et al. (2022). SummaC: Re-visiting NLI-based models for inconsistency detection in summarization. *Transactions of the Association for Computational Linguistics (TACL)*, 10, 163–177.
12. Lyu, Q., et al. (2023). Translating radiology reports into plain language using ChatGPT and GPT-4 with prompt learning. *Visual Computing for Industry, Biomedicine, and Art*, 6(1), 9.
13. Min, S., et al. (2023). FActScore: Fine-grained atomic evaluation of factual precision in long form text generation. *Proceedings of EMNLP 2023*.
14. Ostmeier, S., et al. (2024). GREEN: Generative radiology report evaluation and error notation. *Findings of EMNLP 2024*.
15. Smit, A., et al. (2020). Combining automatic labelers and expert annotations for accurate radiology report labeling using BERT (CheXbert). *Proceedings of EMNLP 2020*.
16. You, Z., & Guo, Y. (2025). PlainQAFact: Factuality evaluation for biomedical plain language adaptation. *Proceedings of ACL / BioNLP*.
17. Zha, Y., et al. (2023). AlignScore: Evaluating factual consistency with a unified alignment function. *Proceedings of ACL 2023*.
