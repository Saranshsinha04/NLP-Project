<div align="center">

![University of Petroleum and Energy Studies (UPES) Logo](upes_project_introduction/upes_logo.png)

### UNIVERSITY OF PETROLEUM AND ENERGY STUDIES
Dehradun, Uttarakhand  
**School of Computer Science**

---

**PROJECT INTRODUCTION**

# Explainable Radiology Report Simplification Using Atomic Clinical Claim Extraction and Natural Language Inference Verification

*ClaimPreserve: A Local, Privacy-Preserving Clinical Natural Language Processing Pipeline*

---

*Submitted by*

| S. No. | Student Name | University Registration No. | Batch |
| :---: | :--- | :---: | :---: |
| 1 | Saransh Sinha | 500126090 | Batch 13 |
| 2 | Ashmit Dodwal | 500126262 | Batch 14 |
| 3 | Charanjeet Singh | 500125049 | Batch 14 |

*Submitted under the guidance of*  
**Dr. Toseef Iqbal**

Academic Session: 2025–2026  
University of Petroleum and Energy Studies (UPES), Dehradun

</div>

---

<!-- pagebreak -->

## Abstract

Regulatory patient-access mandates, notably the information-blocking provisions of the United States 21st Century Cures Act, have transformed diagnostic radiology reports from specialist-to-specialist technical communications into primary patient-facing health records. However, radiology prose is characterized by telegraphic syntax, specialized anatomical and pathological nomenclature, dense pertinent negative enumerations, and calibrated diagnostic hedging that lay readers frequently misinterpret. Although sequence-to-sequence transformers and large language models (LLMs) can paraphrase technical radiology text into accessible English, unverified neural generators routinely omit secondary findings, invert negative assertions into false positives, escalate probabilistic uncertainty into definitive pathology, and hallucinate cross-organ anatomy when confronted with unseen imaging modalities. Furthermore, conventional automatic evaluation metrics—including ROUGE, BERTScore, and surface lexical similarity—fail catastrophically as clinical safety gates because valid plain-language rewriting lowers surface word overlap while single-token negation deletions preserve high n-gram similarity.

This paper presents ClaimPreserve, a completely local, privacy-preserving, four-stage clinical natural language processing (NLP) architecture designed to investigate whether explicit structured claim conditioning and independent post-hoc natural language inference (NLI) verification mitigate clinical information loss and factual distortion. Stage 0 implements hybrid page-level PDF and image ingestion pairing native text extraction with local ONNX optical character recognition (RapidOCR PP-OCRv3), structural section parsing, and a fail-closed HTTP 409 quality gate on degraded scans. Stage A decomposes reports deterministically into 6-field atomic clinical claims spanning 52 canonical finding categories with character-offset and source-page provenance. Stage B pairs a controlled four-arm sequence-to-sequence investigation of compact fine-tuned FLAN-T5-Small (77M parameters) with a cross-organ domain router shielding non-thoracic reports from chest-trained weight hallucinations. Stage C executes an independent dual-hypothesis DeBERTa-v3-Small NLI verifier (142M parameters) with clause-scoped entailment auditing, comma-list negative cross-checking, and explicit human-review abstention.

Evaluated under a strict cluster- and patient-isolated split across 3,128 deduplicated Indiana University Chest X-Ray (OpenI) reports (2,502 training, 313 validation, and 313 held-out test reports comprising 1,504 source claims, alongside a 50-report stratified audited subset), supervised fine-tuning improves Flesch Reading Ease from 24.12 to 66.78–67.34 and increases claim coverage from 68.35% to 99.87%. Critically, our controlled four-arm ablation reveals a pivotal negative empirical result: although claim-guided conditioning attains the lowest validation loss (0.0551 vs. 0.0621), highest ROUGE-L (0.8989), highest BERTScore F1 (0.9807), and lowest contradiction rate (0.0785), it underperforms unconditioned baseline fine-tuning on matched uncertainty preservation (0.6545 vs. 0.7455 on test; 0.5862 vs. 0.7586 on audited), and 46.65%–50.48% of held-out test reports across all fine-tuned compact arms still trigger Stage C flags. On a 250-case clinical perturbation benchmark, Stage C attains F1 = 0.8923 (Precision = 0.9158, Recall = 0.8700) and 68.00% specificity on faithful paraphrases compared with 0.00%–10.00% specificity for surface-similarity cutoffs. Across an eight-condition document OCR benchmark and live evaluation on a scanned paranasal sinus CT PDF, ClaimPreserve achieves a character error rate of 0.0023, word error rate of 0.0169, 100% clinical recall, and 100% (13/13) Stage C claim preservation with zero thoracic hallucinations.

**Index Terms:** Clinical Natural Language Processing, Radiology Report Simplification, Atomic Claim Extraction, Natural Language Inference, Factuality Verification, Medical Optical Character Recognition, FLAN-T5, DeBERTa-v3, Human-in-the-Loop Abstention.

**Project Repository:** [https://github.com/Saranshsinha04/NLP-Project](https://github.com/Saranshsinha04/NLP-Project)

---


## 1. Introduction


### 1.1 Background and Clinical Context

Diagnostic radiology reports constitute the definitive textual record interpreting medical imaging
 studies such as chest radiographs, computed tomography (CT) scans, and magnetic resonance imaging
 (MRI) examinations. Historically authored by board-certified radiologists for referring clinicians,
 these documents prioritize diagnostic brevity, medico-legal precision, and exhaustive anatomic
 accounting over lay comprehensibility. Following the implementation of electronic health record
 transparency mandates—most prominently the Open Notes and information-blocking provisions of the
 United States 21st Century Cures Act—health systems routinely release finalized radiology reports
 directly into patient portals immediately upon signature, often hours or days before an ordering
 physician can counsel the patient.

When patients encounter unedited imaging prose independently, acute comprehension barriers frequently
 trigger confusion, distress, and unscheduled clinical telephone traffic [10], [13]. Routine
 clinical phrases such as *"bibasilar subsegmental atelectasis,"* *"mild enlargement of the
 cardiomediastinal silhouette,"* *"hiatus semilunaris,"* or *"no acute radiographic
 cardiopulmonary process"* convey unambiguous clinical reassurance or mild chronic states to a
 physician, yet sound ominous or incomprehensible to lay readers. Conversely, subtle probabilistic
 hedging—such as *"focal opacity cannot exclude early infectious infiltrate"*—carries critical
 follow-up obligations that overly casual paraphrasing can dangerously obscure.


### 1.2 Problem Statement and Clinical Communication Hazards

Deploying neural text simplification or general-purpose sequence-to-sequence models on diagnostic
 radiology text introduces three high-consequence safety hazards that preclude unverified end-to-end
 automation:

First, **omission and modifier erosion** occur when abstractive models compress multi-sentence
 *FINDINGS* and *IMPRESSION* sections by discarding secondary observations, unilateral
 laterality markers (*"left lower lobe"* versus *"right apex"*), or severity gradations
 (*"minimal," "mild," "moderate"*). In radiology, dropping a secondary nodule or omitting an
 implanted support device fundamentally alters clinical follow-up.

Second, **polarity inversion and certainty distortion** arise from radiology's exceptionally high
 density of negated observations and nuanced epistemic hedging. Because a typical chest radiograph
 report lists four to eight pertinent negatives alongside one or two positive abnormalities,
 misattaching a negation cue across a comma or dropping a single negative particle (*"no," "without,"
 "negative for"*) transforms a reassuring finding (*"no pleural effusion"*) into a fabricated
 emergency (*"fluid around the lungs"*). Equally hazardous is uncertainty escalation, wherein
 probabilistic language (*"may represent," "cannot be excluded"*) is rewritten as an unqualified
 definitive diagnosis.

Third, **cross-domain hallucination and input degradation** emerge when systems are evaluated on
 authentic patient-uploaded documents rather than pristine research datasets. Compact models fine-tuned
 solely on chest radiographs hallucinate thoracic organs—rewriting *"paranasal sinuses"* or
 *"nasal septum"* as *"lungs"* or *"main chest artery"*—if invoked without modality
 routing. Simultaneously, real patient uploads arrive as scanned PDFs or smartphone photographs marred
 by institutional headers, acquisition protocol boilerplate, tilt, low DPI, and scanner noise.


### 1.3 Research Motivation and the Verification Fallacy

A central methodological deficiency in automated medical text simplification is reliance on surface
 lexical overlap metrics—such as ROUGE [21], BLEU, or superficial token similarity—and even dense
 contextual embeddings such as BERTScore [22] as proxies for factual safety. This reliance creates a
 dangerous **verification fallacy**. Successful plain-language translation deliberately replaces
 low-frequency Latinate terminology with consumer paraphrases (for instance, rewriting
 *"cardiomegaly"* as *"an enlarged heart"* or *"patent ostia"* as *"open sinus
 drainage openings"*), which severely depresses surface lexical similarity. Indeed, across 50
 faithful reference translations examined in our stress test, mean surface similarity between source
 reports and accurate lay explanations is merely **0.1666**. Conversely, a catastrophic failure
 deleting the single word *"no"* leaves lexical ROUGE-1 above 0.90 while inverting medical reality.
 Safe clinical NLP therefore requires separating *fluency and readability optimization* from
 *structured atomic factuality auditing* backed by explicit abstention when verification fails.


### 1.4 Research Objectives, Questions, and Falsifiable Hypotheses

To establish empirical clarity without commercial cloud APIs or unverified generative wrappers, this
 research pursues four concrete objectives: (1) construct a leak-free, cluster-deduplicated radiology
 benchmark from OpenI XML examinations [6]; (2) design a deterministic atomic clinical claim
 representation serving both generative conditioning and post-hoc auditing; (3) conduct a strictly
 controlled four-arm ablation isolating the causal impact of claim conditioning and attribute tagging
 in compact sequence-to-sequence models (`FLAN-T5-Small`) [3]; and (4) engineer and benchmark an
 end-to-end offline safety stack spanning hybrid ONNX OCR (`RapidOCR`) [24], cross-organ domain
 guarding, and dual-hypothesis `DeBERTa-v3` NLI verification [23] with human-review abstention.

We formalize our investigation around three operational research questions:
 **RQ1 (Claim Conditioning):** Does explicitly conditioning a fine-tuned encoder–decoder generator
 on structured atomic clinical claims improve claim coverage, reduce omissions, and elevate structural
 entity-relation alignment relative to conventional unconditioned fine-tuning under identical patient
 splits?
 **RQ2 (Polarity and Uncertainty Fidelity):** Do explicit polarity and certainty conditioning tags
 preserve pertinent negatives and hedged findings better than unconditioned fine-tuning and a
 findings-only checklist ablation?
 **RQ3 (Independent Verification and Abstention):** Can an independent claim-level NLI verifier
 detect polarity flips, certainty shifts, omissions, and hallucinations while maintaining substantially
 higher specificity on faithful paraphrases than lexical similarity cutoffs?
 Table 1 specifies the four falsifiable hypotheses (`H1–H4`) tested in this study.



**Table 1: Formal Specification of Falsifiable Research Hypotheses, Evaluation Criteria, and Refutation Standards.**

| ID | Falsifiable Research Hypothesis | Primary Metrics | Null / Refutation Criterion |
| :--- | :--- | :--- | :--- |
| H1 | Conditioning fine-tuned FLAN-T5 on Stage A structured claims increases claim coverage, lowers omission rates, and raises RadGraph-schema F1 relative to baseline fine-tuning on identical cluster splits. | Claim Coverage (↑), Omission Rate (↓), RG-Schema F1 (↑), Strict Preservation (↑) | Claim-guided fine-tuning fails to meaningfully exceed baseline fine-tuning on strict preservation or omission reduction. |
| H2 | Explicit polarity and certainty attribute tags in the conditioning prompt preserve negative assertions and epistemic hedging better than both baseline fine-tuning and a findings-only checklist ablation. | Polarity Preservation Rate (↑), Uncertainty Preservation Matched/All (↑) | Claim-guided fine-tuning trails either baseline fine-tuning or findings-only ablation on negative or hedged assertions. |
| H3 | Structured claim conditioning reduces contradiction and unsupported hallucination rates without sacrificing lexical fluency, semantic similarity, or patient readability. | Contradiction Rate (↓), Unsupported Rate (↓), FRE, ROUGE-L, BERTScore F1 | Error reduction occurs only through degenerate refusal or degrades core text quality and fluency. |
| H4 | An independent Stage C verifier combining claim re-extraction with dual-hypothesis DeBERTa-v3 NLI detects clinical errors with substantially higher specificity than surface-similarity heuristics. | Stress-Test Precision, Recall, F1, Accuracy, Faithful Specificity (↑) | Stage C fails to outperform surface-similarity thresholds or falsely flags faithful paraphrases at comparable rates. |


### 1.5 Scope and Summary of Research Contributions

In strict adherence to scientific transparency, ClaimPreserve does not claim isolated novelty for
 standardized building blocks such as sequence-to-sequence transformers, clinical assertion rules, or
 NLI cross-encoders. Rather, the research contribution lies in the unified architectural synthesis and
 honest empirical testing across an end-to-end clinical pipeline: (1) a **dual-role 6-field atomic
 claim representation** connecting Stage B prompt conditioning, Stage C claim verification, and
 page/character-offset explainability across 52 canonical findings; (2) a **rigorous negative empirical
 finding** demonstrating that on a 77M-parameter `FLAN-T5-Small` backbone, claim-augmented input
 prompts marginally improve ROUGE-L (`0.8989`) and BERTScore (`0.9807`) while degrading matched
 uncertainty preservation (`0.6545` vs. `0.7455`) due to encoder prompt dilution and upstream extractor
 noise—proving empirically why post-hoc NLI verification cannot be replaced by prompt engineering;
 (3) an **adversarial 250-case stress test** quantifying a 58–68 percentage-point specificity gain
 over lexical similarity gates (`68.00%` vs. `0.00%–10.00%`); and (4) a **production-ready local
 safety pipeline** integrating page-level hybrid OCR with an `HTTP 409` fail-closed quality gate,
 cross-organ domain routing verified on real paranasal sinus CT PDFs (`CER = 0.0023`, `13/13` Stage C
 preservation), and ephemeral zero-database PHI storage.


## 2. Literature Review and Critical Gap Analysis


### 2.1 Linguistic Structure and Telegraphic Syntax of Diagnostic Radiology Reports

Diagnostic radiology reporting follows an institutionalized discourse macro-structure typically
 partitioned into administrative/acquisition metadata (*EXAM*, *INDICATION*, *COMPARISON*,
 *TECHNIQUE* or *PROCEDURE*) followed by descriptive observations (*FINDINGS*) and
 synthesized diagnostic conclusions (*IMPRESSION*) [6], [11]. Unlike biomedical journal abstracts
 that employ complete academic prose, radiology reports rely heavily on telegraphic nominalizations,
 elided copular verbs (e.g., *"Heart size normal," "No acute cardiopulmonary process"*), dense
 coordinated negative lists (*"No focal consolidation, pleural effusion, or pneumothorax"*), and
 domain-specific epistemic modifiers calibrated by radiologists to convey diagnostic probability [19],
 [20]. Because clinically normal reports list numerous negative assertions by convention, negation
 identification algorithms initialized by Chapman et al. with NegEx [19] demonstrated that fixed-window
 negation matching breaks frequently on pseudo-negations (e.g., *"cannot be excluded"* or
 *"not ruled out"*) and right-bounded conjunctions—necessitating clause-scoped parsing tailored
 to imaging grammar.


### 2.2 Biomedical and Clinical Text Simplification

Research on automated medical text simplification originated largely around consumer adaptation of
 biomedical literature rather than live hospital imaging reports. Devaraj et al. [7] curated a
 paragraph-level simplification corpus from Cochrane systematic reviews and introduced unlikelihood
 training objectives to discourage technical jargon generation in BART sequence-to-sequence models.
 Basu et al. [2] released Med-EASi, comprising approximately 1,979 finely annotated expert–simple
 pairs categorized across four discrete edit operations—elaboration, replacement, deletion, and
 insertion—enabling controllable generation via operation tags (`CTRL-SIMP`). Expanding coverage to
 consumer health questions, Attal et al. [1] developed PLABA for sentence- and document-aligned plain
 language adaptation of PubMed abstracts, benchmarking BART, PEGASUS, and T5 transformers [26], while
 Guo et al. [8] introduced the large-scale CELLS corpus pairing scientific abstracts with plain-language
 summaries via retrieval-augmented generation.

While instruction-tuned encoder–decoder transformers such as FLAN-T5 [3] established strong
 parameter-efficient transfer down to 77M parameters (`flan-t5-small`) and 248M parameters (`flan-t5-base`),
 direct translation of diagnostic radiology reports using proprietary LLMs exposed persistent safety
 deficits. In a foundational clinical evaluation by Jeblick et al. [10], 15 board-certified radiologists
 assessed ChatGPT-simplified radiology reports; although readability scores were high, experts
 documented missed key findings, fabricated statements, and distorted interpretations capable of patient
 harm, concluding that autonomous clinical release without verification is unsafe. Similarly, Lyu et al.
 [13] evaluated ChatGPT and GPT-4 across 138 chest CT and brain MRI reports, achieving an average score
 of 4.27/5 alongside nonzero rates of missing information (~0.08 errors per report) and factual
 misinformation (~0.07 errors per report), high sensitivity to prompt construction, and prohibitive
 institutional privacy barriers against transmitting protected health information (PHI) to external cloud
 servers.


### 2.3 Radiology Datasets, Entity Graphs, and Assertion Schemas

Large-scale computational radiology builds upon de-identified repositories led by the Indiana
 University Chest X-Ray collection (OpenI / IU X-Ray) curated by Demner-Fushman et al. [6] (3,955
 XML reports distributed openly by the U.S. National Library of Medicine) and MIMIC-CXR introduced by
 Johnson et al. [11] (377,110 images and free-text reports governed by PhysioNet credentialing). To
 evaluate clinical content beyond bag-of-words n-grams, Irvin et al. [20] formalized CheXpert's
 14-observation three-state assertion labeling (present, absent, uncertain), later extended by Smit
 et al. [16] with CheXbert's semi-supervised BERT labeler.

Moving beyond document-level observation tags toward fine-grained structural graphs, Jain et al. [9]
 proposed RadGraph, annotating radiology reports with typed entity spans (`Anatomy`, `Observation:
 Definitely Present`, `Observation: Uncertain`, `Observation: Definitely Absent`) linked via directed
 relations (`located_at`, `modify`, `suggestive_of`). Delbrouck et al. [4] operationalized this
 representation into the `F1-RadGraph` reward metric for semantic correctness, and subsequently
 scaled cross-modality coverage via RadGraph-XL [5]. Most recently, Ostmeier et al. [15] introduced
 GREEN, classifying generative radiology discrepancies into clinically meaningful error taxonomies
 (omitted observations, false findings, anatomic location mismatches, and uncertainty shifts) rather
 than opaque scalar similarities.


### 2.4 Factual Consistency Evaluation and Natural Language Inference Verification

General-domain summarization research established that document-level classifiers underperform
 granular unit-level inference when checking factual consistency. Laban et al. [12] introduced SummaC,
 demonstrating that decomposing source and summary documents into sentence-pair NLI probability matrices
 dramatically improves inconsistency detection. Zha et al. [18] unified NLI, question answering, and
 fact verification into AlignScore, while Min et al. [14] proposed FActScore, splitting generations into
 atomic propositions evaluated individually against source evidence. Crucially for medical lay
 simplification, You and Guo [17] demonstrated through PlainQAFact that literal NLI models frequently
 misclassify benign explanatory definitions (e.g., glossing a technical disorder into consumer words) as
 unsupported hallucinations unless terminology alignment explicitly bridges clinical and everyday registers.


### 2.5 Critical Analysis of Existing Research and Research Gap Identification

Table 2 synthesizes the technical scope and unmet limitations across prior work. Three intersecting
 research gaps motivate ClaimPreserve:
 (1) **Corpus and Linguistic Mismatch:** Biomedical simplification corpora [1], [2], [7], [8] focus
 on prose abstracts lacking telegraphic pertinent-negative grammar and diagnostic uncertainty hedges,
 whereas LLM radiology studies [10], [13] depend on non-reproducible proprietary cloud APIs.
 (2) **Generation–Verification Decoupling and Input-Side Overconfidence:** Prior studies rarely
 evaluate both claim-conditioned generation and independent NLI auditing under unified, patient-isolated
 splits—leaving unverified whether prompt conditioning alone eliminates polarity/uncertainty errors in
 resource-constrained local models.
 (3) **Missing End-to-End Clinical Document Safeguards:** Academic benchmarks routinely assume clean
 plain-text inputs and chest-only inputs, neglecting real scanned PDF degradation, OCR failure gating,
 cross-organ hallucination when chest models encounter head/sinus scans, and software-level dependency
 brittleness such as the breakage of legacy `radgraph` AllenNLP tokenizers under modern Hugging Face
 `transformers` releases.



**Table 2: Critical Comparison of Prior Biomedical Simplification and Factuality Verification Literature Relative to ClaimPreserve.**

| Study / System | Primary Task & Corpus | Core Technique / Model | Key Empirical Finding | Identified Limitation / Gap Addressed |
| :--- | :--- | :--- | :--- | :--- |
| Devaraj et al. (2021) [7] | Cochrane paragraph simplification | BART / Unlikelihood training | Controlled readability–jargon trade-off on scientific abstracts. | Trained on literature abstracts; lacks telegraphic radiology negatives & NLI gate. |
| Med-EASi (Basu et al., 2023) [2] | Medical sentence simplification (1,979 pairs) | T5 with edit-operation control tokens (CTRL-SIMP) | Controllable elaboration, replacement, deletion, and insertion. | Short literature sentences; no atomic imaging claims or post-hoc verification. |
| PLABA (Attal et al., 2023) [1] & CELLS (Guo et al., 2024) [8] | Biomedical abstract plain-language adaptation | T5/BART/PEGASUS & retrieval-augmented LLMs | Demonstrates effective jargon glossing in consumer health Q&A. | Abstract-centric prose lacks diagnostic hedging & pertinent negative lists. |
| Jeblick et al. (2023) [10] & Lyu et al. (2023) [13] | Chest/neuro radiology simplification (138+ reports) | Zero-/few-shot ChatGPT & GPT-4 API prompts | High clinician readability (4.27/5) but ~0.08 omissions & ~0.07 errors/rpt. | Closed cloud APIs risk PHI leakage; lacks deterministic claim/NLI abstention. |
| CheXbert (Smit et al., 2020) [16] & RadGraph-XL (Delbrouck et al., 2024) [5] | Radiology entity, assertion & graph extraction | BERT clinical labelers & entity-relation graphs | Present/Absent/Uncertain schemas correlate strongly with clinical truth. | Evaluates diagnostic labeling rather than patient-facing simplification pipelines. |
| SummaC [12], AlignScore [18], FActScore [14], PlainQAFact [17] | Summary hallucination & plain-language NLI | Sentence-pair NLI matrices & atomic QA checking | Shows lay definitions cause false alarms without terminology alignment. | ClaimPreserve integrates dual clinical/plain NLI + domain-guarded OCR & UI abstention. |


## 3. Proposed Methodology and Overall System Architecture


### 3.1 Architectural Design Principles and Clinical Safety Invariants

ClaimPreserve is engineered around four non-negotiable clinical safety and scientific reproducibility
 invariants: (1) **100% Local Offline Execution**—every optical, generative, and inference checkpoint
 executes locally (`HF_HUB_OFFLINE=1` supported) without transmitting patient text to third-party APIs;
 (2) **Fail-Closed Input Gating**—unreadable or corrupted scans trigger explicit summarization
 blocking (`HTTP 409`) rather than hallucinating over empty OCR output; (3) **Modality-Scoped
 Generation**—neural weights fine-tuned strictly on chest radiographs are shielded behind an automated
 cross-organ domain router so non-thoracic scans cannot trigger anatomical confabulations; and
 (4) **Independent Post-Hoc Abstention**—verification never depends solely on surface lexical
 overlap and defaults to explicit clinician review (`needs_human_review = True`) whenever any claim
 exhibits an unverified contradiction, certainty shift, omission, hallucination, or inconclusive NLI score.


### 3.2 Overall Four-Stage Processing Pipeline

As depicted in Figure 1, ClaimPreserve organizes document ingestion, linguistic decomposition,
 patient-friendly rewriting, and clinical factuality verification into four modular, auditable stages
 (`Stage 0` through `Stage C`) exposed via a FastAPI service layer and an interactive Next.js frontend.

![Figure 1](../results/phase4/figures/system_architecture_pipeline.png)
*Figure 1: ClaimPreserve four-stage processing pipeline.*


### 3.3 Stage 0: Hybrid Document Ingestion, Page-Level Routing, and Local ONNX OCR

Implemented in `src/documents/`, Stage 0 ingests clinical uploads in
 `.pdf`, `.png`, `.jpg/.jpeg`,
 and `.txt` formats up to 15 MB (document pipeline) or 5 MB (direct report
 endpoint). First, `validate_document_upload` enforces strict content-based
 magic-byte signatures (`%PDF-`, PNG binary header, JPEG `0xFF 0xD8 0xFF`, and binary-free UTF-8/Latin-1
 validation) prior to parsing. Next, `HybridDocumentPipeline` evaluates every PDF
 page *p* independently rather than applying a fragile all-or-nothing document flag. It measures
 substantive non-boilerplate character count *C*_{sub}(*p*), unique raster image bbox
 coverage *R*_{img}(*p*), and corrupted character-ID glyph noise
 *N*_{cid}(*p*) (`U+FFFD` or `(cid:n)`), falling back to `pdfplumber`
 whenever `PyMuPDF` returns empty digital text.

Pages requiring OCR are rasterized at 300 DPI (or 400 DPI under the `high_dpi_400` profile) and passed
 through selective OpenCV enhancement in `src/documents/preprocessing.py`: white-backed
 alpha compositing, resolution upscaling toward 1,800 px width for low-resolution images below 1,600 px
 (capped at 4,200 px max dimension), conditional bilateral denoising (`d=5`) plus CLAHE (`clipLimit=1.8`)
 triggered only when brightness falls below 215, contrast standard deviation below 15, or Laplacian
 blur variance below 85, and conservative deskewing via `cv2.minAreaRect` strictly within
 2.2° to 15.0° to prevent sub-degree margin blurring on crisp scans.

Local text recognition runs on CPU via `rapidocr-onnxruntime` bundling
 PP-OCRv3 detection (`ch_PP-OCRv3_det_infer.onnx`) and recognition
 (`ch_PP-OCRv3_rec_infer.onnx`) [24]. Critically, radiology reports contain wide
 horizontal lines that compress aspect-ratio accuracy in standard CRNN recognizers. To prevent spacing
 collapse (e.g., *"noobstructive"*), `OCREngineManager._recognize_box_chunked`
 splits wide text bounding boxes along genuine inter-word white column gaps with 8 px horizontal border
 replication padding, reconstructs multi-line paragraph layout geometrically, filters low-confidence
 handwritten signature scribbles near sign-off blocks (`< 0.50` confidence), and automatically retries
 adaptive Gaussian thresholding (block 31, offset 14) or containerized `Tesseract` when page confidence
 drops below `0.78`. Finally, `parse_radiology_structure` isolates clinical
 sections from institutional headers and decorative rules while recording exact
 `page_char_ranges` offsets, and `assess_extraction_quality`
 assigns `HIGH`, `MEDIUM`, or `LOW`
 quality—raising an `HTTP 409` summarization block whenever total clinical words
 fall below 12, characters below 60, all pages are blank, or mean OCR confidence drops below `0.60`.


### 3.4 Stage A: Deterministic Atomic Clinical Claim Extraction and Traceability

Because sequence-to-sequence models lack native span alignment and frequently drop clauses, Stage A
 (`src/claims/`) implements a deterministic, zero-hallucination symbolic parser.
 The ontology (`src/claims/ontology.py`) encodes **52 canonical clinical finding
 concepts** (paired with both formal radiological phrases and consumer-English equivalents across
 cardiopulmonary, osseous, device, and paranasal sinus domains), **31 anatomical location patterns**,
 **11 severity descriptors**, and **8 normal-state assertion classes** (`NORMAL_STATE_KEYS`).

Stage A explicitly excludes administrative metadata headers (`EXAM`, `INDICATIONS`, `COMPARISON`,
 `TECHNIQUE`, `PROCEDURE`, `CLINICAL HISTORY`) so procedural wording never pollutes clinical claim
 counts. Within `FINDINGS` and `IMPRESSION` spans, `extract_claims` decomposes
 sentences into clause segments along semicolons, contrastive discourse connectives (`however, but,
 although, though, while`), and post-positive negation junctions (`without, with no, negative for,
 otherwise`), plus targeted comma splits preceding negation or uncertainty transitions (`_COMPOUND_POSITIVE_BREAK_RE`).
 Crucially, pseudo-negation masking executes **before** negation matching: hedged patterns such as
 *"cannot be excluded"* or *"not excluded"* are detected by `UNCERTAIN_PATTERNS` and masked
 prior to `NEGATION_PATTERNS`, ensuring hedged observations resolve cleanly to
 `polarity="positive", certainty="uncertain"` rather than false negatives.
 Anatomical location and severity searches are further confined to the tight local modifier phrase
 containing the finding via `_local_modifier_segment`, preventing cross-clause
 bleed (such as assigning *"pleura"* to an upstream *"consolidation"* or matching midfoot
 osteoarthritis to thoracic spine degeneration). Each claim records its supporting sentence alongside
 exact `char_start`, `char_end`, and document
 `source_page` metadata.


### 3.5 Stage B: Sequence-to-Sequence Transformer Simplification and Cross-Organ Domain Guarding

Stage B (`src/models/`) investigates compact, locally trainable transformer simplification using
 `google/flan-t5-small` (76,961,152 parameters) [3], [26]. An instruction-tuned T5 encoder–decoder
 architecture uses relative position biases and text-to-text conditioning that fit within a 4 GB consumer
 GPU under full FP32 stability. To test whether structured clinical conditioning improves fidelity, prompts
 (`src/models/prompts.py`) place the raw `Radiology Report` **first** and compact serialized Stage A
 claims second (`format_claims_for_prompt`, omitting default unspecified attributes), guaranteeing that
 diagnostic `IMPRESSION` sections are never truncated at the 640-token encoder boundary.

During inference on diverse clinical documents, however, any chest-trained neural checkpoint poses an
 acute out-of-domain risk: encountering unfamiliar ENT or abdominal nouns (e.g., *"hiatus semilunaris,"
 "uncinate processes"*), seq2seq decoders hallucinate high-prior chest concepts learned during training.
 ClaimPreserve eliminates this failure mode using `detect_clinical_domain` and
 `has_cross_domain_hallucination` in `src/models/plain_english.py`.
 Reports classified as `chest_xray` invoke the fine-tuned `FLAN-T5` beam-search decoder followed by
 `polish_everyday_english` and cross-organ sanity guarding; reports classified as non-thoracic (`sinus_ent`,
 `neuro`, `abdomen_pelvis`, `msk_spine`, or `general`) bypass chest-only neural weights and execute
 `simplify_to_everyday_english`, which strips non-diagnostic scanner acquisition
 protocol sentences and applies longest-match-first UMLS/RadLex consumer paraphrasing while preserving
 all negations, measurements, and certainty markers prior to mandatory Stage C auditing.


### 3.6 Stage C: Independent Dual-Hypothesis DeBERTa-v3 NLI Verification and Abstention

Stage C (`src/verification/`) decouples generation from safety auditing by pairing
 Stage A claim re-extraction with an independent cross-encoder NLI classifier,
 `cross-encoder/nli-deberta-v3-small` (142M parameters, ELECTRA-style disentangled
 relative attention) [23]. Rather than assuming hardcoded class index conventions across checkpoints,
 `NLIVerifier` resolves `model.config.id2label` dynamically (`{0: contradiction,
 1: entailment, 2: neutral}`) and caches normalized pairs across batched GPU inference (`batch_size=32`,
 `max_length=256`). Verified runtime smoke tests (`phase4_runtime_smoke.json`) confirmed strong
 calibration: `entailment = 0.9691` on aligned chest paraphrasing (*"no extra fluid around the lungs"*
 entails *"no pleural effusion"*), `contradiction = 0.9989` on polarity flips, and `neutral = 0.8798`
 on unrelated organ statements.

To solve the PlainQAFact terminology-gap problem [17] identified in Section 2.4, `ClaimVerifier`
 converts every source claim into two parallel hypotheses: a normalized clinical phrasing (`claim_to_hypothesis`)
 and an ontology-grounded plain-English phrasing (`claim_to_plain_hypothesis`). When a canonical finding
 matches in the simplified text, Stage C scores both the full sentence and its isolated clause
 (`_find_matching_clause`) so multi-finding summaries do not dilute premise entailment. Furthermore, to
 suppress false contradiction spikes observed empirically when NLI cross-encoders evaluate three-item
 comma-enumerated negative lists (e.g., *"No consolidation, pleural effusion, or pneumothorax"*),
 Stage C automatically cross-checks the inverted positive hypothesis whenever both source and output
 polarities agree as negative. Unmatched source claims trigger SummaC-style sentence scanning [12]
 across all output sentences, while generated claims absent from source claim keys are reverse-checked
 for unsupported hallucinations. Every claim is classified into one of six auditable states—`preserved`,
 `missing`, `polarity_changed`,
 `certainty_changed`, `unsupported`, or
 `inconclusive_human_review`—and `needs_human_review` defaults
 to `True` whenever any non-preserved status arises.


## 4. Mathematical Formulations and Algorithmic Specifications

This section formalizes the mathematical decision criteria, training objectives, NLI aggregation rules,
 and evaluation equations implemented across Stages 0 through C.


### 4.1 Stage 0 Page-Level OCR Routing and Layout Chunking

For each page *p* of an uploaded PDF document, let *C*_{sub}(*p*) denote the count
 of alphanumeric characters remaining after filtering institutional footers and decorative divider lines,
 let *R*_{img}(*p*) denote unique raster bounding-box area coverage, and let
 *N*_{cid}(*p*) denote the frequency of replacement glyphs (`U+FFFD`) or corrupted font-encoding
 tokens (`cid:n`). Selective page routing and area coverage are governed by Equations (1) and (2):

> **Eq. (1):** `NeedsOCR(*p*) = force_ocr *or* (*C*_{sub}(*p*) < 60) *or* (*R*_{img}(*p*) >= 0.15 *and* *C*_{sub}(*p*) < 350) *or* (*N*_{cid}(*p*) >= 5)`

> **Eq. (2):** `*R*_{img}(*p*) = min(1.0, (Σ_{*r* ∈ Boxes(*p*)} Area(*r*)) / Area(Page_{*p*}))`

When *NeedsOCR*(*p*) holds, `RapidOCR` outputs text line regions of pixel width *w* and height
 *h*. To keep text line aspect ratios well-conditioned inside CRNN sequence recognition, wide regions
 exceeding *W*_{max}(*h*) are recursively partitioned at the rightmost contiguous whitespace
 column gap of minimum width *g*_{min}(*h*) defined in Equation (3):

> **Eq. (3):** `*W*_{max}(*h*) = max(280, min(360, ⌊7.6 · *h*⌋)), *g*_{min}(*h*) = max(6, ⌊0.17 · *h*⌋)`


### 4.2 Zero-Leakage Shingle Clustering and Stage A Modifier Windowing

After lowercased punctuation-stripped SHA-256 deduplication eliminates exact templates, let
 *S*_{3}(*A*) and *S*_{3}(*B*) denote the sets of contiguous word 3-grams
 and *T*_{A}, *T*_{B} denote word token sequences of reports *A* and *B*.
 An undirected equivalence edge connects (*A*, *B*) whenever both share a patient identifier
 (`patient_uid`) or satisfy the length-pruned Jaccard threshold in Equation (4), after which Union-Find
 extracts disjoint connected components for cluster-level splitting:

> **Eq. (4):** `*J*(*S*_{3}(*A*), *S*_{3}(*B*)) = |*S*_{3}(*A*) ∩ *S*_{3}(*B*)| / |*S*_{3}(*A*) ∪ *S*_{3}(*B*)| >= 0.90, subject to min(|*T*_{*A*}|, |*T*_{*B*}|) / max(|*T*_{*A*}|, |*T*_{*B*}|) >= 0.90`

During Stage A atomic decomposition, let a matched canonical finding occupy character interval
 [*s*_{m}, *e*_{m}] inside clause *u*, and let Β(*u*) be the set of
 clause-internal modifier boundary indices defined by commas, coordinating conjunctions (`and`, `or`),
 and prepositional phrase delimiters (`with`, `without`, `superimposed on`). Anatomical location and
 severity modifiers are queried strictly inside the localized phrase window given by Equation (5):

> **Eq. (5):** `*W*_{local}(*u*, [*s*_{*m*}, *e*_{*m*}]) = *u*[*b*_{left} : *b*_{right}], *b*_{left} = max{*k* <= *s*_{*m*} : *k* ∈ Β(*u*)}, *b*_{right} = min{*k* >= *e*_{*m*} : *k* ∈ Β(*u*)}`


> Algorithm 1: Stage A Deterministic Atomic Clinical Claim Extraction and Traceability**Input:** Raw radiology or simplified report text X; ontology FINDING_ONTOLOGY (52 keys); section exclusion set S_excl.<br/>**Output:** Ordered list of verified 6-field ClinicalClaim tuples C with exact character spans.1: Segment X into (sec_name, sec_start, sec_end) spans via radiology section header regex.
> 2: Skip any span where sec_name in {EXAM, INDICATION, COMPARISON, TECHNIQUE, PROCEDURE, HISTORY}.
> 3: For each remaining clinical span, tokenize sentences while preserving exact offsets [char_start, char_end].
> 4: Split each sentence into assertion-homogeneous clauses at semicolons, contrastive discourse markers, and 'without / with no / negative for' boundaries.
> 5: Match longest-first finding patterns over each clause while disallowing overlapping character spans.
> 6: For each matched finding: evaluate UNCERTAIN_PATTERNS first; mask pseudo-negation phrases ('cannot be excluded'); evaluate NEGATION_PATTERNS on the masked clause to resolve (polarity, certainty).
> 7: Slice local modifier phrase W_local around [m_start, m_end] to extract anatomical_location (31 patterns) and severity (11 patterns), applying cardiac/pulmonary disambiguation rules.
> 8: Deduplicate on signature (canonical_key, location, polarity, certainty, severity) and emit ClinicalClaim tuple.


### 4.3 Stage B Sequence-to-Sequence Objective and Stage C Dual-Hypothesis Verification

Let Π(*X*, *C*) denote the Stage B input prompt constructed from source report *X* and
 (optionally empty or findings-filtered) Stage A claims *C*, and let *Y* = (*y*_{1},
 ..., *y*_{|Y|}) be the token sequence of the target plain-language explanation under
 `FLAN-T5-Small` parameters θ. All three fine-tuned arms minimize identical token-level
 autoregressive negative log-likelihood in Equation (6):

> **Eq. (6):** `*L*_{seq}(θ; *X*, *C*, *Y*) = - Σ_{*t*=1..|*Y*|} log *P*_{θ}(*y*_{*t*} | *y*_{<*t*}, Π(*X*, *C*))`

At audit time, given any textual premise *p* (full simplified sentence, isolated matching clause,
 or source sentence) and atomic claim *c*, Stage C computes dual NLI softmax triples across the
 canonical clinical hypothesis *h*_{clin}(*c*) and plain-English hypothesis
 *h*_{plain}(*c*), selecting the highest-margin triple unless either formulation exceeds
 contradiction threshold τ_{con} = 0.55 without symmetric entailment (τ_{ent} = 0.55),
 as written in Equation (7):

> **Eq. (7):** `*s*_{dual}(*p*, *c*) = argmax_{*h* ∈ {*h*clin}(*c*), *h*_{plain}(*c*)} [ *P*_{ent}(*p*, *h*) - *P*_{con}(*p*, *h*) ] (subject to contradiction override if max *P*_{con} >= τ_{con})`

For diagnostic comparison against lexical heuristics, ClaimPreserve computes surface similarity
 *S*_{surf}(*u*, *v*) in Equation (8) combining alphanumeric token Jaccard with
 Ratcliff–Obershelp gestalt sequence similarity—explicitly enforcing in software invariants that
 *S*_{surf} can **never** override an inconclusive or contradicting NLI score:

> **Eq. (8):** `*S*_{surf}(*u*, *v*) = 0.5 · (|*W*(*u*) ∩ *W*(*v*)| / max(1, |*W*(*u*) ∪ *W*(*v*)|)) + 0.5 · GestaltRatio(*u*, *v*)`


> Algorithm 2: Stage C Dual-Hypothesis NLI Verification, Negative-List Guard, and Abstention**Input:** Source report X, candidate simplified text Y, DeBERTa-v3 NLI scorer M_NLI, thresholds tau_ent=0.55, tau_con=0.55, tau_para=0.72, tau_floor=0.35.<br/>**Output:** Audited VerificationReport with per-claim statuses, unsupported list, summary metrics, and needs_human_review flag.1: Extract C_src = extract_claims(X) and C_simp = extract_claims(Y); split Y into sentence spans S_simp.
> 2: For each claim c in C_src: look up ontology-matched candidates in C_simp.
> 3: If candidates exist: select best candidate maximizing (polarity match, certainty tier match, location match); score both full sentence and isolated matching clause under dual hypotheses {h_clin(c), h_plain(c)}.
> 4: If both claim & output polarities are negative inside a comma-enumerated negative list but P_con >= 0.55: evaluate symmetric positive hypothesis; rescue to 'preserved' only if P_pos_ent < 0.45 and (P_pos_con >= 0.65 or P_neg_ent >= 0.45).
> 5: Else classify claim mismatch: 'polarity_changed' if polarity mismatch or P_con >= 0.55; 'certainty_changed' if certainty tier mismatch; 'preserved' if P_ent >= 0.55 and P_con < 0.35; otherwise 'inconclusive_human_review'.
> 6: If no ontology candidate exists: score c against all sentences S_simp; assign 'preserved' (P_ent >= 0.72, P_con < 0.20), 'polarity_changed' (P_con >= 0.55, P_ent < 0.55), 'inconclusive_human_review' (P_ent >= 0.35), else 'missing'.
> 7: Reverse hallucination check: verify every c_gen in C_simp whose canonical finding is absent from C_src against S_src; flag unentailed claims as 'unsupported' or 'inconclusive_human_review'.
> 8: Compute coverage/error rates and enforce needs_human_review = True iff any non-preserved status exists.


### 4.4 OCR, Readability, Graph Schema, and Clinical Preservation Metrics

Optical extraction fidelity against curated ground-truth transcripts *R* uses exact Wagner–Fischer
 Levenshtein edit distance *D*(·, ·) via Character Error Rate (CER) and Word Error Rate
 (WER) in Equation (9), while linguistic accessibility uses Flesch Reading Ease (FRE) [25] over word count
 *W*, sentence count *S*, and syllable count *Syl* in Equation (10):

> **Eq. (9):** `CER(*H*, *R*) = *D*_{char}(*H*, *R*) / |*R*_{char}|, WER(*H*, *R*) = *D*_{word}(*H*, *R*) / |*R*_{word}|`

> **Eq. (10):** `FRE = 206.835 - 1.015 · (*W* / *S*) - 84.6 · (Syl / *W*)`

Structural radiological accuracy (`radgraph_schema_f1`) evaluates micro-averaged precision *P*_{T}
 and recall *R*_{T} across assertion triples linking canonical findings, anatomical locations,
 and RadGraph assertion polarity/certainty states (`OBS-DP`: definitely present, `OBS-DA`: definitely absent,
 `OBS-U`: uncertain) [9] in Equation (11). Stage C clinical coverage, preservation, error rates, and
 stress-test classification performance over *N*_{src} source claims and *N*_{gen}
 generated claims follow Equations (12)–(14):

> **Eq. (11):** `F1_{RG-Schema} = 2 · *P*_{T} · *R*_{T} / (*P*_{T} + *R*_{T}), over *T* = (canonical_finding, location, OBS-DP | OBS-DA | OBS-U)`

> **Eq. (12):** `ClaimCov = 1 - (*N*_{miss} / *N*_{src}), StrictPres = *N*_{pres} / *N*_{src}, PolPres = (*N*_{src} - *N*_{miss} - *N*_{pol}) / (*N*_{src} - *N*_{miss})`

> **Eq. (13):** `ContradictRate = *N*_{pol} / *N*_{src}, CertShiftRate = *N*_{cert} / *N*_{src}, UnsupRate = *N*_{unsup} / *N*_{gen}`

> **Eq. (14):** `Precision = TP / (TP + FP), Recall = TP / (TP + FN), Specificity_{faithful} = TN / (TN + FP)`


## 5. Dataset Acquisition, Deduplication, and Anti-Leakage Preprocessing


### 5.1 Corpus Acquisition and Defused XML Sanitization

ClaimPreserve conducts primary training and benchmarking on the Indiana University Chest X-Ray /
 OpenI repository (`NLMCXR_reports.tgz`, archive size 1,112,632 bytes), publicly released by
 Demner-Fushman et al. [6] via the U.S. National Library of Medicine. An extensible `MIMICCXRAdapter`
 in `src/data/openi_loader.py` additionally supports credentialed PhysioNet
 MIMIC-CXR tabular exports [11] (`study_id, subject_id, findings, impression`) without redistributing
 restricted records.

To prevent XML entity-expansion vulnerabilities, `scripts/phase2_prepare_dataset.py`
 parses all **3,955 raw XML files** using `defusedxml`, recording 0 parsing errors.
 Filtering out malformed or non-diagnostic records lacking substantive `FINDINGS` or `IMPRESSION` text
 (`< 15` characters or `< 3` alphabetic tokens) excludes 28 empty examinations, retaining
 **3,927 usable clinical reports** (of which 3,425 contain a `FINDINGS` section, 3,921 contain an
 `IMPRESSION` section, and 3,419 contain both). Deterministic normalization via
 `clean_radiology_text` strips institution de-identification artifacts such as
 `XXXX` tokens, `"dated XXXX"`, and dangling punctuation while keeping untouched `raw_findings` and
 `raw_impression` columns on every record for audit reproducibility.


### 5.2 Two-Stage Deduplication and Cluster-Stratified Zero-Leakage Splitting

In hospital chest radiography archives, normal screening exams routinely repeat near-identical dictation
 templates across distinct patients, and follow-up encounters repeat a patient's chronic abnormalities.
 Random report-level splitting therefore leaks template strings and patient-specific phenotypes across
 training and evaluation partitions, artificially inflating generation scores. As illustrated in Figure 2,
 ClaimPreserve enforces a strict two-stage anti-leakage protocol before splitting.

First, exact SHA-256 hashing over lowercased, punctuation-stripped text (`deduplicate_exact`) merges
 **799 exact duplicate templates**, reducing 3,927 usable reports to **3,128 unique report texts**
 while retaining collapsed `duplicate_report_ids` metadata. Second, `cluster_near_duplicates_and_patients`
 constructs an inverted word 3-gram index with length-ratio pruning (>= 0.90) and exact Jaccard similarity
 (>= 0.90) combined via Union-Find with shared `patient_uid` identifiers, linking 17 near-duplicate edges
 across 13 multi-report clusters to yield **3,112 independent clinical clusters**. Deterministic 80/10/10
 cluster-level partitioning (`seed=42`) allocates **2,502 reports** (2,490 clusters) to training,
 **313 reports** (312 clusters) to validation, and **313 reports** (310 clusters) to held-out testing.
 Automated leakage verification (`verify_no_leakage`) confirms **0 overlaps** across all split pairs
 along `report_id`, `patient_uid`, `exact_hash`, and `cluster_id` (Table 3).

![Figure 2](../results/phase4/figures/dataset_deduplication_workflow.png)
*Figure 2: OpenI zero-leakage deduplication and split workflow.*

**Table 3: Zero-Leakage Indiana University OpenI Dataset Splits, Stage A Claim Statistics, and Weak-Supervision Readability.**

| Split Name | Reports | Patients | Clusters | Stage A Claims | Claims / Rpt | Words (Src / Tgt) | FRE (Src → Tgt, Gain) | Neg / Unc Rpts |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| train | 2,502 | 2,502 | 2,490 | 12,113 | 4.84 | 42.21 / 60.75 | 24.27 → 68.60 (+44.33) | 2,345 / 336 |
| val | 313 | 313 | 312 | 1,561 | 4.99 | 41.84 / 60.51 | 22.87 → 67.54 (+44.67) | 293 / 54 |
| test | 313 | 313 | 310 | 1,504 | 4.81 | 43.11 / 61.16 | 24.12 → 67.49 (+43.37) | 296 / 49 |
| researcher_audited_50 | 50 | 50 | 50 | 256 | 5.12 | — | 19.32 → 65.91 (+46.59) | Stratified (5x10) |


### 5.3 Non-Circular Weak Supervision and AST Isolation Verification

Because OpenI `IMPRESSION` sections remain compressed physician shorthand rather than patient-accessible
 explanations, weakly supervised reference targets (`weak_supervision_v1`) are constructed for model
 training and validation using `src/data/weak_supervision.py` paired with a
 dedicated UMLS/RadLex consumer lexicon (`src/data/radiology_lexicon.py`).
 Using longest-match-first substitution guarded by placeholder tokens (`__LEX_{idx}__`), the builder
 expands telegraphic noun phrases into natural English sentences while filtering duplicate sentences shared
 between `FINDINGS` and `IMPRESSION`. Across splits, weak supervision lifts average FRE by +43.37 to
 +44.67 points (Table 3). Critically, to avoid circular evaluation tautology, an Abstract Syntax Tree (AST)
 unit test in `tests/test_phase2_data_and_claims.py` enforces that weak-supervision
 synthesis contains zero imports or runtime calls to the Stage A claim extractor (`src.claims`).


### 5.4 Stratified Researcher-Audited Evaluation Subset

To ensure evaluation reflects fluent human paraphrasing rather than matching lexicon templates alone,
 `researcher_audited_50` selects 50 held-out reports strictly from the test split
 (zero train or validation overlap), stratified evenly across five clinical challenge archetypes (10 reports
 per stratum): `uncertain_hedged`, `devices_chronic_degenerative`, `graded_severity`, `definite_positive`,
 and `normal`. Each report was individually audited and rewritten into fluent patient English while
 documenting preservation of anatomy, polarity, severity, and uncertainty (`256` Stage A claims; `5.12`
 claims/report; FRE raised from `19.32` to `65.91`, gain `+46.59`). As discussed in Section 10.1,
 `researcher_audited_50` serves strictly as a controlled style-independent evaluation reference rather than
 an external radiologist trial; all factual fidelity rates are computed directly against original OpenI
 source reports.


## 6. Experimental Design, Implementation, and Evaluation Protocol


### 6.1 Computational Environment, FP32 Precision Policy, and RadGraph Compatibility

All dataset construction, training, inference, and benchmarking were executed on a local workstation
 running Windows 11 (`AMD64`, 6-core/12-thread CPU, 25.06 GB system RAM) equipped with a consumer-grade
 **NVIDIA GeForce GTX 1650 GPU (4,096 MiB VRAM, Turing SM 7.5 architecture)**. Early hardware
 profiling (`docs/hardware_feasibility.md`) identified two critical engineering
 constraints documented in Table 4. First, Turing SM 7.5 hardware lacks native `bfloat16` tensor cores,
 and T5 transformer architectures exhibit well-documented activation overflow (`NaN` training loss) under
 standard IEEE FP16 mixed precision. ClaimPreserve therefore mandates strict **FP32 (`torch.float32`)**
 weights for all `FLAN-T5` training and inference, serializing GPU execution behind a thread lock to
 prevent out-of-memory contention when running Stage B alongside Stage C.

Second, live runtime verification revealed an upstream incompatibility in `radgraph==0.1.18` when run
 under modern `Python 3.13.4` and `transformers==5.24.0`: the bundled AllenNLP `PretrainedTransformerTokenizer`
 invokes `BertTokenizer.encode_plus`, raising `AttributeError: BertTokenizer has no attribute encode_plus`.
 Rather than silently failing or downgrading the entire environment, `RadGraphEvaluator` logs
 `f1_radgraph_upstream_available = false` explicitly in all metrics artifacts and executes deterministic
 `radgraph_schema_f1` over exact `(canonical_finding, anatomical_location, assertion_state)` tuples.



**Table 4: Verified Computational Environment, Local Model Footprint, and Dependency Compatibility Matrix.**

| Subsystem / Resource | Verified Hardware or Software Specification | Architectural Constraint & Mitigation Policy |
| :--- | :--- | :--- |
| Host Platform & CPU/RAM | Windows 11 AMD64 (10.0.26200), 6 cores / 12 threads, 25.06 GB system RAM | Supports parallel CPU ONNX OCR (RapidOCR) and full offline dataset curation |
| GPU & Numerical Precision | NVIDIA GeForce GTX 1650 (4096 MiB VRAM, Turing SM 7.5); FP32 enforced | SM 7.5 lacks native BF16 cores; FP32 + serialized threading.Lock prevents T5 FP16 NaN overflow and CUDA OOM |
| Deep Learning & OCR Stack | Python 3.13.4, torch 2.14.1+cu126, transformers 5.24.0, rapidocr-onnxruntime 1.2.3, PyMuPDF, OpenCV, pdfplumber | 100% offline local inference (HF_HUB_OFFLINE=1); bundled ch_PP-OCRv3_det/rec ONNX + mobile cls models |
| Local Generative & NLI Weights | google/flan-t5-small (76,961,152 params) & cross-encoder/nli-deberta-v3-small (142M params) | Zero external API calls; zero PHI transmission; bounded 50-item in-memory DocumentStore |
| radgraph 0.1.18 Compatibility | Runtime error under transformers 5.24.0: AttributeError: BertTokenizer has no attribute encode_plus | Logs f1_radgraph_upstream_available=false explicitly; falls back to deterministic radgraph_schema_f1 |
| Web Interface & Containers | Node.js v22.16.0, npm 11.6.0, Next.js 15.5.29 standalone UI; FastAPI + Docker Compose GPU/CPU | Includes tesseract-ocr fallback inside Dockerfile.backend for containerized deployment |


### 6.2 Controlled Four-Arm Sequence-to-Sequence Ablation Protocol

To isolate causal attribution without confounding hyperparameters, all four generative configurations
 share identical OpenI cluster splits (`2,502 / 313 / 313` plus `50` audited) and identical Stage A/Stage C
 auditors:
 (1) **Zero-Shot Baseline (`zero_shot_flan_t5`)**: unmodified pretrained `google/flan-t5-small` weights
 prompted to simplify the radiology report;
 (2) **Conventional Fine-Tuned Baseline (`baseline_ft_flan_t5`)**: full FP32 fine-tuning mapping
 raw `Radiology Report` directly to plain-language explanations (`max_source_len = 512`);
 (3) **Findings-Only Ablation (`ablation_findings_only_flan_t5`)**: identical fine-tuning conditioned
 on `Radiology Report` paired with a checklist of extracted finding names and optional locations,
 explicitly omitting polarity, certainty, and severity tags (`max_source_len = 640`); and
 (4) **Proposed Claim-Guided Model (`proposed_claim_guided_flan_t5`)**: full fine-tuning conditioned
 on `Radiology Report` plus complete Stage A structured attribute tuples (`polarity`, `certainty`,
 optional `loc`, and optional `sev`, `max_source_len = 640`).


### 6.3 Token-Length Auditing, Optimization, and Decoding

Initial prompt telemetry uncovered a subtle truncation pitfall: placing verbose claim lists *before*
 the report text pushed 55 training prompts above 512 tokens (up to 772 tokens), risking truncation of
 diagnostic `IMPRESSION` sections inside `flan-t5-small`. Compacting `format_claims_for_prompt` and
 enforcing **report-first prompt ordering** (`Radiology Report` preceding `Structured Clinical Claims`)
 reduced truncation risk across all 313 validation examples (`0 > 640`), left only 3 of 2,502 training
 examples above 640 tokens (`p95 = 420`, `p99 = 498`, `max = 710`), and only 1 of 313 test examples above
 640 (`max = 644`, `0` in `researcher_audited_50`). All three fine-tuned variants trained all 76,961,152
 parameters identically (`use_lora = false`) for 4 epochs (628 optimizer steps) with `batch_size = 4`,
 `gradient_accumulation_steps = 4` (effective batch 16), AdamW learning rate `2e-4`, 10% linear warmup,
 `weight_decay = 0.01`, `max_target_len = 256`, and deterministic `seed = 42`. Decoding used beam search
 (`num_beams = 4`, `no_repeat_ngram_size = 3`). Note that the three fine-tuned checkpoints were trained in
 Phases 2–3 prior to our Phase 4 comma-clause Stage A boundary refinements (`without / with no / negative
 for` splits and `"differential diagnosis"` uncertainty tagging), and all four frozen prediction files were
 subsequently audited uniformly using the repaired Stage A + Stage C verifier—providing an instructive
 empirical test of prompt sensitivity to imperfect extractor tags.


### 6.4 Perturbation Stress-Test and Hybrid Document OCR Benchmark

To validate Stage C independently of OpenI seq2seq error distributions, `scripts/phase4_verifier_stress_test.py`
 constructed a balanced **250-case perturbation benchmark** derived from the 50 audited reference
 summaries (50 cases across each of five conditions): unperturbed `faithful` source–target translations
 (expected unsafe = False) versus four synthetic clinical error injections (expected unsafe = True):
 `polarity_flip` (negating or flipping negative/positive wording), `certainty_escalation` (replacing hedged
 cues with definitive assertion verbs), `omission` (dropping an informative clinical sentence), and
 `unsupported_hallucination` (injecting fabricated pneumonia or pneumothorax claims). Stage C was benchmarked
 head-to-head against surface similarity heuristic cutoffs `S_surf < 0.60` and `S_surf < 0.25`.
 Separately, `HybridDocumentPipeline` was benchmarked across **8 real and synthetic clinical documents**
 (`results/ocr/ocr_benchmark_results.json`) spanning the authentic scanned PDF
 `CT-Sinus-Without-Contrast.pdf`, native digital PDFs, clean and multi-page
 scans, mixed digital+scanned hybrid PDFs, upscaled low-resolution JPEGs (`750x375`), skewed noisy
 PNGs (`-3.18`° tilt), and blank unreadable PDFs testing `HTTP 409` blocking.


## 7. Experimental Results and Comparative Analysis


### 7.1 Stage B Fine-Tuning Convergence Analysis

As reported in Table 5, all three FP32 fine-tuning runs on the GTX 1650 completed smoothly across 628 steps
 with zero `NaN` gradient anomalies. Validation cross-entropy loss decreased monotonically across all four
 epochs for every configuration, confirming optimization stability. Conditioning on structured claims
 consistently reduced validation loss relative to unconditioned fine-tuning: `proposed_claim_guided_flan_t5`
 attained the lowest Epoch 4 validation loss of **0.0551** (versus **0.0560** for `ablation_findings_only`
 and **0.0621** for `baseline_ft`), while longer prompt encoding increased training runtime proportionally
 from 672.69 s to 959.65 s (+42.7%).

**Table 5: Stage B Full FP32 Fine-Tuning Convergence Across Four Epochs on GTX 1650 (76,961,152 Params, 628 Steps, Seed 42).**

| Experimental Arm | Prompt Max Tokens (Train / Test) | Runtime (s) | Final Train Loss | Epoch 1 Val Loss | Epoch 2 Val Loss | Epoch 3 Val Loss | Epoch 4 Val Loss |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| baseline_ft_flan_t5 | 422 / 392 | 672.69 | 1.5825 | 0.2186 | 0.1031 | 0.0683 | 0.0621 |
| ablation_findings_only_flan_t5 | 521 / 533 | 764.57 | 1.5232 | 0.2029 | 0.0927 | 0.0617 | 0.0560 |
| proposed_claim_guided_flan_t5 | 710 / 644 | 959.65 | 1.5334 | 0.2086 | 0.0927 | 0.0614 | 0.0551 |


### 7.2 Held-Out Test Split Fluency, Readability, and Pipeline Latency

Table 6 summarizes surface overlap, semantic similarity, Flesch Reading Ease, average sentence length
 (ASL), and end-to-end execution latency across the 313 held-out test reports. Zero-shot `flan-t5-small`
 performed poorly, copying or truncating clinical fragments that degraded readability (`FRE = 2.19`,
 a `-21.92` drop from the source average of `24.12`) and yielded low ROUGE-L (`0.2199`). By contrast,
 supervised fine-tuning transformed clipped telegraphic inputs (`ASL = 6.85` words) into coherent
 multi-clause patient explanations (`ASL = 10.59–10.65` words), lifting FRE by **+42.66 to +43.22 points**
 (output `66.78–67.34`) and achieving high semantic alignment (`BERTScore F1 = 0.9788–0.9807`). Among
 all variants, `proposed_claim_guided_flan_t5` achieved the highest lexical and semantic scores on the
 held-out split (`ROUGE-1 = 0.9075`, `ROUGE-2 = 0.8562`, `ROUGE-L = 0.8989`, `BERTScore F1 = 0.9807`),
 while total end-to-end latency (Stage B generation plus Stage C verification on CUDA) averaged roughly
 **1.05–1.07 seconds per report**—well within interactive portal responsiveness.

**Table 6: Held-Out Test Split (n = 313, 1,504 Claims) Text Overlap, Semantic Similarity, Readability, and Pipeline Latency.**

| Model Configuration | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 | FRE Output (Gain) | ASL Output (Src 6.85) | Gen Latency (Mean / Med) | Stage C Lat. | Total Pipeline |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| zero_shot_flan_t5 | 0.2240 | 0.1577 | 0.2199 | 0.8670 | 2.19 (-21.92) | 5.70 words | 409.1 / 374.5 ms | 141.5 ms | 550.6 ms |
| baseline_ft_flan_t5 | 0.9045 | 0.8455 | 0.8934 | 0.9788 | 67.34 (+43.22) | 10.65 words | 905.8 / 867.6 ms | 163.5 ms | 1,069.3 ms |
| ablation_findings_only_flan_t5 | 0.9070 | 0.8523 | 0.8969 | 0.9799 | 66.78 (+42.66) | 10.65 words | 990.7 / 949.6 ms | 75.2 ms | 1,065.9 ms |
| proposed_claim_guided_flan_t5 | 0.9075 | 0.8562 | 0.8989 | 0.9807 | 66.83 (+42.71) | 10.59 words | 987.0 / 939.5 ms | 66.1 ms | 1,053.1 ms |


### 7.3 Held-Out Test Split Clinical Preservation and Stage C Human-Review Triage

Table 7 and Figures 3 and 4 uncover the most clinically consequential finding of this study. Measured against
 zero-shot inference—which omitted 31.65% (`476 / 1,504`) of source claims, suffered a 28.39% contradiction
 rate (`427` claims), and triggered Stage C human review on **87.86%** (`275 / 313`) of test reports—all
 three fine-tuned arms nearly eliminated outright omissions (`0.13%–0.20%`, only 2–3 missing claims across
 1,504 total claims) and pushed claim coverage to **99.80%–99.87%**.

However, comparing fine-tuned architectures reveals a decisive divergence between lexical optimization
 and clinical attribute fidelity. Although `proposed_claim_guided_flan_t5` obtained the best
 `radgraph_schema_f1_vs_source` (`0.5629`), highest polarity preservation (`0.9214`), and lowest
 contradiction rate (`0.0785`, 118 claims vs. 121 for baseline), it **underperformed `baseline_ft_flan_t5`
 on strict preserved rate (`0.8152` vs. `0.8338`) and suffered a marked 9.10-percentage-point drop in
 matched uncertainty preservation (`0.6545` vs. `0.7455`, and `0.6429` vs. `0.7321` across all uncertain
 claims)**, alongside slightly higher certainty-shift (`0.0160` vs. `0.0073`) and unsupported rates
 (`0.0200` vs. `0.0163`). Critically, across all fine-tuned variants on the 77M-parameter backbone,
 between **46.65% (`baseline_ft`) and 50.48% (`claim_guided`) of held-out reports still exhibited hard
 clinical discrepancies (29.39%–35.14%) or inconclusive entailment (14.38%–17.25%)** flagged by Stage C.



**Table 7: Held-Out Test Split (n = 313, 1,504 Source Claims) Clinical Fidelity, Stage C Error Rates, and Human-Review Triage.**

| Configuration | RG-F1 (Src / Ref) | Claim Cov. | Strict Pres. | Pol. Pres. | Unc. (M / All) | Omission (n) | Contradict. (n) | Cert. Shift (n) | Unsup. (n) | Hard Err. / Flagged / Clean |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| zero_shot | 0.4139 / 0.2258 | 0.6835 | 0.3178 | 0.5846 | 0.5224 / 0.3125 | 0.3165 (476) | 0.2839 (427) | 0.0066 (10) | 0.0000 (0) | 78.27% / 87.86% / 12.14% |
| baseline_ft | 0.5618 / 0.8759 | 0.9987 | 0.8338 | 0.9194 | 0.7455 / 0.7321 | 0.0013 (2) | 0.0805 (121) | 0.0073 (11) | 0.0163 (22) | 29.39% / 46.65% / 53.35% |
| ablation_fo | 0.5506 / 0.8641 | 0.9980 | 0.8185 | 0.9174 | 0.7273 / 0.7143 | 0.0020 (3) | 0.0824 (124) | 0.0133 (20) | 0.0092 (12) | 33.87% / 48.24% / 51.76% |
| claim_guided | 0.5629 / 0.8759 | 0.9987 | 0.8152 | 0.9214 | 0.6545 / 0.6429 | 0.0013 (2) | 0.0785 (118) | 0.0160 (24) | 0.0200 (26) | 35.14% / 50.48% / 49.52% |

![Figure 3](../results/phase4/figures/model_comparison_clinical.png)
*Figure 3: Held-out test split clinical preservation comparison.*

![Figure 4](../results/phase4/figures/reliability_error_rates.png)
*Figure 4: Stage C clinical error rates across held-out test reports.*


### 7.4 Researcher-Audited Evaluation Subset (n = 50) Performance

Evaluation against independently authored human reference summaries (`researcher_audited_50`, 256 source
 claims across five clinical strata) removes any shared phrasing advantage from weak supervision. As shown
 in Table 8 and Figure 5, absolute ROUGE scores naturally drop from `~0.90` to `0.4569–0.4582` ROUGE-L
 because human rewrites use varied everyday syntax, while `BERTScore F1` remains strong at
 `0.9090–0.9101` and FRE rises from `19.32` to `65.04–65.91` (`+45.72` to `+46.59` gain). Crucially,
 the safety ranking persists: `baseline_ft_flan_t5` preserves matched uncertainty markedly better than
 claim-guided fine-tuning (`0.7586` vs. `0.5862`, a 17.24-point gap) and keeps flagged reports lower
 (`60.0%` vs. `66.0%`), whereas `ablation_findings_only` achieves the lowest total flag rate (`58.0%`,
 `0` unsupported claims) while tying on claim coverage (`0.9961`). Across all fine-tuned variants, only
 34% to 42% of complex stratified reports pass completely cleanly (`needs_human_review = False`), underscoring
 how severely stratified cases (`uncertain_hedged`, `devices_chronic_degenerative`) strain small generators.

**Table 8: Researcher-Audited Evaluation Subset (researcher_audited_50, n = 50, 256 Source Claims) Full Performance Breakdown.**

| Configuration | R-1 / R-2 / R-L | BERTScore | RG-F1 (Src / Ref) | Claim Cov. / Strict | Pol. / Unc.(M/All) | FRE Out (Gain; ASL) | Omission / Contrad. | Cert. / Unsup. | Flagged / Clean |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| zero_shot | 0.1508 / 0.0388 / 0.1214 | 0.8526 | 0.4002 / 0.1645 | 0.6914 / 0.3008 | 0.6045 / 0.6471/0.3667 | -2.27 (-21.59; 5.82) | 0.3086 (79) / 0.2734 (70) | 0.0195 (5) / 0.0000 (0) | 90.0% / 10.0% |
| baseline_ft | 0.6000 / 0.2939 / 0.4582 | 0.9101 | 0.5115 / 0.6316 | 0.9961 / 0.7539 | 0.8941 / 0.7586/0.7333 | 65.91 (+46.59; 10.97) | 0.0039 (1) / 0.1055 (27) | 0.0195 (5) / 0.0086 (2) | 60.0% / 40.0% |
| ablation_fo | 0.5978 / 0.2893 / 0.4569 | 0.9092 | 0.4939 / 0.5943 | 0.9961 / 0.7539 | 0.8863 / 0.7241/0.7000 | 65.06 (+45.74; 11.18) | 0.0039 (1) / 0.1133 (29) | 0.0273 (7) / 0.0000 (0) | 58.0% / 42.0% |
| claim_guided | 0.5967 / 0.2886 / 0.4575 | 0.9090 | 0.5198 / 0.6189 | 0.9961 / 0.7305 | 0.8941 / 0.5862/0.5667 | 65.04 (+45.72; 11.19) | 0.0039 (1) / 0.1055 (27) | 0.0273 (7) / 0.0092 (2) | 66.0% / 34.0% |

![Figure 5](../results/phase4/figures/model_comparison_text_and_readability.png)
*Figure 5: Audited subset text overlap and normalized FRE comparison.*




### 7.5 Stage C Perturbation Stress Test vs. Surface Similarity Cutoffs

Tables 9 and 10 alongside Figure 6 validate Research Hypothesis `H4` across 250 adversarial paired cases.
 Because accurate plain-English summaries intentionally replace technical words (exhibiting a mean surface
 similarity of just **0.1666** on `faithful` translations), lexical similarity gates completely break
 down: requiring `S_surf >= 0.60` triggers a **100% false-positive rate (0.00% specificity)** on
 faithful paraphrases, and lowering the bar to `S_surf >= 0.25` still falsely blocks **90% of faithful
 outputs (10.00% specificity)** while missing 30% of true sentence omissions.

In stark contrast, Stage C combining ontology alignment with dual-hypothesis `DeBERTa-v3` NLI achieves
 **F1 = 0.8923**, **Precision = 0.9158**, **Recall = 0.8700**, **Accuracy = 0.8320**, and
 **68.00% faithful specificity (`34/50` true negatives)**—a 58- to 68-percentage-point reduction in
 unnecessary clinician escalations relative to similarity heuristics. Across injected error categories, Stage C
 catches **88.0% of polarity flips** (`84.0%` labeled strictly `polarity_changed`), **88.0% of certainty
 escalations**, **84.0% of omissions**, and **88.0% of unsupported hallucinations** (`78.0%` labeled
 strictly `unsupported`). Notably, while overall detection on certainty escalation reaches `88.0%`, exact
 `certainty_changed` tagging accounts for `24.0%` with the remainder flagged conservatively via
 `inconclusive_human_review` when hedged nuances escape lexical regex patterns—confirming safe conservative
 abstention. The remaining `12%–16%` false-negative rate occurs mainly when synthetic omissions delete an
 out-of-ontology finding (such as `coronary artery stents` in Report 340).

**Table 9: Overall Confusion Matrix and Classification Performance on the 250-Case Perturbation Stress Test.**

| Verification Method | TP | FP | TN | FN | Precision | Recall | F1 Score | Accuracy | Specificity on Faithful (↑) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Stage C Verifier (Claim + DeBERTa-v3 NLI) | 174 | 16 | 34 | 26 | 0.9158 | 0.8700 | 0.8923 | 0.8320 | 0.6800 |
| Surface Similarity Cutoff (sim < 0.60) | 200 | 50 | 0 | 0 | 0.8000 | 1.0000 | 0.8889 | 0.8000 | 0.0000 |
| Surface Similarity Cutoff (sim < 0.25) | 179 | 45 | 5 | 21 | 0.7991 | 0.8950 | 0.8443 | 0.7360 | 0.1000 |

**Table 10: Per-Condition Perturbation Detection Rates Across 50 Paired Reports per Condition.**

| Stress Condition (n = 50 each) | Expected Unsafe | Mean Surface Sim. | Stage C Flag Rate | Exact Primary Status Rate | Sim < 0.60 Flag Rate | Sim < 0.25 Flag Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| faithful (False Positive Rate ↓) | False | 0.1666 | 0.3200 | — (68.0% TN) | 1.0000 (100% FP) | 0.9000 (90% FP) |
| polarity_flip (Catch ↑) | True | 0.1564 | 0.8800 | 0.8400 (polarity_changed) | 1.0000 | 0.9200 |
| certainty_escalation (Catch ↑) | True | 0.1621 | 0.8800 | 0.2400 (certainty_changed) | 1.0000 | 0.9600 |
| omission (Catch ↑) | True | 0.2108 | 0.8400 | 0.5800 (missing / inconclusive) | 1.0000 | 0.7000 |
| unsupported_hallucination (Catch ↑) | True | 0.1506 | 0.8800 | 0.7800 (unsupported) | 1.0000 | 1.0000 |

![Figure 6](../results/phase4/figures/stage_c_stress_test_comparison.png)
*Figure 6: Stage C vs. surface similarity cutoffs on 250 stress cases.*


### 7.6 Hybrid Document OCR Benchmark and Live Out-of-Domain Sinus CT Verification

Table 11 presents extraction accuracy and quality-gating behavior across all eight real and synthetic
 document test cases. On native digital PDFs (Case 2), selective routing bypasses OCR entirely in **7.2 ms**
 with zero errors (`CER = 0.0000`, `4/4` recall). On mixed digital-and-scanned PDFs (Case 5), page-level
 routing extracts page 1 digitally while applying 300 DPI adaptive `RapidOCR` strictly to page 2 (`CER = 0.0000`,
 `3/3` recall). Under severe physical degradations—upscaled low-resolution `750x375` JPEGs (Case 6) and
 tilted noisy PNGs deskewed automatically by `-3.18`° (Case 7)—preprocessing recovers clean prose with
 `CER = 0.0000` and `100%` clinical phrase recall, conservatively downgrading overall quality to `MEDIUM`
 to prompt user inspection. On blank unreadable uploads (Case 8), variance gating flags `quality = low`
 and enforces `blocks_auto_summarization = True` (`HTTP 409`).

Most importantly, on the authentic multi-section clinical scan
 `CT-Sinus-Without-Contrast.pdf` (Case 1), 300 DPI `RapidOCR` with word-gap line
 chunking achieves **CER = 0.0023** (99.77% character fidelity), **WER = 0.0169**, and **9/9 (100%)
 clinical phrase recall** across all six detected report sections. Executing the live uploaded document
 through `/api/documents/upload -> /extract -> /api/reports/simplify` triggers
 `detect_clinical_domain = "sinus_ent"`, removes non-diagnostic scanner acquisition boilerplate, elevates
 FRE from `19.04` to `31.29` (`+12.25`), avoids every thoracic hallucination observed previously when chest
 weights processed sinus terminology, and attains **13/13 (100%) Stage C claim preservation**
 (`entailment = 0.97–1.00`, `0` contradictions, `0` unsupported claims, `needs_human_review = False`).



**Table 11: Eight-Condition Hybrid Document OCR and Quality-Gate Benchmark (ocr_benchmark_results.json).**

| Benchmark Case | Fmt | Method & Engine | Quality | Mean Conf. | CER (↓) | WER (↓) | Clinical Recall | Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1. Real CT Sinus (CT-Sinus-Without-Contrast.pdf) | PDF | ocr (rapidocr_ppocr) | medium | 0.8674 | 0.0023 | 0.0169 | 9 / 9 (100%) | 10,811.7 ms |
| 2. Digital Native PDF | PDF | native (native_pymupdf) | high | — | 0.0000 | 0.0000 | 4 / 4 (100%) | 7.2 ms |
| 3. Clean Scanned Image PDF | PDF | ocr (rapidocr_ppocr) | high | 0.8700 | 0.0043 | 0.0571 | 3 / 4 (75%) | 5,312.8 ms |
| 4. Multi-Page Scanned PDF (2 Pages) | PDF | ocr (rapidocr_ppocr) | high | 0.8708 | 0.0000 | 0.0000 | 3 / 3 (100%) | 10,902.5 ms |
| 5. Mixed Digital + Scanned Hybrid PDF (2p) | PDF | hybrid (pymupdf + rapidocr_adaptive) | high | 0.8859 | 0.0000 | 0.0000 | 3 / 3 (100%) | 6,182.8 ms |
| 6. Low-Resolution JPEG (750x375 upscaled) | JPG | ocr (rapidocr_ppocr) | medium | 0.8905 | 0.0000 | 0.0000 | 2 / 2 (100%) | 1,432.4 ms |
| 7. Degraded Skewed (-3.18 deg) Noisy PNG | PNG | ocr (rapidocr_ppocr) | medium | 0.8818 | 0.0000 | 0.0000 | 2 / 2 (100%) | 1,672.9 ms |
| 8. Blank Unreadable PDF Quality Gate | PDF | ocr (none) | low | 0.0000 | — | — | blocks_auto = true | 225.1 ms |


## 8. Qualitative Error Analysis and Discussion


### 8.1 In-Depth Case Studies of Real Clinical Failure Modes and Safe Abstention

Auditing individual test outputs in `results/phase4/phase4_error_analysis_examples.json`
 illuminates precisely how compact seq2seq generators fail—and how Stage C prevents unsafe auto-certification:

**Case Study 1 — Catastrophic Three-Way Polarity Inversion (Report 1702, `baseline_ft`):**
 The authentic OpenI source states cleanly: *"No focal area of consolidation, pleural effusion, or
 pneumothorax."* Unconditioned fine-tuned `FLAN-T5` dropped the opening negative determiner and generated:
 *"There is minimal area of fluid or infection filling part of the lung, extra fluid around the lungs, or
 air trapped outside the lung causing lung collapse."* Rather than treating high word fluency as safe,
 Stage C decomposed all three findings and flagged **3/3 as `polarity_changed`** (assigning explicit NLI
 contradiction probability `0.9987` on pleural effusion and `1.00` on pneumothorax), immediately triggering
 mandatory clinician review while marking *"sudden bone injury"* cautiously as
 `inconclusive_human_review` (`entailment = 0.0005`, `surface_similarity = 0.3667`).

**Case Study 2 — Anatomic Site Distortion Despite High Lexical Overlap (Report 2430, `baseline_ft`):**
 Given *"Osteopenia and deformities, degenerative changes and scoliosis are present in the thoracic spine.
 Calcified granuloma is present in the left upper lobe... The other nodules seen on the chest CT scan are
 not identified,"* the generator warped skeletal anatomy into parenchymal lung disease (*"present in
 the upper part of the upper lung"*) and altered unilateral laterality into bilateral lesions (*"present
 in both sides upper lobe"*). Crucially, surface similarity remained relatively high (`0.6045–0.6280`),
 meaning lexical heuristics would have passed these distortions cleanly; Stage C recorded low NLI
 entailment (`0.0036–0.1760`), caught a `polarity_changed` mismatch on pulmonary nodules (`contradiction = 0.9988`),
 and refused certification.

**Case Study 3 — Compound Uncertainty Distortion, Omission, and Hallucination (Report 867,
 `proposed_claim_guided`):** On a complex hedged chest study citing
 *"irregular interstitial markings,"* *"differential diagnosis reactive lymphadenopathy,"* and
 *"asymmetric pulmonary edema, inflammation, atypical infection, infiltrative process,"* the claim-guided
 checkpoint distorted probabilistic phrasing (e.g., conflating hilar fullness with *"over-expanded lungs"*).
 Stage C simultaneously surfaced three distinct failure classes: `certainty_changed` (`interstitial prominence`),
 `missing` (`lymphadenopathy`, `entailment = 0.2779`), and `unsupported` (`pneumonia / infiltrate`,
 `entailment = 0.2104`).

**Case Study 4 — Surgical Single-Clause Abstention vs. Clean Approval (Reports 340 and 3990):** On Report
 340, `claim_guided` produced the ungrammatical clause *"The breathing muscle buildup in the diaphragm
 eventration"* while preserving four cardiopulmonary claims (`entailment = 0.9877–0.9970`). Stage C
 verified those four cleanly and isolated only the corrupted diaphragm clause (`entailment = 0.3829`) for
 human review. Conversely, on Report 3990 (*"Possible tuberculosis. Right upper lobe fibronodular infiltrate..."*),
 every hedged finding aligned (`entailment = 0.9785–0.9946`) and Stage C passed `needs_human_review = False`.


### 8.2 Empirical Synthesis of Hypotheses H1–H4

Table 12 integrates all quantitative and qualitative findings against the pre-registered hypotheses from
 Section 1.4. Hypotheses `H1` through `H3` yield nuanced mixed or partially refuted conclusions demonstrating
 the boundary of compact input-conditioned generation, whereas Hypothesis `H4` receives unambiguous empirical
 support.

**Table 12: Empirical Synthesis of Falsifiable Hypotheses H1–H4 Against Phase 4 Experimental Outcomes.**

| Hypothesis | Empirical Verdict | Quantitative Evidence and Root-Cause Determination |
| :--- | :--- | :--- |
| H1 (Claim Coverage & Structural Fidelity) | Mixed / Refuted on Strict Preservation | Claim-guided matches Baseline FT on coverage (0.9987 test; 0.9961 audited) and omission (0.0013 / 0.0039), marginally leads on ROUGE-L (0.8989), BERTScore (0.9807), and Source RG-F1 (0.5629), but trails on Strict Preservation (0.8152 vs. 0.8338). |
| H2 (Polarity & Uncertainty Preservation) | Supported on Polarity, Refuted on Uncertainty | Claim-guided leads marginally on Polarity Preservation (0.9214 vs. 0.9194 Baseline FT) and Contradiction Rate (0.0785), yet falls markedly below Baseline FT on Matched Uncertainty (0.6545 vs. 0.7455 test; 0.5862 vs. 0.7586 audited). |
| H3 (Contradiction & Unsupported Reduction) | Partially Supported / Mixed Trade-Off | Fluency (ROUGE-L 0.8989) and readability (FRE 66.83) remain strong and Contradiction Rate edges down (0.0785 vs. 0.0805), yet Unsupported Rate (0.0200 vs. 0.0163) and Certainty Shift Rate (0.0160 vs. 0.0073) increase slightly. |
| H4 (Independent Stage C Verification) | Strongly Supported | Achieves F1 = 0.8923, Precision = 0.9158, Recall = 0.8700, and 68.00% Faithful Specificity (vs. 0.00%–10.00% for lexical cutoffs), intercepting hard or inconclusive clinical risks in 46.65%–50.48% of held-out test reports. |


### 8.3 Mechanistic Explanation of Small-Model Uncertainty Degradation Under Claim Conditioning

Why did explicitly providing structured polarity and certainty tags lower uncertainty preservation from
 `0.7455` (`baseline_ft`) to `0.6545` (`claim_guided`) on the held-out test set—and even more sharply from
 `0.7586` to `0.5862` on `researcher_audited_50`? Inspecting Phase 3 training logs and `prompt_token_length_stats.json`
 identifies two interacting mechanisms. First, **temporal conditioning noise**: during Phase 3 fine-tuning,
 the `proposed_claim_guided` model received tags generated prior to our Phase 4 comma-clause and
 differential-diagnosis refinements (`Section 6.3`). On syntactically complex reports such as 340 and 867,
 comma bleed and missed differential-diagnosis hedging cues caused the conditioning checklist to supply
 `polarity: negative` or `certainty: definite` tags that contradicted nuances inside the accompanying raw
 report, training the 77M decoder to occasionally overrule subtle lexical hedges. Second, **encoder attention
 dilution at 77M scale**: appending serialized claim lists roughly doubled average source prompt lengths
 (`p95 = 206 -> 420` tokens in training; `220 -> 448` in testing). When both `baseline_ft` and `claim_guided`
 optimize against identical weak-supervision targets inside a capacity-constrained 6-layer encoder (`d_model = 512`),
 cross-attending across redundant prose plus structured tokens dilutes gradient allocation on rare hedged
 modifiers (representing ~13% of training reports) while slightly boosting global token overlap (`ROUGE-L`).


### 8.4 Architectural Implications: Why Verification and Domain Guarding Are Non-Negotiable

Rather than diminishing the project's scientific contribution, this negative finding constitutes ClaimPreserve's
 most important practical insight for clinical informatics: **soft prompt engineering inside compact local
 transformers cannot serve as a self-sufficient safety mechanism**. Even with 99.87% claim coverage and
 0.9807 BERTScore F1, nearly half (`46.65%–50.48%`) of simplified reports across all fine-tuned variants
 contain hard contradictions, certainty escalations, or unentailed phrasings detectable only by an independent
 Stage C semantic auditor. Pairing compact local generators with modality-aware domain routing (`Stage B Guard`)
 and explicit NLI abstention (`Stage C`) converts unsafe ~50%-reliable raw generation into an accountable
 triage workflow that passes verifiably safe summaries immediately while quarantining doubtful outputs for
 clinician inspection.


## 9. Practical Applications, Privacy Architecture, and Software Verification


### 9.1 Clinical Portal Explainability and Claim-Level Source Traceability

Beyond offline benchmarking, ClaimPreserve operates as a deployable reference web application tailored for
 patient-portal companion tooling and clinician-assisted communication workflows. Its four-route Next.js 15
 interface (`/` ingestion & progress polling, `/results` claim-by-claim interactive inspection, `/compare`
 4-arm model benchmarking viewer, and `/research` live corpus/stress-test dashboard) surfaces patient-readable
 explanations side-by-side with exact source sentences and document page badges (`Page N`). Clicking any
 verified or flagged claim highlights the originating source span (`char_start, char_end`) and displays raw
 Stage C entailment, neutral, and contradiction probabilities alongside the specific triage reason (`omitted`,
 `polarity_changed`, `certainty_changed`, `unsupported`, or `inconclusive_human_review`), empowering clinicians
 to sign off or edit only flagged clauses rather than rewriting entire reports manually. When `LOW`-quality
 OCR uploads trigger `HTTP 409`, an intermediate Extracted Text Review screen requires explicit human text
 correction before simplification proceeds.


### 9.2 Ephemeral Zero-Database Privacy Architecture and Containerized Stack

Hospital adoption of external LLM wrappers is routinely blocked by HIPAA and institutional PHI data-egress
 policies [10], [13]. ClaimPreserve enforces strict architectural privacy by design: (1) **zero third-party
 network inference**—all `RapidOCR`, `FLAN-T5`, and `DeBERTa-v3` artifacts run locally inside the Python
 process; (2) **zero persistent SQL/NoSQL database**—uploaded bytes and extracted texts reside solely inside
 a thread-safe bounded FIFO RAM `DocumentStore` (`max_items = 50`) purged on restart
 without writing report bodies to disk or application logs; and (3) decoupled browser `sessionStorage` state
 combined with `Dockerfile.backend` (bundling `tesseract-ocr` fallback alongside ONNX Runtime),
 `Dockerfile.frontend` (standalone Next.js), and CPU/GPU `docker-compose` profiles for single-command
 clinical sandbox deployment.


### 9.3 Automated Software Verification Matrix

Core modules, schema boundaries, OCR preprocessing, cross-organ domain guarding, and deployment
 configurations are available in the project repository
 ([https://github.com/Saranshsinha04/NLP-Project](https://github.com/Saranshsinha04/NLP-Project)) and verified by
 automated pytest suites summarized in Table 13. Fifty-one unit and
 pipeline invariant tests across Phases 1–4 and Phase 6 passed offline in 81.22 s, and six non-API
 hybrid OCR and Sinus-CT domain-guard tests passed in 62.58 s (57 tests passed cleanly under direct
 verification; FastAPI `TestClient` endpoint specs were collected separately in repository test suites).

**Table 13: Automated Software Verification, OCR Pipeline, and Deployment Artifact Matrix.**

| Verification Suite | Scope Verified | Execution Status | Notes |
| :--- | :--- | :--- | :--- |
| Phase 1–4 & 6 Unit Suites (pytest) | Hardware/config invariants, zero-leakage deduplication, AST isolation, Stage A claims, prompt parity, Stage C NLI logic, Docker configs | 51 passed in 81.22s | Verified offline under HF_HUB_OFFLINE=1 |
| Hybrid OCR & Domain Guard (pytest) | Magic-byte limits, CT Sinus 300 DPI OCR, native digital & mixed hybrid traceability, blank HTTP 409 gate, cross-organ guard | 6 passed in 62.58s | Non-API tests verified directly (4 API TestClient tests deselected) |
| Offline Benchmark & Stress Suites | 8-case OCR benchmark (ocr_benchmark_results.json) & 250-case Stage C stress test (stage_c_stress_test.json) | Artifacts verified on disk | Real CT Sinus CER = 0.0023, 9/9 recall; Stress F1 = 0.8923 |
| Service Architecture & Build Assets | FastAPI service (src/api/main.py), Next.js 15 frontend (frontend/), Dockerfile.{backend,frontend}, compose configs | Active daemons on ports 8000 / 3000 | Zero persistent DB; ephemeral FIFO DocumentStore (max_items=50) |


## 10. Limitations, Ethical Considerations, and Future Research Directions


### 10.1 Methodological and Dataset Limitations

Six concrete boundaries govern interpretation of these results:
 (1) **Weak-Supervision Bias:** Training targets in `train` and `val` rely on deterministic RadLex
 paraphrasing (`weak_supervision_v1`) rather than large-scale physician-written consumer explanations,
 capping neural prose variety at the training distribution;
 (2) **Non-Radiologist Reference Scale:** While `researcher_audited_50` breaks lexicon circularity cleanly,
 human references were authored by a domain researcher rather than a multi-reader panel of board-certified
 radiologists, and comprehensive clinician-likert validation remains unconducted;
 (3) **Closed 52-Concept Stage A Ontology:** Findings outside `FINDING_ONTOLOGY` (such as specialized
 cardiac devices like `coronary artery stents`) are not extracted symbolically, explaining the 12%–16%
 false-negative miss rate on out-of-ontology synthetic omissions;
 (4) **Modality Scope of Neural Checkpoints:** Neural `FLAN-T5` weights are fine-tuned solely on OpenI
 chest X-rays, requiring the deterministic cross-organ router (`plain_english.py`) to guard CT sinus,
 brain MRI, abdominal, and musculoskeletal reports rather than unified multi-modality neural weights;
 (5) **Residual 32% False-Positive Flagging on Faithful Rewrites:** Stage C conservatively flags nearly
 one-third of faithful idiomatic translations as `inconclusive_human_review` when DeBERTa-v3 prefers
 `neutral` over `entailment >= 0.55`; and
 (6) **Host OCR Fallbacks:** Native `tesseract.exe` is omitted on standard Windows hosts outside the
 Docker backend image, and upstream `radgraph==0.1.18` awaits AllenNLP compatibility patching for
 `transformers 5.x`.


### 10.2 Ethical Considerations, Regulatory Scope, and Clinical Safety Governance

Medical text simplification sits adjacent to clinical decision-making and must never substitute for
 physician–patient dialogue. Even a factually accurate plain-language summary can omit patient-specific
 clinical history essential for interpreting benign versus urgent findings. Accordingly, ClaimPreserve displays
 the immutable `DEFAULT_VERIFICATION_DISCLAIMER` across API payloads and UI views, explicitly blocks
 automated summarization on degraded `LOW`-quality uploads (`HTTP 409`), refuses silent pass-through whenever
 Stage C raises any discrepancy (`needs_human_review = True`), and classifies the system strictly as an
 experimental clinical informatics research platform rather than a cleared diagnostic medical device. From a
 fairness perspective, restricting training to OpenI (`n = 3,955` exams from one academic center) limits
 generalizability across institutional dictation dialects, pediatric imaging, and non-English patient
 populations.


### 10.3 Future Research Directions

Three concrete research avenues extend this architecture naturally:
 (1) **Multi-Institution Clinician-Audited Corpora:** Extending zero-leakage splits across credentialed
 MIMIC-CXR [11], multi-organ CT/MRI datasets with RadGraph-XL [5] supervision, and double-blind
 radiologist comprehension and safety trials evaluating GREEN error reductions [15];
 (2) **Verifier-Guided Closed-Loop Repair & Larger LoRA Models:** Training parameter-efficient LoRA
 adapters [27] on larger 1B–3B open-weight clinical backbones using the **fixed** Phase 4 Stage A extractor,
 and pairing Stage C directly in a generate-verify-repair loop that selectively regenerates only flagged
 contradicted or omitted claims; and
 (3) **Expanded Biomedical Ontology & FHIR Integration:** Enlarging Stage A coverage via unified
 UMLS concept normalization and building HL7 FHIR / SMART-on-FHIR clinician sign-off queues with encrypted
 audit trails, role-based access control (RBAC), and multilingual lay translation.


## 11. Conclusion

ClaimPreserve demonstrates a principled, 100% locally executable methodology for explainable radiology
 report simplification unifying hybrid document ingestion and ONNX OCR (`Stage 0`), deterministic atomic
 clinical claim decomposition (`Stage A`), domain-guarded sequence-to-sequence simplification (`Stage B`),
 and independent dual-hypothesis NLI verification with abstention (`Stage C`). Across 3,128 deduplicated,
 zero-leakage OpenI chest X-ray reports, fine-tuning compact 77M `FLAN-T5-Small` models elevates patient
 readability by more than 42 FRE points (`24.12 -> 66.78–67.34`) and boosts claim coverage to `99.87%`.
 Simultaneously, controlled ablation proves that input-side claim conditioning yields small fluency gains
 (`ROUGE-L = 0.8989`, `BERTScore = 0.9807`, `val loss = 0.0551`) at the cost of reduced uncertainty
 preservation (`0.6545` vs. `0.7455`), while nearly half of held-out reports (`46.65%–50.48%`) across all
 compact fine-tuned models still harbor factual discrepancies or low-entailment risks. On a 250-case
 perturbation stress test, Stage C resolves the lexical similarity verification fallacy cleanly—achieving
 `F1 = 0.8923`, `Precision = 0.9158`, and `68.00%` faithful specificity versus `0.00%–10.00%` for surface
 cutoffs—while real-world integration on a scanned sinus CT PDF recovers `CER = 0.0023` (`100%` recall) and
 `13/13` verified plain-English claims without cross-organ hallucination. Together, these findings establish
 that safe clinical report simplification depends on integrating modality-guarded generation with independent
 post-hoc NLI verification and fail-closed human review.


## References

- **[1]** K. Attal, B. Ondov, and D. Demner-Fushman, "A dataset for plain language adaptation of biomedical abstracts," *Scientific Data*, vol. 10, no. 1, p. 497, 2023.
- **[2]** C. Basu, R. Vasu, M. Yasunaga, and Q. Yang, "Med-EASi: Finely annotated dataset and models for controllable simplification of medical texts," in *Proc. AAAI Conf. Artif. Intell.*, vol. 37, no. 11, pp. 12548–12556, 2023.
- **[3]** H. W. Chung, L. Hou, S. Longpre, B. Zoph, Y. Tay, W. Fedus, et al., "Scaling instruction-finetuned language models," *J. Mach. Learn. Res.*, vol. 25, no. 70, pp. 1–53, 2024.
- **[4]** J.-B. Delbrouck, P. Chambon, C. Bluethgen, E. Tsai, O. Almusa, and C. Langlotz, "Improving the factual correctness of radiology report generation with semantic rewards," in *Findings Assoc. Comput. Linguistics: EMNLP 2022*, pp. 4348–4360, 2022.
- **[5]** J.-B. Delbrouck, P. Chambon, Z. Chen, M. Varma, A. Johnston, L. Blankemeier, et al., "RadGraph-XL: A large-scale expert-annotated dataset for entity and relation extraction from radiology reports," in *Findings Assoc. Comput. Linguistics: ACL 2024*, pp. 12902–12915, 2024.
- **[6]** D. Demner-Fushman, M. D. Kohli, M. B. Rosenman, S. E. Shooshan, L. Rodriguez, S. Antani, G. R. Thoma, and C. J. McDonald, "Preparing a collection of radiology examinations for distribution and retrieval," *J. Am. Med. Inform. Assoc.*, vol. 23, no. 2, pp. 304–310, 2016.
- **[7]** A. Devaraj, I. Marshall, B. Wallace, and J. J. Li, "Paragraph-level simplification of medical texts," in *Proc. Conf. North Am. Chapter Assoc. Comput. Linguistics (NAACL-HLT)*, pp. 4972–4984, 2021.
- **[8]** Y. Guo, W. Qiu, G. Leroy, S. Wang, and T. Cohen, "Retrieval augmentation of large language models for lay language generation," *J. Biomed. Inform.*, vol. 149, p. 104580, 2024.
- **[9]** S. Jain, A. Agrawal, A. Saporta, S. Q. H. Truong, D. N. Duong, T. Bui, et al., "RadGraph: Extracting clinical entities and relations from radiology reports," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS Datasets and Benchmarks)*, 2021.
- **[10]** K. Jeblick, B. Schachtner, J. Dexl, A. Mittermeier, A. T. Stuber, J. Topalis, et al., "ChatGPT makes medicine easy to swallow: An exploratory case study on simplified radiology reports," *Eur. Radiol.*, vol. 34, pp. 2817–2825, 2024 (online 2023).
- **[11]** A. E. W. Johnson, T. J. Pollard, S. J. Berkowitz, N. R. Greenbaum, M. P. Lungren, C.-Y. Deng, R. G. Mark, and S. Horng, "MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports," *Scientific Data*, vol. 6, p. 317, 2019.
- **[12]** P. Laban, T. Schnabel, P. N. Bennett, and M. A. Hearst, "SummaC: Re-visiting NLI-based models for inconsistency detection in summarization," *Trans. Assoc. Comput. Linguistics*, vol. 10, pp. 163–177, 2022.
- **[13]** Q. Lyu, J. Tan, M. E. Zapadka, J. Ponnatapura, C. Niu, K. J. Myers, C. T. Whitlow, and G. Wang, "Translating radiology reports into plain language using ChatGPT and GPT-4 with prompt learning: results, limitations, and potential," *Vis. Comput. Ind. Biomed. Art*, vol. 6, no. 1, p. 9, 2023.
- **[14]** S. Min, K. Krishna, X. Lyu, M. Lewis, W.-t. Yih, P. W. Koh, M. Iyyer, L. Zettlemoyer, and H. Hajishirzi, "FActScore: Fine-grained atomic evaluation of factual precision in long form text generation," in *Proc. Conf. Empirical Methods Nat. Lang. Process. (EMNLP)*, pp. 12076–12100, 2023.
- **[15]** S. Ostmeier, J. Xu, Z. Chen, M. Varma, L. Blankemeier, C. Bluethgen, et al., "GREEN: Generative radiology report evaluation and error notation," in *Findings Assoc. Comput. Linguistics: EMNLP 2024*, pp. 374–390, 2024.
- **[16]** A. Smit, S. Jain, P. Rajpurkar, A. Pareek, A. Y. Ng, and M. P. Lungren, "Combining automatic labelers and expert annotations for accurate radiology report labeling using BERT," in *Proc. Conf. Empirical Methods Nat. Lang. Process. (EMNLP)*, pp. 1500–1519, 2020.
- **[17]** Z. You and Y. Guo, "PlainQAFact: Retrieval-augmented factual consistency evaluation metric for biomedical plain language summarization," in *Proc. ACL BioNLP Workshop*, 2025.
- **[18]** Y. Zha, Y. Yang, R. Li, and Z. Hu, "AlignScore: Evaluating factual consistency with a unified alignment function," in *Proc. Annu. Meet. Assoc. Comput. Linguistics (ACL)*, pp. 11328–11348, 2023.
- **[19]** W. W. Chapman, W. Bridewell, P. Hanbury, G. F. Cooper, and B. G. Buchanan, "A simple algorithm for identifying negated findings and diseases in discharge summaries," *J. Biomed. Inform.*, vol. 34, no. 5, pp. 301–310, 2001.
- **[20]** J. Irvin, P. Rajpurkar, M. Ko, Y. Yu, S. Ciurea-Ilcus, C. Chute, et al., "CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison," in *Proc. AAAI Conf. Artif. Intell.*, vol. 33, pp. 590–597, 2019.
- **[21]** C.-Y. Lin, "ROUGE: A package for automatic evaluation of summaries," in *Proc. ACL Workshop Text Summarization Branches Out*, pp. 74–81, 2004.
- **[22]** T. Zhang, V. Kishore, F. Wu, K. Q. Weinberger, and Y. Artzi, "BERTScore: Evaluating text generation with BERT," in *Proc. Int. Conf. Learn. Representations (ICLR)*, 2020.
- **[23]** P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing," in *Proc. Int. Conf. Learn. Representations (ICLR)*, 2023.
- **[24]** C. Li, W. Liu, R. Guo, X. Yin, K. Jiang, Y. Du, et al., "PP-OCRv3: More attempts for the improvement of ultra lightweight OCR system," *arXiv preprint arXiv:2206.03001*, 2022.
- **[25]** R. Flesch, "A new readability yardstick," *J. Appl. Psychol.*, vol. 32, no. 3, pp. 221–233, 1948.
- **[26]** C. Raffel, N. Shazeer, A. Roberts, K. Lee, S. Narang, M. Matena, Y. Zhou, W. Li, and P. J. Liu, "Exploring the limits of transfer learning with a unified text-to-text transformer," *J. Mach. Learn. Res.*, vol. 21, no. 140, pp. 1–67, 2020.
- **[27]** E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen, "LoRA: Low-rank adaptation of large language models," in *Proc. Int. Conf. Learn. Representations (ICLR)*, 2022.
