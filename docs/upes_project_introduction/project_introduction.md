# PROJECT INTRODUCTION

**University:** University of Petroleum and Energy Studies (UPES), Dehradun  
**School:** School of Computer Science  
**Project Title:** Explainable Radiology Report Simplification Using Atomic Clinical Claim Extraction and Natural Language Inference Verification  
**Subtitle:** ClaimPreserve: A Local, Privacy-Preserving Clinical Natural Language Processing Pipeline  

**Submitted by:**
1. **Saransh Sinha** — University Registration No.: 500126090 | Batch 13
2. **Ashmit Dodwal** — University Registration No.: 500126262 | Batch 14
3. **Charanjeet Singh** — University Registration No.: 500125049 | Batch 14

**Submitted under the guidance of:** **Dr. Toseef Iqbal**  
**Semester:** Semester VII | **Academic Session:** 2025–2026  

---

## 1. Introduction

### 1.1 Background and Clinical Context

Diagnostic radiology reports constitute the principal written medical record through which imaging physicians communicate anatomical findings, impressions, and follow-up recommendations for examinations such as chest radiographs, computed tomography (CT) scans, and magnetic resonance imaging (MRI) studies. Historically, radiology prose has been composed for referring clinicians rather than patients, resulting in a highly compressed register characterized by specialized Latinate nomenclature, telegraphic clauses, dropped copular verbs, dense enumerations of pertinent negatives, and subtle epistemic hedging (Chapman et al., 2001; Demner-Fushman et al., 2016). Routine expressions such as *"no acute radiographic cardiopulmonary process"*, *"bibasilar subsegmental atelectasis"*, or *"focal opacity cannot exclude early infectious infiltrate"* transmit precise diagnostic nuance between physicians but are routinely difficult for patients without medical training to interpret accurately.

This comprehension gap has assumed immediate practical relevance as electronic health record transparency initiatives, notably the open-notes movement and patient-access provisions of the United States 21st Century Cures Act, accelerate the direct release of finalized diagnostic reports to patient portals often before ordering clinicians can review findings with the patient (Jeblick et al., 2024; Lyu et al., 2023). Concurrent advances in biomedical and clinical natural language processing (NLP) have established structured radiography benchmarks such as the Indiana University Chest X-Ray collection (OpenI) (Demner-Fushman et al., 2016) and MIMIC-CXR (Johnson et al., 2019), alongside medical text simplification corpora covering Cochrane systematic reviews (Devaraj et al., 2021), sentence-level edit operations in Med-EASi (Basu et al., 2023), and plain-language biomedical abstract adaptation in PLABA (Attal et al., 2023). Extending lay simplification safely from academic journal abstracts to live diagnostic imaging documents remains a substantially harder clinical safety challenge.

### 1.2 Problem Statement

Applying unconstrained neural sequence-to-sequence models (Raffel et al., 2020; Chung et al., 2024) or general-purpose large language models directly to diagnostic radiology reports introduces four high-consequence failure modes that prohibit autonomous deployment without explicit verification:

1. **Omission and Modifier Erosion:** Neural summarizers frequently truncate or omit secondary pathological findings, implanted support devices, unilateral laterality markers (e.g., conflating left-sided and bilateral involvement), or severity qualifiers such as *"minimal"*, *"mild"*, and *"moderate"*.
2. **Polarity Inversion and Certainty Distortion:** Diagnostic radiology reports contain dense negative assertions separated by commas or prepositional clauses. Misattaching a negative cue across a clause boundary or dropping a negative determiner converts reassuring exclusions (e.g., *"no pleural effusion"*) into false-positive pathology, while softening or stiffening epistemic hedges (e.g., *"cannot be excluded"* rewritten as definitive disease) misstates diagnostic certainty (Chapman et al., 2001; Smit et al., 2020).
3. **Cross-Organ Hallucination and Input Degradation:** Real patient documents frequently arrive as multi-page PDF files or noisy photographs containing scanner boilerplate and optical artifacts, and come from diverse non-thoracic imaging modalities such as sinus CT or neurological MRI. Applying a model trained solely on chest radiographs to non-thoracic text induces severe anatomical hallucinations.
4. **The Metric Verification Fallacy:** Conventional overlap metrics such as ROUGE (Lin, 2004) and embedding similarity scores such as BERTScore (Zhang et al., 2020) fail as clinical safety checks: valid plain-language explanations intentionally replace technical terminology with consumer phrases (lowering surface overlap), whereas dropping a single negation word preserves high lexical overlap while inverting medical truth (You & Guo, 2025).

### 1.3 Significance and Necessity of the Proposed Work

Empirical audits conducted by board-certified radiologists underscore the severity of unverified simplification. Jeblick et al. (2024) documented missed key findings, fabricated statements, and potentially harmful interpretations in ChatGPT-generated radiology summaries despite high perceived readability. Lyu et al. (2023) similarly reported missing clinical details, occasional misinformation, and prompt sensitivity in large language model translations of chest CT and brain MRI reports, while emphasizing institutional constraints prohibiting transmission of protected health information (PHI) to external cloud endpoints. Relying on commercial remote APIs is therefore clinically, legally, and reproducibly unsuitable for privacy-sensitive hospital settings.

Addressing these deficiencies requires an architecture that separates surface readability generation from structured clinical factuality auditing and fail-closed safety triage. Although factual consistency frameworks such as SummaC (Laban et al., 2022), AlignScore (Zha et al., 2023), and FActScore (Min et al., 2023) established sentence-level and atomic-claim NLI verification, and radiology entity-relation graphs such as CheXbert (Smit et al., 2020) and RadGraph (Jain et al., 2021; Delbrouck et al., 2022) formalized clinical assertion triples, two critical integration gaps remain open. First, literal NLI verifiers often confuse benign consumer terminology definitions with hallucinations unless clinical and plain-English phrasings are aligned explicitly (You & Guo, 2025). Second, prior pipelines assume pristine plain-text chest inputs rather than integrating local optical character recognition (OCR) (Li et al., 2022), unreadable-scan blocking, and modality guarding prior to inference. A unified, locally executable pipeline bridging document ingestion, claim decomposition, guarded simplification, and independent NLI abstention is consequently both timely and necessary.

### 1.4 Proposed Solution and Central Idea

To investigate whether structured clinical representation and decoupled post-hoc inference mitigate clinical simplification errors under strict local privacy, this project develops **ClaimPreserve**, a modular four-stage pipeline running offline on consumer hardware. The central idea pairs deterministic symbolic claim extraction with modality-guarded sequence-to-sequence simplification and independent natural language inference (NLI) auditing, defaulting conservatively to explicit human review whenever factual alignment cannot be verified. Processing proceeds sequentially through Stages 0, A, B, and C (see Table 1; Figure 1 in `main.tex`).

- **Stage 0 (Document Ingestion and Hybrid OCR):** Uploaded PDFs and clinical scans undergo strict magic-byte validation and per-page digital versus optical routing. Digital pages are extracted directly, whereas rasterized pages are enhanced selectively with OpenCV (resolution upscaling, bilateral denoising, CLAHE contrast enhancement, and bounded deskewing) and decoded locally using ONNX-based RapidOCR PP-OCRv3 (Li et al., 2022) with white-gap horizontal line chunking. A fail-closed quality gate raises an `HTTP 409` block on corrupted or blank uploads so downstream generators never fabricate findings from unreadable scans.
- **Stage A (Deterministic Atomic Claim Extraction):** Administrative headers such as *EXAM* and *TECHNIQUE* are excluded, and diagnostic sentences within *FINDINGS* and *IMPRESSION* are partitioned into homogeneous clauses. Using a curated 52-finding ontology paired with 31 anatomical location patterns, 11 severity modifiers, pseudo-negation masking (distinguishing hedges like *"cannot be excluded"* from negations), and localized modifier windows, Stage A produces structured 6-field clinical claims retaining exact character offsets and source page numbers.
- **Stage B (Domain-Guarded Simplification):** Reports are automatically classified by imaging anatomy. Chest radiograph studies invoke fine-tuned FP32 `FLAN-T5-Small` checkpoints (77M parameters) (Chung et al., 2024; Raffel et al., 2020) trained across controlled experimental arms under strict cluster- and patient-isolated OpenI splits (zero overlap across training, validation, and testing), whereas non-thoracic reports (such as paranasal sinus CT, neurological, abdominal, or musculoskeletal studies) bypass chest-trained weights and execute deterministic lexicon-based simplification so unrelated chest anatomy cannot be hallucinated.
- **Stage C (Independent Dual-Hypothesis NLI Verification):** Candidate plain-language outputs are audited independently by `cross-encoder/nli-deberta-v3-small` (142M parameters) (He et al., 2023). To avoid terminology false alarms (You & Guo, 2025), each source claim is evaluated under both clinical and plain-English hypotheses, supplemented by comma-enumerated negative-list cross-checking and reverse hallucination scanning. Every claim resolves to one of six auditable states (*preserved*, *missing*, *polarity\_changed*, *certainty\_changed*, *unsupported*, or *inconclusive\_human\_review*), enforcing clinician review abstention whenever any discrepancy arises.

**Table 1: Architectural Overview of ClaimPreserve Stages, Components, and Safety Mechanisms.**

| Stage | Primary Module | Core Models & Techniques | Safety Mechanism |
| :--- | :--- | :--- | :--- |
| **Stage 0: Ingestion** | `src/documents/` | PyMuPDF, pdfplumber, selective OpenCV preprocessing, RapidOCR PP-OCRv3 (ONNX) with white-gap line chunking | Per-page digital/OCR routing; fail-closed `HTTP 409` gate on blank or unreadable scans |
| **Stage A: Claims** | `src/claims/` | Deterministic symbolic parser with 52 canonical findings, 31 anatomical patterns, 11 severity modifiers, pseudo-negation masking | Section exclusion (*EXAM*, *TECHNIQUE*); exact source page and character-span provenance |
| **Stage B: Simplifier** | `src/models/` | Fine-tuned FP32 `FLAN-T5-Small` (77M parameters) for chest X-rays paired with RadLex/UMLS consumer lexicon adaptation | Automated cross-organ domain router bypassing chest-only weights on non-thoracic reports |
| **Stage C: Verifier** | `src/verification/` | `DeBERTa-v3-Small` NLI cross-encoder (142M parameters), clause-scoped scoring, reverse hallucination auditing | Dual clinical/plain hypotheses, comma negative-list guard, mandatory human review gate |

### 1.5 Expected Contributions and Practical Applications

This project contributes to safe, reproducible clinical informatics through four integrated outcomes:

1. **Zero-Leakage Curated Simplification Benchmark:** A deterministic two-stage deduplication (SHA-256 template hashing paired with word 3-gram Jaccard and patient Union-Find clustering) across OpenI chest reports, accompanied by Abstract Syntax Tree (AST) testing verifying non-circularity between weak supervision targets and Stage A verification.
2. **Controlled Empirical Analysis of Claim Conditioning:** A rigorous four-arm ablation (zero-shot, conventional fine-tuned, findings-only checklist, and full structured claim-guided `FLAN-T5-Small`) demonstrating whether soft prompt tags resolve polarity and hedging errors on compact local models or necessitate independent post-hoc NLI verification.
3. **Adversarial Factuality and OCR Robustness Benchmarking:** Quantitative validation separating semantic NLI auditing from lexical overlap thresholds across synthetic polarity, uncertainty, omission, and hallucination perturbations, paired with multi-condition scanned document evaluation (Li et al., 2022).
4. **Interactive Privacy-Preserving Prototype Application:** A fully offline FastAPI and Next.js inspection interface (monitoring readability via Flesch Reading Ease; Flesch, 1948) with ephemeral in-memory storage (no persistent patient database), clickable span-level explainability highlighting verified and flagged clauses, and review gating for patient-portal companion tooling and clinician-assisted communication workflows.

### 1.6 Scope and Boundaries of the Project

To maintain rigorous scientific integrity, the project operates within explicitly delineated boundaries:

- **Experimental Clinical Informatics Prototype:** ClaimPreserve is developed and evaluated as an academic decision-support and explainability research tool rather than an approved autonomous diagnostic medical device; uncertain or contradicted summaries default to mandatory human review.
- **Anatomical and Symbolic Coverage:** Neural generative fine-tuning is bounded strictly to the OpenI chest radiograph corpus, with non-thoracic reports safeguarded by deterministic lexical translation; Stage A symbolic extraction is bounded to its curated 52-finding radiology ontology.
- **Local Hardware and Offline Constraints:** Model selection (77M generator and 142M verifier in strict FP32 numerical precision) targets offline consumer workstation execution without third-party cloud inference.
- **Evaluation Reference Scope:** Model benchmarking relies on cluster-isolated OpenI test partitions, non-circular weak supervision, and a stratified researcher-audited human reference subset; large-scale double-blind clinical validation by board-certified radiologists and multi-institution corpus expansion remain designated future directions.

---

## References

- Attal, K., Ondov, B., & Demner-Fushman, D. (2023). A dataset for plain language adaptation of biomedical abstracts. *Scientific Data*, *10*(1), 497.
- Basu, C., Vasu, R., Yasunaga, M., & Yang, Q. (2023). Med-EASi: Finely annotated dataset and models for controllable simplification of medical texts. *Proceedings of the AAAI Conference on Artificial Intelligence*, *37*(11), 12548–12556.
- Chapman, W. W., Bridewell, W., Hanbury, P., Cooper, G. F., & Buchanan, B. G. (2001). A simple algorithm for identifying negated findings and diseases in discharge summaries. *Journal of Biomedical Informatics*, *34*(5), 301–310.
- Chung, H. W., Hou, L., Longpre, S., Zoph, B., Tay, Y., Fedus, W., Li, Y., Wang, X., Dehghani, M., Brahma, S., Webson, A., Gu, S. S., Dai, Z., Suzgun, M., Chen, X., Chowdhery, A., Castro-Ros, A., Pellat, M., Robinson, K., . . . Wei, J. (2024). Scaling instruction-finetuned language models. *Journal of Machine Learning Research*, *25*(70), 1–53.
- Delbrouck, J.-B., Chambon, P., Bluethgen, C., Tsai, E., Almusa, O., & Langlotz, C. (2022). Improving the factual correctness of radiology report generation with semantic rewards. *Findings of the Association for Computational Linguistics: EMNLP 2022*, 4348–4360.
- Demner-Fushman, D., Kohli, M. D., Rosenman, M. B., Shooshan, S. E., Rodriguez, L., Antani, S., Thoma, G. R., & McDonald, C. J. (2016). Preparing a collection of radiology examinations for distribution and retrieval. *Journal of the American Medical Informatics Association*, *23*(2), 304–310.
- Devaraj, A., Marshall, I., Wallace, B., & Li, J. J. (2021). Paragraph-level simplification of medical texts. *Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, 4972–4984.
- Flesch, R. (1948). A new readability yardstick. *Journal of Applied Psychology*, *32*(3), 221–233.
- He, P., Gao, J., & Chen, W. (2023). DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing. *International Conference on Learning Representations (ICLR)*.
- Jain, S., Agrawal, A., Saporta, A., Truong, S. Q. H., Duong, D. N., Bui, T., Chambon, P., Zhang, Y., Lungren, M. P., Ng, A. Y., Langlotz, C. P., & Rajpurkar, P. (2021). RadGraph: Extracting clinical entities and relations from radiology reports. *Advances in Neural Information Processing Systems (Datasets and Benchmarks Track)*.
- Jeblick, K., Schachtner, B., Dexl, J., Mittermeier, A., Stüber, A. T., Topalis, J., Weber, T., Wesp, P., Sabel, B. O., Ricke, J., & Ingrisch, M. (2024). ChatGPT makes medicine easy to swallow: An exploratory case study on simplified radiology reports. *European Radiology*, *34*, 2817–2825.
- Johnson, A. E. W., Pollard, T. J., Berkowitz, S. J., Greenbaum, N. R., Lungren, M. P., Deng, C.-Y., Mark, R. G., & Horng, S. (2019). MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports. *Scientific Data*, *6*, 317.
- Laban, P., Schnabel, T., Bennett, P. N., & Hearst, M. A. (2022). SummaC: Re-visiting NLI-based models for inconsistency detection in summarization. *Transactions of the Association for Computational Linguistics*, *10*, 163–177.
- Li, C., Liu, W., Guo, R., Yin, X., Jiang, K., Du, Y., Du, Y., Zhu, L., Lai, B., Hu, X., Yu, D., & Ma, Y. (2022). PP-OCRv3: More attempts for the improvement of ultra lightweight OCR system. *arXiv preprint arXiv:2206.03001*.
- Lin, C.-Y. (2004). ROUGE: A package for automatic evaluation of summaries. *Proceedings of the ACL Workshop on Text Summarization Branches Out*, 74–81.
- Lyu, Q., Tan, J., Zapadka, M. E., Ponnatapura, J., Niu, C., Myers, K. J., Whitlow, C. T., & Wang, G. (2023). Translating radiology reports into plain language using ChatGPT and GPT-4 with prompt learning: Results, limitations, and potential. *Visual Computing for Industry, Biomedicine, and Art*, *6*(1), 9.
- Min, S., Krishna, K., Lyu, X., Lewis, M., Yih, W.-t., Koh, P. W., Iyyer, M., Zettlemoyer, L., & Hajishirzi, H. (2023). FActScore: Fine-grained atomic evaluation of factual precision in long form text generation. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, 12076–12100.
- Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., & Liu, P. J. (2020). Exploring the limits of transfer learning with a unified text-to-text transformer. *Journal of Machine Learning Research*, *21*(140), 1–67.
- Smit, A., Jain, S., Rajpurkar, P., Pareek, A., Ng, A. Y., & Lungren, M. P. (2020). Combining automatic labelers and expert annotations for accurate radiology report labeling using BERT. *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing*, 1500–1519.
- You, Z., & Guo, Y. (2025). PlainQAFact: Retrieval-augmented factual consistency evaluation metric for biomedical plain language summarization. *Proceedings of the ACL BioNLP Workshop*.
- Zha, Y., Yang, Y., Li, R., & Hu, Z. (2023). AlignScore: Evaluating factual consistency with a unified alignment function. *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics*, 11328–11348.
- Zhang, T., Kishore, V., Wu, F., Weinberger, K. Q., & Artzi, Y. (2020). BERTScore: Evaluating text generation with BERT. *International Conference on Learning Representations (ICLR)*.
