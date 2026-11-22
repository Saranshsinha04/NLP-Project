# Literature Review and Novelty Validation — ClaimPreserve

## 1. Radiology Report Simplification and Patient Communication

Mandatory electronic patient access to clinical notes and diagnostic imaging results—accelerated by the U.S. 21st Century Cures Act—has intensified demand for automated translation of radiology reports into accessible language. Early exploratory studies demonstrated both the promise and clinical hazards of generative language models in this domain:

- **Jeblick et al. (2023 / *European Radiology*)** (*"ChatGPT makes medicine easy to swallow: an exploratory case study on simplified radiology reports"*) had 15 radiologists evaluate simplified versions of technical radiology reports. While radiologists rated most outputs positively for readability and general correctness, they documented **omitted key findings, factual inaccuracies, and hallucinations** capable of causing patient harm or anxiety, concluding that physician verification remains mandatory.
- **Lyu et al. (2023)** (*"Translating Radiology Reports into Plain Language using ChatGPT and GPT-4 with Prompt Learning"*) evaluated 138 real chest CT and brain MRI reports, observing strong average radiologist ratings (4.27/5) with low but non-zero rates of missing information (~0.08 per report) and misinformation (~0.07 per report), while demonstrating substantial sensitivity to prompt design and model capability.
- **Clinical Portal Deployments & Privacy-Preserving Open-Weight Studies (2024–2026):** Real-world clinical portal initiatives (such as structured interactive plain-language radiology explanations in pediatric and adult care, e.g., Scanslated deployments reported at Stanford and Duke) improved patient comprehension and lowered anxiety. Parallel clinical NLP benchmarks comparing locally hosted open-weight models against proprietary APIs emphasize that **local sequence-to-sequence or compact open-weight models avoid external PHI/EHR transmission**, yet still exhibit residual factual errors requiring explicit clinician-in-the-loop review.

**Gap Identified:** Most radiology simplification studies rely either on proprietary black-box APIs (unsuitable for reproducible local training/ablation or privacy-sensitive deployment) or unconstrained prompting without explicit claim-level conditioning or post-hoc evidence-linked verification.

---

## 2. Biomedical Text Simplification Corpora and Sequence-to-Sequence Models

Outside diagnostic radiology, the biomedical NLP community has established dedicated plain-language adaptation corpora and controllable seq2seq models:

- **Devaraj et al. (NAACL 2021)** (*"Paragraph-level Simplification of Medical Texts"*) introduced a paragraph-level medical simplification corpus derived from Cochrane systematic reviews and demonstrated controllable lexical/readability trade-offs using sequence-to-sequence transformers.
- **Basu et al. (AAAI 2023)** (*"Med-EASi: Finely Annotated Dataset and Models for Controllable Simplification of Medical Texts"*) contributed ~1,979 expert–simple pairs annotated with four fine-grained edit operations (*elaboration, replacement, deletion, insertion*) and demonstrated controllable seq2seq simplification (`CTRL-SIMP`).
- **Attal, Ondov, & Demner-Fushman (*Scientific Data*, 2023)** (*"A Dataset for Plain Language Adaptation of Biomedical Abstracts" — PLABA*) created the first document- and sentence-aligned biomedical abstract simplification dataset designed around consumer health questions, benchmarking BART, PEGASUS, and T5 architectures.
- **Guo et al. (*Journal of Biomedical Informatics*, 2024)** (*"Retrieval augmentation of large language models for lay language generation"*) introduced **CELLS**, a large-scale parallel biomedical lay-language corpus pairing scientific abstracts with plain-language summaries.
- **Model Foundations — FLAN-T5 & LoRA:** **Chung et al. (*JMLR*, 2024)** showed that instruction-tuned encoder-decoder models (**FLAN-T5**) exhibit strong zero-shot and fine-tuned performance across summarization and text-to-text transformations at modest parameter scales (`small`: 77M, `base`: 248M). **Hu et al. (ICLR 2022)** introduced **LoRA** (Low-Rank Adaptation), enabling memory-efficient fine-tuning of attention projections on consumer GPUs while preserving pretrained generalization.

**Gap Identified:** Existing corpora (`Med-EASi`, `PLABA`, `CELLS`) focus on biomedical abstracts, clinical trials, and consumer health literature—**not diagnostic radiology reports**, which exhibit distinct telegraphic grammar, dense pertinent negatives, lateral/lobar anatomy qualifiers, and calibrated diagnostic hedging.

---

## 3. Radiology Datasets and Clinical Factuality Evaluation

Radiology NLP relies on specialized corpora and clinically grounded evaluation metrics because lexical metrics (ROUGE, BLEU) are insensitive to negation flips and swapped anatomical sites:

- **IU X-Ray / OpenI — Demner-Fushman et al. (*JAMIA*, 2016)** (*"Preparing a collection of radiology examinations for distribution and retrieval"*): Openly accessible archive of ~3,955 de-identified chest X-ray examinations with structured XML `INDICATION`, `COMPARISON`, `FINDINGS`, and `IMPRESSION` sections.
- **MIMIC-CXR — Johnson et al. (2019)**: Large-scale de-identified chest radiograph report corpus requiring credentialed PhysioNet access and data-use agreement compliance.
- **CheXbert — Smit et al. (EMNLP 2020)**: BERT-based labeler mapping chest X-ray impressions to 14 observations with explicit `present`, `absent`, and `uncertain` assertion states.
- **RadGraph & RadGraph-XL — Jain et al. (NeurIPS 2021); Delbrouck et al. (Findings of EMNLP 2022; Findings of ACL 2024)**: Structured entity-relation graph schema representing radiology reports via `Anatomy` and `Observation` nodes (`Definitely Present`, `Uncertain`, `Definitely Absent`) connected by `located_at`, `modify`, and `suggestive_of` edges. Delbrouck et al. introduced **F1-RadGraph** semantic alignment scoring, showing substantially higher correlation with radiologist judgments than n-gram overlap.
- **GREEN — Ostmeier et al. (2024)**: Generative radiology evaluation framework emphasizing interpretable error categories (missed findings, false findings, location/severity errors, uncertainty mismatches) rather than opaque single scalar scores.

---

## 4. Atomic Claim Decomposition and Factual Verification

Recent general and biomedical NLP research converges on **claim-level decomposition + NLI entailment** for hallucination detection:

- **SummaC — Laban et al. (*TACL*, 2022)**: Demonstrated that sentence-level Natural Language Inference (NLI) pair matrices outperform document-level NLI classifiers for inconsistency detection in summarization.
- **AlignScore — Zha et al. (2023)**: Unified alignment function trained across NLI, QA, and fact verification tasks to quantify source-summary consistency.
- **FActScore — Min et al. (EMNLP 2023)**: Decomposes long-form generations into atomic facts and verifies precision against a reference source.
- **PlainQAFact — You & Guo (2025)**: Highlighted a subtle pitfall specific to **medical plain-language simplification**: legitimate simplifications often introduce *elaborative explanations* (defining terms like "cardiomegaly" as "an enlarged heart") that standard literal NLI/QA checkers may misclassify as unsupported hallucinations unless definitions are distinguished from newly fabricated clinical assertions.

---

## 5. Novelty Validation and Honest Positioning

In accordance with sound scientific practice, **ClaimPreserve does not claim novelty for any individual building block in isolation**:

| Component | Established Prior Art | ClaimPreserve's Specific Research Contribution |
| :--- | :--- | :--- |
| **Compact Seq2Seq Simplification** | T5/FLAN-T5/BART used in PLABA (Attal et al., 2023) & Med-EASi (Basu et al., 2023) | Controlled comparison on **chest radiology reports** (IU X-Ray) comparing conventional fine-tuning vs. explicit structured claim conditioning under identical patient-level splits. |
| **Clinical Assertion Representation** | CheXbert (Smit et al., 2020) & RadGraph (Jain et al., 2021) | Operationalizing atomic 6-field clinical claims (`finding`, `anatomical_location`, `polarity`, `certainty`, `severity`, `supporting_sentence`) both as **generation conditioning** and as **auditable evidence units**. |
| **Post-Hoc NLI Verification** | SummaC (Laban et al., 2022), FActScore (Min et al., 2023), PlainQAFact (You & Guo, 2025) | **Independent Stage C clinical attribute + NLI discrepancy verifier** distinguishing *omissions*, *polarity flips*, *certainty shifts*, and *unsupported claims*, paired with **explicit abstention/human-review flagging** rather than similarity-based auto-certification. |
| **End-to-End Experimental Rigor** | Separate papers on generation OR verification | End-to-end controlled ablation (Zero-Shot vs. Baseline FT vs. Findings-Only Ablation vs. Claim-Guided FT vs. +Stage C Verifier) coupled with an evidence-traceable clinical UI. |

**Conclusion:** ClaimPreserve's contribution lies in the **controlled empirical investigation and tight clinical-reliability integration** of structured claim conditioning with independent, abstention-capable post-generation verification for radiology report simplification—using transparent, reproducible local models rather than unverified LLM wrappers.
