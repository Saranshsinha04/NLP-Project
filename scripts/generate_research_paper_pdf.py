"""Generate a publication-formatted academic PDF of the ClaimPreserve research paper.

Uses PyMuPDF (`fitz.Story` + `DocumentWriter`) to typeset `docs/research_paper.md`
into `docs/ClaimPreserve_Research_Paper.pdf` with academic serif typography,
formatted benchmark tables, embedded Phase 4 evaluation figures, running headers,
and page numbers.
"""

from __future__ import annotations

import base64
from pathlib import Path

import pymupdf as fitz


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "results" / "phase4" / "figures"
OUTPUT_PDF = PROJECT_ROOT / "docs" / "ClaimPreserve_Research_Paper.pdf"


def _img_data_uri(path: Path) -> str:
    if not path.is_file():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html() -> str:
    fig_stress = _img_data_uri(FIGURES_DIR / "stage_c_stress_test_comparison.png")
    fig_clinical = _img_data_uri(FIGURES_DIR / "model_comparison_clinical.png")
    fig_errors = _img_data_uri(FIGURES_DIR / "reliability_error_rates.png")

    stress_img_html = (
        f'<div class="figure"><img src="{fig_stress}" width="450"/><p class="caption">'
        "<b>Figure 3:</b> Stage C Verifier (Claim + DeBERTa-v3 NLI) vs. Surface Similarity "
        "Baselines on the 250-Case Perturbation Stress Test.</p></div>"
        if fig_stress
        else ""
    )
    clinical_img_html = (
        f'<div class="figure"><img src="{fig_clinical}" width="450"/><p class="caption">'
        "<b>Figure 1:</b> Held-Out Test Split (n = 313) Clinical Preservation Comparison Across "
        "Zero-Shot, Baseline FT, Findings-Only Ablation, and Claim-Guided FLAN-T5.</p></div>"
        if fig_clinical
        else ""
    )
    errors_img_html = (
        f'<div class="figure"><img src="{fig_errors}" width="450"/><p class="caption">'
        "<b>Figure 2:</b> Stage C Clinical Error &amp; Triage Rates Across Held-Out Test Reports "
        "(n = 313, 1,504 Source Claims).</p></div>"
        if fig_errors
        else ""
    )

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  body {{
    font-family: "Times New Roman", Times, serif;
    font-size: 10.2pt;
    line-height: 1.38;
    color: #111827;
  }}
  h1 {{
    font-size: 16pt;
    line-height: 1.22;
    text-align: center;
    margin-bottom: 6pt;
    color: #0f172a;
  }}
  .authors {{
    text-align: center;
    font-size: 10pt;
    color: #334155;
    margin-bottom: 12pt;
  }}
  .abstract-box {{
    background-color: #f8fafc;
    border: 0.7pt solid #cbd5e1;
    padding: 8pt 10pt;
    margin-bottom: 12pt;
    font-size: 9.5pt;
  }}
  .abstract-title {{
    font-weight: bold;
    text-align: center;
    margin-bottom: 4pt;
    font-size: 10pt;
  }}
  h2 {{
    font-size: 12pt;
    color: #0f172a;
    border-bottom: 0.6pt solid #94a3b8;
    padding-bottom: 2pt;
    margin-top: 12pt;
    margin-bottom: 5pt;
  }}
  h3 {{
    font-size: 10.6pt;
    color: #1e293b;
    margin-top: 9pt;
    margin-bottom: 4pt;
  }}
  p {{
    margin-top: 0pt;
    margin-bottom: 6pt;
    text-align: justify;
  }}
  ul, ol {{
    margin-top: 2pt;
    margin-bottom: 6pt;
    padding-left: 16pt;
  }}
  li {{
    margin-bottom: 3pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 5pt;
    margin-bottom: 8pt;
    font-size: 7.8pt;
  }}
  th {{
    background-color: #e2e8f0;
    color: #0f172a;
    font-weight: bold;
    text-align: left;
    padding: 3pt 3pt;
    border-top: 0.9pt solid #475569;
    border-bottom: 0.7pt solid #475569;
  }}
  td {{
    padding: 2.5pt 3pt;
    border-bottom: 0.4pt solid #cbd5e1;
  }}
  .table-caption {{
    font-size: 8.8pt;
    margin-bottom: 3pt;
    color: #1e293b;
  }}
  .equation {{
    background-color: #f8fafc;
    border-left: 2pt solid #0d9488;
    padding: 4pt 8pt;
    margin: 5pt 0pt;
    font-family: "Courier New", Courier, monospace;
    font-size: 8.6pt;
  }}
  .figure {{
    text-align: center;
    margin-top: 8pt;
    margin-bottom: 8pt;
  }}
  .caption {{
    font-size: 8.6pt;
    color: #334155;
    text-align: center;
    margin-top: 3pt;
  }}
  .code {{
    font-family: "Courier New", Courier, monospace;
    font-size: 8.8pt;
  }}
</style>
</head>
<body>

<h1>ClaimPreserve: Explainable Radiology Report Simplification via Atomic Clinical Claim Conditioning, Hybrid Document OCR, and Abstention-Capable NLI Verification</h1>

<p class="authors">
  <b>ClaimPreserve Clinical NLP Research Project</b><br/>
  Reproducible Local Open-Weight Stack: <span class="code">google/flan-t5-small (77M)</span> &bull;
  <span class="code">cross-encoder/nli-deberta-v3-small</span> &bull;
  <span class="code">RapidOCR PP-OCR ONNX</span>
</p>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  <p>
    Patient access mandates such as the U.S. 21st Century Cures Act allow patients to read diagnostic radiology reports directly in electronic health portals, often before consulting a physician. While sequence-to-sequence transformers and large language models can translate specialized radiological terminology into readable prose, they frequently omit secondary findings, distort diagnostic uncertainty (e.g., turning <i>"cannot be excluded"</i> into a definite diagnosis), invert pertinent negatives (e.g., flipping <i>"no pleural effusion"</i> to <i>"fluid is present"</i>), or hallucinate cross-organ anatomy when applied outside their training domain. Furthermore, standard lexical and embedding similarity metrics (ROUGE, BERTScore, cosine similarity) fail as safety gates because plain-language rewriting intentionally lowers surface word overlap.
  </p>
  <p>
    We present <b>ClaimPreserve</b>, an end-to-end, locally deployable clinical NLP system for explainable radiology report simplification and verification. ClaimPreserve integrates: (0) a <b>Hybrid PDF/Image Ingestion and Local OCR Pipeline</b> with extraction quality gating (<span class="code">HIGH</span> / <span class="code">MEDIUM</span> / <span class="code">LOW</span>, enforcing an <span class="code">HTTP 409</span> block on unreadable scans); (1) <b>Stage A Atomic Clinical Claim Extraction</b>, decomposing reports into structured 6-field clinical assertions (<span class="code">finding, anatomical_location, polarity, certainty, severity, supporting_sentence + source_page</span>); (2) <b>Stage B Domain-Guarded Simplification</b>, combining controlled sequence-to-sequence <span class="code">FLAN-T5-Small</span> (77M) fine-tuning on Indiana University Chest X-Ray (OpenI) reports with a cross-organ domain router for non-thoracic studies; and (3) <b>Stage C Independent Verification</b>, an abstention-capable natural language inference audit (<span class="code">DeBERTa-v3 NLI</span>) that verifies every source claim against the simplified output and links each claim to exact source character spans and PDF pages.
  </p>
  <p>
    In a leak-free patient- and cluster-grouped evaluation across 3,128 deduplicated OpenI reports (2,502 train, 313 validation, 313 test, plus a 50-report stratified audited subset), fine-tuning improves Flesch Reading Ease by +42.66 to +43.22 points (24.12 &rarr; 66.78&ndash;67.34) and reaches 99.87% claim coverage. Crucially, our controlled 4-arm ablation (<b>Zero-Shot</b> vs. <b>Baseline Fine-Tuned</b> vs. <b>Findings-Only Ablation</b> vs. <b>Claim-Guided Fine-Tuned</b>) reveals an important negative finding: while claim-guided conditioning achieves the lowest validation loss (0.0551 vs. 0.0621), highest ROUGE-L (0.8989), highest BERTScore F1 (0.9807), highest RadGraph-schema F1 (0.5629), and lowest contradiction rate (0.0785), <b>it underperforms unconditioned baseline fine-tuning on matched uncertainty preservation (0.6545 vs. 0.7455), and 46.65%&ndash;50.48% of test reports across all fine-tuned compact models still require human review</b>. On a 250-case clinical perturbation benchmark, our independent Stage C verifier achieves F1 = 0.8923 (Precision = 0.9158, Recall = 0.8700) and 68.0% specificity on faithful translations&mdash;outperforming surface-similarity cutoffs (0.0%&ndash;10.0% specificity) by 58&ndash;68 percentage points. On real scanned radiology documents (<span class="code">CT-Sinus-Without-Contrast.pdf</span>), the hybrid OCR + domain-guarded pipeline achieves CER = 0.0023, WER = 0.0169, 100% (9/9) clinical phrase recall, and 100% (13/13) Stage C claim preservation with zero thoracic hallucinations.
  </p>
</div>

<h2>1. Introduction</h2>
<p>
  Diagnostic radiology reports are written for physician-to-physician communication. They employ dense telegraphic syntax, anatomical and pathological jargon (e.g., <i>"perihilar interstitial prominence," "costophrenic angle blunting," "hiatus semilunaris"</i>), calibrated diagnostic hedging (e.g., <i>"cannot be excluded," "suspicious for"</i>), and high densities of pertinent negatives (e.g., <i>"no pneumothorax or pleural effusion"</i>). When patients access these reports directly through electronic health portals, comprehension barriers frequently lead to anxiety and misinterpretation.
</p>
<p>
  Recent studies applying generative language models to radiology report simplification (Jeblick et al., 2023; Lyu et al., 2023) demonstrate strong surface fluency but document three recurring clinical safety hazards: (1) <b>Omission of Secondary Findings and Modifiers</b> (dropping anatomical locations, severity qualifiers, or secondary observations); (2) <b>Polarity and Uncertainty Distortion</b> (flipping negative findings into positive assertions or escalating hedged possibilities into definitive diagnoses); and (3) <b>Extrapolation and Cross-Domain Hallucination</b> (inventing unsupported claims or, when compact fine-tuned models encounter out-of-domain imaging modalities, hallucinating training-domain anatomy such as mapping paranasal sinus CT findings onto lungs, pleura, or the thoracic aorta).
</p>
<p>
  Compounding these generation hazards is an input and verification gap. First, real-world patient uploads are frequently scanned PDFs or smartphone photographs containing vendor headers, decorative rules, or physician signatures rather than clean electronic text. Second, standard surface-overlap metrics (ROUGE, BLEU) and lexical similarity thresholds cannot certify clinical safety: a single deleted <i>"no"</i> leaves lexical overlap above 90% while reversing clinical meaning, whereas faithful plain-language translations naturally exhibit low surface word similarity (mean = 0.1666).
</p>

<h3>1.1 Core Research Question and Falsifiable Hypotheses</h3>
<p>
  <b>Core Research Question:</b> <i>Does explicitly extracting, preserving, and verifying clinical claims during radiology report simplification reduce information loss, uncertainty distortion, and unsupported statements compared with conventional fine-tuned summarization models?</i>
</p>
<ul>
  <li><b>H1 (Claim Coverage &amp; Structural Fidelity):</b> Conditioning a fine-tuned FLAN-T5 generator on structured Stage A clinical claims improves claim coverage, lowers omission rates, and raises RadGraph-schema F1 compared with unconditioned baseline fine-tuning on identical patient splits.</li>
  <li><b>H2 (Polarity &amp; Uncertainty Preservation):</b> Explicit <span class="code">polarity</span> and <span class="code">certainty</span> tags in the conditioning prompt preserve negative findings and diagnostic uncertainty better than both unconditioned fine-tuning and a findings-only ablation.</li>
  <li><b>H3 (Hallucination &amp; Contradiction Reduction):</b> Claim-guided conditioning lowers unsupported claim and contradiction rates without degrading readability (Flesch Reading Ease) or fluency (ROUGE-L, BERTScore).</li>
  <li><b>H4 (Independent Stage C Verification vs. Surface Similarity):</b> An independent Stage C verifier combining structured claim re-extraction with clause-scoped DeBERTa-v3 NLI detects clinical errors (polarity flips, certainty shifts, omissions, hallucinations) and abstains safely with substantially higher specificity than surface-similarity heuristics.</li>
</ul>

<h2>2. Related Work</h2>
<p>
  <b>Biomedical Text Simplification:</b> Corpora such as Cochrane paragraph simplification (Devaraj et al., 2021), Med-EASi (Basu et al., 2023), PLABA (Attal et al., 2023), and CELLS (Guo et al., 2024) established encoder&ndash;decoder benchmarks (BART, T5, FLAN-T5; Chung et al., 2024) for scientific abstracts and consumer health text, which differ from diagnostic radiology reports in telegraphic grammar and pertinent-negative density.
</p>
<p>
  <b>Radiology Assertion Extraction &amp; Atomic Fact Verification:</b> CheXbert (Smit et al., 2020) and RadGraph / RadGraph-XL (Jain et al., 2021; Delbrouck et al., 2022, 2024) model clinical assertions across presence, absence, and uncertainty (<span class="code">OBS-DP, OBS-DA, OBS-U</span>). In general summarization, SummaC (Laban et al., 2022), AlignScore (Zha et al., 2023), FActScore (Min et al., 2023), and PlainQAFact (You &amp; Guo, 2025) demonstrate sentence- and claim-level NLI verification, showing that plain-language medical adaptations require ontology-grounded hypothesis matching so valid lay definitions (e.g., <i>"pleural effusion"</i> &harr; <i>"extra fluid around the lungs"</i>) are not misclassified as hallucinations.
</p>

<h2>3. Dataset Construction and Anti-Leakage Protocol</h2>
<p>
  We use the publicly available <b>Indiana University Chest X-Ray (OpenI) XML Collection</b> (<span class="code">NLMCXR_reports.tgz</span>; Demner-Fushman et al., <i>JAMIA</i> 2016). All 3,955 raw XML files were parsed using <span class="code">defusedxml</span> with 0 parse errors; 28 records lacking usable <span class="code">FINDINGS</span> or <span class="code">IMPRESSION</span> text (&lt;15 characters or &lt;3 alphabetic tokens) were excluded, yielding <b>3,927 usable clinical reports</b>.
</p>
<p>
  To prevent boilerplate normal reports or multi-encounter patients from leaking across splits, we enforced two-stage deduplication: (1) lowercased punctuation-stripped SHA-256 hashing collapsed 799 exact duplicates (3,927 &rarr; <b>3,128 unique reports</b>); and (2) word 3-gram Jaccard similarity (&ge;0.90) combined with shared <span class="code">patient_uid</span> via Union-Find merged 17 near-duplicate edges across 13 clusters, yielding <b>3,112 independent clusters</b> partitioned deterministically (80/10/10, <span class="code">seed = 42</span>) with <b>0 overlap</b> across <span class="code">report_id, patient_uid, exact_hash</span>, and <span class="code">cluster_id</span>.
</p>

<p class="table-caption"><b>Table 1:</b> Zero-Leakage OpenI Dataset Splits, Stage A Claim Counts, and Weak-Supervision Readability Gains.</p>
<table>
  <tr>
    <th>Split</th>
    <th>Reports</th>
    <th>Patients</th>
    <th>Clusters</th>
    <th>Stage A Claims</th>
    <th>Claims / Rpt</th>
    <th>Src Words</th>
    <th>Tgt Words</th>
    <th>FRE (Src &rarr; Tgt)</th>
  </tr>
  <tr>
    <td><span class="code">train</span></td>
    <td>2,502</td>
    <td>2,502</td>
    <td>2,490</td>
    <td>12,113</td>
    <td>4.84</td>
    <td>42.21</td>
    <td>60.75</td>
    <td>24.27 &rarr; 68.60 (+44.33)</td>
  </tr>
  <tr>
    <td><span class="code">val</span></td>
    <td>313</td>
    <td>313</td>
    <td>312</td>
    <td>1,561</td>
    <td>4.99</td>
    <td>41.84</td>
    <td>60.51</td>
    <td>22.87 &rarr; 67.54 (+44.67)</td>
  </tr>
  <tr>
    <td><span class="code">test</span></td>
    <td>313</td>
    <td>313</td>
    <td>310</td>
    <td>1,504</td>
    <td>4.81</td>
    <td>43.11</td>
    <td>61.16</td>
    <td>24.12 &rarr; 67.49 (+43.37)</td>
  </tr>
  <tr>
    <td><span class="code">audited_50</span></td>
    <td>50</td>
    <td>50</td>
    <td>50</td>
    <td>256</td>
    <td>5.12</td>
    <td>&mdash;</td>
    <td>&mdash;</td>
    <td>19.32 &rarr; 65.91 (+46.59)</td>
  </tr>
</table>

<p>
  <b>Non-Circular Weak Supervision vs. Audited Subset:</b> Weakly supervised training targets (<span class="code">weak_supervision_v1</span>) were built from raw report sentences using a UMLS/RadLex plain-language lexicon and verified via AST inspection to never import <span class="code">src.claims</span>. In addition, 50 test reports (<span class="code">researcher_audited_50</span>, 10 per clinical complexity stratum) were manually rewritten into natural plain English for audited evaluation.
</p>

<h2>4. System Architecture and Methodology</h2>

<h3>4.1 Stage 0: Hybrid PDF/Image Ingestion, Local OCR, and Quality Gate</h3>
<p>
  For each page <i>p</i> of a magic-byte-validated document upload (<span class="code">.pdf, .jpg, .jpeg, .png, .txt</span>), <span class="code">HybridDocumentPipeline</span> computes substantive non-boilerplate native characters <i>C</i><sub>sub</sub>(<i>p</i>), raster image coverage ratio <i>R</i><sub>img</sub>(<i>p</i>), and font-encoding noise count <i>N</i><sub>cid</sub>(<i>p</i>), routing page <i>p</i> to 300/400 DPI local OCR if and only if:
</p>
<div class="equation">
  NeedsOCR(p) = force_ocr OR (C_sub(p) &lt; 60) OR (R_img(p) &gt;= 0.15 AND C_sub(p) &lt; 350) OR (N_cid(p) &gt;= 5)
</div>
<p>
  Pages routed to OCR undergo selective OpenCV preprocessing (grayscale normalization, &lt;900 px upscaling, deskewing for 2.2&deg; &le; |&theta;| &le; 15.0&deg;, and conditional CLAHE/denoising) followed by local ONNX <span class="code">RapidOCR</span> (<span class="code">PP-OCR</span>) with adaptive-threshold and optional <span class="code">pytesseract</span> fallback. To avoid horizontal compression inside the 3&times;48&times;320 CRNN recognizer, wide line boxes are split at the rightmost inter-word whitespace column run (&ge; max(6, &lfloor;0.17&middot;<i>h</i>&rfloor;) px) with 8 px border padding. <span class="code">parse_radiology_structure</span> separates clinical sections from headers and low-confidence signature scribbles, and <span class="code">assess_extraction_quality</span> enforces an <span class="code">HTTP 409</span> block whenever quality is classified as <span class="code">LOW</span>.
</p>

<h3>4.2 Stage A: Deterministic Clinical Claim Extraction</h3>
<p>
  <span class="code">extract_claims</span> segments <span class="code">FINDINGS</span>, <span class="code">IMPRESSION</span>, and <span class="code">RECOMMENDATIONS</span> into sentences and splits compound clauses at semicolons, contrastive conjunctions, and post-positive negation boundaries (<span class="code">without, with no, negative for</span>). Matched concepts emit structured 6-field <span class="code">ClinicalClaim</span> records (<span class="code">finding, canonical_finding, anatomical_location, polarity, certainty, severity, supporting_sentence, char_start, char_end, source_page</span>) using a localized modifier window (<span class="code">_local_modifier_segment</span>) to prevent cross-clause negation bleed.
</p>

<h3>4.3 Stage B: Controlled Seq2Seq Conditioning &amp; Multi-Domain Guard</h3>
<p>
  For in-domain chest radiographs (<span class="code">detect_clinical_domain(x) == "chest_xray"</span>), we compare four <span class="code">google/flan-t5-small</span> (76,961,152 trainable parameters) models trained under identical hyperparameters (4 epochs, effective batch size 16 via batch 4 &times; grad_accum 4, lr = 2&times;10<sup>&minus;4</sup>, FP32 on NVIDIA GTX 1650, beam search <span class="code">num_beams = 4</span>, <span class="code">no_repeat_ngram_size = 3</span>): (1) <span class="code">zero_shot_flan_t5</span>, (2) <span class="code">baseline_ft_flan_t5</span> (report only, <span class="code">max_source_len = 512</span>), (3) <span class="code">ablation_findings_only_flan_t5</span> (report-first + finding names/locations only, <span class="code">max_source_len = 640</span>), and (4) <span class="code">proposed_claim_guided_flan_t5</span> (report-first + full claims including polarity, certainty, location, severity, <span class="code">max_source_len = 640</span>).
</p>
<p>
  For non-thoracic studies (<span class="code">sinus_ent, neuro, abdomen_pelvis, msk_spine, general</span>), our domain router (<span class="code">src/models/plain_english.py</span>) bypasses the chest-X-ray-only weights to prevent cross-organ hallucinations, removes scanner acquisition boilerplate, and translates findings into structured everyday English (<span class="code">Exam Overview, Overall Summary, Detailed Findings</span>).
</p>

<h3>4.4 Stage C: Independent Dual-Hypothesis NLI Verification &amp; Abstention</h3>
<p>
  Stage C (<span class="code">ClaimVerifier</span> backed by <span class="code">cross-encoder/nli-deberta-v3-small</span>) generates both a clinical hypothesis and an ontology-grounded plain-English hypothesis for each source claim and evaluates sentence- and clause-scoped entailment: matched claims with <span class="code">P_entail &ge; 0.55</span> (or paraphrase <span class="code">P_entail &ge; 0.72</span>) are marked <span class="code">preserved</span>; polarity inversions or <span class="code">P_contradict &ge; 0.55</span> become <span class="code">polarity_changed</span>; hedged claims rendered definite become <span class="code">certainty_changed</span>; unentailed target claims become <span class="code">unsupported</span>; and borderline cases (<span class="code">0.35 &le; P_entail &lt; 0.72</span>) abstain as <span class="code">inconclusive_human_review</span>.
</p>

<h2>5. Experimental Results</h2>

<p class="table-caption"><b>Table 2:</b> Stage B Fine-Tuning Convergence on NVIDIA GeForce GTX 1650 (FP32, 4 Epochs, 628 Steps).</p>
<table>
  <tr>
    <th>Model Variant</th>
    <th>Trainable Params</th>
    <th>Runtime (s)</th>
    <th>Final Train Loss</th>
    <th>Ep 1 Val</th>
    <th>Ep 2 Val</th>
    <th>Ep 3 Val</th>
    <th>Ep 4 Best Val Loss</th>
  </tr>
  <tr>
    <td><span class="code">baseline_ft_flan_t5</span></td>
    <td>76,961,152</td>
    <td>672.69</td>
    <td>1.5825</td>
    <td>0.2186</td>
    <td>0.1031</td>
    <td>0.0683</td>
    <td>0.0621</td>
  </tr>
  <tr>
    <td><span class="code">ablation_findings_only_flan_t5</span></td>
    <td>76,961,152</td>
    <td>764.57</td>
    <td>1.5232</td>
    <td>0.2029</td>
    <td>0.0927</td>
    <td>0.0617</td>
    <td>0.0560</td>
  </tr>
  <tr>
    <td><span class="code">proposed_claim_guided_flan_t5</span></td>
    <td>76,961,152</td>
    <td>959.65</td>
    <td>1.5334</td>
    <td>0.2086</td>
    <td>0.0927</td>
    <td>0.0614</td>
    <td><b>0.0551</b></td>
  </tr>
</table>

<p class="table-caption"><b>Table 3:</b> Held-Out Test Split Evaluation (<span class="code">test</span>, n = 313 Reports, 1,504 Source Claims).</p>
<table>
  <tr>
    <th>Model Configuration</th>
    <th>R-1</th>
    <th>R-2</th>
    <th>R-L</th>
    <th>BERTScore</th>
    <th>RG-F1 (Src/Ref)</th>
    <th>Claim Cov.</th>
    <th>Strict Pres.</th>
    <th>Pol. Pres.</th>
    <th>Unc. Pres.</th>
    <th>FRE (&Delta;)</th>
  </tr>
  <tr>
    <td><span class="code">zero_shot_flan_t5</span></td>
    <td>0.2240</td>
    <td>0.1577</td>
    <td>0.2199</td>
    <td>0.8670</td>
    <td>0.4139 / 0.2258</td>
    <td>0.6835</td>
    <td>0.3178</td>
    <td>0.5846</td>
    <td>0.5224</td>
    <td>2.19 (&minus;21.92)</td>
  </tr>
  <tr>
    <td><span class="code">baseline_ft_flan_t5</span></td>
    <td>0.9045</td>
    <td>0.8455</td>
    <td>0.8934</td>
    <td>0.9788</td>
    <td>0.5618 / <b>0.8759</b></td>
    <td><b>0.9987</b></td>
    <td><b>0.8338</b></td>
    <td>0.9194</td>
    <td><b>0.7455</b></td>
    <td><b>67.34</b> (+43.22)</td>
  </tr>
  <tr>
    <td><span class="code">ablation_findings_only_flan_t5</span></td>
    <td>0.9070</td>
    <td>0.8523</td>
    <td>0.8969</td>
    <td>0.9799</td>
    <td>0.5506 / 0.8641</td>
    <td>0.9980</td>
    <td>0.8185</td>
    <td>0.9174</td>
    <td>0.7273</td>
    <td>66.78 (+42.66)</td>
  </tr>
  <tr>
    <td><span class="code">proposed_claim_guided_flan_t5</span></td>
    <td><b>0.9075</b></td>
    <td><b>0.8562</b></td>
    <td><b>0.8989</b></td>
    <td><b>0.9807</b></td>
    <td><b>0.5629 / 0.8759</b></td>
    <td><b>0.9987</b></td>
    <td>0.8152</td>
    <td><b>0.9214</b></td>
    <td>0.6545</td>
    <td>66.83 (+42.71)</td>
  </tr>
</table>

<p class="table-caption"><b>Table 4:</b> Stage C Reliability &amp; Clinical Error Triage (<span class="code">test</span>, n = 313 Reports).</p>
<table>
  <tr>
    <th>Model</th>
    <th>Omission</th>
    <th>Contradict.</th>
    <th>Cert. Shift</th>
    <th>Unsup.</th>
    <th>Hard Err.</th>
    <th>Inconc.</th>
    <th>Flagged</th>
    <th>Clean</th>
  </tr>
  <tr>
    <td><span class="code">zero_shot_flan_t5</span></td>
    <td>0.3165 (476)</td>
    <td>0.2839 (427)</td>
    <td><b>0.0066</b> (10)</td>
    <td><b>0.0000</b> (0)</td>
    <td>245 (78.27%)</td>
    <td>30 (9.58%)</td>
    <td>275 (87.86%)</td>
    <td>38 (12.14%)</td>
  </tr>
  <tr>
    <td><span class="code">baseline_ft_flan_t5</span></td>
    <td><b>0.0013</b> (2)</td>
    <td>0.0805 (121)</td>
    <td>0.0073 (11)</td>
    <td>0.0163 (22)</td>
    <td><b>92 (29.39%)</b></td>
    <td>54 (17.25%)</td>
    <td><b>146 (46.65%)</b></td>
    <td><b>167 (53.35%)</b></td>
  </tr>
  <tr>
    <td><span class="code">ablation_findings_only_flan_t5</span></td>
    <td>0.0020 (3)</td>
    <td>0.0824 (124)</td>
    <td>0.0133 (20)</td>
    <td>0.0092 (12)</td>
    <td>106 (33.87%)</td>
    <td>45 (14.38%)</td>
    <td>151 (48.24%)</td>
    <td>162 (51.76%)</td>
  </tr>
  <tr>
    <td><span class="code">proposed_claim_guided_flan_t5</span></td>
    <td><b>0.0013</b> (2)</td>
    <td><b>0.0785 (118)</b></td>
    <td>0.0160 (24)</td>
    <td>0.0200 (26)</td>
    <td>110 (35.14%)</td>
    <td>48 (15.34%)</td>
    <td>158 (50.48%)</td>
    <td>155 (49.52%)</td>
  </tr>
</table>

{clinical_img_html}
{errors_img_html}

<p class="table-caption"><b>Table 5:</b> Stage C Verifier 250-Case Perturbation Stress Test vs. Surface Similarity Baselines.</p>
<table>
  <tr>
    <th>Verification Method</th>
    <th>TP</th>
    <th>FP</th>
    <th>TN</th>
    <th>FN</th>
    <th>Precision</th>
    <th>Recall</th>
    <th>F1</th>
    <th>Accuracy</th>
    <th>Specificity on Faithful</th>
  </tr>
  <tr>
    <td><b>Stage C Verifier (Claim + DeBERTa NLI)</b></td>
    <td>174</td>
    <td>16</td>
    <td>34</td>
    <td>26</td>
    <td><b>0.9158</b></td>
    <td>0.8700</td>
    <td><b>0.8923</b></td>
    <td><b>0.8320</b></td>
    <td><b>0.6800</b></td>
  </tr>
  <tr>
    <td>Surface Similarity Cutoff (<span class="code">sim &lt; 0.60</span>)</td>
    <td>200</td>
    <td>50</td>
    <td>0</td>
    <td>0</td>
    <td>0.8000</td>
    <td>1.0000</td>
    <td>0.8889</td>
    <td>0.8000</td>
    <td>0.0000</td>
  </tr>
  <tr>
    <td>Surface Similarity Cutoff (<span class="code">sim &lt; 0.25</span>)</td>
    <td>179</td>
    <td>45</td>
    <td>5</td>
    <td>21</td>
    <td>0.7991</td>
    <td>0.8950</td>
    <td>0.8443</td>
    <td>0.7360</td>
    <td>0.1000</td>
  </tr>
</table>

{stress_img_html}

<p class="table-caption"><b>Table 6:</b> Hybrid Document OCR Benchmark Across 8 Real and Synthetic Conditions.</p>
<table>
  <tr>
    <th>Benchmark Case</th>
    <th>Method / Engine</th>
    <th>Quality</th>
    <th>Mean Conf.</th>
    <th>CER (&darr;)</th>
    <th>WER (&darr;)</th>
    <th>Clinical Recall</th>
  </tr>
  <tr>
    <td><b>1. Real CT Sinus Scan (<span class="code">CT-Sinus-Without-Contrast.pdf</span>)</b></td>
    <td><span class="code">ocr (rapidocr_ppocr)</span></td>
    <td>medium</td>
    <td>0.8674</td>
    <td><b>0.0023</b></td>
    <td><b>0.0169</b></td>
    <td><b>9 / 9 (100%)</b></td>
  </tr>
  <tr>
    <td><b>2. Digital Native PDF (Measurements / Hedging)</b></td>
    <td><span class="code">native (native_pymupdf)</span></td>
    <td>high</td>
    <td>&mdash;</td>
    <td><b>0.0000</b></td>
    <td><b>0.0000</b></td>
    <td><b>4 / 4 (100%)</b></td>
  </tr>
  <tr>
    <td><b>3. Clean Scanned Image PDF</b></td>
    <td><span class="code">ocr (rapidocr_ppocr)</span></td>
    <td>high</td>
    <td>0.8700</td>
    <td>0.0043</td>
    <td>0.0571</td>
    <td>3 / 4 (75%)</td>
  </tr>
  <tr>
    <td><b>4. Multi-Page Scanned PDF (2 Pages)</b></td>
    <td><span class="code">ocr (rapidocr_ppocr)</span></td>
    <td>high</td>
    <td>0.8708</td>
    <td><b>0.0000</b></td>
    <td><b>0.0000</b></td>
    <td><b>3 / 3 (100%)</b></td>
  </tr>
  <tr>
    <td><b>5. Mixed Digital + Scanned Hybrid PDF (2 Pages)</b></td>
    <td><span class="code">hybrid (pymupdf + rapidocr)</span></td>
    <td>high</td>
    <td>0.8859</td>
    <td><b>0.0000</b></td>
    <td><b>0.0000</b></td>
    <td><b>3 / 3 (100%)</b></td>
  </tr>
  <tr>
    <td><b>6. Low-Resolution JPEG Photo (750&times;375 upscaled)</b></td>
    <td><span class="code">ocr (rapidocr_ppocr)</span></td>
    <td>medium</td>
    <td>0.8905</td>
    <td><b>0.0000</b></td>
    <td><b>0.0000</b></td>
    <td><b>2 / 2 (100%)</b></td>
  </tr>
  <tr>
    <td><b>7. Degraded Skewed (3.2&deg;) Noisy Low-Contrast PNG</b></td>
    <td><span class="code">ocr (rapidocr_ppocr)</span></td>
    <td>medium</td>
    <td>0.8818</td>
    <td><b>0.0000</b></td>
    <td><b>0.0000</b></td>
    <td><b>2 / 2 (100%)</b></td>
  </tr>
  <tr>
    <td><b>8. Blank Unreadable PDF Gate Check</b></td>
    <td><span class="code">ocr (none)</span></td>
    <td>low</td>
    <td>&mdash;</td>
    <td>&mdash;</td>
    <td>&mdash;</td>
    <td><span class="code">blocked = true</span></td>
  </tr>
</table>

<h2>6. Discussion, Limitations, and Conclusion</h2>
<p>
  <b>Hypothesis Verdicts:</b> (1) <b>H1 &amp; H3 (Partially Supported / Mixed):</b> Claim-guided fine-tuning achieves the lowest validation loss (0.0551), highest ROUGE-L (0.8989), highest BERTScore F1 (0.9807), highest RadGraph-schema F1 against source reports (0.5629 on <span class="code">test</span>, 0.5198 on <span class="code">audited_50</span>), and lowest contradiction rate (0.0785), while tying baseline fine-tuning at 99.87% claim coverage. (2) <b>H2 (Supported on Polarity, Refuted on Uncertainty):</b> While explicit claim conditioning yields the highest polarity preservation (0.9214), doubling encoder prompt length with structured claim lists dilutes attention over subtle hedging phrases in a 77M-parameter encoder (0.6545 vs. 0.7455 on <span class="code">baseline_ft_flan_t5</span>). (3) <b>H4 (Strongly Supported):</b> Because 46.65%&ndash;50.48% of held-out test reports across all fine-tuned 77M variants still exhibit at least one clinical discrepancy or low-entailment ambiguity, input-side conditioning alone cannot guarantee clinical safety. Stage C detects 84%&ndash;88% of clinical perturbations while reducing false alarms on faithful rewrites by 68 percentage points relative to <span class="code">sim &lt; 0.60</span>.
</p>
<p>
  <b>Limitations:</b> Training targets rely on rule-based UMLS/RadLex weak supervision, <span class="code">researcher_audited_50</span> was audited by researchers rather than board-certified radiologists, and neural seq2seq weights are currently trained on chest radiographs (with non-chest modalities handled by the deterministic domain-guarded translator). ClaimPreserve is an experimental research system and never substitutes for physician interpretation.
</p>
<p>
  <b>Conclusion:</b> ClaimPreserve demonstrates that trustworthy patient-facing radiology simplification requires an integrated safety loop combining hybrid OCR quality gating, atomic claim extraction, domain-guarded plain-English generation, and independent, abstention-capable NLI verification.
</p>

<h2>References</h2>
<ol>
  <li>Attal, K., Ondov, B., &amp; Demner-Fushman, D. (2023). A dataset for plain language adaptation of biomedical abstracts (PLABA). <i>Scientific Data</i>, 10(1), 497.</li>
  <li>Basu, C., et al. (2023). Med-EASi: Finely annotated dataset and models for controllable simplification of medical texts. <i>AAAI 2023</i>.</li>
  <li>Chung, H. W., et al. (2024). Scaling instruction-finetuned language models (FLAN-T5). <i>JMLR</i>, 25(70), 1&ndash;53.</li>
  <li>Delbrouck, J.-B., et al. (2022). Improving the factual correctness of radiology report generation with semantic rewards (F1-RadGraph). <i>Findings of EMNLP 2022</i>.</li>
  <li>Delbrouck, J.-B., et al. (2024). RadGraph-XL: A large-scale expert-annotated dataset for entity and relation extraction from radiology reports. <i>Findings of ACL 2024</i>.</li>
  <li>Demner-Fushman, D., et al. (2016). Preparing a collection of radiology examinations for distribution and retrieval (IU X-Ray / OpenI). <i>JAMIA</i>, 23(2), 304&ndash;310.</li>
  <li>Devaraj, A., et al. (2021). Paragraph-level simplification of medical texts. <i>NAACL-HLT 2021</i>.</li>
  <li>Guo, Y., et al. (2024). Retrieval augmentation of large language models for lay language generation (CELLS). <i>Journal of Biomedical Informatics</i>, 149, 104580.</li>
  <li>Jain, S., et al. (2021). RadGraph: Extracting clinical entities and relations from radiology reports. <i>NeurIPS 2021</i>.</li>
  <li>Jeblick, K., et al. (2023). ChatGPT makes medicine easy to swallow: An exploratory case study on simplified radiology reports. <i>European Radiology</i>, 34, 2817&ndash;2825.</li>
  <li>Laban, P., et al. (2022). SummaC: Re-visiting NLI-based models for inconsistency detection in summarization. <i>TACL</i>, 10, 163&ndash;177.</li>
  <li>Lyu, Q., et al. (2023). Translating radiology reports into plain language using ChatGPT and GPT-4 with prompt learning. <i>VCIBA</i>, 6(1), 9.</li>
  <li>Min, S., et al. (2023). FActScore: Fine-grained atomic evaluation of factual precision in long form text generation. <i>EMNLP 2023</i>.</li>
  <li>Ostmeier, S., et al. (2024). GREEN: Generative radiology report evaluation and error notation. <i>Findings of EMNLP 2024</i>.</li>
  <li>Smit, A., et al. (2020). Combining automatic labelers and expert annotations for accurate radiology report labeling using BERT (CheXbert). <i>EMNLP 2020</i>.</li>
  <li>You, Z., &amp; Guo, Y. (2025). PlainQAFact: Factuality evaluation for biomedical plain language adaptation. <i>ACL / BioNLP</i>.</li>
  <li>Zha, Y., et al. (2023). AlignScore: Evaluating factual consistency with a unified alignment function. <i>ACL 2023</i>.</li>
</ol>

</body>
</html>
"""


def generate_pdf() -> Path:
    import io

    html = build_html()
    mediabox = fitz.paper_rect("letter")
    where = mediabox + (42, 46, -42, -46)

    story = fitz.Story(html=html)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)

    more = True
    while more:
        device = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
    writer.close()

    # Stamp running header and page numbers cleanly in memory
    doc = fitz.open("pdf", buf.getvalue())
    total = len(doc)
    for idx, page in enumerate(doc):
        pno = idx + 1
        if pno > 1:
            page.insert_text(
                (42, 28),
                "ClaimPreserve: Explainable Radiology Report Simplification & Independent NLI Verification",
                fontsize=8,
                fontname="tiit",
                color=(0.35, 0.4, 0.45),
            )
        page.insert_text(
            (mediabox.width / 2 - 22, mediabox.height - 24),
            f"Page {pno} of {total}",
            fontsize=8.5,
            fontname="tiro",
            color=(0.3, 0.35, 0.4),
        )
    pdf_bytes = doc.tobytes(garbage=4, deflate=True)
    doc.close()

    tmp_out = OUTPUT_PDF.with_suffix(".tmp.pdf")
    if tmp_out.exists():
        tmp_out.unlink()
    OUTPUT_PDF.write_bytes(pdf_bytes)
    print(f"Generated research paper PDF: {OUTPUT_PDF} ({total} pages, {len(pdf_bytes)} bytes)")
    return OUTPUT_PDF


if __name__ == "__main__":
    generate_pdf()
