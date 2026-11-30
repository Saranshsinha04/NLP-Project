"""Generate the publication-grade ClaimPreserve scientific research paper PDF, LaTeX, and Markdown.

Produces synchronized academic deliverables using PyMuPDF (`fitz.Story` + in-memory
`DocumentWriter` on A4 geometry with booktabs rules, numbered display equations,
algorithms, 6 verified PNG figures, 13 experimental tables, and 25 IEEE references):
  1. `docs/ClaimPreserve_Complete_Scientific_Report.pdf`
  2. `docs/Final_Research_Paper.pdf`
  3. `docs/ClaimPreserve_Scientific_Research_Paper.tex`
  4. `docs/ClaimPreserve_Complete_Scientific_Report.md`
"""

from __future__ import annotations

import base64
import html
import io
import re
import sys
from pathlib import Path

import pymupdf as fitz

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from paper_content import (  # noqa: E402
    ABSTRACT_PARAGRAPHS,
    IEEE_REFERENCES,
    KEYWORDS,
    PAPER_AFFILIATION,
    PAPER_AUTHORS,
    PAPER_SHORT_TITLE,
    PAPER_TITLE,
    TABLE_1_HYPOTHESES,
    TABLE_2_LITERATURE,
    TABLE_3_DATASET,
    TABLE_4_ENV,
    TABLE_5_TRAINING,
    TABLE_6_TEST_TEXT,
    TABLE_7_TEST_CLINICAL,
    TABLE_8_AUDITED,
    TABLE_9_STRESS_OVERALL,
    TABLE_10_STRESS_CONDITION,
    TABLE_11_OCR,
    TABLE_12_VERDICTS,
    TABLE_13_SOFTWARE,
)


FIGURES_DIR = PROJECT_ROOT / "results" / "phase4" / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"
OUTPUT_PDF_PRIMARY = DOCS_DIR / "ClaimPreserve_Complete_Scientific_Report.pdf"
OUTPUT_PDF_FINAL = DOCS_DIR / "Final_Research_Paper.pdf"
OUTPUT_TEX = DOCS_DIR / "ClaimPreserve_Scientific_Research_Paper.tex"
OUTPUT_MD = DOCS_DIR / "ClaimPreserve_Complete_Scientific_Report.md"


def _img_data_uri(filename: str) -> str:
    path = FIGURES_DIR / filename
    if not path.is_file():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _esc(text: str) -> str:
    return (
        html.escape(text, quote=False)
        .replace("->", "&rarr;")
        .replace(">=", "&ge;")
        .replace("<=", "&le;")
        .replace("↑", "&uarr;")
        .replace("↓", "&darr;")
        .replace("→", "&rarr;")
    )


def _render_table(
    table_data: dict[str, object],
    compact: bool = False,
    page_break: bool = False,
) -> str:
    caption = _esc(str(table_data["caption"]))
    headers = list(table_data["headers"])  # type: ignore[arg-type]
    rows = list(table_data["rows"])  # type: ignore[arg-type]

    cls = "data-table compact-table" if compact else "data-table"
    pb = '<div class="page-break"></div>\n' if page_break else ""
    parts = [
        f'{pb}<div class="keep-together">',
        f'<p class="table-caption"><b>{caption.split(":", 1)[0]}:</b>{caption.split(":", 1)[1]}</p>',
        f'<table class="{cls}">',
        "<tr>" + "".join(f"<th>{_esc(str(h))}</th>" for h in headers) + "</tr>",
    ]
    for idx, row in enumerate(rows):
        row_cls = ' class="last-row"' if idx == len(rows) - 1 else ""
        cells = "".join(
            f"<td><b>{_esc(str(cell))}</b></td>" if c_idx == 0 else f"<td>{_esc(str(cell))}</td>"
            for c_idx, cell in enumerate(row)
        )
        parts.append(f"<tr{row_cls}>{cells}</tr>")
    parts.extend(["</table>", "</div>"])
    return "\n".join(parts)


def _render_figure(filename: str, caption_title: str, caption_body: str, width: int = 445) -> str:
    uri = _img_data_uri(filename)
    if not uri:
        return ""
    return (
        '<div class="figure keep-together">'
        f'<img src="{uri}" width="{width}"/>'
        f'<p class="fig-caption"><b>{caption_title}:</b> {caption_body}</p>'
        "</div>"
    )


def _render_eq(formula_html: str, eq_num: int) -> str:
    return (
        '<table class="eq-table">'
        f'<tr><td class="eq-math">{formula_html}</td>'
        f'<td class="eq-num">({eq_num})</td></tr>'
        "</table>"
    )


def _render_algo(title: str, inputs: str, outputs: str, lines: list[str]) -> str:
    steps = "\n".join(f'<div class="algo-line">{ln}</div>' for ln in lines)
    return (
        '<div class="algo-box keep-together">'
        f'<div class="algo-hdr">{title}</div>'
        f'<div class="algo-io"><b>Input:</b> {inputs}<br/><b>Output:</b> {outputs}</div>'
        f'<div class="algo-body">{steps}</div>'
        "</div>"
    )


def _build_body_sections_html() -> str:
    fig1 = _render_figure(
        "system_architecture_pipeline.png",
        "Figure 1",
        "ClaimPreserve four-stage processing pipeline spanning Stage 0 hybrid PDF/OCR extraction "
        "and HTTP 409 quality gating, Stage A atomic claim extraction, Stage B cross-organ domain "
        "routing and FLAN-T5 simplification, and Stage C independent DeBERTa-v3 NLI abstention.",
        width=415,
    )
    fig2 = _render_figure(
        "dataset_deduplication_workflow.png",
        "Figure 2",
        "Indiana University OpenI dataset curation, exact SHA-256 deduplication (3,927 to 3,128 "
        "reports), word 3-gram Jaccard plus patient Union-Find clustering (3,112 clusters), and "
        "zero-leakage split construction yielding train, validation, test, and audited_50 sets.",
        width=400,
    )
    fig3 = _render_figure(
        "model_comparison_clinical.png",
        "Figure 3",
        "Held-out test split (n = 313 reports, 1,504 source claims) comparison of RadGraph-schema F1, "
        "claim coverage, strict preservation, polarity preservation, and uncertainty preservation "
        "across zero-shot, baseline fine-tuned, findings-only ablation, and claim-guided FLAN-T5.",
        width=435,
    )
    fig4 = _render_figure(
        "reliability_error_rates.png",
        "Figure 4",
        "Stage C clinical error rates on held-out test reports (n = 313), illustrating omission, "
        "contradiction, certainty shift, and unsupported claim rates across the four generative arms.",
        width=435,
    )
    fig5 = _render_figure(
        "model_comparison_text_and_readability.png",
        "Figure 5",
        "Stratified researcher-audited evaluation subset (n = 50, 256 source claims) comparing "
        "ROUGE-L, BERTScore F1, and normalized Flesch Reading Ease across model variants.",
        width=435,
    )
    fig6 = _render_figure(
        "stage_c_stress_test_comparison.png",
        "Figure 6",
        "Stage C verifier (Claim + DeBERTa-v3 NLI) versus lexical surface-similarity cutoffs "
        "(< 0.60 and < 0.25) across 250 paired stress-test cases spanning faithful paraphrases and "
        "four clinical perturbation categories.",
        width=405,
    )

    eq1 = _render_eq(
        "NeedsOCR(<i>p</i>) &nbsp;=&nbsp; force_ocr &nbsp;<i>or</i>&nbsp; "
        "(<i>C</i><sub>sub</sub>(<i>p</i>) &lt; 60) &nbsp;<i>or</i>&nbsp; "
        "(<i>R</i><sub>img</sub>(<i>p</i>) &ge; 0.15 &nbsp;<i>and</i>&nbsp; "
        "<i>C</i><sub>sub</sub>(<i>p</i>) &lt; 350) &nbsp;<i>or</i>&nbsp; "
        "(<i>N</i><sub>cid</sub>(<i>p</i>) &ge; 5)",
        1,
    )
    eq2 = _render_eq(
        "<i>R</i><sub>img</sub>(<i>p</i>) &nbsp;=&nbsp; min(1.0, &nbsp;"
        "(&Sigma;<sub><i>r</i> &isin; Boxes(<i>p</i>)</sub> Area(<i>r</i>)) / Area(Page<sub><i>p</i></sub>))",
        2,
    )
    eq3 = _render_eq(
        "<i>W</i><sub>max</sub>(<i>h</i>) &nbsp;=&nbsp; max(280, &nbsp;min(360, &nbsp;&lfloor;7.6 &middot; <i>h</i>&rfloor;)), "
        "&nbsp;&nbsp;&nbsp;&nbsp; "
        "<i>g</i><sub>min</sub>(<i>h</i>) &nbsp;=&nbsp; max(6, &nbsp;&lfloor;0.17 &middot; <i>h</i>&rfloor;)",
        3,
    )
    eq4 = _render_eq(
        "<i>J</i>(<i>S</i><sub>3</sub>(<i>A</i>), <i>S</i><sub>3</sub>(<i>B</i>)) &nbsp;=&nbsp; "
        "|<i>S</i><sub>3</sub>(<i>A</i>) &cap; <i>S</i><sub>3</sub>(<i>B</i>)| / "
        "|<i>S</i><sub>3</sub>(<i>A</i>) &cup; <i>S</i><sub>3</sub>(<i>B</i>)| &nbsp;&ge;&nbsp; 0.90, "
        "&nbsp;&nbsp;&nbsp; subject to &nbsp; "
        "min(|<i>T</i><sub><i>A</i></sub>|, |<i>T</i><sub><i>B</i></sub>|) / "
        "max(|<i>T</i><sub><i>A</i></sub>|, |<i>T</i><sub><i>B</i></sub>|) &ge; 0.90",
        4,
    )
    eq5 = _render_eq(
        "<i>W</i><sub>local</sub>(<i>u</i>, [<i>s</i><sub><i>m</i></sub>, <i>e</i><sub><i>m</i></sub>]) &nbsp;=&nbsp; "
        "<i>u</i>[<i>b</i><sub>left</sub> : <i>b</i><sub>right</sub>], "
        "&nbsp;&nbsp; <i>b</i><sub>left</sub> = max{<i>k</i> &le; <i>s</i><sub><i>m</i></sub> : <i>k</i> &isin; &Beta;(<i>u</i>)}, "
        "&nbsp; <i>b</i><sub>right</sub> = min{<i>k</i> &ge; <i>e</i><sub><i>m</i></sub> : <i>k</i> &isin; &Beta;(<i>u</i>)}",
        5,
    )
    eq6 = _render_eq(
        "<i>L</i><sub>seq</sub>(&theta;; <i>X</i>, <i>C</i>, <i>Y</i>) &nbsp;=&nbsp; "
        "&minus; &Sigma;<sub><i>t</i>=1..|<i>Y</i>|</sub> log <i>P</i><sub>&theta;</sub>("
        "<i>y</i><sub><i>t</i></sub> &mid; <i>y</i><sub>&lt;<i>t</i></sub>, &Pi;(<i>X</i>, <i>C</i>))",
        6,
    )
    eq7 = _render_eq(
        "<i>s</i><sub>dual</sub>(<i>p</i>, <i>c</i>) &nbsp;=&nbsp; "
        "argmax<sub><i>h</i> &isin; {<i>h</i><sub>clin</sub>(<i>c</i>), <i>h</i><sub>plain</sub>(<i>c</i>)}</sub> "
        "[ <i>P</i><sub>ent</sub>(<i>p</i>, <i>h</i>) &minus; <i>P</i><sub>con</sub>(<i>p</i>, <i>h</i>) ] "
        "&nbsp;&nbsp; (subject to contradiction override if max <i>P</i><sub>con</sub> &ge; &tau;<sub>con</sub>)",
        7,
    )
    eq8 = _render_eq(
        "<i>S</i><sub>surf</sub>(<i>u</i>, <i>v</i>) &nbsp;=&nbsp; "
        "0.5 &middot; (|<i>W</i>(<i>u</i>) &cap; <i>W</i>(<i>v</i>)| / max(1, |<i>W</i>(<i>u</i>) &cup; <i>W</i>(<i>v</i>)|)) "
        "&nbsp;+&nbsp; 0.5 &middot; GestaltRatio(<i>u</i>, <i>v</i>)",
        8,
    )
    eq9 = _render_eq(
        "CER(<i>H</i>, <i>R</i>) &nbsp;=&nbsp; <i>D</i><sub>char</sub>(<i>H</i>, <i>R</i>) / |<i>R</i><sub>char</sub>|, "
        "&nbsp;&nbsp;&nbsp;&nbsp; "
        "WER(<i>H</i>, <i>R</i>) &nbsp;=&nbsp; <i>D</i><sub>word</sub>(<i>H</i>, <i>R</i>) / |<i>R</i><sub>word</sub>|",
        9,
    )
    eq10 = _render_eq(
        "FRE &nbsp;=&nbsp; 206.835 &nbsp;&minus;&nbsp; 1.015 &middot; (<i>W</i> / <i>S</i>) "
        "&nbsp;&minus;&nbsp; 84.6 &middot; (Syl / <i>W</i>)",
        10,
    )
    eq11 = _render_eq(
        "F1<sub>RG-Schema</sub> &nbsp;=&nbsp; 2 &middot; <i>P</i><sub>T</sub> &middot; <i>R</i><sub>T</sub> "
        "/ (<i>P</i><sub>T</sub> + <i>R</i><sub>T</sub>), "
        "&nbsp;&nbsp;&nbsp; over &nbsp; "
        "<i>T</i> = (canonical_finding, location, OBS-DP | OBS-DA | OBS-U)",
        11,
    )
    eq12 = _render_eq(
        "ClaimCov &nbsp;=&nbsp; 1 &minus; (<i>N</i><sub>miss</sub> / <i>N</i><sub>src</sub>), "
        "&nbsp;&nbsp;&nbsp;&nbsp; "
        "StrictPres &nbsp;=&nbsp; <i>N</i><sub>pres</sub> / <i>N</i><sub>src</sub>, "
        "&nbsp;&nbsp;&nbsp;&nbsp; "
        "PolPres &nbsp;=&nbsp; (<i>N</i><sub>src</sub> &minus; <i>N</i><sub>miss</sub> &minus; <i>N</i><sub>pol</sub>) "
        "/ (<i>N</i><sub>src</sub> &minus; <i>N</i><sub>miss</sub>)",
        12,
    )
    eq13 = _render_eq(
        "ContradictRate &nbsp;=&nbsp; <i>N</i><sub>pol</sub> / <i>N</i><sub>src</sub>, "
        "&nbsp;&nbsp;&nbsp;&nbsp; "
        "CertShiftRate &nbsp;=&nbsp; <i>N</i><sub>cert</sub> / <i>N</i><sub>src</sub>, "
        "&nbsp;&nbsp;&nbsp;&nbsp; "
        "UnsupRate &nbsp;=&nbsp; <i>N</i><sub>unsup</sub> / <i>N</i><sub>gen</sub>",
        13,
    )
    eq14 = _render_eq(
        "Precision &nbsp;=&nbsp; TP / (TP + FP), "
        "&nbsp;&nbsp;&nbsp; Recall &nbsp;=&nbsp; TP / (TP + FN), "
        "&nbsp;&nbsp;&nbsp; Specificity<sub>faithful</sub> &nbsp;=&nbsp; TN / (TN + FP)",
        14,
    )

    algo1 = _render_algo(
        "Algorithm 1: Stage A Deterministic Atomic Clinical Claim Extraction and Traceability",
        "Raw radiology or simplified report text X; ontology FINDING_ONTOLOGY (52 keys); section exclusion set S_excl.",
        "Ordered list of verified 6-field ClinicalClaim tuples C with exact character spans.",
        [
            "1: Segment X into (sec_name, sec_start, sec_end) spans via radiology section header regex.",
            "2: Skip any span where sec_name in {EXAM, INDICATION, COMPARISON, TECHNIQUE, PROCEDURE, HISTORY}.",
            "3: For each remaining clinical span, tokenize sentences while preserving exact offsets [char_start, char_end].",
            "4: Split each sentence into assertion-homogeneous clauses at semicolons, contrastive discourse markers, and 'without / with no / negative for' boundaries.",
            "5: Match longest-first finding patterns over each clause while disallowing overlapping character spans.",
            "6: For each matched finding: evaluate UNCERTAIN_PATTERNS first; mask pseudo-negation phrases ('cannot be excluded'); evaluate NEGATION_PATTERNS on the masked clause to resolve (polarity, certainty).",
            "7: Slice local modifier phrase W_local around [m_start, m_end] to extract anatomical_location (31 patterns) and severity (11 patterns), applying cardiac/pulmonary disambiguation rules.",
            "8: Deduplicate on signature (canonical_key, location, polarity, certainty, severity) and emit ClinicalClaim tuple.",
        ],
    )

    algo2 = _render_algo(
        "Algorithm 2: Stage C Dual-Hypothesis NLI Verification, Negative-List Guard, and Abstention",
        "Source report X, candidate simplified text Y, DeBERTa-v3 NLI scorer M_NLI, thresholds tau_ent=0.55, tau_con=0.55, tau_para=0.72, tau_floor=0.35.",
        "Audited VerificationReport with per-claim statuses, unsupported list, summary metrics, and needs_human_review flag.",
        [
            "1: Extract C_src = extract_claims(X) and C_simp = extract_claims(Y); split Y into sentence spans S_simp.",
            "2: For each claim c in C_src: look up ontology-matched candidates in C_simp.",
            "3: If candidates exist: select best candidate maximizing (polarity match, certainty tier match, location match); score both full sentence and isolated matching clause under dual hypotheses {h_clin(c), h_plain(c)}.",
            "4: If both claim & output polarities are negative inside a comma-enumerated negative list but P_con >= 0.55: evaluate symmetric positive hypothesis; rescue to 'preserved' only if P_pos_ent < 0.45 and (P_pos_con >= 0.65 or P_neg_ent >= 0.45).",
            "5: Else classify claim mismatch: 'polarity_changed' if polarity mismatch or P_con >= 0.55; 'certainty_changed' if certainty tier mismatch; 'preserved' if P_ent >= 0.55 and P_con < 0.35; otherwise 'inconclusive_human_review'.",
            "6: If no ontology candidate exists: score c against all sentences S_simp; assign 'preserved' (P_ent >= 0.72, P_con < 0.20), 'polarity_changed' (P_con >= 0.55, P_ent < 0.55), 'inconclusive_human_review' (P_ent >= 0.35), else 'missing'.",
            "7: Reverse hallucination check: verify every c_gen in C_simp whose canonical finding is absent from C_src against S_src; flag unentailed claims as 'unsupported' or 'inconclusive_human_review'.",
            "8: Compute coverage/error rates and enforce needs_human_review = True iff any non-preserved status exists.",
        ],
    )

    refs_html = "\n".join(
        f'<tr><td class="ref-num">{num}</td><td class="ref-text">{body}</td></tr>'
        for num, body in IEEE_REFERENCES
    )

    sections: list[str] = []

    # =========================================================================
    # SECTION 1: INTRODUCTION
    # =========================================================================
    sections.append(
        f"""
<h2>1. Introduction</h2>

<h3>1.1 Background and Clinical Context</h3>
<p>
  Diagnostic radiology reports constitute the definitive textual record interpreting medical imaging
  studies such as chest radiographs, computed tomography (CT) scans, and magnetic resonance imaging
  (MRI) examinations. Historically authored by board-certified radiologists for referring clinicians,
  these documents prioritize diagnostic brevity, medico-legal precision, and exhaustive anatomic
  accounting over lay comprehensibility. Following the implementation of electronic health record
  transparency mandates—most prominently the Open Notes and information-blocking provisions of the
  United States 21st Century Cures Act—health systems routinely release finalized radiology reports
  directly into patient portals immediately upon signature, often hours or days before an ordering
  physician can counsel the patient.
</p>
<p>
  When patients encounter unedited imaging prose independently, acute comprehension barriers frequently
  trigger confusion, distress, and unscheduled clinical telephone traffic [10], [13]. Routine
  clinical phrases such as <i>"bibasilar subsegmental atelectasis,"</i> <i>"mild enlargement of the
  cardiomediastinal silhouette,"</i> <i>"hiatus semilunaris,"</i> or <i>"no acute radiographic
  cardiopulmonary process"</i> convey unambiguous clinical reassurance or mild chronic states to a
  physician, yet sound ominous or incomprehensible to lay readers. Conversely, subtle probabilistic
  hedging—such as <i>"focal opacity cannot exclude early infectious infiltrate"</i>—carries critical
  follow-up obligations that overly casual paraphrasing can dangerously obscure.
</p>

<h3>1.2 Problem Statement and Clinical Communication Hazards</h3>
<p>
  Deploying neural text simplification or general-purpose sequence-to-sequence models on diagnostic
  radiology text introduces three high-consequence safety hazards that preclude unverified end-to-end
  automation:
</p>
<p>
  First, <b>omission and modifier erosion</b> occur when abstractive models compress multi-sentence
  <i>FINDINGS</i> and <i>IMPRESSION</i> sections by discarding secondary observations, unilateral
  laterality markers (<i>"left lower lobe"</i> versus <i>"right apex"</i>), or severity gradations
  (<i>"minimal," "mild," "moderate"</i>). In radiology, dropping a secondary nodule or omitting an
  implanted support device fundamentally alters clinical follow-up.
</p>
<p>
  Second, <b>polarity inversion and certainty distortion</b> arise from radiology's exceptionally high
  density of negated observations and nuanced epistemic hedging. Because a typical chest radiograph
  report lists four to eight pertinent negatives alongside one or two positive abnormalities,
  misattaching a negation cue across a comma or dropping a single negative particle (<i>"no," "without,"
  "negative for"</i>) transforms a reassuring finding (<i>"no pleural effusion"</i>) into a fabricated
  emergency (<i>"fluid around the lungs"</i>). Equally hazardous is uncertainty escalation, wherein
  probabilistic language (<i>"may represent," "cannot be excluded"</i>) is rewritten as an unqualified
  definitive diagnosis.
</p>
<p>
  Third, <b>cross-domain hallucination and input degradation</b> emerge when systems are evaluated on
  authentic patient-uploaded documents rather than pristine research datasets. Compact models fine-tuned
  solely on chest radiographs hallucinate thoracic organs—rewriting <i>"paranasal sinuses"</i> or
  <i>"nasal septum"</i> as <i>"lungs"</i> or <i>"main chest artery"</i>—if invoked without modality
  routing. Simultaneously, real patient uploads arrive as scanned PDFs or smartphone photographs marred
  by institutional headers, acquisition protocol boilerplate, tilt, low DPI, and scanner noise.
</p>

<h3>1.3 Research Motivation and the Verification Fallacy</h3>
<p>
  A central methodological deficiency in automated medical text simplification is reliance on surface
  lexical overlap metrics—such as ROUGE [21], BLEU, or superficial token similarity—and even dense
  contextual embeddings such as BERTScore [22] as proxies for factual safety. This reliance creates a
  dangerous <b>verification fallacy</b>. Successful plain-language translation deliberately replaces
  low-frequency Latinate terminology with consumer paraphrases (for instance, rewriting
  <i>"cardiomegaly"</i> as <i>"an enlarged heart"</i> or <i>"patent ostia"</i> as <i>"open sinus
  drainage openings"</i>), which severely depresses surface lexical similarity. Indeed, across 50
  faithful reference translations examined in our stress test, mean surface similarity between source
  reports and accurate lay explanations is merely <b>0.1666</b>. Conversely, a catastrophic failure
  deleting the single word <i>"no"</i> leaves lexical ROUGE-1 above 0.90 while inverting medical reality.
  Safe clinical NLP therefore requires separating <i>fluency and readability optimization</i> from
  <i>structured atomic factuality auditing</i> backed by explicit abstention when verification fails.
</p>

<h3>1.4 Research Objectives, Questions, and Falsifiable Hypotheses</h3>
<p>
  To establish empirical clarity without commercial cloud APIs or unverified generative wrappers, this
  research pursues four concrete objectives: (1) construct a leak-free, cluster-deduplicated radiology
  benchmark from OpenI XML examinations [6]; (2) design a deterministic atomic clinical claim
  representation serving both generative conditioning and post-hoc auditing; (3) conduct a strictly
  controlled four-arm ablation isolating the causal impact of claim conditioning and attribute tagging
  in compact sequence-to-sequence models (`FLAN-T5-Small`) [3]; and (4) engineer and benchmark an
  end-to-end offline safety stack spanning hybrid ONNX OCR (`RapidOCR`) [24], cross-organ domain
  guarding, and dual-hypothesis `DeBERTa-v3` NLI verification [23] with human-review abstention.
</p>
<p>
  We formalize our investigation around three operational research questions:
  <b>RQ1 (Claim Conditioning):</b> Does explicitly conditioning a fine-tuned encoder–decoder generator
  on structured atomic clinical claims improve claim coverage, reduce omissions, and elevate structural
  entity-relation alignment relative to conventional unconditioned fine-tuning under identical patient
  splits?
  <b>RQ2 (Polarity and Uncertainty Fidelity):</b> Do explicit polarity and certainty conditioning tags
  preserve pertinent negatives and hedged findings better than unconditioned fine-tuning and a
  findings-only checklist ablation?
  <b>RQ3 (Independent Verification and Abstention):</b> Can an independent claim-level NLI verifier
  detect polarity flips, certainty shifts, omissions, and hallucinations while maintaining substantially
  higher specificity on faithful paraphrases than lexical similarity cutoffs?
  Table 1 specifies the four falsifiable hypotheses (<span class="code">H1–H4</span>) tested in this study.
</p>

{_render_table(TABLE_1_HYPOTHESES, page_break=True)}

<h3>1.5 Scope and Summary of Research Contributions</h3>
<p>
  In strict adherence to scientific transparency, ClaimPreserve does not claim isolated novelty for
  standardized building blocks such as sequence-to-sequence transformers, clinical assertion rules, or
  NLI cross-encoders. Rather, the research contribution lies in the unified architectural synthesis and
  honest empirical testing across an end-to-end clinical pipeline: (1) a <b>dual-role 6-field atomic
  claim representation</b> connecting Stage B prompt conditioning, Stage C claim verification, and
  page/character-offset explainability across 52 canonical findings; (2) a <b>rigorous negative empirical
  finding</b> demonstrating that on a 77M-parameter `FLAN-T5-Small` backbone, claim-augmented input
  prompts marginally improve ROUGE-L (`0.8989`) and BERTScore (`0.9807`) while degrading matched
  uncertainty preservation (`0.6545` vs. `0.7455`) due to encoder prompt dilution and upstream extractor
  noise—proving empirically why post-hoc NLI verification cannot be replaced by prompt engineering;
  (3) an <b>adversarial 250-case stress test</b> quantifying a 58–68 percentage-point specificity gain
  over lexical similarity gates (`68.00%` vs. `0.00%–10.00%`); and (4) a <b>production-ready local
  safety pipeline</b> integrating page-level hybrid OCR with an `HTTP 409` fail-closed quality gate,
  cross-organ domain routing verified on real paranasal sinus CT PDFs (`CER = 0.0023`, `13/13` Stage C
  preservation), and ephemeral zero-database PHI storage.
</p>
"""
    )

    # =========================================================================
    # SECTION 2: LITERATURE REVIEW AND CRITICAL GAP ANALYSIS
    # =========================================================================
    sections.append(
        f"""
<h2>2. Literature Review and Critical Gap Analysis</h2>

<h3>2.1 Linguistic Structure and Telegraphic Syntax of Diagnostic Radiology Reports</h3>
<p>
  Diagnostic radiology reporting follows an institutionalized discourse macro-structure typically
  partitioned into administrative/acquisition metadata (<i>EXAM</i>, <i>INDICATION</i>, <i>COMPARISON</i>,
  <i>TECHNIQUE</i> or <i>PROCEDURE</i>) followed by descriptive observations (<i>FINDINGS</i>) and
  synthesized diagnostic conclusions (<i>IMPRESSION</i>) [6], [11]. Unlike biomedical journal abstracts
  that employ complete academic prose, radiology reports rely heavily on telegraphic nominalizations,
  elided copular verbs (e.g., <i>"Heart size normal," "No acute cardiopulmonary process"</i>), dense
  coordinated negative lists (<i>"No focal consolidation, pleural effusion, or pneumothorax"</i>), and
  domain-specific epistemic modifiers calibrated by radiologists to convey diagnostic probability [19],
  [20]. Because clinically normal reports list numerous negative assertions by convention, negation
  identification algorithms initialized by Chapman et al. with NegEx [19] demonstrated that fixed-window
  negation matching breaks frequently on pseudo-negations (e.g., <i>"cannot be excluded"</i> or
  <i>"not ruled out"</i>) and right-bounded conjunctions—necessitating clause-scoped parsing tailored
  to imaging grammar.
</p>

<h3>2.2 Biomedical and Clinical Text Simplification</h3>
<p>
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
</p>
<p>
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
</p>

<h3>2.3 Radiology Datasets, Entity Graphs, and Assertion Schemas</h3>
<p>
  Large-scale computational radiology builds upon de-identified repositories led by the Indiana
  University Chest X-Ray collection (OpenI / IU X-Ray) curated by Demner-Fushman et al. [6] (3,955
  XML reports distributed openly by the U.S. National Library of Medicine) and MIMIC-CXR introduced by
  Johnson et al. [11] (377,110 images and free-text reports governed by PhysioNet credentialing). To
  evaluate clinical content beyond bag-of-words n-grams, Irvin et al. [20] formalized CheXpert's
  14-observation three-state assertion labeling (present, absent, uncertain), later extended by Smit
  et al. [16] with CheXbert's semi-supervised BERT labeler.
</p>
<p>
  Moving beyond document-level observation tags toward fine-grained structural graphs, Jain et al. [9]
  proposed RadGraph, annotating radiology reports with typed entity spans (`Anatomy`, `Observation:
  Definitely Present`, `Observation: Uncertain`, `Observation: Definitely Absent`) linked via directed
  relations (`located_at`, `modify`, `suggestive_of`). Delbrouck et al. [4] operationalized this
  representation into the `F1-RadGraph` reward metric for semantic correctness, and subsequently
  scaled cross-modality coverage via RadGraph-XL [5]. Most recently, Ostmeier et al. [15] introduced
  GREEN, classifying generative radiology discrepancies into clinically meaningful error taxonomies
  (omitted observations, false findings, anatomic location mismatches, and uncertainty shifts) rather
  than opaque scalar similarities.
</p>

<h3>2.4 Factual Consistency Evaluation and Natural Language Inference Verification</h3>
<p>
  General-domain summarization research established that document-level classifiers underperform
  granular unit-level inference when checking factual consistency. Laban et al. [12] introduced SummaC,
  demonstrating that decomposing source and summary documents into sentence-pair NLI probability matrices
  dramatically improves inconsistency detection. Zha et al. [18] unified NLI, question answering, and
  fact verification into AlignScore, while Min et al. [14] proposed FActScore, splitting generations into
  atomic propositions evaluated individually against source evidence. Crucially for medical lay
  simplification, You and Guo [17] demonstrated through PlainQAFact that literal NLI models frequently
  misclassify benign explanatory definitions (e.g., glossing a technical disorder into consumer words) as
  unsupported hallucinations unless terminology alignment explicitly bridges clinical and everyday registers.
</p>

<h3>2.5 Critical Analysis of Existing Research and Research Gap Identification</h3>
<p>
  Table 2 synthesizes the technical scope and unmet limitations across prior work. Three intersecting
  research gaps motivate ClaimPreserve:
  (1) <b>Corpus and Linguistic Mismatch:</b> Biomedical simplification corpora [1], [2], [7], [8] focus
  on prose abstracts lacking telegraphic pertinent-negative grammar and diagnostic uncertainty hedges,
  whereas LLM radiology studies [10], [13] depend on non-reproducible proprietary cloud APIs.
  (2) <b>Generation–Verification Decoupling and Input-Side Overconfidence:</b> Prior studies rarely
  evaluate both claim-conditioned generation and independent NLI auditing under unified, patient-isolated
  splits—leaving unverified whether prompt conditioning alone eliminates polarity/uncertainty errors in
  resource-constrained local models.
  (3) <b>Missing End-to-End Clinical Document Safeguards:</b> Academic benchmarks routinely assume clean
  plain-text inputs and chest-only inputs, neglecting real scanned PDF degradation, OCR failure gating,
  cross-organ hallucination when chest models encounter head/sinus scans, and software-level dependency
  brittleness such as the breakage of legacy `radgraph` AllenNLP tokenizers under modern Hugging Face
  `transformers` releases.
</p>

{_render_table(TABLE_2_LITERATURE, page_break=True)}
"""
    )

    # =========================================================================
    # SECTION 3: PROPOSED METHODOLOGY AND SYSTEM ARCHITECTURE
    # =========================================================================
    sections.append(
        f"""
<h2>3. Proposed Methodology and Overall System Architecture</h2>

<h3>3.1 Architectural Design Principles and Clinical Safety Invariants</h3>
<p>
  ClaimPreserve is engineered around four non-negotiable clinical safety and scientific reproducibility
  invariants: (1) <b>100% Local Offline Execution</b>—every optical, generative, and inference checkpoint
  executes locally (`HF_HUB_OFFLINE=1` supported) without transmitting patient text to third-party APIs;
  (2) <b>Fail-Closed Input Gating</b>—unreadable or corrupted scans trigger explicit summarization
  blocking (`HTTP 409`) rather than hallucinating over empty OCR output; (3) <b>Modality-Scoped
  Generation</b>—neural weights fine-tuned strictly on chest radiographs are shielded behind an automated
  cross-organ domain router so non-thoracic scans cannot trigger anatomical confabulations; and
  (4) <b>Independent Post-Hoc Abstention</b>—verification never depends solely on surface lexical
  overlap and defaults to explicit clinician review (`needs_human_review = True`) whenever any claim
  exhibits an unverified contradiction, certainty shift, omission, hallucination, or inconclusive NLI score.
</p>

<h3>3.2 Overall Four-Stage Processing Pipeline</h3>
<p>
  As depicted in Figure 1, ClaimPreserve organizes document ingestion, linguistic decomposition,
  patient-friendly rewriting, and clinical factuality verification into four modular, auditable stages
  (`Stage 0` through `Stage C`) exposed via a FastAPI service layer and an interactive Next.js frontend.
</p>

{fig1}

<h3>3.3 Stage 0: Hybrid Document Ingestion, Page-Level Routing, and Local ONNX OCR</h3>
<p>
  Implemented in <span class="code">src/documents/</span>, Stage 0 ingests clinical uploads in
  <span class="code">.pdf</span>, <span class="code">.png</span>, <span class="code">.jpg/.jpeg</span>,
  and <span class="code">.txt</span> formats up to 15 MB (document pipeline) or 5 MB (direct report
  endpoint). First, <span class="code">validate_document_upload</span> enforces strict content-based
  magic-byte signatures (`%PDF-`, PNG binary header, JPEG `0xFF 0xD8 0xFF`, and binary-free UTF-8/Latin-1
  validation) prior to parsing. Next, <span class="code">HybridDocumentPipeline</span> evaluates every PDF
  page <i>p</i> independently rather than applying a fragile all-or-nothing document flag. It measures
  substantive non-boilerplate character count <i>C</i><sub>sub</sub>(<i>p</i>), unique raster image bbox
  coverage <i>R</i><sub>img</sub>(<i>p</i>), and corrupted character-ID glyph noise
  <i>N</i><sub>cid</sub>(<i>p</i>) (`U+FFFD` or `(cid:n)`), falling back to <span class="code">pdfplumber</span>
  whenever `PyMuPDF` returns empty digital text.
</p>
<p>
  Pages requiring OCR are rasterized at 300 DPI (or 400 DPI under the `high_dpi_400` profile) and passed
  through selective OpenCV enhancement in <span class="code">src/documents/preprocessing.py</span>: white-backed
  alpha compositing, resolution upscaling toward 1,800 px width for low-resolution images below 1,600 px
  (capped at 4,200 px max dimension), conditional bilateral denoising (`d=5`) plus CLAHE (`clipLimit=1.8`)
  triggered only when brightness falls below 215, contrast standard deviation below 15, or Laplacian
  blur variance below 85, and conservative deskewing via `cv2.minAreaRect` strictly within
  2.2&deg; to 15.0&deg; to prevent sub-degree margin blurring on crisp scans.
</p>
<p>
  Local text recognition runs on CPU via <span class="code">rapidocr-onnxruntime</span> bundling
  PP-OCRv3 detection (<span class="code">ch_PP-OCRv3_det_infer.onnx</span>) and recognition
  (<span class="code">ch_PP-OCRv3_rec_infer.onnx</span>) [24]. Critically, radiology reports contain wide
  horizontal lines that compress aspect-ratio accuracy in standard CRNN recognizers. To prevent spacing
  collapse (e.g., <i>"noobstructive"</i>), <span class="code">OCREngineManager._recognize_box_chunked</span>
  splits wide text bounding boxes along genuine inter-word white column gaps with 8 px horizontal border
  replication padding, reconstructs multi-line paragraph layout geometrically, filters low-confidence
  handwritten signature scribbles near sign-off blocks (`< 0.50` confidence), and automatically retries
  adaptive Gaussian thresholding (block 31, offset 14) or containerized `Tesseract` when page confidence
  drops below `0.78`. Finally, <span class="code">parse_radiology_structure</span> isolates clinical
  sections from institutional headers and decorative rules while recording exact
  <span class="code">page_char_ranges</span> offsets, and <span class="code">assess_extraction_quality</span>
  assigns <span class="code">HIGH</span>, <span class="code">MEDIUM</span>, or <span class="code">LOW</span>
  quality—raising an <span class="code">HTTP 409</span> summarization block whenever total clinical words
  fall below 12, characters below 60, all pages are blank, or mean OCR confidence drops below `0.60`.
</p>

<h3>3.4 Stage A: Deterministic Atomic Clinical Claim Extraction and Traceability</h3>
<p>
  Because sequence-to-sequence models lack native span alignment and frequently drop clauses, Stage A
  (<span class="code">src/claims/</span>) implements a deterministic, zero-hallucination symbolic parser.
  The ontology (<span class="code">src/claims/ontology.py</span>) encodes <b>52 canonical clinical finding
  concepts</b> (paired with both formal radiological phrases and consumer-English equivalents across
  cardiopulmonary, osseous, device, and paranasal sinus domains), <b>31 anatomical location patterns</b>,
  <b>11 severity descriptors</b>, and <b>8 normal-state assertion classes</b> (`NORMAL_STATE_KEYS`).
</p>
<p>
  Stage A explicitly excludes administrative metadata headers (`EXAM`, `INDICATIONS`, `COMPARISON`,
  `TECHNIQUE`, `PROCEDURE`, `CLINICAL HISTORY`) so procedural wording never pollutes clinical claim
  counts. Within `FINDINGS` and `IMPRESSION` spans, <span class="code">extract_claims</span> decomposes
  sentences into clause segments along semicolons, contrastive discourse connectives (`however, but,
  although, though, while`), and post-positive negation junctions (`without, with no, negative for,
  otherwise`), plus targeted comma splits preceding negation or uncertainty transitions (`_COMPOUND_POSITIVE_BREAK_RE`).
  Crucially, pseudo-negation masking executes <b>before</b> negation matching: hedged patterns such as
  <i>"cannot be excluded"</i> or <i>"not excluded"</i> are detected by `UNCERTAIN_PATTERNS` and masked
  prior to `NEGATION_PATTERNS`, ensuring hedged observations resolve cleanly to
  <span class="code">polarity="positive", certainty="uncertain"</span> rather than false negatives.
  Anatomical location and severity searches are further confined to the tight local modifier phrase
  containing the finding via <span class="code">_local_modifier_segment</span>, preventing cross-clause
  bleed (such as assigning <i>"pleura"</i> to an upstream <i>"consolidation"</i> or matching midfoot
  osteoarthritis to thoracic spine degeneration). Each claim records its supporting sentence alongside
  exact <span class="code">char_start</span>, <span class="code">char_end</span>, and document
  <span class="code">source_page</span> metadata.
</p>

<h3>3.5 Stage B: Sequence-to-Sequence Transformer Simplification and Cross-Organ Domain Guarding</h3>
<p>
  Stage B (`src/models/`) investigates compact, locally trainable transformer simplification using
  `google/flan-t5-small` (76,961,152 parameters) [3], [26]. An instruction-tuned T5 encoder–decoder
  architecture uses relative position biases and text-to-text conditioning that fit within a 4 GB consumer
  GPU under full FP32 stability. To test whether structured clinical conditioning improves fidelity, prompts
  (`src/models/prompts.py`) place the raw `Radiology Report` <b>first</b> and compact serialized Stage A
  claims second (`format_claims_for_prompt`, omitting default unspecified attributes), guaranteeing that
  diagnostic `IMPRESSION` sections are never truncated at the 640-token encoder boundary.
</p>
<p>
  During inference on diverse clinical documents, however, any chest-trained neural checkpoint poses an
  acute out-of-domain risk: encountering unfamiliar ENT or abdominal nouns (e.g., <i>"hiatus semilunaris,"
  "uncinate processes"</i>), seq2seq decoders hallucinate high-prior chest concepts learned during training.
  ClaimPreserve eliminates this failure mode using <span class="code">detect_clinical_domain</span> and
  <span class="code">has_cross_domain_hallucination</span> in <span class="code">src/models/plain_english.py</span>.
  Reports classified as `chest_xray` invoke the fine-tuned `FLAN-T5` beam-search decoder followed by
  `polish_everyday_english` and cross-organ sanity guarding; reports classified as non-thoracic (`sinus_ent`,
  `neuro`, `abdomen_pelvis`, `msk_spine`, or `general`) bypass chest-only neural weights and execute
  <span class="code">simplify_to_everyday_english</span>, which strips non-diagnostic scanner acquisition
  protocol sentences and applies longest-match-first UMLS/RadLex consumer paraphrasing while preserving
  all negations, measurements, and certainty markers prior to mandatory Stage C auditing.
</p>

<h3>3.6 Stage C: Independent Dual-Hypothesis DeBERTa-v3 NLI Verification and Abstention</h3>
<p>
  Stage C (<span class="code">src/verification/</span>) decouples generation from safety auditing by pairing
  Stage A claim re-extraction with an independent cross-encoder NLI classifier,
  <span class="code">cross-encoder/nli-deberta-v3-small</span> (142M parameters, ELECTRA-style disentangled
  relative attention) [23]. Rather than assuming hardcoded class index conventions across checkpoints,
  <span class="code">NLIVerifier</span> resolves `model.config.id2label` dynamically (`{{0: contradiction,
  1: entailment, 2: neutral}}`) and caches normalized pairs across batched GPU inference (`batch_size=32`,
  `max_length=256`). Verified runtime smoke tests (`phase4_runtime_smoke.json`) confirmed strong
  calibration: `entailment = 0.9691` on aligned chest paraphrasing (<i>"no extra fluid around the lungs"</i>
  entails <i>"no pleural effusion"</i>), `contradiction = 0.9989` on polarity flips, and `neutral = 0.8798`
  on unrelated organ statements.
</p>
<p>
  To solve the PlainQAFact terminology-gap problem [17] identified in Section 2.4, <span class="code">ClaimVerifier</span>
  converts every source claim into two parallel hypotheses: a normalized clinical phrasing (`claim_to_hypothesis`)
  and an ontology-grounded plain-English phrasing (`claim_to_plain_hypothesis`). When a canonical finding
  matches in the simplified text, Stage C scores both the full sentence and its isolated clause
  (`_find_matching_clause`) so multi-finding summaries do not dilute premise entailment. Furthermore, to
  suppress false contradiction spikes observed empirically when NLI cross-encoders evaluate three-item
  comma-enumerated negative lists (e.g., <i>"No consolidation, pleural effusion, or pneumothorax"</i>),
  Stage C automatically cross-checks the inverted positive hypothesis whenever both source and output
  polarities agree as negative. Unmatched source claims trigger SummaC-style sentence scanning [12]
  across all output sentences, while generated claims absent from source claim keys are reverse-checked
  for unsupported hallucinations. Every claim is classified into one of six auditable states—<span class="code">preserved</span>,
  <span class="code">missing</span>, <span class="code">polarity_changed</span>,
  <span class="code">certainty_changed</span>, <span class="code">unsupported</span>, or
  <span class="code">inconclusive_human_review</span>—and <span class="code">needs_human_review</span> defaults
  to `True` whenever any non-preserved status arises.
</p>
"""
    )

    # =========================================================================
    # SECTION 4: MATHEMATICAL FORMULATIONS AND ALGORITHMIC SPECIFICATIONS
    # =========================================================================
    sections.append(
        f"""
<h2>4. Mathematical Formulations and Algorithmic Specifications</h2>

<p>
  This section formalizes the mathematical decision criteria, training objectives, NLI aggregation rules,
  and evaluation equations implemented across Stages 0 through C.
</p>

<h3>4.1 Stage 0 Page-Level OCR Routing and Layout Chunking</h3>
<p>
  For each page <i>p</i> of an uploaded PDF document, let <i>C</i><sub>sub</sub>(<i>p</i>) denote the count
  of alphanumeric characters remaining after filtering institutional footers and decorative divider lines,
  let <i>R</i><sub>img</sub>(<i>p</i>) denote unique raster bounding-box area coverage, and let
  <i>N</i><sub>cid</sub>(<i>p</i>) denote the frequency of replacement glyphs (`U+FFFD`) or corrupted font-encoding
  tokens (`cid:n`). Selective page routing and area coverage are governed by Equations (1) and (2):
</p>
{eq1}
{eq2}
<p>
  When <i>NeedsOCR</i>(<i>p</i>) holds, `RapidOCR` outputs text line regions of pixel width <i>w</i> and height
  <i>h</i>. To keep text line aspect ratios well-conditioned inside CRNN sequence recognition, wide regions
  exceeding <i>W</i><sub>max</sub>(<i>h</i>) are recursively partitioned at the rightmost contiguous whitespace
  column gap of minimum width <i>g</i><sub>min</sub>(<i>h</i>) defined in Equation (3):
</p>
{eq3}

<h3>4.2 Zero-Leakage Shingle Clustering and Stage A Modifier Windowing</h3>
<p>
  After lowercased punctuation-stripped SHA-256 deduplication eliminates exact templates, let
  <i>S</i><sub>3</sub>(<i>A</i>) and <i>S</i><sub>3</sub>(<i>B</i>) denote the sets of contiguous word 3-grams
  and <i>T</i><sub>A</sub>, <i>T</i><sub>B</sub> denote word token sequences of reports <i>A</i> and <i>B</i>.
  An undirected equivalence edge connects (<i>A</i>, <i>B</i>) whenever both share a patient identifier
  (`patient_uid`) or satisfy the length-pruned Jaccard threshold in Equation (4), after which Union-Find
  extracts disjoint connected components for cluster-level splitting:
</p>
{eq4}
<p>
  During Stage A atomic decomposition, let a matched canonical finding occupy character interval
  [<i>s</i><sub>m</sub>, <i>e</i><sub>m</sub>] inside clause <i>u</i>, and let &Beta;(<i>u</i>) be the set of
  clause-internal modifier boundary indices defined by commas, coordinating conjunctions (`and`, `or`),
  and prepositional phrase delimiters (`with`, `without`, `superimposed on`). Anatomical location and
  severity modifiers are queried strictly inside the localized phrase window given by Equation (5):
</p>
{eq5}

{algo1}

<h3>4.3 Stage B Sequence-to-Sequence Objective and Stage C Dual-Hypothesis Verification</h3>
<p>
  Let &Pi;(<i>X</i>, <i>C</i>) denote the Stage B input prompt constructed from source report <i>X</i> and
  (optionally empty or findings-filtered) Stage A claims <i>C</i>, and let <i>Y</i> = (<i>y</i><sub>1</sub>,
  ..., <i>y</i><sub>|Y|</sub>) be the token sequence of the target plain-language explanation under
  `FLAN-T5-Small` parameters &theta;. All three fine-tuned arms minimize identical token-level
  autoregressive negative log-likelihood in Equation (6):
</p>
{eq6}
<p>
  At audit time, given any textual premise <i>p</i> (full simplified sentence, isolated matching clause,
  or source sentence) and atomic claim <i>c</i>, Stage C computes dual NLI softmax triples across the
  canonical clinical hypothesis <i>h</i><sub>clin</sub>(<i>c</i>) and plain-English hypothesis
  <i>h</i><sub>plain</sub>(<i>c</i>), selecting the highest-margin triple unless either formulation exceeds
  contradiction threshold &tau;<sub>con</sub> = 0.55 without symmetric entailment (&tau;<sub>ent</sub> = 0.55),
  as written in Equation (7):
</p>
{eq7}
<p>
  For diagnostic comparison against lexical heuristics, ClaimPreserve computes surface similarity
  <i>S</i><sub>surf</sub>(<i>u</i>, <i>v</i>) in Equation (8) combining alphanumeric token Jaccard with
  Ratcliff–Obershelp gestalt sequence similarity—explicitly enforcing in software invariants that
  <i>S</i><sub>surf</sub> can <b>never</b> override an inconclusive or contradicting NLI score:
</p>
{eq8}

{algo2}

<h3>4.4 OCR, Readability, Graph Schema, and Clinical Preservation Metrics</h3>
<p>
  Optical extraction fidelity against curated ground-truth transcripts <i>R</i> uses exact Wagner–Fischer
  Levenshtein edit distance <i>D</i>(&middot;, &middot;) via Character Error Rate (CER) and Word Error Rate
  (WER) in Equation (9), while linguistic accessibility uses Flesch Reading Ease (FRE) [25] over word count
  <i>W</i>, sentence count <i>S</i>, and syllable count <i>Syl</i> in Equation (10):
</p>
{eq9}
{eq10}
<p>
  Structural radiological accuracy (`radgraph_schema_f1`) evaluates micro-averaged precision <i>P</i><sub>T</sub>
  and recall <i>R</i><sub>T</sub> across assertion triples linking canonical findings, anatomical locations,
  and RadGraph assertion polarity/certainty states (`OBS-DP`: definitely present, `OBS-DA`: definitely absent,
  `OBS-U`: uncertain) [9] in Equation (11). Stage C clinical coverage, preservation, error rates, and
  stress-test classification performance over <i>N</i><sub>src</sub> source claims and <i>N</i><sub>gen</sub>
  generated claims follow Equations (12)–(14):
</p>
{eq11}
{eq12}
{eq13}
{eq14}
"""
    )

    # =========================================================================
    # SECTION 5: DATASET ACQUISITION, DEDUPLICATION & PREPROCESSING
    # =========================================================================
    sections.append(
        f"""
<h2>5. Dataset Acquisition, Deduplication, and Anti-Leakage Preprocessing</h2>

<h3>5.1 Corpus Acquisition and Defused XML Sanitization</h3>
<p>
  ClaimPreserve conducts primary training and benchmarking on the Indiana University Chest X-Ray /
  OpenI repository (`NLMCXR_reports.tgz`, archive size 1,112,632 bytes), publicly released by
  Demner-Fushman et al. [6] via the U.S. National Library of Medicine. An extensible `MIMICCXRAdapter`
  in <span class="code">src/data/openi_loader.py</span> additionally supports credentialed PhysioNet
  MIMIC-CXR tabular exports [11] (`study_id, subject_id, findings, impression`) without redistributing
  restricted records.
</p>
<p>
  To prevent XML entity-expansion vulnerabilities, <span class="code">scripts/phase2_prepare_dataset.py</span>
  parses all <b>3,955 raw XML files</b> using <span class="code">defusedxml</span>, recording 0 parsing errors.
  Filtering out malformed or non-diagnostic records lacking substantive `FINDINGS` or `IMPRESSION` text
  (`&lt; 15` characters or `&lt; 3` alphabetic tokens) excludes 28 empty examinations, retaining
  <b>3,927 usable clinical reports</b> (of which 3,425 contain a `FINDINGS` section, 3,921 contain an
  `IMPRESSION` section, and 3,419 contain both). Deterministic normalization via
  <span class="code">clean_radiology_text</span> strips institution de-identification artifacts such as
  `XXXX` tokens, `"dated XXXX"`, and dangling punctuation while keeping untouched `raw_findings` and
  `raw_impression` columns on every record for audit reproducibility.
</p>

<h3>5.2 Two-Stage Deduplication and Cluster-Stratified Zero-Leakage Splitting</h3>
<p>
  In hospital chest radiography archives, normal screening exams routinely repeat near-identical dictation
  templates across distinct patients, and follow-up encounters repeat a patient's chronic abnormalities.
  Random report-level splitting therefore leaks template strings and patient-specific phenotypes across
  training and evaluation partitions, artificially inflating generation scores. As illustrated in Figure 2,
  ClaimPreserve enforces a strict two-stage anti-leakage protocol before splitting.
</p>
<p>
  First, exact SHA-256 hashing over lowercased, punctuation-stripped text (`deduplicate_exact`) merges
  <b>799 exact duplicate templates</b>, reducing 3,927 usable reports to <b>3,128 unique report texts</b>
  while retaining collapsed `duplicate_report_ids` metadata. Second, `cluster_near_duplicates_and_patients`
  constructs an inverted word 3-gram index with length-ratio pruning (&ge; 0.90) and exact Jaccard similarity
  (&ge; 0.90) combined via Union-Find with shared `patient_uid` identifiers, linking 17 near-duplicate edges
  across 13 multi-report clusters to yield <b>3,112 independent clinical clusters</b>. Deterministic 80/10/10
  cluster-level partitioning (`seed=42`) allocates <b>2,502 reports</b> (2,490 clusters) to training,
  <b>313 reports</b> (312 clusters) to validation, and <b>313 reports</b> (310 clusters) to held-out testing.
  Automated leakage verification (`verify_no_leakage`) confirms <b>0 overlaps</b> across all split pairs
  along `report_id`, `patient_uid`, `exact_hash`, and `cluster_id` (Table 3).
</p>

{fig2}

{_render_table(TABLE_3_DATASET, compact=True)}

<h3>5.3 Non-Circular Weak Supervision and AST Isolation Verification</h3>
<p>
  Because OpenI `IMPRESSION` sections remain compressed physician shorthand rather than patient-accessible
  explanations, weakly supervised reference targets (`weak_supervision_v1`) are constructed for model
  training and validation using <span class="code">src/data/weak_supervision.py</span> paired with a
  dedicated UMLS/RadLex consumer lexicon (<span class="code">src/data/radiology_lexicon.py</span>).
  Using longest-match-first substitution guarded by placeholder tokens (`__LEX_{{idx}}__`), the builder
  expands telegraphic noun phrases into natural English sentences while filtering duplicate sentences shared
  between `FINDINGS` and `IMPRESSION`. Across splits, weak supervision lifts average FRE by +43.37 to
  +44.67 points (Table 3). Critically, to avoid circular evaluation tautology, an Abstract Syntax Tree (AST)
  unit test in <span class="code">tests/test_phase2_data_and_claims.py</span> enforces that weak-supervision
  synthesis contains zero imports or runtime calls to the Stage A claim extractor (<span class="code">src.claims</span>).
</p>

<h3>5.4 Stratified Researcher-Audited Evaluation Subset</h3>
<p>
  To ensure evaluation reflects fluent human paraphrasing rather than matching lexicon templates alone,
  <span class="code">researcher_audited_50</span> selects 50 held-out reports strictly from the test split
  (zero train or validation overlap), stratified evenly across five clinical challenge archetypes (10 reports
  per stratum): `uncertain_hedged`, `devices_chronic_degenerative`, `graded_severity`, `definite_positive`,
  and `normal`. Each report was individually audited and rewritten into fluent patient English while
  documenting preservation of anatomy, polarity, severity, and uncertainty (`256` Stage A claims; `5.12`
  claims/report; FRE raised from `19.32` to `65.91`, gain `+46.59`). As discussed in Section 10.1,
  `researcher_audited_50` serves strictly as a controlled style-independent evaluation reference rather than
  an external radiologist trial; all factual fidelity rates are computed directly against original OpenI
  source reports.
</p>
"""
    )

    # =========================================================================
    # SECTION 6: EXPERIMENTAL DESIGN & IMPLEMENTATION SETUP
    # =========================================================================
    sections.append(
        f"""
<h2>6. Experimental Design, Implementation, and Evaluation Protocol</h2>

<h3>6.1 Computational Environment, FP32 Precision Policy, and RadGraph Compatibility</h3>
<p>
  All dataset construction, training, inference, and benchmarking were executed on a local workstation
  running Windows 11 (`AMD64`, 6-core/12-thread CPU, 25.06 GB system RAM) equipped with a consumer-grade
  <b>NVIDIA GeForce GTX 1650 GPU (4,096 MiB VRAM, Turing SM 7.5 architecture)</b>. Early hardware
  profiling (<span class="code">docs/hardware_feasibility.md</span>) identified two critical engineering
  constraints documented in Table 4. First, Turing SM 7.5 hardware lacks native `bfloat16` tensor cores,
  and T5 transformer architectures exhibit well-documented activation overflow (`NaN` training loss) under
  standard IEEE FP16 mixed precision. ClaimPreserve therefore mandates strict <b>FP32 (`torch.float32`)</b>
  weights for all `FLAN-T5` training and inference, serializing GPU execution behind a thread lock to
  prevent out-of-memory contention when running Stage B alongside Stage C.
</p>
<p>
  Second, live runtime verification revealed an upstream incompatibility in `radgraph==0.1.18` when run
  under modern `Python 3.13.4` and `transformers==5.24.0`: the bundled AllenNLP `PretrainedTransformerTokenizer`
  invokes `BertTokenizer.encode_plus`, raising `AttributeError: BertTokenizer has no attribute encode_plus`.
  Rather than silently failing or downgrading the entire environment, `RadGraphEvaluator` logs
  `f1_radgraph_upstream_available = false` explicitly in all metrics artifacts and executes deterministic
  `radgraph_schema_f1` over exact `(canonical_finding, anatomical_location, assertion_state)` tuples.
</p>

{_render_table(TABLE_4_ENV, page_break=True)}

<h3>6.2 Controlled Four-Arm Sequence-to-Sequence Ablation Protocol</h3>
<p>
  To isolate causal attribution without confounding hyperparameters, all four generative configurations
  share identical OpenI cluster splits (`2,502 / 313 / 313` plus `50` audited) and identical Stage A/Stage C
  auditors:
  (1) <b>Zero-Shot Baseline (`zero_shot_flan_t5`)</b>: unmodified pretrained `google/flan-t5-small` weights
  prompted to simplify the radiology report;
  (2) <b>Conventional Fine-Tuned Baseline (`baseline_ft_flan_t5`)</b>: full FP32 fine-tuning mapping
  raw `Radiology Report` directly to plain-language explanations (`max_source_len = 512`);
  (3) <b>Findings-Only Ablation (`ablation_findings_only_flan_t5`)</b>: identical fine-tuning conditioned
  on `Radiology Report` paired with a checklist of extracted finding names and optional locations,
  explicitly omitting polarity, certainty, and severity tags (`max_source_len = 640`); and
  (4) <b>Proposed Claim-Guided Model (`proposed_claim_guided_flan_t5`)</b>: full fine-tuning conditioned
  on `Radiology Report` plus complete Stage A structured attribute tuples (`polarity`, `certainty`,
  optional `loc`, and optional `sev`, `max_source_len = 640`).
</p>

<h3>6.3 Token-Length Auditing, Optimization, and Decoding</h3>
<p>
  Initial prompt telemetry uncovered a subtle truncation pitfall: placing verbose claim lists <i>before</i>
  the report text pushed 55 training prompts above 512 tokens (up to 772 tokens), risking truncation of
  diagnostic `IMPRESSION` sections inside `flan-t5-small`. Compacting `format_claims_for_prompt` and
  enforcing <b>report-first prompt ordering</b> (`Radiology Report` preceding `Structured Clinical Claims`)
  reduced truncation risk across all 313 validation examples (`0 &gt; 640`), left only 3 of 2,502 training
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
</p>

<h3>6.4 Perturbation Stress-Test and Hybrid Document OCR Benchmark</h3>
<p>
  To validate Stage C independently of OpenI seq2seq error distributions, <span class="code">scripts/phase4_verifier_stress_test.py</span>
  constructed a balanced <b>250-case perturbation benchmark</b> derived from the 50 audited reference
  summaries (50 cases across each of five conditions): unperturbed `faithful` source–target translations
  (expected unsafe = False) versus four synthetic clinical error injections (expected unsafe = True):
  `polarity_flip` (negating or flipping negative/positive wording), `certainty_escalation` (replacing hedged
  cues with definitive assertion verbs), `omission` (dropping an informative clinical sentence), and
  `unsupported_hallucination` (injecting fabricated pneumonia or pneumothorax claims). Stage C was benchmarked
  head-to-head against surface similarity heuristic cutoffs `S_surf &lt; 0.60` and `S_surf &lt; 0.25`.
  Separately, `HybridDocumentPipeline` was benchmarked across <b>8 real and synthetic clinical documents</b>
  (<span class="code">results/ocr/ocr_benchmark_results.json</span>) spanning the authentic scanned PDF
  <span class="code">CT-Sinus-Without-Contrast.pdf</span>, native digital PDFs, clean and multi-page
  scans, mixed digital+scanned hybrid PDFs, upscaled low-resolution JPEGs (`750x375`), skewed noisy
  PNGs (`-3.18`&deg; tilt), and blank unreadable PDFs testing `HTTP 409` blocking.
</p>
"""
    )

    # =========================================================================
    # SECTION 7: EXPERIMENTAL RESULTS AND COMPARATIVE ANALYSIS
    # =========================================================================
    sections.append(
        f"""
<h2>7. Experimental Results and Comparative Analysis</h2>

<h3>7.1 Stage B Fine-Tuning Convergence Analysis</h3>
<p>
  As reported in Table 5, all three FP32 fine-tuning runs on the GTX 1650 completed smoothly across 628 steps
  with zero `NaN` gradient anomalies. Validation cross-entropy loss decreased monotonically across all four
  epochs for every configuration, confirming optimization stability. Conditioning on structured claims
  consistently reduced validation loss relative to unconditioned fine-tuning: `proposed_claim_guided_flan_t5`
  attained the lowest Epoch 4 validation loss of <b>0.0551</b> (versus <b>0.0560</b> for `ablation_findings_only`
  and <b>0.0621</b> for `baseline_ft`), while longer prompt encoding increased training runtime proportionally
  from 672.69 s to 959.65 s (+42.7%).
</p>

{_render_table(TABLE_5_TRAINING)}

<h3>7.2 Held-Out Test Split Fluency, Readability, and Pipeline Latency</h3>
<p>
  Table 6 summarizes surface overlap, semantic similarity, Flesch Reading Ease, average sentence length
  (ASL), and end-to-end execution latency across the 313 held-out test reports. Zero-shot `flan-t5-small`
  performed poorly, copying or truncating clinical fragments that degraded readability (`FRE = 2.19`,
  a `-21.92` drop from the source average of `24.12`) and yielded low ROUGE-L (`0.2199`). By contrast,
  supervised fine-tuning transformed clipped telegraphic inputs (`ASL = 6.85` words) into coherent
  multi-clause patient explanations (`ASL = 10.59–10.65` words), lifting FRE by <b>+42.66 to +43.22 points</b>
  (output `66.78–67.34`) and achieving high semantic alignment (`BERTScore F1 = 0.9788–0.9807`). Among
  all variants, `proposed_claim_guided_flan_t5` achieved the highest lexical and semantic scores on the
  held-out split (`ROUGE-1 = 0.9075`, `ROUGE-2 = 0.8562`, `ROUGE-L = 0.8989`, `BERTScore F1 = 0.9807`),
  while total end-to-end latency (Stage B generation plus Stage C verification on CUDA) averaged roughly
  <b>1.05–1.07 seconds per report</b>—well within interactive portal responsiveness.
</p>

{_render_table(TABLE_6_TEST_TEXT, compact=True)}

<h3>7.3 Held-Out Test Split Clinical Preservation and Stage C Human-Review Triage</h3>
<p>
  Table 7 and Figures 3 and 4 uncover the most clinically consequential finding of this study. Measured against
  zero-shot inference—which omitted 31.65% (`476 / 1,504`) of source claims, suffered a 28.39% contradiction
  rate (`427` claims), and triggered Stage C human review on <b>87.86%</b> (`275 / 313`) of test reports—all
  three fine-tuned arms nearly eliminated outright omissions (`0.13%–0.20%`, only 2–3 missing claims across
  1,504 total claims) and pushed claim coverage to <b>99.80%–99.87%</b>.
</p>
<p>
  However, comparing fine-tuned architectures reveals a decisive divergence between lexical optimization
  and clinical attribute fidelity. Although `proposed_claim_guided_flan_t5` obtained the best
  `radgraph_schema_f1_vs_source` (`0.5629`), highest polarity preservation (`0.9214`), and lowest
  contradiction rate (`0.0785`, 118 claims vs. 121 for baseline), it <b>underperformed `baseline_ft_flan_t5`
  on strict preserved rate (`0.8152` vs. `0.8338`) and suffered a marked 9.10-percentage-point drop in
  matched uncertainty preservation (`0.6545` vs. `0.7455`, and `0.6429` vs. `0.7321` across all uncertain
  claims)</b>, alongside slightly higher certainty-shift (`0.0160` vs. `0.0073`) and unsupported rates
  (`0.0200` vs. `0.0163`). Critically, across all fine-tuned variants on the 77M-parameter backbone,
  between <b>46.65% (`baseline_ft`) and 50.48% (`claim_guided`) of held-out reports still exhibited hard
  clinical discrepancies (29.39%–35.14%) or inconclusive entailment (14.38%–17.25%)</b> flagged by Stage C.
</p>

{_render_table(TABLE_7_TEST_CLINICAL, compact=True, page_break=True)}

{fig3}

{fig4}

<h3>7.4 Researcher-Audited Evaluation Subset (n = 50) Performance</h3>
<p>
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
</p>

{_render_table(TABLE_8_AUDITED, compact=True)}

{fig5}

<div class="page-break"></div>
<h3>7.5 Stage C Perturbation Stress Test vs. Surface Similarity Cutoffs</h3>
<p>
  Tables 9 and 10 alongside Figure 6 validate Research Hypothesis `H4` across 250 adversarial paired cases.
  Because accurate plain-English summaries intentionally replace technical words (exhibiting a mean surface
  similarity of just <b>0.1666</b> on `faithful` translations), lexical similarity gates completely break
  down: requiring `S_surf &gt;= 0.60` triggers a <b>100% false-positive rate (0.00% specificity)</b> on
  faithful paraphrases, and lowering the bar to `S_surf &gt;= 0.25` still falsely blocks <b>90% of faithful
  outputs (10.00% specificity)</b> while missing 30% of true sentence omissions.
</p>
<p>
  In stark contrast, Stage C combining ontology alignment with dual-hypothesis `DeBERTa-v3` NLI achieves
  <b>F1 = 0.8923</b>, <b>Precision = 0.9158</b>, <b>Recall = 0.8700</b>, <b>Accuracy = 0.8320</b>, and
  <b>68.00% faithful specificity (`34/50` true negatives)</b>—a 58- to 68-percentage-point reduction in
  unnecessary clinician escalations relative to similarity heuristics. Across injected error categories, Stage C
  catches <b>88.0% of polarity flips</b> (`84.0%` labeled strictly `polarity_changed`), <b>88.0% of certainty
  escalations</b>, <b>84.0% of omissions</b>, and <b>88.0% of unsupported hallucinations</b> (`78.0%` labeled
  strictly `unsupported`). Notably, while overall detection on certainty escalation reaches `88.0%`, exact
  `certainty_changed` tagging accounts for `24.0%` with the remainder flagged conservatively via
  `inconclusive_human_review` when hedged nuances escape lexical regex patterns—confirming safe conservative
  abstention. The remaining `12%–16%` false-negative rate occurs mainly when synthetic omissions delete an
  out-of-ontology finding (such as `coronary artery stents` in Report 340).
</p>

{_render_table(TABLE_9_STRESS_OVERALL)}

{_render_table(TABLE_10_STRESS_CONDITION)}

{fig6}

<h3>7.6 Hybrid Document OCR Benchmark and Live Out-of-Domain Sinus CT Verification</h3>
<p>
  Table 11 presents extraction accuracy and quality-gating behavior across all eight real and synthetic
  document test cases. On native digital PDFs (Case 2), selective routing bypasses OCR entirely in <b>7.2 ms</b>
  with zero errors (`CER = 0.0000`, `4/4` recall). On mixed digital-and-scanned PDFs (Case 5), page-level
  routing extracts page 1 digitally while applying 300 DPI adaptive `RapidOCR` strictly to page 2 (`CER = 0.0000`,
  `3/3` recall). Under severe physical degradations—upscaled low-resolution `750x375` JPEGs (Case 6) and
  tilted noisy PNGs deskewed automatically by `-3.18`&deg; (Case 7)—preprocessing recovers clean prose with
  `CER = 0.0000` and `100%` clinical phrase recall, conservatively downgrading overall quality to `MEDIUM`
  to prompt user inspection. On blank unreadable uploads (Case 8), variance gating flags `quality = low`
  and enforces `blocks_auto_summarization = True` (`HTTP 409`).
</p>
<p>
  Most importantly, on the authentic multi-section clinical scan
  <span class="code">CT-Sinus-Without-Contrast.pdf</span> (Case 1), 300 DPI `RapidOCR` with word-gap line
  chunking achieves <b>CER = 0.0023</b> (99.77% character fidelity), <b>WER = 0.0169</b>, and <b>9/9 (100%)
  clinical phrase recall</b> across all six detected report sections. Executing the live uploaded document
  through `/api/documents/upload -&gt; /extract -&gt; /api/reports/simplify` triggers
  `detect_clinical_domain = "sinus_ent"`, removes non-diagnostic scanner acquisition boilerplate, elevates
  FRE from `19.04` to `31.29` (`+12.25`), avoids every thoracic hallucination observed previously when chest
  weights processed sinus terminology, and attains <b>13/13 (100%) Stage C claim preservation</b>
  (`entailment = 0.97–1.00`, `0` contradictions, `0` unsupported claims, `needs_human_review = False`).
</p>

{_render_table(TABLE_11_OCR, compact=True, page_break=True)}
"""
    )

    # =========================================================================
    # SECTION 8: QUALITATIVE ERROR ANALYSIS AND DISCUSSION
    # =========================================================================
    sections.append(
        """
<h2>8. Qualitative Error Analysis and Discussion</h2>

<h3>8.1 In-Depth Case Studies of Real Clinical Failure Modes and Safe Abstention</h3>
<p>
  Auditing individual test outputs in <span class="code">results/phase4/phase4_error_analysis_examples.json</span>
  illuminates precisely how compact seq2seq generators fail—and how Stage C prevents unsafe auto-certification:
</p>
<p>
  <b>Case Study 1 — Catastrophic Three-Way Polarity Inversion (Report 1702, <span class="code">baseline_ft</span>):</b>
  The authentic OpenI source states cleanly: <i>"No focal area of consolidation, pleural effusion, or
  pneumothorax."</i> Unconditioned fine-tuned `FLAN-T5` dropped the opening negative determiner and generated:
  <i>"There is minimal area of fluid or infection filling part of the lung, extra fluid around the lungs, or
  air trapped outside the lung causing lung collapse."</i> Rather than treating high word fluency as safe,
  Stage C decomposed all three findings and flagged <b>3/3 as `polarity_changed`</b> (assigning explicit NLI
  contradiction probability `0.9987` on pleural effusion and `1.00` on pneumothorax), immediately triggering
  mandatory clinician review while marking <i>"sudden bone injury"</i> cautiously as
  `inconclusive_human_review` (`entailment = 0.0005`, `surface_similarity = 0.3667`).
</p>
<p>
  <b>Case Study 2 — Anatomic Site Distortion Despite High Lexical Overlap (Report 2430, <span class="code">baseline_ft</span>):</b>
  Given <i>"Osteopenia and deformities, degenerative changes and scoliosis are present in the thoracic spine.
  Calcified granuloma is present in the left upper lobe... The other nodules seen on the chest CT scan are
  not identified,"</i> the generator warped skeletal anatomy into parenchymal lung disease (<i>"present in
  the upper part of the upper lung"</i>) and altered unilateral laterality into bilateral lesions (<i>"present
  in both sides upper lobe"</i>). Crucially, surface similarity remained relatively high (`0.6045–0.6280`),
  meaning lexical heuristics would have passed these distortions cleanly; Stage C recorded low NLI
  entailment (`0.0036–0.1760`), caught a `polarity_changed` mismatch on pulmonary nodules (`contradiction = 0.9988`),
  and refused certification.
</p>
<p>
  <b>Case Study 3 — Compound Uncertainty Distortion, Omission, and Hallucination (Report 867,
  <span class="code">proposed_claim_guided</span>):</b> On a complex hedged chest study citing
  <i>"irregular interstitial markings,"</i> <i>"differential diagnosis reactive lymphadenopathy,"</i> and
  <i>"asymmetric pulmonary edema, inflammation, atypical infection, infiltrative process,"</i> the claim-guided
  checkpoint distorted probabilistic phrasing (e.g., conflating hilar fullness with <i>"over-expanded lungs"</i>).
  Stage C simultaneously surfaced three distinct failure classes: `certainty_changed` (`interstitial prominence`),
  `missing` (`lymphadenopathy`, `entailment = 0.2779`), and `unsupported` (`pneumonia / infiltrate`,
  `entailment = 0.2104`).
</p>
<p>
  <b>Case Study 4 — Surgical Single-Clause Abstention vs. Clean Approval (Reports 340 and 3990):</b> On Report
  340, `claim_guided` produced the ungrammatical clause <i>"The breathing muscle buildup in the diaphragm
  eventration"</i> while preserving four cardiopulmonary claims (`entailment = 0.9877–0.9970`). Stage C
  verified those four cleanly and isolated only the corrupted diaphragm clause (`entailment = 0.3829`) for
  human review. Conversely, on Report 3990 (<i>"Possible tuberculosis. Right upper lobe fibronodular infiltrate..."</i>),
  every hedged finding aligned (`entailment = 0.9785–0.9946`) and Stage C passed `needs_human_review = False`.
</p>

<h3>8.2 Empirical Synthesis of Hypotheses H1–H4</h3>
<p>
  Table 12 integrates all quantitative and qualitative findings against the pre-registered hypotheses from
  Section 1.4. Hypotheses `H1` through `H3` yield nuanced mixed or partially refuted conclusions demonstrating
  the boundary of compact input-conditioned generation, whereas Hypothesis `H4` receives unambiguous empirical
  support.
</p>
"""
        + _render_table(TABLE_12_VERDICTS)
        + """
<h3>8.3 Mechanistic Explanation of Small-Model Uncertainty Degradation Under Claim Conditioning</h3>
<p>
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
</p>

<h3>8.4 Architectural Implications: Why Verification and Domain Guarding Are Non-Negotiable</h3>
<p>
  Rather than diminishing the project's scientific contribution, this negative finding constitutes ClaimPreserve's
  most important practical insight for clinical informatics: <b>soft prompt engineering inside compact local
  transformers cannot serve as a self-sufficient safety mechanism</b>. Even with 99.87% claim coverage and
  0.9807 BERTScore F1, nearly half (`46.65%–50.48%`) of simplified reports across all fine-tuned variants
  contain hard contradictions, certainty escalations, or unentailed phrasings detectable only by an independent
  Stage C semantic auditor. Pairing compact local generators with modality-aware domain routing (`Stage B Guard`)
  and explicit NLI abstention (`Stage C`) converts unsafe ~50%-reliable raw generation into an accountable
  triage workflow that passes verifiably safe summaries immediately while quarantining doubtful outputs for
  clinician inspection.
</p>
"""
    )

    # =========================================================================
    # SECTION 9: PRACTICAL APPLICATIONS, PRIVACY GOVERNANCE & VERIFICATION
    # =========================================================================
    sections.append(
        f"""
<h2>9. Practical Applications, Privacy Architecture, and Software Verification</h2>

<h3>9.1 Clinical Portal Explainability and Claim-Level Source Traceability</h3>
<p>
  Beyond offline benchmarking, ClaimPreserve operates as a deployable reference web application tailored for
  patient-portal companion tooling and clinician-assisted communication workflows. Its four-route Next.js 15
  interface (`/` ingestion &amp; progress polling, `/results` claim-by-claim interactive inspection, `/compare`
  4-arm model benchmarking viewer, and `/research` live corpus/stress-test dashboard) surfaces patient-readable
  explanations side-by-side with exact source sentences and document page badges (`Page N`). Clicking any
  verified or flagged claim highlights the originating source span (`char_start, char_end`) and displays raw
  Stage C entailment, neutral, and contradiction probabilities alongside the specific triage reason (`omitted`,
  `polarity_changed`, `certainty_changed`, `unsupported`, or `inconclusive_human_review`), empowering clinicians
  to sign off or edit only flagged clauses rather than rewriting entire reports manually. When `LOW`-quality
  OCR uploads trigger `HTTP 409`, an intermediate Extracted Text Review screen requires explicit human text
  correction before simplification proceeds.
</p>

<h3>9.2 Ephemeral Zero-Database Privacy Architecture and Containerized Stack</h3>
<p>
  Hospital adoption of external LLM wrappers is routinely blocked by HIPAA and institutional PHI data-egress
  policies [10], [13]. ClaimPreserve enforces strict architectural privacy by design: (1) <b>zero third-party
  network inference</b>—all `RapidOCR`, `FLAN-T5`, and `DeBERTa-v3` artifacts run locally inside the Python
  process; (2) <b>zero persistent SQL/NoSQL database</b>—uploaded bytes and extracted texts reside solely inside
  a thread-safe bounded FIFO RAM `DocumentStore` (<span class="code">max_items = 50</span>) purged on restart
  without writing report bodies to disk or application logs; and (3) decoupled browser `sessionStorage` state
  combined with `Dockerfile.backend` (bundling `tesseract-ocr` fallback alongside ONNX Runtime),
  `Dockerfile.frontend` (standalone Next.js), and CPU/GPU `docker-compose` profiles for single-command
  clinical sandbox deployment.
</p>

<h3>9.3 Automated Software Verification Matrix</h3>
<p>
  Core modules, schema boundaries, OCR preprocessing, cross-organ domain guarding, and deployment
  configurations are verified by automated pytest suites summarized in Table 13. Fifty-one unit and
  pipeline invariant tests across Phases 1–4 and Phase 6 passed offline in 81.22 s, and six non-API
  hybrid OCR and Sinus-CT domain-guard tests passed in 62.58 s (57 tests passed cleanly under direct
  verification; FastAPI `TestClient` endpoint specs were collected separately in repository test suites).
</p>

{_render_table(TABLE_13_SOFTWARE)}
"""
    )

    # =========================================================================
    # SECTION 10: LIMITATIONS, ETHICAL CONSIDERATIONS & FUTURE WORK
    # =========================================================================
    sections.append(
        """
<h2>10. Limitations, Ethical Considerations, and Future Research Directions</h2>

<h3>10.1 Methodological and Dataset Limitations</h3>
<p>
  Six concrete boundaries govern interpretation of these results:
  (1) <b>Weak-Supervision Bias:</b> Training targets in `train` and `val` rely on deterministic RadLex
  paraphrasing (`weak_supervision_v1`) rather than large-scale physician-written consumer explanations,
  capping neural prose variety at the training distribution;
  (2) <b>Non-Radiologist Reference Scale:</b> While `researcher_audited_50` breaks lexicon circularity cleanly,
  human references were authored by a domain researcher rather than a multi-reader panel of board-certified
  radiologists, and comprehensive clinician-likert validation remains unconducted;
  (3) <b>Closed 52-Concept Stage A Ontology:</b> Findings outside `FINDING_ONTOLOGY` (such as specialized
  cardiac devices like `coronary artery stents`) are not extracted symbolically, explaining the 12%–16%
  false-negative miss rate on out-of-ontology synthetic omissions;
  (4) <b>Modality Scope of Neural Checkpoints:</b> Neural `FLAN-T5` weights are fine-tuned solely on OpenI
  chest X-rays, requiring the deterministic cross-organ router (`plain_english.py`) to guard CT sinus,
  brain MRI, abdominal, and musculoskeletal reports rather than unified multi-modality neural weights;
  (5) <b>Residual 32% False-Positive Flagging on Faithful Rewrites:</b> Stage C conservatively flags nearly
  one-third of faithful idiomatic translations as `inconclusive_human_review` when DeBERTa-v3 prefers
  `neutral` over `entailment &ge; 0.55`; and
  (6) <b>Host OCR Fallbacks:</b> Native `tesseract.exe` is omitted on standard Windows hosts outside the
  Docker backend image, and upstream `radgraph==0.1.18` awaits AllenNLP compatibility patching for
  `transformers 5.x`.
</p>

<h3>10.2 Ethical Considerations, Regulatory Scope, and Clinical Safety Governance</h3>
<p>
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
</p>

<h3>10.3 Future Research Directions</h3>
<p>
  Three concrete research avenues extend this architecture naturally:
  (1) <b>Multi-Institution Clinician-Audited Corpora:</b> Extending zero-leakage splits across credentialed
  MIMIC-CXR [11], multi-organ CT/MRI datasets with RadGraph-XL [5] supervision, and double-blind
  radiologist comprehension and safety trials evaluating GREEN error reductions [15];
  (2) <b>Verifier-Guided Closed-Loop Repair &amp; Larger LoRA Models:</b> Training parameter-efficient LoRA
  adapters [27] on larger 1B–3B open-weight clinical backbones using the <b>fixed</b> Phase 4 Stage A extractor,
  and pairing Stage C directly in a generate-verify-repair loop that selectively regenerates only flagged
  contradicted or omitted claims; and
  (3) <b>Expanded Biomedical Ontology &amp; FHIR Integration:</b> Enlarging Stage A coverage via unified
  UMLS concept normalization and building HL7 FHIR / SMART-on-FHIR clinician sign-off queues with encrypted
  audit trails, role-based access control (RBAC), and multilingual lay translation.
</p>
"""
    )

    # =========================================================================
    # SECTION 11: CONCLUSION & REFERENCES
    # =========================================================================
    sections.append(
        f"""
<h2>11. Conclusion</h2>
<p>
  ClaimPreserve demonstrates a principled, 100% locally executable methodology for explainable radiology
  report simplification unifying hybrid document ingestion and ONNX OCR (`Stage 0`), deterministic atomic
  clinical claim decomposition (`Stage A`), domain-guarded sequence-to-sequence simplification (`Stage B`),
  and independent dual-hypothesis NLI verification with abstention (`Stage C`). Across 3,128 deduplicated,
  zero-leakage OpenI chest X-ray reports, fine-tuning compact 77M `FLAN-T5-Small` models elevates patient
  readability by more than 42 FRE points (`24.12 -&gt; 66.78–67.34`) and boosts claim coverage to `99.87%`.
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
</p>

<h2>References</h2>
<table class="ref-table">
{refs_html}
</table>
"""
    )

    return "\n".join(sections)


def _format_prose_html(body_html: str) -> str:
    """Convert any inline Markdown backticks/bold markers to crisp HTML typography."""
    body_html = re.sub(r"`([^`]+)`", r'<span class="code">\1</span>', body_html)
    body_html = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", body_html)
    body_html = body_html.replace(" -&gt; ", " &rarr; ")
    return body_html


def build_html() -> str:
    body_sections = _format_prose_html(_build_body_sections_html())
    abstract_html = "\n".join(f"<p>{_format_prose_html(_esc(p))}</p>" for p in ABSTRACT_PARAGRAPHS)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  body {{
    font-family: "Times New Roman", Times, serif;
    font-size: 11.0pt;
    line-height: 1.44;
    color: #111111;
  }}
  h1 {{
    font-size: 15.5pt;
    line-height: 1.28;
    text-align: center;
    margin-top: 2pt;
    margin-bottom: 10pt;
    color: #000000;
    font-weight: bold;
  }}
  .author-block {{
    text-align: center;
    font-size: 11.0pt;
    line-height: 1.38;
    margin-bottom: 14pt;
    color: #111111;
  }}
  .affiliation {{
    font-size: 10.2pt;
    font-style: italic;
    color: #333333;
  }}
  .abstract-sec {{
    margin-left: 14pt;
    margin-right: 14pt;
    margin-bottom: 10pt;
    padding-top: 6pt;
    padding-bottom: 8pt;
    border-top: 0.6pt solid #333333;
    border-bottom: 0.6pt solid #333333;
  }}
  .abstract-title {{
    text-align: center;
    font-size: 11.2pt;
    font-weight: bold;
    margin-bottom: 4pt;
    color: #000000;
  }}
  .abstract-sec p {{
    font-size: 9.7pt;
    line-height: 1.32;
    margin-bottom: 4.5pt;
    text-align: justify;
  }}
  .keywords {{
    font-size: 9.5pt;
    line-height: 1.30;
    margin-top: 4pt;
    text-align: justify;
  }}
  .page-break {{
    page-break-before: always;
    break-before: page;
  }}
  h2 {{
    font-size: 13.5pt;
    font-weight: bold;
    color: #000000;
    border-bottom: 0.5pt solid #555555;
    padding-bottom: 2.5pt;
    margin-top: 16pt;
    margin-bottom: 7pt;
    page-break-after: avoid;
    break-after: avoid;
  }}
  h3 {{
    font-size: 11.8pt;
    font-weight: bold;
    color: #111111;
    margin-top: 12pt;
    margin-bottom: 4.5pt;
    page-break-after: avoid;
    break-after: avoid;
  }}
  p {{
    margin-top: 0pt;
    margin-bottom: 7.5pt;
    text-align: justify;
  }}
  .keep-together {{
    page-break-inside: avoid;
    break-inside: avoid;
  }}
  .table-caption {{
    font-size: 9.2pt;
    line-height: 1.32;
    margin-top: 8pt;
    margin-bottom: 3pt;
    text-align: justify;
    color: #111111;
  }}
  table.data-table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 2pt;
    margin-bottom: 10pt;
    font-size: 8.2pt;
    line-height: 1.28;
  }}
  table.compact-table {{
    font-size: 7.3pt;
    line-height: 1.24;
  }}
  table.data-table th {{
    color: #000000;
    font-weight: bold;
    text-align: left;
    padding: 3.5pt 3pt;
    border-top: 1.1pt solid #000000;
    border-bottom: 0.7pt solid #000000;
    vertical-align: bottom;
  }}
  table.data-table td {{
    padding: 3pt 3pt;
    border-bottom: 0.35pt solid #cbd5e1;
    vertical-align: top;
    text-align: left;
  }}
  table.data-table tr.last-row td {{
    border-bottom: 1.1pt solid #000000;
  }}
  table.eq-table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 4pt;
    margin-bottom: 7pt;
  }}
  table.eq-table td.eq-math {{
    width: 91%;
    text-align: center;
    font-family: "Times New Roman", Times, serif;
    font-size: 9.1pt;
    padding: 3pt 4pt;
    border: none;
  }}
  table.eq-table td.eq-num {{
    width: 9%;
    text-align: right;
    font-size: 10.2pt;
    padding: 3pt 0pt;
    border: none;
  }}
  .algo-box {{
    border-top: 1.1pt solid #000000;
    border-bottom: 1.1pt solid #000000;
    padding: 4pt 4pt;
    margin-top: 6pt;
    margin-bottom: 8pt;
  }}
  .algo-hdr {{
    font-weight: bold;
    font-size: 9.6pt;
    border-bottom: 0.6pt solid #000000;
    padding-bottom: 2.5pt;
    margin-bottom: 3pt;
    color: #000000;
  }}
  .algo-io {{
    font-size: 8.8pt;
    line-height: 1.26;
    border-bottom: 0.4pt solid #666666;
    padding-bottom: 2.5pt;
    margin-bottom: 3pt;
  }}
  .algo-line {{
    font-size: 8.7pt;
    line-height: 1.24;
    padding-left: 10pt;
    text-indent: -10pt;
    margin-bottom: 1.5pt;
    text-align: justify;
  }}
  .figure {{
    text-align: center;
    margin-top: 10pt;
    margin-bottom: 11pt;
  }}
  .fig-caption {{
    font-size: 9.0pt;
    line-height: 1.32;
    color: #222222;
    text-align: justify;
    margin-top: 4pt;
    margin-left: 10pt;
    margin-right: 10pt;
  }}
  table.ref-table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 4pt;
    font-size: 9.0pt;
    line-height: 1.28;
  }}
  table.ref-table td {{
    border: none;
    vertical-align: top;
    padding: 1.2pt 2pt 3.0pt 0pt;
  }}
  table.ref-table td.ref-num {{
    width: 24pt;
    text-align: left;
    font-weight: normal;
  }}
  table.ref-table td.ref-text {{
    text-align: justify;
    padding-left: 2pt;
  }}
  .code {{
    font-family: "Courier New", Courier, monospace;
    font-size: 9.2pt;
  }}
</style>
</head>
<body>

<h1>{_esc(PAPER_TITLE)}</h1>
<div class="author-block">
  <b>{_esc(PAPER_AUTHORS)}</b><br/>
  <span class="affiliation">{_esc(PAPER_AFFILIATION)}</span>
</div>

<div class="abstract-sec">
  <div class="abstract-title">Abstract</div>
  {abstract_html}
  <div class="keywords"><i><b>Index Terms</b></i>&mdash;{_esc(KEYWORDS)}</div>
</div>
<div class="page-break"></div>

{body_sections}

</body>
</html>
"""


def _strip_html_tags(text: str) -> str:
    txt = re.sub(r'<span class="code">(.*?)</span>', r"`\1`", text, flags=re.DOTALL)
    txt = re.sub(r"<i>(.*?)</i>", r"*\1*", txt, flags=re.DOTALL)
    txt = re.sub(r"<b>(.*?)</b>", r"**\1**", txt, flags=re.DOTALL)
    txt = re.sub(r"<sub>(.*?)</sub>", r"_{\1}", txt, flags=re.DOTALL)
    txt = re.sub(r"<sup>(.*?)</sup>", r"^{\1}", txt, flags=re.DOTALL)
    txt = re.sub(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s+[^>]*)?>", "", txt)
    txt = (
        txt.replace("&rarr;", "->")
        .replace("&ge;", ">=")
        .replace("&le;", "<=")
        .replace("&uarr;", "↑")
        .replace("&darr;", "↓")
        .replace("&minus;", "-")
        .replace("&plusmn;", "±")
        .replace("&deg;", "°")
        .replace("&times;", "x")
        .replace("&middot;", "·")
        .replace("&Sigma;", "Σ")
        .replace("&Beta;", "Β")
        .replace("&Pi;", "Π")
        .replace("&theta;", "θ")
        .replace("&tau;", "τ")
        .replace("&isin;", "∈")
        .replace("&cap;", "∩")
        .replace("&cup;", "∪")
        .replace("&lfloor;", "⌊")
        .replace("&rfloor;", "⌋")
        .replace("&mid;", "|")
        .replace("&hellip;", "...")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", " ")
        .replace("&mdash;", "—")
    )
    return re.sub(r"[ \t]+", " ", txt).strip()


def _md_table(t: dict[str, object]) -> str:
    headers = list(t["headers"])  # type: ignore[arg-type]
    rows = list(t["rows"])  # type: ignore[arg-type]
    out = [f"**{t['caption']}**\n"]
    out.append("| " + " | ".join(str(h) for h in headers) + " |")
    out.append("| " + " | ".join(":---" for _ in headers) + " |")
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def _tex_escape(text: str) -> str:
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "→": r"$\rightarrow$",
        "->": r"$\rightarrow$",
        ">=": r"$\ge$",
        "≥": r"$\ge$",
        "<=": r"$\le$",
        "≤": r"$\le$",
        "↑": r"$\uparrow$",
        "↓": r"$\downarrow$",
        "±": r"$\pm$",
        "°": r"$^\circ$",
        "×": r"$\times$",
        "·": r"$\cdot$",
        "Σ": r"$\Sigma$",
        "Β": r"$\mathrm{B}$",
        "Π": r"$\Pi$",
        "θ": r"$\theta$",
        "τ": r"$\tau$",
        "∈": r"$\in$",
        "∩": r"$\cap$",
        "∪": r"$\cup$",
        "⌊": r"$\lfloor$",
        "⌋": r"$\rfloor$",
        "—": r"---",
    }
    out: list[str] = []
    i = 0
    while i < len(text):
        if text[i : i + 2] in ("->", ">=", "<="):
            out.append(repl[text[i : i + 2]])
            i += 2
            continue
        ch = text[i]
        out.append(repl.get(ch, ch))
        i += 1
    return "".join(out)


def _tex_format(text: str) -> str:
    """Escape plain text for LaTeX and convert Markdown inline emphasis/code to TeX macros."""
    escaped = _tex_escape(text)
    code_tokens: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        idx = len(code_tokens)
        code_tokens.append(rf"\texttt{{{match.group(1)}}}")
        return f"\x00CODE{idx}\x00"

    masked = re.sub(r"`([^`]+?)`", _stash_code, escaped, flags=re.DOTALL)
    masked = re.sub(r"\*\*([^*]+?)\*\*", lambda m: rf"\textbf{{{m.group(1)}}}", masked, flags=re.DOTALL)
    masked = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", lambda m: rf"\textit{{{m.group(1)}}}", masked, flags=re.DOTALL)
    masked = re.sub(
        r"(?<=[A-Za-z0-9\}])\\_\\\{([^}]+?)\\\}",
        lambda m: rf"\textsubscript{{{m.group(1)}}}",
        masked,
    )
    for idx, tok in enumerate(code_tokens):
        masked = masked.replace(f"\x00CODE{idx}\x00", tok)
    return masked


def _tex_equation(eq_html: str) -> str:
    """Convert an HTML display-equation block into clean LaTeX math."""
    body = re.sub(r'<td class="eq-num">.*?</td>', "", eq_html, flags=re.DOTALL)
    body = re.sub(
        r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s+[^>]*)?>",
        lambda m: {"<sub>": "_{", "</sub>": "}", "<sup>": "^{", "</sup>": "}"}.get(m.group(0).lower(), ""),
        body,
    )
    for src_ent, tex_tok in [
        ("&Sigma;", r"\Sigma "),
        ("&Beta;", r"\mathrm{B}"),
        ("&Pi;", r"\Pi "),
        ("&theta;", r"\theta "),
        ("&tau;", r"\tau "),
        ("&isin;", r"\in "),
        ("&cap;", r"\cap "),
        ("&cup;", r"\cup "),
        ("&lfloor;", r"\lfloor "),
        ("&rfloor;", r"\rfloor "),
        ("&mid;", r" \mid "),
        ("&ge;", r"\ge "),
        ("&le;", r"\le "),
        ("&minus;", "- "),
        ("&middot;", r"\cdot "),
        ("&rarr;", r"\to "),
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&amp;", r"\&"),
        ("&nbsp;", " "),
    ]:
        body = body.replace(src_ent, tex_tok)
    body = re.sub(r"(?<=[A-Za-z])_(?=[A-Za-z])", r"\_", body)
    return re.sub(r"\s+", " ", body).strip()


def _tex_table(t: dict[str, object], cols_spec: str) -> str:
    headers = list(t["headers"])  # type: ignore[arg-type]
    rows = list(t["rows"])  # type: ignore[arg-type]
    caption = str(t["caption"]).split(":", 1)[-1].strip()
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        rf"\caption{{{_tex_format(caption)}}}",
        rf"\begin{{tabular}}{{{cols_spec}}}",
        r"\toprule",
        " & ".join(rf"\textbf{{{_tex_format(str(h))}}}" for h in headers) + r" \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(_tex_format(str(c)) for c in r) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def write_synced_sources() -> None:
    """Export synchronized LaTeX (.tex) and Markdown (.md) editions of the research paper."""
    raw_body = _build_body_sections_html()
    tables_by_id = [
        TABLE_1_HYPOTHESES,
        TABLE_2_LITERATURE,
        TABLE_3_DATASET,
        TABLE_4_ENV,
        TABLE_5_TRAINING,
        TABLE_6_TEST_TEXT,
        TABLE_7_TEST_CLINICAL,
        TABLE_8_AUDITED,
        TABLE_9_STRESS_OVERALL,
        TABLE_10_STRESS_CONDITION,
        TABLE_11_OCR,
        TABLE_12_VERDICTS,
        TABLE_13_SOFTWARE,
    ]

    # Build clean Markdown edition from structured paragraphs + canonical tables
    md_lines = [
        f"# {PAPER_TITLE}\n",
        f"**Author:** {PAPER_AUTHORS}  ",
        f"**Affiliation:** {PAPER_AFFILIATION}\n",
        "---\n",
        "## Abstract\n",
    ]
    for ap in ABSTRACT_PARAGRAPHS:
        md_lines.append(ap + "\n")
    md_lines.append(f"**Index Terms:** {KEYWORDS}\n\n---\n")

    # Convert section headers and paragraphs cleanly for Markdown
    cleaned = raw_body
    # Remove HTML tables/divs already represented cleanly
    cleaned_no_tables = re.sub(
        r'<div class="keep-together">.*?</table>\s*</div>',
        "\n[TABLE_PLACEHOLDER]\n",
        cleaned,
        flags=re.DOTALL,
    )
    cleaned_no_figs = re.sub(
        r'<div class="figure keep-together">.*?</div>',
        "\n[FIGURE_PLACEHOLDER]\n",
        cleaned_no_tables,
        flags=re.DOTALL,
    )
    cleaned_no_ref_tbl = re.sub(
        r'<table class="ref-table">.*?</table>',
        "",
        cleaned_no_figs,
        flags=re.DOTALL,
    )

    tokens = re.split(r"(<h2>.*?</h2>|<h3>.*?</h3>|<p>.*?</p>|<table class=\"eq-table\">.*?</table>|<div class=\"algo-box.*?</div>\s*</div>)", cleaned_no_ref_tbl, flags=re.DOTALL)
    tbl_idx = 0
    fig_caps = [
        ("Figure 1", "../results/phase4/figures/system_architecture_pipeline.png", "ClaimPreserve four-stage processing pipeline."),
        ("Figure 2", "../results/phase4/figures/dataset_deduplication_workflow.png", "OpenI zero-leakage deduplication and split workflow."),
        ("Figure 3", "../results/phase4/figures/model_comparison_clinical.png", "Held-out test split clinical preservation comparison."),
        ("Figure 4", "../results/phase4/figures/reliability_error_rates.png", "Stage C clinical error rates across held-out test reports."),
        ("Figure 5", "../results/phase4/figures/model_comparison_text_and_readability.png", "Audited subset text overlap and normalized FRE comparison."),
        ("Figure 6", "../results/phase4/figures/stage_c_stress_test_comparison.png", "Stage C vs. surface similarity cutoffs on 250 stress cases."),
    ]
    fig_idx = 0
    for tok in tokens:
        s = tok.strip()
        if not s:
            continue
        if "[TABLE_PLACEHOLDER]" in s or "[FIGURE_PLACEHOLDER]" in s:
            for line in s.splitlines():
                ls = line.strip()
                if ls == "[TABLE_PLACEHOLDER]" and tbl_idx < len(tables_by_id):
                    md_lines.append(_md_table(tables_by_id[tbl_idx]) + "\n")
                    tbl_idx += 1
                elif ls == "[FIGURE_PLACEHOLDER]" and fig_idx < len(fig_caps):
                    ft, fp, fc = fig_caps[fig_idx]
                    md_lines.append(f"![{ft}]({fp})\n*{ft}: {fc}*\n")
                    fig_idx += 1
                elif ls and not ls.startswith("["):
                    md_lines.append(_strip_html_tags(ls) + "\n")
            continue
        if s.startswith("<h2>"):
            md_lines.append("\n## " + _strip_html_tags(s) + "\n")
        elif s.startswith("<h3>"):
            md_lines.append("\n### " + _strip_html_tags(s) + "\n")
        elif s.startswith("<p>"):
            md_lines.append(_strip_html_tags(s) + "\n")
        elif s.startswith('<table class="eq-table">'):
            m_num = re.search(r'\((\d+)\)', s)
            eq_n = m_num.group(1) if m_num else ""
            eq_txt = _strip_html_tags(re.sub(r'<td class="eq-num">.*?</td>', "", s))
            md_lines.append(f"> **Eq. ({eq_n}):** `{eq_txt}`\n")
        elif s.startswith('<div class="algo-box'):
            md_lines.append("\n> " + _strip_html_tags(s).replace("\n", "\n> ") + "\n")

    for num, body in IEEE_REFERENCES:
        md_lines.append(f"- **{num}** {_strip_html_tags(body)}")

    OUTPUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Build clean LaTeX edition (.tex)
    tex_lines = [
        r"\documentclass[11pt,a4paper]{article}",
        r"\usepackage[margin=0.9in]{geometry}",
        r"\usepackage{times}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{booktabs}",
        r"\usepackage{graphicx}",
        r"\usepackage{array}",
        r"\usepackage{hyperref}",
        r"",
        rf"\title{{{_tex_escape(PAPER_TITLE)}}}",
        rf"\author{{{_tex_escape(PAPER_AUTHORS)} \\ \textit{{{_tex_escape(PAPER_AFFILIATION)}}}}}",
        r"\date{}",
        r"",
        r"\begin{document}",
        r"\maketitle",
        r"",
        r"\begin{abstract}",
    ]
    for ap in ABSTRACT_PARAGRAPHS:
        tex_lines.append(_tex_escape(ap) + "\n")
    tex_lines.extend([
        r"\end{abstract}",
        rf"\noindent\textbf{{Index Terms---}}\textit{{{_tex_escape(KEYWORDS)}}}",
        r"",
    ])

    tbl_specs = [
        "llll", "lllll", "lcccccccc", "lll", "lccccccc",
        "lccccccccc", "lcccccccccc", "lccccccccc", "lccccccccc",
        "lcccccc", "lcccccccc", "lll", "llll",
    ]
    fig_idx = 0
    tbl_idx = 0
    for tok in tokens:
        s = tok.strip()
        if not s:
            continue
        if "[TABLE_PLACEHOLDER]" in s or "[FIGURE_PLACEHOLDER]" in s:
            for line in s.splitlines():
                ls = line.strip()
                if ls == "[TABLE_PLACEHOLDER]" and tbl_idx < len(tables_by_id):
                    tex_lines.append(_tex_table(tables_by_id[tbl_idx], tbl_specs[tbl_idx]))
                    tbl_idx += 1
                elif ls == "[FIGURE_PLACEHOLDER]" and fig_idx < len(fig_caps):
                    ft, fp, fc = fig_caps[fig_idx]
                    tex_lines.extend([
                        r"\begin{figure}[htbp]",
                        r"\centering",
                        rf"\includegraphics[width=0.92\linewidth]{{{fp}}}",
                        rf"\caption{{{_tex_escape(fc)}}}",
                        rf"\label{{fig:{fig_idx+1}}}",
                        r"\end{figure}",
                        "",
                    ])
                    fig_idx += 1
            continue
        if s.startswith("<h2>"):
            title_t = re.sub(r"^\d+\.\s*", "", _strip_html_tags(s))
            if title_t.lower() == "references":
                continue
            tex_lines.append(rf"\section{{{_tex_escape(title_t)}}}")
        elif s.startswith("<h3>"):
            sub_t = re.sub(r"^\d+\.\d+\s*", "", _strip_html_tags(s))
            tex_lines.append(rf"\subsection{{{_tex_format(sub_t)}}}")
        elif s.startswith("<p>"):
            p_clean = re.sub(r"\s+", " ", _strip_html_tags(s)).strip()
            tex_lines.append(_tex_format(p_clean) + "\n")
        elif s.startswith('<table class="eq-table">'):
            tex_lines.extend([r"\begin{equation}", _tex_equation(s), r"\end{equation}", ""])
        elif s.startswith('<div class="algo-box'):
            tex_lines.extend([r"\begin{quote}\small", _tex_format(_strip_html_tags(s)), r"\end{quote}", ""])

    tex_lines.append(r"\begin{thebibliography}{27}")
    for idx_r, (_, body) in enumerate(IEEE_REFERENCES, start=1):
        ref_clean = re.sub(r"\s+", " ", _strip_html_tags(body)).strip()
        tex_lines.append(rf"\bibitem{{ref{idx_r}}} {_tex_format(ref_clean)}")
    tex_lines.extend([r"\end{thebibliography}", r"\end{document}"])

    OUTPUT_TEX.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def generate_pdf() -> tuple[Path, int, int]:
    html_doc = build_html()
    # A4 page geometry (595.28 x 841.89 pt) with generous academic ~0.86 in margins
    mediabox = fitz.paper_rect("a4")
    left_m, top_m, right_m, bottom_m = 62.0, 64.0, 62.0, 62.0
    where = mediabox + (left_m, top_m, -right_m, -bottom_m)

    story = fitz.Story(html=html_doc)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)

    more = True
    while more:
        device = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
    writer.close()

    doc = fitz.open("pdf", buf.getvalue())
    total = len(doc)
    for idx, page in enumerate(doc):
        pno = idx + 1
        if pno > 1:
            page.draw_line(
                fitz.Point(left_m, 47.0),
                fitz.Point(mediabox.width - right_m, 47.0),
                color=(0.55, 0.55, 0.55),
                width=0.45,
            )
            page.insert_text(
                (left_m, 42.0),
                PAPER_SHORT_TITLE,
                fontsize=8.3,
                fontname="tiit",
                color=(0.30, 0.30, 0.30),
            )
        page.insert_text(
            (mediabox.width / 2.0 - 24.0, mediabox.height - 28.0),
            f"Page {pno} of {total}",
            fontsize=9.0,
            fontname="tiro",
            color=(0.25, 0.25, 0.25),
        )

    pdf_bytes = doc.tobytes(garbage=4, deflate=True)
    doc.close()

    OUTPUT_PDF_PRIMARY.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PDF_PRIMARY.write_bytes(pdf_bytes)
    OUTPUT_PDF_FINAL.write_bytes(pdf_bytes)

    return OUTPUT_PDF_PRIMARY, total, len(pdf_bytes)


if __name__ == "__main__":
    write_synced_sources()
    out_path, page_count, size_bytes = generate_pdf()
    print(f"Generated {out_path} ({page_count} pages, {size_bytes} bytes)")
    print(f"Synced copy: {OUTPUT_PDF_FINAL}")
    print(f"LaTeX source: {OUTPUT_TEX} ({OUTPUT_TEX.stat().st_size} bytes)")
    print(f"Markdown source: {OUTPUT_MD} ({OUTPUT_MD.stat().st_size} bytes)")
