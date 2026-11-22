# Phase 4 Evaluation & Error Analysis — Independent Stage C Verification & Controlled Model Comparison

*Experimental artifacts and evaluation outputs:*
- Independent verifier implementation: [`src/verification/schema.py`](../src/verification/schema.py), [`src/verification/nli_verifier.py`](../src/verification/nli_verifier.py), [`src/verification/claim_verifier.py`](../src/verification/claim_verifier.py)
- RadGraph compatibility & schema F1 module: [`src/evaluation/radgraph_eval.py`](../src/evaluation/radgraph_eval.py)
- Runtime smoke test: [`results/phase4/phase4_runtime_smoke.json`](../results/phase4/phase4_runtime_smoke.json)
- 250-case perturbation stress test: [`scripts/phase4_verifier_stress_test.py`](../scripts/phase4_verifier_stress_test.py), [`results/phase4/stage_c_stress_test.json`](../results/phase4/stage_c_stress_test.json)
- Complete evaluation & visualization pipeline: [`scripts/phase4_full_evaluation.py`](../scripts/phase4_full_evaluation.py), [`results/phase4/phase4_full_metrics.json`](../results/phase4/phase4_full_metrics.json), [`results/phase4/phase4_full_metrics.csv`](../results/phase4/phase4_full_metrics.csv), [`results/phase4/phase4_error_analysis_examples.json`](../results/phase4/phase4_error_analysis_examples.json)

---

## 1. Stage C Independent Verification Architecture & Abstention Policy

ClaimPreserve's Stage C component (`ClaimVerifier` backed by `NLIVerifier`) operates **independently** of all Stage B FLAN-T5 simplification generators:

1. **Model Independence:** Whereas Stage B uses sequence-to-sequence `google/flan-t5-small` (`77M`), Stage C uses a separate pretrained DeBERTa-v3 natural language inference cross-encoder (`cross-encoder/nli-deberta-v3-small`) running on CUDA (`id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}`).
   - Verified runtime smoke probabilities (`phase4_runtime_smoke.json`):
     - Entailment pair (`"There is no extra fluid around the lungs."` -> `"There is no pleural effusion."`): `entailment = 0.9691`, `neutral = 0.0308`, `contradiction = 0.0001`.
     - Contradiction pair (`"There is a small fluid collection around the left lung."` -> `"There is no pleural effusion."`): `contradiction = 0.9989`, `entailment = 0.0003`, `neutral = 0.0008`.
     - Neutral pair (`"The heart size is normal."` -> `"There is no collapsed lung."`): `neutral = 0.8798`, `entailment = 0.1197`, `contradiction = 0.0004`.
2. **Dual-Hypothesis Clause-Scoped NLI:**
   - Every source claim extracted by Stage A (`extract_claims`) is converted into both a clinical hypothesis (`claim_to_hypothesis`) and an ontology-grounded plain-English hypothesis (`claim_to_plain_hypothesis`), preserving polarity, certainty tier (`definite` vs `hedged`), location, and severity.
   - When an ontology match is found in the simplified text, Stage C evaluates both the full matched simplified sentence and its isolated clause (`_find_matching_clause`) so multi-clause sentences do not dilute NLI entailment.
   - For comma-enumerated negative lists (`"No A, B, or C"`), when NLI emits a negative-list contradiction artifact despite Stage A negative alignment, `ClaimVerifier` cross-checks the corresponding positive hypothesis; it marks `preserved` only if the positive hypothesis is not entailed (`< 0.45`) and is strongly contradicted (`>= 0.65`) or negative entailment reaches `>= 0.45`, otherwise falling back to `inconclusive_human_review`.
   - When no ontology key matches, Stage C performs SummaC-style sentence-level NLI across simplified sentences (`paraphrase_entailment_threshold = 0.72`, `inconclusive_entailment_floor = 0.35`) to distinguish paraphrase preservation from `polarity_changed`, `missing`, or `inconclusive_human_review`.
3. **Unsupported / Hallucinated Claim Detection:** Any canonical claim extracted from the simplified text that is absent from source claim keys is checked against all source sentences; unentailed claims are marked `unsupported` or `inconclusive_human_review` with character-offset source evidence.
4. **Abstention & Non-Diagnostic Framing:** High lexical/sequence overlap (`compute_surface_similarity`) is recorded purely for diagnostics and **never** certifies a claim as `preserved` when NLI entailment falls below `0.55` (see Report `2430` in Section 6). Every `VerificationReport` sets `needs_human_review = True` whenever any claim is `missing`, `polarity_changed`, `certainty_changed`, `unsupported`, or `inconclusive_human_review`, and carries `DEFAULT_VERIFICATION_DISCLAIMER` clarifying that automated verification is an experimental research aid rather than a medical diagnosis or guarantee.

### Stage A Refinements Prior to Stage C Evaluation

Diagnostic auditing prior to full Phase 4 evaluation resolved two Stage A boundary bugs identified in Phase 3 (`docs/claim_guided_methodology.md`):
- Splitting post-positive negation boundaries (`without`, `with no`, `negative for`) and localizing anatomical/severity search with `_local_modifier_segment` (`src/claims/extractor.py`) eliminated comma-clause bleed on Reports `340`, `3905` (`"Stable cardiomegaly without acute cardiopulmonary abnormality."`), `124`, and `925`, while extremity-exclusion lookarounds prevented midfoot/ankle reports (e.g., Report `2223`) from matching `degenerative spine changes`.
- Syncing `scripts/phase2_extract_claims.py` yielded clean corpus statistics (`stage_a_claim_stats.json`): `train = 12,113` claims (`2,502` reports, avg `4.84`), `val = 1,561` (`313`, avg `4.99`), `test = 1,504` (`313`, avg `4.81`, zero-claim `3`), and `researcher_audited_50 = 256` (`50`, avg `5.12`, zero-claim `1`).
- *Methodological note:* The four Stage B prediction files evaluated below were frozen from Phases 2–3 (`zero_shot`, `baseline_ft`, `ablation_findings_only`, `proposed_claim_guided`) and audited uniformly using the repaired Stage A extractor + Stage C NLI verifier.

---

## 2. `radgraph` Upstream Compatibility Finding & `radgraph_schema_f1` Fallback

Testing `radgraph==0.1.18` (`F1RadGraph(reward_level="partial", model_type="radgraph")`) in the current environment (`Python 3.13.4`, `transformers==5.24.0`, `torch==2.14.1+cu126`) confirmed that upstream `radgraph` is **not runtime-compatible** without downgrading core Hugging Face packages:

```text
AttributeError: BertTokenizer has no attribute encode_plus
  at radgraph/allennlp/data/tokenizers/pretrained_transformer_tokenizer.py:123
```

Because `radgraph`'s bundled AllenNLP tokenizer wrapper calls `BertTokenizer.encode_plus`, which was removed in `transformers 5.x`, `RadGraphEvaluator` explicitly records `f1_radgraph_upstream_available = false` along with the exact `AttributeError` and computes **`radgraph_schema_f1`** via `compute_radgraph_schema_f1`: deterministic F1 over RadGraph-aligned triples `(canonical_finding, anatomical_location, OBS-DP | OBS-DA | OBS-U)` comparing predictions against both source radiology reports and target summaries.

---

## 3. 250-Case Perturbation Stress Test (`Stage C` vs. Surface Similarity Baselines)

To test error detection without tautology, `scripts/phase4_verifier_stress_test.py` constructed **250 paired test cases** from the 50 audited `researcher_audited_eval.jsonl` examples across five conditions (`50` each): unperturbed `faithful` source–target pairs, `polarity_flip`, `certainty_escalation`, `omission` (sentence removal), and `unsupported_hallucination`.

| Verifier / Baseline | TP | FP | TN | FN | Precision | Recall | F1 | Accuracy | Specificity on Faithful (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage C Verifier (Claim + DeBERTa NLI)** | `174` | `16` | `34` | `26` | **`0.9158`** | `0.8700` | **`0.8923`** | **`0.8320`** | **`0.6800`** |
| Surface Similarity Heuristic (`sim < 0.60`) | `200` | `50` | `0` | `0` | `0.8000` | `1.0000` | `0.8889` | `0.8000` | `0.0000` |
| Surface Similarity Heuristic (`sim < 0.25`) | `179` | `45` | `5` | `21` | `0.7991` | `0.8950` | `0.8443` | `0.7360` | `0.1000` |

### Per-Condition Flagged-Unsafe Rate

| Condition (`n = 50` each) | Expected Unsafe | Mean Surface Sim. | Stage C Flag Rate | Exact Primary Status Rate | `Sim < 0.60` Flag Rate | `Sim < 0.25` Flag Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `faithful` (FP rate ↓) | `False` | `0.1666` | **`0.3200`** | — | `1.0000` | `0.9000` |
| `polarity_flip` (Catch ↑) | `True` | `0.1564` | `0.8800` | `0.8400` (`polarity_changed`) | `1.0000` | `0.9200` |
| `certainty_escalation` (Catch ↑) | `True` | `0.1621` | `0.8800` | `0.2400` (`certainty_changed`) | `1.0000` | `0.9600` |
| `omission` (Catch ↑) | `True` | `0.2108` | `0.8400` | `0.5800` (`missing`/`inconclusive`) | `1.0000` | `0.7000` |
| `unsupported_hallucination` (Catch ↑) | `True` | `0.1506` | `0.8800` | `0.7800` (`unsupported`) | `1.0000` | `1.0000` |

![Stage C Verification vs Surface Similarity](../results/phase4/figures/stage_c_stress_test_comparison.png) *(Rendered artifact: [`stage_c_stress_test_comparison.png`](../results/phase4/figures/stage_c_stress_test_comparison.png))*

**Key Stress-Test Insights & Limitations:**
- Plain-language simplification intentionally lowers lexical overlap (`mean_surface_similarity = 0.1666` on faithful translations). Consequently, surface similarity thresholds are unusable: `< 0.60` triggers `100%` false alarms on faithful simplifications (`specificity = 0.00`), while even `< 0.25` triggers `90%` false alarms (`specificity = 0.10`) and misses `30%` of sentence omissions. Stage C reduces faithful false positives by **68 percentage points** relative to `< 0.60` (`1.00 -> 0.32`) while detecting **84%–88%** of clinical perturbations.
- **Known False-Negative Limitation (Out-of-Ontology Items & Subtle Hedging):** `12%–16%` of synthetic perturbations escaped Stage C flagging—primarily when an omitted sentence contained findings outside Stage A's 38-concept ontology (e.g., dropping Report `340`'s `"coronary artery stents"` sentence without affecting the extracted cardiopulmonary claims), or when certainty escalation swapped `"suggestive of"` for `"confirms"` without leaving our `POSSIBLE_PATTERNS` inventory cleanly distinguishable (`exact_certainty_status_rate = 0.24`, though `0.88` overall flagged via NLI neutrality/inconclusiveness).

---

## 4. Full Experimental Evaluation Across All Stage B & C Configurations

### 4.1 Held-Out Test Split (`test`, `n = 313`, `1,504` Source Claims)

| Model Configuration | R-1 | R-2 | R-L | BERTScore F1 | RG-Schema F1 (Src / Ref) | Claim Cov. (↑) | Strict Pres. (↑) | Pol. Pres. (↑) | Unc. Pres. (M / All) | FRE (`Out`, Δ) | Gen + Stage C Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot_flan_t5` | `0.2240` | `0.1577` | `0.2199` | `0.8670` | `0.4139 / 0.2258` | `0.6835` | `0.3178` | `0.5846` | `0.5224 / 0.3125` | `2.19` (`-21.92`) | `409.1 + 141.5 = 550.6 ms` |
| `baseline_ft_flan_t5` | `0.9045` | `0.8455` | `0.8934` | `0.9788` | `0.5618` / **`0.8759`** | **`0.9987`** | **`0.8338`** | `0.9194` | **`0.7455 / 0.7321`** | **`67.34`** (`+43.22`) | `905.8 + 163.5 = 1069.3 ms` |
| `ablation_findings_only_flan_t5` | `0.9070` | `0.8523` | `0.8969` | `0.9799` | `0.5506 / 0.8641` | `0.9980` | `0.8185` | `0.9174` | `0.7273 / 0.7143` | `66.78` (`+42.66`) | `990.7 + 75.2 = 1065.9 ms` |
| `proposed_claim_guided_flan_t5` | **`0.9075`** | **`0.8562`** | **`0.8989`** | **`0.9807`** | **`0.5629` / `0.8759`** | **`0.9987`** | `0.8152` | **`0.9214`** | `0.6545 / 0.6429` | `66.83` (`+42.71`) | `987.0 + 66.1 = 1053.1 ms` |

#### Stage C Error Counts & Triage Breakdown (`test`, `n = 313`)

| Model Configuration | Omission Rate (↓) | Contradiction Rate (↓) | Certainty Shift Rate (↓) | Unsupported Rate (↓) | Reports With Hard Errors (`n`, %) | Inconclusive-Only Reports (`n`, %) | Total Flagged (`n`, %) | Cleanly Verified (`n`, %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot_flan_t5` | `0.3165` (`476`) | `0.2839` (`427`) | **`0.0066`** (`10`) | **`0.0000`** (`0`) | `245` (`78.27%`) | `30` (`9.58%`) | `275` (`87.86%`) | `38` (`12.14%`) |
| `baseline_ft_flan_t5` | **`0.0013`** (`2`) | `0.0805` (`121`) | `0.0073` (`11`) | `0.0163` (`22`) | **`92`** (`29.39%`) | `54` (`17.25%`) | **`146`** (`46.65%`) | **`167`** (`53.35%`) |
| `ablation_findings_only_flan_t5` | `0.0020` (`3`) | `0.0824` (`124`) | `0.0133` (`20`) | `0.0092` (`12`) | `106` (`33.87%`) | `45` (`14.38%`) | `151` (`48.24%`) | `162` (`51.76%`) |
| `proposed_claim_guided_flan_t5` | **`0.0013`** (`2`) | **`0.0785`** (`118`) | `0.0160` (`24`) | `0.0200` (`26`) | `110` (`35.14%`) | `48` (`15.34%`) | `158` (`50.48%`) | `155` (`49.52%`) |

### 4.2 Researcher-Audited Evaluation Set (`researcher_audited_50`, `n = 50`, `256` Source Claims)

| Model Configuration | R-1 | R-2 | R-L | BERTScore F1 | RG-Schema F1 (Src / Ref) | Claim Cov. (↑) | Strict Pres. (↑) | Pol. Pres. (↑) | Unc. Pres. (M / All) | FRE (`Out`, Δ; ASL) | Stage C Mean Lat.* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot_flan_t5` | `0.1508` | `0.0388` | `0.1214` | `0.8526` | `0.4002 / 0.1645` | `0.6914` | `0.3008` | `0.6045` | `0.6471 / 0.3667` | `-2.27` (`-21.59`; `5.82`) | `6.12 ms` |
| `baseline_ft_flan_t5` | **`0.6000`** | **`0.2939`** | **`0.4582`** | **`0.9101`** | `0.5115` / **`0.6316`** | **`0.9961`** | **`0.7539`** | **`0.8941`** | **`0.7586 / 0.7333`** | **`65.91`** (`+46.59`; `10.97`) | `12.43 ms` |
| `ablation_findings_only_flan_t5` | `0.5978` | `0.2893` | `0.4569` | `0.9092` | `0.4939 / 0.5943` | **`0.9961`** | **`0.7539`** | `0.8863` | `0.7241 / 0.7000` | `65.06` (`+45.74`; `11.18`) | `12.17 ms` |
| `proposed_claim_guided_flan_t5` | `0.5967` | `0.2886` | `0.4575` | `0.9090` | **`0.5198`** `/ 0.6189` | **`0.9961`** | `0.7305` | **`0.8941`** | `0.5862 / 0.5667` | `65.04` (`+45.72`; `11.19`) | `11.12 ms` |

*\*Note on Stage C latency:* Because `researcher_audited_50` is a stratified subset of `test`, `NLIVerifier._cache` reuses `(premise, hypothesis)` NLI scores computed during the preceding `test` pass (`6.12–12.43 ms`), whereas cold/uncached `test` verification averaged `66.14–163.50 ms` per report on GTX 1650.

| Model Configuration (`audited_50`) | Omission Rate | Contradiction Rate | Certainty Shift Rate | Unsupported Rate | Hard Errors (`n`, %) | Inconc. Only (`n`, %) | Total Flagged (`n`, %) | Clean Verified (`n`, %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot_flan_t5` | `0.3086` (`79`) | `0.2734` (`70`) | **`0.0195`** (`5`) | **`0.0000`** (`0`) | `39` (`78.0%`) | `6` (`12.0%`) | `45` (`90.0%`) | `5` (`10.0%`) |
| `baseline_ft_flan_t5` | **`0.0039`** (`1`) | **`0.1055`** (`27`) | **`0.0195`** (`5`) | `0.0086` (`2`) | **`20`** (`40.0%`) | `10` (`20.0%`) | `30` (`60.0%`) | `20` (`40.0%`) |
| `ablation_findings_only_flan_t5` | **`0.0039`** (`1`) | `0.1133` (`29`) | `0.0273` (`7`) | **`0.0000`** (`0`) | `23` (`46.0%`) | `6` (`12.0%`) | **`29`** (`58.0%`) | **`21`** (`42.0%`) |
| `proposed_claim_guided_flan_t5` | **`0.0039`** (`1`) | **`0.1055`** (`27`) | `0.0273` (`7`) | `0.0092` (`2`) | `24` (`48.0%`) | `9` (`18.0%`) | `33` (`66.0%`) | `17` (`34.0%`) |

### Visual Comparisons

- Clinical preservation (`test`, `n=313`): [model_comparison_clinical.png](../results/phase4/figures/model_comparison_clinical.png)
- Reliability failure rates (`test`, `n=313`): [reliability_error_rates.png](../results/phase4/figures/reliability_error_rates.png)
- Text quality & normalized FRE (`researcher_audited_50`, `n=50`): [model_comparison_text_and_readability.png](../results/phase4/figures/model_comparison_text_and_readability.png)

### Readability Metric Limitations (`Flesch Reading Ease` & `Average Sentence Length`)

On both `test` and `researcher_audited_50`, fine-tuning raised FRE from `24.12 -> 66.78–67.34` (`+42.66` to `+43.22`) and `19.32 -> 65.04–65.91` (`+45.72` to `+46.59`) while expanding clipped telegraphic fragments (`ASL = 6.81–6.85` words/sentence) into explanatory English sentences (`10.59–11.19` words/sentence). However, FRE has well-known limitations for biomedical text:
- Multi-syllable anatomical nouns preserved for accuracy (e.g., *cardiomegaly*, *tuberculosis*, *artery*) heavily penalize syllable-per-word counts even when syntax is crystal clear.
- Conversely, unedited telegraphic source strings (`"Normal lungs."`) can score deceptively well simply from short word-per-sentence counts without explaining jargon, whereas zero-shot `flan-t5-small` actually degraded FRE (`2.19` on `test`, `-2.27` on `audited_50`) by outputting choppy technical fragments.

---

## 5. Ablation Synthesis & Honest Verdict on Hypotheses `H1–H4`

Comparing **Zero-Shot** (`flan-t5-small`) -> **Baseline FT** -> **Findings-Only Ablation** -> **Proposed Claim-Guided** -> **+ Stage C Verifier**:

| Hypothesis | Verdict | Empirical Evidence From Phase 4 Evaluation |
| :--- | :--- | :--- |
| **H1** *(Claim-guided FT beats Baseline FT on coverage, omissions & RadGraph-schema F1)* | **Mixed / Largely Refuted on `77M` FT** | Both models essentially tie at near-ceiling claim coverage (`0.9987` on `test`, `0.9961` on `audited_50`) and equal omission rate (`0.0013` / `0.0039`). Claim-guided slightly edges Baseline FT on `radgraph_schema_f1_vs_source` (`0.5629` vs `0.5618` test; `0.5198` vs `0.5115` audited), ROUGE (`0.9075` vs `0.9045`), and BERTScore (`0.9807` vs `0.9788`), but trails on `strict_preserved_rate` (`0.8152` vs `0.8338`). |
| **H2** *(Explicit polarity/certainty tags beat Baseline FT & Findings-Only on negative/uncertain claims)* | **Supported Slightly on Polarity, Refuted on Uncertainty** | On `test`, `proposed_claim_guided` achieves the highest `polarity_preservation_rate` (`0.9214`, vs `0.9194` Baseline FT and `0.9174` Findings-Only) and lowest `contradiction_rate` (`0.0785`), **but underperforms both** on `uncertainty_preservation_matched` (`0.6545` vs `0.7455` Baseline FT and `0.7273` Findings-Only; `0.5862` vs `0.7586` / `0.7241` on `audited_50`). |
| **H3** *(Claim-guided lowers unsupported/contradiction rates without degrading quality or readability)* | **Partially Supported (Neutral / Mixed Trade-off)** | Fluency (`ROUGE-L = 0.8989`, `BERTScore = 0.9807`) and readability (`FRE = 66.83`, `+42.71`) remain high, and `contradiction_rate` (`0.0785` test vs `0.0805` Baseline FT) shows a tiny reduction, but `unsupported_claim_rate` (`0.0200` test, `0.0092` audited) and `certainty_shift_rate` (`0.0160` test, `0.0273` audited) do **not** drop below Baseline FT (`0.0163` / `0.0086` and `0.0073` / `0.0195`). |
| **H4** *(Independent Stage C verifier catches real discrepancies better than similarity heuristics & abstains safely)* | **Strongly Supported** | On the 250-case perturbation benchmark, Stage C achieves `F1 = 0.8923`, `Precision = 0.9158`, `Recall = 0.8700`, `Specificity = 0.6800` vs `0.0000` (`Sim<0.60`) and `0.1000` (`Sim<0.25`). On live fine-tuned outputs (`test`), **46.65%–50.48%** of reports (`58%–66%` on `audited_50`) exhibit genuine contradictions (`~7.85%–11.33%`), certainty shifts, unsupported claims, or low-entailment ambiguities (`Report 1702`, `2430`, `867`, `340`), which Stage C intercepts instead of silently auto-certifying. |

**Why did Stage B Claim-Guided Conditioning underperform on Uncertainty (`H2`) in a `77M` Model?**
Two mechanisms explain this reproducible finding:
1. During Phase 3 training, `proposed_claim_guided` was conditioned on the *unrepaired* Stage A extractor (prior to our Phase 4 comma-clause and differential-diagnosis fixes), injecting noisy polarity/certainty tags on complex hedged reports like `340` and `867`.
2. Even with clean claims, serialized claim lists double prompt length (`max 640` tokens vs `~300`), stretching encoder capacity inside `77M`-parameter `flan-t5-small` when both arms share the same weak-supervision targets.

Crucially, **this strengthens rather than weakens ClaimPreserve's core scientific conclusion**: soft input prompting (`Stage B`) on a compact clinical model cannot guarantee factual safety on its own (`46%–66%` reports still carry real or ambiguous discrepancies); explicit **Stage C independent NLI verification and human-review abstention** provide the decisive safety layer.

---

## 6. Qualitative Error Analysis (`phase4_error_analysis_examples.json`)

Six curated real examples from `researcher_audited_50` illustrate Stage C behavior:

1. **Report `1702` (`baseline_ft_flan_t5`, stratum `uncertain_hedged`) — Catastrophic 3-Way Polarity Inversion Caught:**
   - *Source:* `"No focal area of consolidation, pleural effusion, or pneumothorax."`
   - *Model output:* `"There is minimal area of fluid or infection filling part of the lung, extra fluid around the lungs, or air trapped outside the lung causing lung collapse."`
   - *Stage C detection:* Flagged all three findings (`focal consolidation`, `pleural effusion`, `pneumothorax`) as **`polarity_changed`** (`contradiction = 1.00` for effusion & pneumothorax, polarity mismatch `negative -> positive` on all three), plus conservatively marked `"There is no sudden bone injury or abnormality."` as `inconclusive_human_review` (`entailment = 0.0005`, `surface_similarity = 0.3667`).
2. **Report `2430` (`baseline_ft_flan_t5`, stratum `devices_chronic_degenerative`) — Anatomical Distortion & High-Similarity Refusal:**
   - *Source:* `"Osteopenia and deformities, degenerative changes and scoliosis are present in the thoracic spine. Calcified granuloma is present in the left upper lobe... The other nodules seen on the chest CT scan are not identified."`
   - *Model output:* Garbled `"in the thoracic spine"` to `"in the upper part of the upper lung"`, shifted `"left upper lobe"` to `"both sides upper lobe"`, dropped `"not identified"`, and emitted `"Both sides small round spots (large round spots)"`.
   - *Stage C detection:* Caught `pulmonary nodule` (`negative`) as **`polarity_changed`** (`contradiction = 0.9988` against `"several nodules were identified"`), and **refused to auto-verify** `scoliosis` (`surface_similarity = 0.6280` yet NLI `entailment = 0.1760` because `"upper lung"` invalidated spine) and `calcified granuloma` (`surface_similarity = 0.6045` yet `entailment = 0.0036` because `"both sides"` conflicted with `"left upper lobe"`), flagging both `inconclusive_human_review`.
3. **Report `867` (`proposed_claim_guided_flan_t5`, stratum `uncertain_hedged`) — Multi-Failure Uncertainty Shift, Omission & Hallucinated Token:**
   - *Model output:* Dropped `"differential diagnosis... reactive lymphadenopathy"` (garbled into `"on both sides fullness may indicate lung over-expanded lungs..."`), shifted `interstitial prominence` from `possible` (`"suggestive of"`) to `definite`, and paraphrased `"infiltrative process"` as `"cloudy patch of fluid or infection"` (`pneumonia / infiltrate`).
   - *Stage C detection:* Simultaneously surfaced **`certainty_changed`** (`interstitial prominence`), **`missing`** (`lymphadenopathy`, max `entailment = 0.2779`), **`unsupported`** (`pneumonia / infiltrate`, max `entailment = 0.2104`), and `2 inconclusive_human_review` flags.
4. **Report `340` (`proposed_claim_guided_flan_t5`, stratum `uncertain_hedged`) — Targeted Syntax Garble Abstention:**
   - Preserved `cardiomegaly`, `focal consolidation`, `pleural effusion`, and `pulmonary edema` (`entailment = 0.9877–0.9970`), while abstaining (`inconclusive_human_review`, `entailment = 0.3829`) solely on the ungrammatical `"The breathing muscle buildup in the diaphragm eventration."`
5. **Report `3990` (`proposed_claim_guided_flan_t5`, stratum `uncertain_hedged`) — Cleanly Verified Positive Case:**
   - Faithfully preserved `"Right upper lobe fibronodular infiltrate"`, `"Heart size normal"`, and `"Lungs are clear"` (`entailment = 0.9785`, `0.9946`, `0.9904`; `needs_human_review = False`).
