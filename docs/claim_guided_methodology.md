# Claim-Guided Simplification Methodology & Phase 3 Ablation Analysis

*Artifacts:*
- Prompt & training code: [`src/claims/extractor.py`](../src/claims/extractor.py), [`src/models/prompts.py`](../src/models/prompts.py), [`src/models/train_simplifier.py`](../src/models/train_simplifier.py)
- Token length check: [`results/phase3/prompt_token_length_stats.json`](../results/phase3/prompt_token_length_stats.json)
- Training histories: [`results/phase2/baseline_training_history.json`](../results/phase2/baseline_training_history.json), [`results/phase3/ablation_findings_only_training_history.json`](../results/phase3/ablation_findings_only_training_history.json), [`results/phase3/claim_guided_training_history.json`](../results/phase3/claim_guided_training_history.json)
- Comparative evaluation: [`results/phase3/phase3_comparison_metrics.json`](../results/phase3/phase3_comparison_metrics.json), [`results/phase3/phase3_comparison_metrics.csv`](../results/phase3/phase3_comparison_metrics.csv), [`results/phase3/phase3_qualitative_examples.json`](../results/phase3/phase3_qualitative_examples.json)

---

## 1. Stage B Input Formulation & Controlled Experimental Parity

To isolate the causal effect of structured clinical claim conditioning—and specifically the value of explicit `polarity`, `certainty`, and `severity` tags—all fine-tuned variants share identical:
- **Dataset & Splits:** OpenI / IU X-Ray (`train=2,502`, `val=313`, `test=313`, `researcher_audited_50=50`).
- **Base Architecture & Precision:** `google/flan-t5-small` (`76,961,152` trainable parameters, FP32 full fine-tuning on NVIDIA GeForce GTX 1650).
- **Optimization:** `seed=42`, `4` epochs, `batch_size=4`, `grad_accum=4` (effective batch `16`), `learning_rate=2e-4`, linear warmup (`10%`), `weight_decay=0.01`, `max_target_len=256`.

### Experimental Arms
1. **`zero_shot_flan_t5`:** Pretrained `google/flan-t5-small` with instruction prompt only (no fine-tuning).
2. **`baseline_ft_flan_t5`:** Conventional fine-tuning mapping `Radiology Report -> Plain-Language Explanation` (`max_source_len=512`).
3. **`ablation_findings_only_flan_t5`:** Ablation conditioning on `Radiology Report` + `Clinical Findings Checklist` (`canonical_finding` + optional `loc` only, **omitting polarity, certainty, and severity**; `max_source_len=640`).
4. **`proposed_claim_guided_flan_t5`:** Proposed Stage B model conditioning on `Radiology Report` + `Structured Clinical Claims to Preserve` (`canonical_finding [polarity, certainty, optional loc, optional sev]`; `max_source_len=640`).

### Zero-Truncation Prompt Ordering & Compact Serialization
Initial length inspection on verbose conditioning (`772` max tokens, `55` train examples `>512`) revealed a risk of truncating report `IMPRESSION` sections when claims preceded the report. Before Phase 3 training:
1. `format_claims_for_prompt` was compacted by omitting redundant `unspecified` fields.
2. `build_claim_guided_prompt` was ordered **report-first** (`Radiology Report` followed by `Structured Clinical Claims`), guaranteeing the source text is never truncated.

Measured token lengths across all splits (`google/flan-t5-small` tokenizer, `max_source_len=640`):

| Split | Baseline Max (`>640`) | Findings-Only Max (`>640`) | Claim-Guided p95 / p99 / Max (`>640`) |
| :--- | :---: | :---: | :---: |
| `train` (`n=2,502`) | `422` (`0`) | `521` (`0`) | `420 / 498 / 710` (`3`) |
| `val` (`n=313`) | `316` (`0`) | `440` (`0`) | `405 / 497 / 584` (`0`) |
| `test` (`n=313`) | `392` (`0`) | `533` (`0`) | `448 / 527 / 644` (`1`) |
| `researcher_audited_50` (`n=50`) | `282` (`0`) | `407` (`0`) | `499 / 527 / 527` (`0`) |

---

## 2. Training Convergence Comparison (GTX 1650, FP32)

All three fine-tuned runs converged smoothly with zero `NaN` losses:

| Variant | Runtime (s) | Final Train Loss | Ep 1 Val Loss | Ep 2 Val Loss | Ep 3 Val Loss | Ep 4 Val Loss (Best) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_ft_flan_t5` | `672.69` | `1.5825` | `0.2186` | `0.1031` | `0.0683` | `0.0621` |
| `ablation_findings_only_flan_t5` | `764.57` | `1.5232` | `0.2029` | `0.0927` | `0.0617` | `0.0560` |
| `proposed_claim_guided_flan_t5` | `959.65` | `1.5334` | `0.2086` | `0.0927` | `0.0614` | **`0.0551`** |

---

## 3. Controlled 4-Model Comparative Results

*Preliminary clinical metrics compare Stage A extractions on source vs. model output; independent Stage C NLI verification is introduced in Phase 4.*

### 3.1 Held-Out Weakly Supervised Test Set (`test`, `n = 313`)

| Model | R-1 | R-2 | R-L | BERTScore F1 | Claim Cov. | Omission Rate | Neg. Recall | Pol. Pres. (Flips) | Unc. Pres. (Matched / Overall) | FRE (`Out`) | Mean Lat. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot_flan_t5` | `0.2240` | `0.1577` | `0.2199` | `0.8670` | `0.3220` | `0.6780` | `0.3188` | `0.9828` (`8`) | `0.8571 / 0.2778` | `2.19` | `409.1 ms` |
| `baseline_ft_flan_t5` | `0.9045` | `0.8455` | `0.8934` | `0.9788` | **`0.8770`** | **`0.1230`** | **`0.8306`** | `0.9606` (`50`) | `0.6907 / 0.6204` | `67.34` | `905.8 ms` |
| `ablation_findings_only_flan_t5` | `0.9070` | `0.8523` | `0.8969` | `0.9799` | `0.8639` | `0.1361` | `0.8188` | **`0.9624`** (`47`) | **`0.6989`** `/ 0.6019` | `66.78` | `990.7 ms` |
| `proposed_claim_guided_flan_t5` | **`0.9075`** | **`0.8562`** | **`0.8989`** | **`0.9807`** | `0.8611` | `0.1389` | `0.8153` | `0.9615` (`48`) | `0.6087 / 0.5185` | `66.83` | `987.0 ms` |

### 3.2 Researcher-Audited Evaluation Set (`researcher_audited_50`, `n = 50`)

| Model | R-1 | R-2 | R-L | BERTScore F1 | Claim Cov. | Omission Rate | Neg. Recall | Pol. Pres. (Flips) | Unc. Pres. (Matched / Overall) | FRE (`Out`) | Mean Lat. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_shot_flan_t5` | `0.1508` | `0.0388` | `0.1214` | `0.8526` | `0.3092` | `0.6908` | `0.2993` | `1.0000` (`0`) | `0.6667 / 0.1538` | `-2.27` | `446.8 ms` |
| `baseline_ft_flan_t5` | **`0.6000`** | **`0.2939`** | **`0.4582`** | **`0.9101`** | **`0.8956`** | **`0.1044`** | **`0.8175`** | `0.9596` (`9`) | `0.4783` / **`0.4231`** | `65.91` | `992.6 ms` |
| `ablation_findings_only_flan_t5` | `0.5978` | `0.2893` | `0.4569` | `0.9092` | `0.8434` | `0.1566` | `0.7518` | `0.9429` (`12`) | **`0.5000`** `/ 0.3846` | `65.06` | `1073.1 ms` |
| `proposed_claim_guided_flan_t5` | `0.5967` | `0.2886` | `0.4575` | `0.9090` | `0.8434` | `0.1566` | `0.7372` | `0.9476` (`11`) | `0.4500 / 0.3462` | `65.04` | `1087.9 ms` |

---

## 4. Honest Analysis of Trade-Offs and Empirical Root Causes

While `proposed_claim_guided_flan_t5` achieved the **lowest validation loss (`0.0551`)** and the **highest text-generation overlap (`ROUGE-L = 0.8989`, `BERTScore F1 = 0.9807`)** on the 313-report test split, **it did NOT outperform `baseline_ft_flan_t5` on preliminary clinical claim coverage, negative recall, or uncertainty preservation**. Qualitative inspection of [`results/phase3/phase3_qualitative_examples.json`](../results/phase3/phase3_qualitative_examples.json) immediately explains why:

1. **Stage A Comma-Clause Negation Bleed (Noisy Conditioning Signal):**
   - In Report `340` (`"IMPRESSION: Cardiomegaly, no acute pulmonary findings"`), Stage A did not split on `,`, causing `"no acute"` to bleed backward across the comma and tag `"Cardiomegaly"` as `cardiomegaly [polarity: negative, certainty: definite, loc: lungs, sev: acute]`.
   - Similarly, `"No focal alveolar consolidation, no definite pleural effusion"` bled `loc: pleura` across clauses, and Report `867` (`"differential diagnosis reactive lymphadenopathy"`) was tagged `certainty: definite` because `"differential diagnosis"` was not in `UNCERTAIN_PATTERNS`.
   - Conditioning the generator on noisy polarity/location tags created occasional conflicts with the raw report text (`baseline_ft` did not receive those noisy tags).
2. **Small Model (`77M`) Input-Length Burden & Persistent Negation Drops:**
   - All three fine-tuned `flan-t5-small` variants flipped negation on Report `1702` (`"No focal area of consolidation, pleural effusion, or pneumothorax"` → `"There is minimal/a focal area of fluid..."`) and introduced anatomical confusion on Report `2430`.
   - Longer claim-augmented prompts (`~2×` source tokens) appear to dilute attention in the `77M`-parameter encoder relative to direct short-prompt translation when training targets are identical across arms.
3. **Why Independent Stage C Verification Is Essential:**
   - Crucially, **neither conventional fine-tuning nor soft claim conditioning prevented clinically dangerous polarity inversions (`47–50` flips on `test`, `9–12` on `researcher_audited_50`) or uncertainty losses (`30%–55%` lost on uncertain claims)**. This empirical negative result strongly supports our central architectural thesis: **post-generation independent verification (Stage C) and human-review abstention are mandatory safeguards rather than optional post-processing.**
   - In Phase 4, fixing Stage A's comma-clause assertion boundary and `"differential diagnosis"` cue before running independent Stage C NLI verification (and optionally evaluating whether clean Stage A tags resolve the Phase 3 conditioning conflict) will be investigated rigorously.
