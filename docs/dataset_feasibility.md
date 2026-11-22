# Dataset Feasibility & Provenance Protocol — ClaimPreserve

*Probe artifact:* [`results/phase1/dataset_feasibility.json`](../results/phase1/dataset_feasibility.json) (captured `2026-11-21T15:54:16Z` via read-only HTTP HEAD and metadata JSON API requests; no bulk archives or model weights were downloaded in Phase 1).

---

## 1. Live Probe Results Summary

### 1.1 Primary Radiology Source (OpenI / IU X-Ray)

| Source | Endpoint | Status | Size | Format / Notes |
| :--- | :--- | :--- | :--- | :--- |
| **OpenI IU X-Ray XML Reports** (`NLMCXR_reports.tgz`) | `https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz` | `200 OK` (`reachable=True`) | `1,112,632` bytes (`1.061 MB`) | `application/x-gzip`; `Last-Modified: Tue, 06 Jun 2017 13:24:26 GMT`. Contains structured de-identified chest X-ray XML reports (~3,955 reports per Demner-Fushman et al., 2016) without needing the multi-gigabyte image archive. |
| **HF Mirror (`ykumards/open-i`)** | `https://huggingface.co/api/datasets/ykumards/open-i` | `200 OK` (`gated=False`) | `1K<n<10K` (7 files) | `license: cc-by-nd-4.0`. Useful as a secondary mirror check, though `CC-BY-ND-4.0` restricts derivative redistribution; direct acquisition of `NLMCXR_reports.tgz` from NLM OpenI is therefore strongly preferred as primary source. |

### 1.2 General Medical Simplification Datasets Probed

| Dataset (`repo_id`) | Status | Gated | Size Category | License | Relevance & Gap Analysis |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `cbasu/Med-EASi` | `200 OK` | `False` | `1K<n<10K` (`train.csv`, `validation.csv`, `test.csv`) | `null` on HF card | Crowdsourced medical sentence simplification annotated for edit types (Basu et al., AAAI 2023). General clinical/medical prose rather than diagnostic chest X-ray syntax; license unspecified on HF card. |
| `liliya-makhmutova/medical_texts_simplification` | `200 OK` | `False` | `n<1K` (65 files) | `cc-by-nc-4.0` | Contains ~30 triples across specialties including a tiny radiology subset; far too small for fine-tuning and includes non-commercial restriction, though helpful as an external sanity-check reference. |
| `GEM/cochrane-simplification` | `200 OK` | `False` | 8 files (`train/val/test.json`) | `cc-by-4.0` | Biomedical systematic-review abstract simplification (Devaraj et al., NAACL 2021). Covers clinical trial abstracts, not telegraphic radiology findings, pertinent negatives, or anatomic qualifiers. |

### 1.3 MIMIC-CXR Assessment

- **Status:** Credentialed PhysioNet access and a signed Data Use Agreement (DUA) are mandatory before downloading or sharing MIMIC-CXR (Johnson et al., 2019).
- **Decision:** MIMIC-CXR is **not** assumed available in this environment. In Phase 2, `src/data/` will support a documented optional local MIMIC-CXR CSV/text adapter for users with PhysioNet credentials, while all reproducible core experiments run on openly accessible **IU X-Ray / OpenI (`NLMCXR_reports.tgz`)**.

---

## 2. Critical Finding: Why Report `IMPRESSION` ≠ Plain-Language Summary

Direct inspection of IU X-Ray schema conventions (Demner-Fushman et al., *JAMIA* 2016) confirms that radiology reports contain structured sections such as `INDICATION`, `COMPARISON`, `FINDINGS`, and `IMPRESSION`.

**Crucial methodological constraint:** The `IMPRESSION` section is **not** an expert-written patient-friendly simplification. Rather, `IMPRESSION` is a compressed clinical synthesis written *by a radiologist for referring physicians*, preserving dense jargon (*e.g.*, *"Mild bibasilar atelectasis; no acute cardiopulmonary abnormality"*) while often omitting normal anatomical negatives detailed in `FINDINGS`. Treating `FINDINGS -> IMPRESSION` as simplification would train the model to summarize into medical shorthand rather than plain English—and would incentivize omitting pertinent negatives.

Because **no large, openly licensed paired corpus of authentic chest radiology reports matched with human-written lay explanations currently exists**, Phase 2 will implement a strictly documented, non-circular weak-supervision training target pipeline paired with a small manually audited evaluation benchmark.

---

## 3. Phase 2 Data Pipeline & Anti-Leakage Protocol

### 3.1 Acquisition, Parsing, and Normalization

1. Download `NLMCXR_reports.tgz` (~1.061 MB) into `data/raw/openi/` (gitignored).
2. Parse each XML file safely (`defusedxml` / standard XML element extraction), retaining:
   - Report / patient UID (`uid` / filename stem)
   - `INDICATION`, `COMPARISON`, `FINDINGS`, `IMPRESSION`
   - Normalized combined source text (`FINDINGS` + `IMPRESSION`, plus `INDICATION` metadata)
3. Clean whitespace, de-identification placeholders (`XXXX`), and empty/malformed reports (dropping reports with neither usable `FINDINGS` nor `IMPRESSION`), recording exact retention counts.

### 3.2 Duplicate Detection and Patient-Level Splitting (Pre-Split)

To prevent train–test leakage (identical normal-study boilerplates or repeated template reports appearing in both training and test splits):

1. **Exact deduplication:** Normalize case/whitespace/punctuation and remove or group exact duplicate report texts prior to splitting.
2. **Near-duplicate detection:** Compute normalized token/shingle Jaccard similarity (`threshold >= 0.90` in `configs/experiment_config.yaml`). Cluster near-duplicates so members of the same near-duplicate cluster **never cross split boundaries** (or deduplicate prior to splitting, logging exact cluster counts).
3. **UID / Patient-Level Split:** Split remaining unique report/patient units deterministically (`seed=42`) into **80% train / 10% validation / 10% test**. Record split manifests and SHA-256 hashes under `data/processed/`.

### 3.3 Non-Circular Weak-Supervision Target Construction

If Stage B's training targets were synthesized directly from Stage A's structured JSON templates, Stage B would merely invert Stage A's deterministic rules—creating circularity that artificially inflates claim-guided performance. To eliminate circularity:

- **Direct Sentence-Level Lexical & Syntactic Adaptation (`weak_supervision_v1`):** Weakly supervised training targets will be derived directly from the raw report sentences via a clinical-to-lay radiology lexicon (grounded in RadLex/UMLS plain-language definitions for cardiopulmonary terms, *e.g.*, *"cardiomegaly"* → *"enlarged heart"*, *"pleural effusion"* → *"fluid around the lungs"*, *"no acute osseous abnormality"* → *"no sudden bone problem seen"*) combined with syntactic clause splitting and explicit uncertainty phrasing preservation—**completely independent of Stage A's structured JSON claim schema**.
- **Automated Quality Gate:** Every weakly supervised pair is checked for readability improvement (Flesch Reading Ease / grade-level reduction relative to source) and zero negation-cue reversal before entering the training manifest.
- **Strict Provenance Tagging:** Every record stores `target_provenance = "weak_supervision_v1"` alongside the untouched original `findings` and `impression` strings. Training pairs are never mislabeled as gold human summaries.

### 3.4 Small Researcher-Audited Evaluation Set (~50 Reports)

- Draw a stratified sample of **~50 held-out test-split IU X-Ray reports** spanning:
  1. Unremarkable / normal pertinent-negative-heavy studies
  2. Definite positive single and multi-finding studies
  3. Uncertain / hedged findings (*"cannot be excluded"*, *"may represent"*, *"possible"*)
  4. Graded severity findings (*"mild"*, *"moderate"*, *"severe"*, *"small"*, *"large"*)
  5. Post-surgical / indwelling devices (*e.g.*, sternotomy wires, pacemaker, PICC line)
- Manually review and refine plain-language reference explanations for these ~50 held-out reports, tagging them `target_provenance = "researcher_audited_v1"`.
- **Honest labeling:** These references are explicitly documented as **researcher-audited plain-language references** for controlled model comparison—never represented as board-certified radiologist gold-standard clinical annotations.
- **Reference-Free Clinical Faithfulness:** Crucially, primary factual reliability metrics (claim coverage, polarity preservation, uncertainty preservation, omission rate, contradiction rate, unsupported claim rate) are measured directly between each model's output and the **authentic source IU X-Ray report**.
