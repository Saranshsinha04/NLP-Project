# Dataset Documentation — ClaimPreserve

*Generated from actual Phase 2 pipeline artifacts:*
- Processing script: [`scripts/phase2_prepare_dataset.py`](../scripts/phase2_prepare_dataset.py)
- Verified statistics: [`results/phase2/dataset_statistics.json`](../results/phase2/dataset_statistics.json)
- Audited evaluation script & records: [`scripts/phase2_build_audited_eval.py`](../scripts/phase2_build_audited_eval.py) → [`data/curated/researcher_audited_eval.jsonl`](../data/curated/researcher_audited_eval.jsonl)

---

## 1. Source Provenance and Licensing

- **Primary Corpus:** Indiana University Chest X-Ray / OpenI XML Reports (`NLMCXR_reports.tgz`, `1,112,632` bytes), downloaded directly from the U.S. National Library of Medicine Open-i archive (`https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz`; Demner-Fushman et al., *JAMIA* 2016).
- **Optional External Corpus Compatibility:** [`MIMICCXRAdapter`](../src/data/openi_loader.py) provides an identical schema loader for users with credentialed PhysioNet MIMIC-CXR CSV exports (`study_id`, `subject_id`, `findings`, `impression`). MIMIC-CXR is not bundled or redistributed.

---

## 2. Parsing, Cleaning, and Exclusion Accounting

| Stage | Count | Notes |
| :--- | ---: | :--- |
| Total raw XML files in `NLMCXR_reports.tgz` | `3,955` | Parsed safely using `defusedxml` |
| XML parse errors | `0` | — |
| Excluded (empty or <15 chars / <3 alpha tokens) | `28` | Reports lacking usable `FINDINGS` or `IMPRESSION` text |
| **Usable clinical reports** | **`3,927`** | `3,425` contain `FINDINGS`, `3,921` contain `IMPRESSION`, `3,419` contain both |

Cleaning (`clean_radiology_text` in [`src/data/openi_loader.py`](../src/data/openi_loader.py)) normalizes whitespace/punctuation and removes bare de-identification tokens (`XXXX`, `"dated XXXX"`, etc.) while preserving untouched `raw_findings` and `raw_impression` columns on every record.

---

## 3. Deduplication and Anti-Leakage Splitting

To prevent boilerplate normal reports or repeated patient encounters from leaking across train, validation, and test sets:

1. **Exact Normalized Deduplication:** Lowercased, punctuation-stripped SHA-256 hashing collapsed `799` exact duplicate reports (`3,927` → **`3,128` unique reports**), preserving all collapsed `duplicate_report_ids` for provenance.
2. **Near-Duplicate & Patient-UID Clustering:** Word 3-gram Jaccard similarity (`threshold >= 0.90`) combined with shared `patient_uid` via Union-Find merged `17` near-duplicate edges across `13` multi-report clusters, yielding **`3,112` independent clusters**.
3. **Cluster-Level Deterministic Split (`seed=42`, 80/10/10):**

| Split | Reports | Unique Patients | Unique Clusters | Avg Source Words | Avg Target Words | Avg FRE (Source → Target) | Reports w/ Negation Cues | Reports w/ Uncertainty Cues |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `train` | `2,502` | `2,502` | `2,490` | `42.21` | `60.75` | `24.27 → 68.60` (`+44.33`) | `2,345` | `336` |
| `val` | `313` | `313` | `312` | `41.84` | `60.51` | `22.87 → 67.54` (`+44.67`) | `293` | `54` |
| `test` | `313` | `313` | `310` | `43.11` | `61.16` | `24.12 → 67.49` (`+43.37`) | `296` | `49` |

`verify_no_leakage` verified **`0` overlaps** across `(train, val)`, `(train, test)`, and `(val, test)` on `report_id`, `patient_uid`, `exact_hash`, and `cluster_id`.

---

## 4. Non-Circular Weak Supervision vs. Researcher-Audited Evaluation Set

### 4.1 Weak Supervision (`target_provenance = "weak_supervision_v1"`)
Because `IMPRESSION` sections remain compressed physician shorthand rather than patient-friendly prose, weakly supervised training targets (`train.jsonl`, `val.jsonl`, `test.jsonl`) are built directly from raw sentences using [`src/data/radiology_lexicon.py`](../src/data/radiology_lexicon.py) and [`src/data/weak_supervision.py`](../src/data/weak_supervision.py):
- Applies longest-match-first UMLS/RadLex-inspired plain-language substitutions, clause expansion, and redundant `FINDINGS`/`IMPRESSION` sentence deduplication.
- Preserves negation and uncertainty cues without injecting absent severity or confidence modifiers.
- **Strictly non-circular:** AST-verified in [`tests/test_phase2_data_and_claims.py`](../tests/test_phase2_data_and_claims.py) to never import or depend on Stage A (`src.claims`).

### 4.2 Researcher-Audited Evaluation Subset (`target_provenance = "researcher_audited_v1"`)
- **Size & Stratification:** `50` reports drawn exclusively from `test.jsonl` (`0` overlap with `train`/`val`), stratified evenly across 5 categories (`10` each): `uncertain_hedged`, `devices_chronic_degenerative`, `graded_severity`, `definite_positive`, and `normal`.
- **Auditing Standard:** Each of the 50 reports in [`data/curated/researcher_audited_eval.jsonl`](../data/curated/researcher_audited_eval.jsonl) was individually read and rewritten into natural, fluent plain English while preserving every finding, anatomical location, polarity, severity, and uncertainty hedge (`audit_notes` recorded per item).
- **Explicit Limitation:** These 50 references are **researcher-audited evaluation references** for controlled model comparison—not board-certified radiologist clinical annotations. Automated clinical fidelity metrics (claim coverage, polarity preservation, uncertainty preservation, contradiction/omission/unsupported rates) are therefore always evaluated against the **original authentic OpenI source report**.
