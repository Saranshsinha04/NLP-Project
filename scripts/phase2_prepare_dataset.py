"""Phase 2 dataset acquisition, cleaning, deduplication, patient-level splitting, and target generation.

Supports `--download-only` and `--process-only` so network download and local
processing can be executed cleanly as separate steps when needed.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dedup_and_split import (
    cluster_near_duplicates_and_patients,
    deduplicate_exact,
    patient_level_split,
    verify_no_leakage,
)
from src.data.openi_loader import download_openi_reports, parse_openi_xml_dir
from src.data.weak_supervision import generate_weak_supervision_target


_UNCERTAIN_RE = re.compile(
    r"\b(?:cannot be excluded|cannot exclude|cannot be ruled out|possible|possibly|"
    r"may represent|could represent|suggestive of|questionable|borderline|equivocal)\b",
    re.IGNORECASE,
)
_DEVICE_CHRONIC_RE = re.compile(
    r"\b(?:sternotomy|pacemaker|defibrillator|picc|catheter|tube|clips|degenerative|"
    r"osteophyte|spondylosis|scoliosis|kyphosis|calcified granuloma|atherosclerotic)\b",
    re.IGNORECASE,
)
_SEVERITY_RE = re.compile(
    r"\b(?:mild|moderate|severe|small|large|minimal|trace|marked)\b",
    re.IGNORECASE,
)
_POSITIVE_FINDING_RE = re.compile(
    r"\b(?:cardiomegaly|atelectasis|effusion|consolidation|opacity|opacities|"
    r"pneumonia|edema|nodule|hernia|tortuous|prominence|hyperinflation|emphysema|"
    r"thickening|blunting|infiltrate)\b",
    re.IGNORECASE,
)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _stratified_eval_candidates(
    test_records: list[dict[str, Any]], target_count: int = 50, seed: int = 42
) -> list[dict[str, Any]]:
    """Select 50 stratified reports strictly from the held-out test split."""
    rng = random.Random(seed)
    shuffled = list(test_records)
    rng.shuffle(shuffled)

    strata: dict[str, list[dict[str, Any]]] = {
        "uncertain_hedged": [],
        "devices_chronic_degenerative": [],
        "graded_severity": [],
        "definite_positive": [],
        "normal": [],
    }
    used_ids: set[str] = set()

    def _classify(rec: dict[str, Any]) -> str:
        text = rec["source_report"]
        if _UNCERTAIN_RE.search(text):
            return "uncertain_hedged"
        if _DEVICE_CHRONIC_RE.search(text):
            return "devices_chronic_degenerative"
        if _SEVERITY_RE.search(text) and _POSITIVE_FINDING_RE.search(text):
            return "graded_severity"
        # Check whether an abnormal finding appears without a leading "no "
        for match in _POSITIVE_FINDING_RE.finditer(text):
            prefix = text[max(0, match.start() - 30) : match.start()].lower()
            if not re.search(r"\b(?:no|without|absent|negative for)\b", prefix):
                return "definite_positive"
        return "normal"

    buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in strata}
    for rec in shuffled:
        buckets[_classify(rec)].append(rec)

    per_stratum = target_count // len(strata)
    selected: list[dict[str, Any]] = []
    for stratum_name in strata:
        for rec in buckets[stratum_name][:per_stratum]:
            item = dict(rec)
            item["eval_stratum"] = stratum_name
            selected.append(item)
            used_ids.add(rec["report_id"])

    # Backfill if any stratum had fewer than 10 candidates
    if len(selected) < target_count:
        for rec in shuffled:
            if rec["report_id"] in used_ids:
                continue
            item = dict(rec)
            item["eval_stratum"] = _classify(rec)
            selected.append(item)
            used_ids.add(rec["report_id"])
            if len(selected) >= target_count:
                break

    return selected[:target_count]


def _compute_split_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"count": 0}
    src_words = [len(r["source_report"].split()) for r in records]
    tgt_words = [len(r["target_text"].split()) for r in records]
    fre_src = [r["fre_source"] for r in records]
    fre_tgt = [r["fre_target"] for r in records]
    return {
        "count": len(records),
        "unique_patients": len({r["patient_uid"] for r in records}),
        "unique_clusters": len({r["cluster_id"] for r in records}),
        "avg_source_words": round(statistics.mean(src_words), 2),
        "avg_target_words": round(statistics.mean(tgt_words), 2),
        "avg_fre_source": round(statistics.mean(fre_src), 2),
        "avg_fre_target": round(statistics.mean(fre_tgt), 2),
        "avg_fre_delta": round(statistics.mean(fre_tgt) - statistics.mean(fre_src), 2),
        "reports_with_negation_cues": sum(1 for r in records if r["negation_cues_source"] > 0),
        "reports_with_uncertainty_cues": sum(
            1 for r in records if r["uncertainty_cues_source"] > 0
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare OpenI dataset for ClaimPreserve.")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--process-only", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "experiment_config.yaml").read_text(encoding="utf-8")
    )
    seed = int(cfg["project"]["seed"])
    raw_dir = PROJECT_ROOT / "data" / "raw" / "openi"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    curated_dir = PROJECT_ROOT / "data" / "curated"
    results_dir = PROJECT_ROOT / "results" / "phase2"

    if not args.process_only:
        xml_dir = download_openi_reports(raw_dir, url=cfg["data"]["openi_reports_url"])
        print(f"OpenI XML reports ready at {xml_dir}")
        if args.download_only:
            return 0
    else:
        existing_xmls = list(raw_dir.rglob("*.xml"))
        if not existing_xmls:
            raise FileNotFoundError(f"No OpenI XML files found under {raw_dir}")
        xml_dir = existing_xmls[0].parent

    records, parse_stats = parse_openi_xml_dir(xml_dir)
    deduped, dedup_stats = deduplicate_exact(records)
    jaccard_thr = float(cfg["data"]["deduplication"]["near_duplicate_jaccard_threshold"])
    clustered, cluster_stats = cluster_near_duplicates_and_patients(
        deduped, jaccard_threshold=jaccard_thr
    )

    splits_cfg = cfg["data"]["splits"]
    train_raw, val_raw, test_raw = patient_level_split(
        clustered,
        train_ratio=float(splits_cfg["train"]),
        val_ratio=float(splits_cfg["val"]),
        test_ratio=float(splits_cfg["test"]),
        seed=seed,
    )
    leakage_report = verify_no_leakage(train_raw, val_raw, test_raw)

    # Generate non-circular weak-supervision targets
    splits_out: dict[str, list[dict[str, Any]]] = {}
    for split_name, bucket in (("train", train_raw), ("val", val_raw), ("test", test_raw)):
        enriched: list[dict[str, Any]] = []
        for rec in bucket:
            ws = generate_weak_supervision_target(
                rec["clean_findings"], rec["clean_impression"], rec["source_report"]
            )
            merged = dict(rec)
            merged.update(ws)
            enriched.append(merged)
        splits_out[split_name] = enriched

    _write_jsonl(processed_dir / "train.jsonl", splits_out["train"])
    _write_jsonl(processed_dir / "val.jsonl", splits_out["val"])
    _write_jsonl(processed_dir / "test.jsonl", splits_out["test"])

    eval_candidates = _stratified_eval_candidates(
        splits_out["test"],
        target_count=int(cfg["data"].get("manual_audit_eval_set", {}).get("target_size", 50)),
        seed=seed,
    )
    _write_jsonl(curated_dir / "eval_candidates_50.jsonl", eval_candidates)

    # Select 8 diverse held-out test reports for demonstration/tests
    sample_reports: list[dict[str, Any]] = []
    seen_strata: dict[str, int] = {}
    for rec in eval_candidates:
        st = rec["eval_stratum"]
        if seen_strata.get(st, 0) < 2 and len(sample_reports) < 8:
            sample_reports.append(
                {
                    "report_id": rec["report_id"],
                    "patient_uid": rec["patient_uid"],
                    "stratum": st,
                    "source_report": rec["source_report"],
                    "clean_findings": rec["clean_findings"],
                    "clean_impression": rec["clean_impression"],
                }
            )
            seen_strata[st] = seen_strata.get(st, 0) + 1
    curated_dir.mkdir(parents=True, exist_ok=True)
    (curated_dir / "sample_reports.json").write_text(
        json.dumps(sample_reports, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    stratum_counts: dict[str, int] = {}
    for rec in eval_candidates:
        st = rec["eval_stratum"]
        stratum_counts[st] = stratum_counts.get(st, 0) + 1

    dataset_stats = {
        "seed": seed,
        "parse_stats": parse_stats,
        "deduplication_stats": dedup_stats,
        "clustering_stats": cluster_stats,
        "leakage_verification": leakage_report,
        "splits": {
            name: _compute_split_stats(items) for name, items in splits_out.items()
        },
        "eval_candidates_50_strata": stratum_counts,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "dataset_statistics.json").write_text(
        json.dumps(dataset_stats, indent=2), encoding="utf-8"
    )

    print(
        f"Parsed {parse_stats['usable_reports']} usable / {parse_stats['total_xml_files']} XMLs | "
        f"Unique exact: {dedup_stats['unique_exact_reports']} | "
        f"Clusters: {cluster_stats['total_clusters']}"
    )
    print(
        f"Split counts -> train: {len(splits_out['train'])}, "
        f"val: {len(splits_out['val'])}, test: {len(splits_out['test'])} | "
        f"Leakage-free: {leakage_report['leakage_free']}"
    )
    print(f"Eval candidates (50) strata: {stratum_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
