"""Run Stage A clinical claim extraction across processed and curated splits."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.claims.extractor import extract_claims, format_claims_for_prompt


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def _process_split(input_path: Path, output_path: Path) -> dict[str, Any]:
    records = _load_jsonl(input_path)
    polarity_counter: Counter[str] = Counter()
    certainty_counter: Counter[str] = Counter()
    finding_counter: Counter[str] = Counter()
    total_claims = 0
    with_location = 0
    with_severity = 0
    zero_claim_reports = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            res = extract_claims(rec["source_report"])
            claims_dicts = [c.model_dump() for c in res.claims]
            if not res.claims:
                zero_claim_reports += 1
            total_claims += len(res.claims)
            for c in res.claims:
                polarity_counter[c.polarity] += 1
                certainty_counter[c.certainty] += 1
                finding_counter[c.canonical_finding] += 1
                if c.anatomical_location:
                    with_location += 1
                if c.severity:
                    with_severity += 1

            sidecar = {
                "report_id": rec["report_id"],
                "patient_uid": rec["patient_uid"],
                "split": rec.get("split"),
                "claim_count": len(res.claims),
                "sentence_count": res.sentence_count,
                "claims": claims_dicts,
                "claims_text_full": format_claims_for_prompt(res.claims, mode="full"),
                "claims_text_findings_only": format_claims_for_prompt(
                    res.claims, mode="findings_only"
                ),
            }
            handle.write(json.dumps(sidecar, ensure_ascii=False) + "\n")

    n_reports = max(1, len(records))
    return {
        "reports": len(records),
        "total_claims": total_claims,
        "avg_claims_per_report": round(total_claims / n_reports, 2),
        "zero_claim_reports": zero_claim_reports,
        "claims_with_location": with_location,
        "claims_with_severity": with_severity,
        "polarity_distribution": dict(polarity_counter),
        "certainty_distribution": dict(certainty_counter),
        "top_15_findings": finding_counter.most_common(15),
    }


def main() -> int:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    curated_dir = PROJECT_ROOT / "data" / "curated"
    results_dir = PROJECT_ROOT / "results" / "phase2"

    stats: dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        in_path = processed_dir / f"{split_name}.jsonl"
        out_path = processed_dir / f"claims_{split_name}.jsonl"
        stats[split_name] = _process_split(in_path, out_path)

    audited_path = curated_dir / "researcher_audited_eval.jsonl"
    if audited_path.is_file():
        stats["researcher_audited_50"] = _process_split(
            audited_path, processed_dir / "claims_researcher_audited_50.jsonl"
        )

    results_dir.mkdir(parents=True, exist_ok=True)
    out_stats_path = results_dir / "stage_a_claim_stats.json"
    out_stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved Stage A claim statistics to {out_stats_path}")
    for split_name, st in stats.items():
        print(
            f"  {split_name}: {st['reports']} reports, {st['total_claims']} claims "
            f"(avg {st['avg_claims_per_report']}/report, zero-claim={st['zero_claim_reports']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
