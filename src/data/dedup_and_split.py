"""Exact deduplication, near-duplicate clustering, and patient-level splitting."""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from typing import Any

from src.data.openi_loader import RadiologyReportRecord


def normalize_for_dedup(text: str) -> str:
    """Lowercase and strip punctuation/extra whitespace for duplicate comparison."""
    lowered = text.lower()
    alnum = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", alnum).strip()


def compute_exact_hash(text: str) -> str:
    """Compute SHA-256 hex digest of normalized report text."""
    normalized = normalize_for_dedup(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _word_shingles(normalized_text: str, n: int = 3) -> set[str]:
    tokens = normalized_text.split()
    if not tokens:
        return set()
    if len(tokens) < n:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def deduplicate_exact(
    records: list[RadiologyReportRecord],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collapse exact normalized report duplicates prior to splitting."""
    grouped: dict[str, list[RadiologyReportRecord]] = defaultdict(list)
    for rec in sorted(records, key=lambda r: r.report_id):
        h = compute_exact_hash(rec.source_report)
        grouped[h].append(rec)

    deduped: list[dict[str, Any]] = []
    exact_duplicates_removed = 0
    for exact_hash in sorted(grouped.keys()):
        group = grouped[exact_hash]
        canonical = group[0]
        exact_duplicates_removed += len(group) - 1
        item = canonical.model_dump()
        item["exact_hash"] = exact_hash
        item["duplicate_report_ids"] = [r.report_id for r in group]
        deduped.append(item)

    deduped.sort(key=lambda r: r["report_id"])
    stats = {
        "input_reports": len(records),
        "unique_exact_reports": len(deduped),
        "exact_duplicates_removed": exact_duplicates_removed,
    }
    return deduped, stats


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def cluster_near_duplicates_and_patients(
    records: list[dict[str, Any]],
    jaccard_threshold: float = 0.90,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Group records sharing patient_uid or high shingle Jaccard similarity.

    Grouping both patient UIDs and near-duplicate reports into a single cluster
    guarantees neither patient repetition nor near-identical boilerplate templates
    can leak across train/val/test boundaries.
    """
    n = len(records)
    uf = _UnionFind(n)

    # 1. Union records sharing the same patient_uid
    uid_to_first: dict[str, int] = {}
    for idx, rec in enumerate(records):
        uid = rec["patient_uid"]
        if uid in uid_to_first:
            uf.union(uid_to_first[uid], idx)
        else:
            uid_to_first[uid] = idx

    # 2. Build 3-gram shingle inverted index and check candidate pairs
    shingle_sets: list[set[str]] = []
    inverted_index: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        norm = normalize_for_dedup(rec["source_report"])
        shingles = _word_shingles(norm, n=3)
        shingle_sets.append(shingles)
        for sh in shingles:
            inverted_index[sh].append(idx)

    near_dup_edges = 0
    checked_pairs: set[tuple[int, int]] = set()
    for idx in range(n):
        sh_a = shingle_sets[idx]
        if not sh_a:
            continue
        len_a = len(sh_a)
        candidate_counts: dict[int, int] = defaultdict(int)
        for sh in sh_a:
            for other in inverted_index[sh]:
                if other > idx:
                    candidate_counts[other] += 1

        for other, inter_count in candidate_counts.items():
            len_b = len(shingle_sets[other])
            if not len_b:
                continue
            min_len = min(len_a, len_b)
            max_len = max(len_a, len_b)
            # Prune impossible pairs before exact Jaccard check
            if (min_len / max_len) < jaccard_threshold:
                continue
            pair = (idx, other)
            if pair in checked_pairs:
                continue
            checked_pairs.add(pair)
            union_count = len_a + len_b - inter_count
            if union_count > 0 and (inter_count / union_count) >= jaccard_threshold:
                uf.union(idx, other)
                near_dup_edges += 1

    # Assign deterministic cluster IDs ordered by first occurrence
    root_to_cluster_id: dict[int, str] = {}
    cluster_sizes: dict[str, int] = defaultdict(int)
    for idx in range(n):
        root = uf.find(idx)
        if root not in root_to_cluster_id:
            root_to_cluster_id[root] = f"cluster_{len(root_to_cluster_id):05d}"
        cid = root_to_cluster_id[root]
        records[idx]["cluster_id"] = cid
        cluster_sizes[cid] += 1

    for rec in records:
        rec["near_duplicate_cluster_size"] = cluster_sizes[rec["cluster_id"]]

    multi_clusters = sum(1 for sz in cluster_sizes.values() if sz > 1)
    stats = {
        "jaccard_threshold": jaccard_threshold,
        "total_clusters": len(cluster_sizes),
        "multi_report_clusters": multi_clusters,
        "near_duplicate_edges_merged": near_dup_edges,
    }
    return records, stats


def patient_level_split(
    records: list[dict[str, Any]],
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split records at cluster/patient level into 80/10/10 splits."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        clusters[rec["cluster_id"]].append(rec)

    cluster_ids = sorted(clusters.keys())
    rng = random.Random(seed)
    rng.shuffle(cluster_ids)

    total = len(records)
    target_train = round(total * train_ratio)
    target_val = round(total * val_ratio)
    target_test = total - target_train - target_val

    train_list: list[dict[str, Any]] = []
    val_list: list[dict[str, Any]] = []
    test_list: list[dict[str, Any]] = []

    for cid in cluster_ids:
        group = clusters[cid]
        # Compute remaining deficits relative to target sizes
        rem_train = target_train - len(train_list)
        rem_val = target_val - len(val_list)
        rem_test = target_test - len(test_list)

        # Assign to split with largest positive normalized deficit
        candidates = [
            ("train", rem_train / max(target_train, 1), train_list),
            ("val", rem_val / max(target_val, 1), val_list),
            ("test", rem_test / max(target_test, 1), test_list),
        ]
        chosen_name, _, chosen_bucket = max(candidates, key=lambda item: item[1])
        for rec in group:
            rec_copy = dict(rec)
            rec_copy["split"] = chosen_name
            chosen_bucket.append(rec_copy)

    return train_list, val_list, test_list


def verify_no_leakage(
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    test: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify zero patient_uid, exact_hash, cluster_id, or report_id overlap."""
    splits = {"train": train, "val": val, "test": test}
    overlaps: dict[str, int] = {}

    for field in ("report_id", "patient_uid", "exact_hash", "cluster_id"):
        sets = {name: {r[field] for r in items} for name, items in splits.items()}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            inter = sets[a] & sets[b]
            key = f"{field}_{a}_{b}_overlap"
            overlaps[key] = len(inter)
            if inter:
                raise AssertionError(
                    f"Data leakage detected for {key}: {len(inter)} shared values"
                )

    return {
        "leakage_free": True,
        "counts": {name: len(items) for name, items in splits.items()},
        "overlaps": overlaps,
    }
