"""RadGraph F1 and deterministic RadGraph-schema clinical entity-relation evaluation."""

from __future__ import annotations

from typing import Any

from src.claims.extractor import extract_claims


def _claims_to_graph_triples(text: str) -> set[tuple[str, str, str]]:
    """Map extracted clinical claims into RadGraph-style `(entity, location, assertion)` triples."""
    res = extract_claims(text)
    triples: set[tuple[str, str, str]] = set()
    for c in res.claims:
        if c.polarity == "negative":
            assertion = "OBS-DA"
        elif c.certainty in ("possible", "uncertain"):
            assertion = "OBS-U"
        else:
            assertion = "OBS-DP"
        loc = c.anatomical_location or "unspecified"
        triples.add((c.canonical_finding, loc, assertion))
    return triples


def compute_radgraph_schema_f1(
    predictions: list[str], references: list[str]
) -> dict[str, Any]:
    """Compute corpus mean RadGraph-schema precision, recall, and F1 over clinical triples."""
    if not predictions or len(predictions) != len(references):
        raise ValueError("predictions and references must be non-empty and equal length")

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for pred, ref in zip(predictions, references):
        pred_set = _claims_to_graph_triples(pred)
        ref_set = _claims_to_graph_triples(ref)
        if not pred_set and not ref_set:
            p = r = f1 = 1.0
        elif not pred_set or not ref_set:
            p = r = f1 = 0.0
        else:
            tp = len(pred_set & ref_set)
            p = tp / len(pred_set)
            r = tp / len(ref_set)
            f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    n = len(f1s)
    return {
        "radgraph_schema_precision": round(sum(precisions) / n, 4),
        "radgraph_schema_recall": round(sum(recalls) / n, 4),
        "radgraph_schema_f1": round(sum(f1s) / n, 4),
    }


class RadGraphEvaluator:
    """Computes both upstream `F1RadGraph` (when runtime-compatible) and RadGraph-schema F1."""

    def __init__(self, try_upstream: bool = True, model_type: str = "radgraph") -> None:
        self.upstream_available = False
        self.upstream_error: str | None = None
        self._scorer: Any = None

        if try_upstream:
            try:
                from radgraph import F1RadGraph  # noqa: PLC0415

                self._scorer = F1RadGraph(reward_level="partial", model_type=model_type)
                self.upstream_available = True
            except Exception as exc:  # noqa: BLE001
                self.upstream_error = f"{type(exc).__name__}: {exc}"
                self._scorer = None

    def score_corpus(
        self, predictions: list[str], references: list[str]
    ) -> dict[str, Any]:
        schema_metrics = compute_radgraph_schema_f1(predictions, references)
        upstream_score: float | None = None
        runtime_err = self.upstream_error

        if self.upstream_available and self._scorer is not None:
            try:
                mean_reward, _, _, _ = self._scorer(hyps=predictions, refs=references)
                upstream_score = round(float(mean_reward), 4)
            except Exception as exc:  # noqa: BLE001
                upstream_score = None
                runtime_err = f"{type(exc).__name__}: {exc}"

        return {
            **schema_metrics,
            "f1_radgraph_upstream": upstream_score,
            "f1_radgraph_upstream_available": upstream_score is not None,
            "f1_radgraph_upstream_error": runtime_err,
        }
