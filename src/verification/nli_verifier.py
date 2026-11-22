"""Independent DeBERTa-v3 NLI cross-encoder wrapper for Stage C verification."""

from __future__ import annotations

import os
from typing import Iterable

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.verification.schema import NLIScores


class NLIVerifier:
    """Batched, cached NLI scorer reading `model.config.id2label` dynamically."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        device: str = "auto",
        batch_size: int = 32,
        max_length: int = 256,
        local_files_only: bool | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if local_files_only is None:
            local_files_only = os.environ.get("HF_HUB_OFFLINE", "").strip() == "1"

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model.to(self.device)
        self.model.eval()

        raw_id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.label_to_idx: dict[str, int] = {}
        for idx, name in raw_id2label.items():
            if "entail" in name:
                self.label_to_idx["entailment"] = idx
            elif "contradict" in name:
                self.label_to_idx["contradiction"] = idx
            elif "neutral" in name:
                self.label_to_idx["neutral"] = idx

        required = {"entailment", "neutral", "contradiction"}
        missing = required - set(self.label_to_idx.keys())
        if missing:
            raise ValueError(
                f"NLI model {model_name} missing expected labels {sorted(missing)}; "
                f"found id2label={raw_id2label}"
            )

        self._cache: dict[tuple[str, str], NLIScores] = {}

    def score_pairs(self, pairs: Iterable[tuple[str, str]]) -> list[NLIScores]:
        """Compute NLI probability triples for `(premise, hypothesis)` pairs."""
        pair_list = [(p.strip(), h.strip()) for p, h in pairs]
        if not pair_list:
            return []

        uncached: list[tuple[str, str]] = []
        seen_uncached: set[tuple[str, str]] = set()
        for pair in pair_list:
            if pair not in self._cache and pair not in seen_uncached:
                seen_uncached.add(pair)
                uncached.append(pair)

        ent_idx = self.label_to_idx["entailment"]
        neu_idx = self.label_to_idx["neutral"]
        con_idx = self.label_to_idx["contradiction"]

        for start in range(0, len(uncached), self.batch_size):
            chunk = uncached[start : start + self.batch_size]
            premises = [item[0] for item in chunk]
            hypotheses = [item[1] for item in chunk]
            enc = self.tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1).detach().cpu().tolist()
            for pair, prob_vec in zip(chunk, probs):
                self._cache[pair] = NLIScores(
                    entailment=round(float(prob_vec[ent_idx]), 4),
                    neutral=round(float(prob_vec[neu_idx]), 4),
                    contradiction=round(float(prob_vec[con_idx]), 4),
                )

        return [self._cache[pair] for pair in pair_list]
