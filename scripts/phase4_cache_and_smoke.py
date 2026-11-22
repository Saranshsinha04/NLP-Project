"""Phase 4 runtime smoke test for cross-encoder/nli-deberta-v3-small and radgraph."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = PROJECT_ROOT / "results" / "phase4" / "phase4_runtime_smoke.json"
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"


def smoke_test_nli(model_name: str = NLI_MODEL) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to(device)
    model.eval()

    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    label_map = {v.lower(): int(k) for k, v in id2label.items()}

    pairs = [
        (
            "expected_entailment",
            "There is no extra fluid around the lungs.",
            "There is no pleural effusion.",
        ),
        (
            "expected_contradiction",
            "There is a small fluid collection around the left lung.",
            "There is no pleural effusion.",
        ),
        (
            "expected_neutral",
            "The heart size is normal.",
            "There is no collapsed lung.",
        ),
    ]

    enc = tokenizer(
        [p[1] for p in pairs],
        [p[2] for p in pairs],
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().tolist()

    sample_results = []
    for (tag, prem, hyp), prob_vec in zip(pairs, probs):
        by_label = {id2label[idx].lower(): round(float(prob_vec[idx]), 4) for idx in range(len(prob_vec))}
        sample_results.append(
            {
                "case": tag,
                "premise": prem,
                "hypothesis": hyp,
                "probs": by_label,
                "predicted_label": max(by_label.items(), key=lambda kv: kv[1])[0],
            }
        )

    return {
        "model_name": model_name,
        "device": str(device),
        "id2label": id2label,
        "label_map_keys": sorted(label_map.keys()),
        "samples": sample_results,
    }


def smoke_test_radgraph() -> dict[str, Any]:
    """Attempt real F1RadGraph execution and report runtime compatibility honestly."""
    try:
        from radgraph import F1RadGraph  # noqa: PLC0415

        scorer = F1RadGraph(reward_level="partial", model_type="radgraph")
        mean_reward, reward_list, _, _ = scorer(
            hyps=["No focal consolidation or pleural effusion. Mild cardiomegaly."],
            refs=["No focal consolidation or pleural effusion. Mild cardiomegaly."],
        )
        return {
            "radgraph_runtime_compatible": True,
            "model_type": "radgraph",
            "reward_level": "partial",
            "identical_pair_score": float(mean_reward),
            "reward_list": [float(x) for x in reward_list],
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "radgraph_runtime_compatible": False,
            "model_type": "radgraph",
            "reward_level": "partial",
            "identical_pair_score": None,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback_tail": traceback.format_exc()[-800:],
        }


def main() -> int:
    nli_res = smoke_test_nli()
    rg_res = smoke_test_radgraph()

    payload = {
        "nli_smoke": nli_res,
        "radgraph_smoke": rg_res,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved Phase 4 runtime smoke test to {OUT_PATH}")
    print(f"NLI id2label: {nli_res['id2label']} | samples: {[s['predicted_label'] for s in nli_res['samples']]}")
    print(f"RadGraph runtime compatible: {rg_res['radgraph_runtime_compatible']} | err={rg_res['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
