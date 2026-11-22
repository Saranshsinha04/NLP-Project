"""Phase 2 model sizing, VRAM, and throughput feasibility benchmark.

Benchmarks google/flan-t5-small (FP32 full fine-tuning) and google/flan-t5-base
(FP32 LoRA r=16 + gradient checkpointing) on real IU X-Ray training examples and
writes verified hardware measurements to results/phase2/model_feasibility_benchmark.json.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.prompts import build_baseline_prompt


def _load_sample_train_pairs(train_path: Path, limit: int = 20) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    with train_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            pairs.append(
                {
                    "prompt": build_baseline_prompt(row["source_report"]),
                    "target": row["target_text"],
                }
            )
            if len(pairs) >= limit:
                break
    return pairs


def _count_train_rows(train_path: Path) -> int:
    with train_path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _benchmark_candidate(
    model_name: str,
    use_lora: bool,
    batch_size: int,
    max_source_len: int,
    max_target_len: int,
    pairs: list[dict[str, str]],
    train_dataset_size: int,
    num_steps: int = 10,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    if use_lora:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q", "v"],
        )
        model = get_peft_model(model, lora_cfg)

    model.to(device)
    model.train()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=3e-4 if use_lora else 1e-4
    )

    step_times: list[float] = []
    losses: list[float] = []
    nan_detected = False

    for step_idx in range(num_steps):
        batch_items = [
            pairs[(step_idx * batch_size + offset) % len(pairs)]
            for offset in range(batch_size)
        ]
        enc = tokenizer(
            [item["prompt"] for item in batch_items],
            max_length=max_source_len,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        labels = tokenizer(
            [item["target"] for item in batch_items],
            max_length=max_target_len,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )["input_ids"].to(device)
        labels[labels == tokenizer.pad_token_id] = -100

        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        out = model(**enc, labels=labels)
        loss = out.loss
        if not torch.isfinite(loss):
            nan_detected = True
            break
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t0)
        losses.append(float(loss.detach().cpu().item()))

    # Measure inference throughput on 4 examples
    model.eval()
    if use_lora:
        # Enable cache during eval generation if supported
        try:
            model.base_model.model.config.use_cache = True
        except AttributeError:
            pass
    gen_latencies_ms: list[float] = []
    with torch.no_grad():
        for item in pairs[:4]:
            enc = tokenizer(
                item["prompt"],
                max_length=max_source_len,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            t0 = time.perf_counter()
            _ = model.generate(**enc, num_beams=4, max_new_tokens=160)
            if device.type == "cuda":
                torch.cuda.synchronize()
            gen_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if device.type == "cuda"
        else 0.0
    )

    avg_step_sec = sum(step_times) / max(1, len(step_times))
    steps_per_epoch = math.ceil(train_dataset_size / batch_size)
    est_3_epoch_minutes = round((avg_step_sec * steps_per_epoch * 3) / 60.0, 2)

    del optimizer
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "use_lora": use_lora,
        "precision": "fp32",
        "device": str(device),
        "batch_size": batch_size,
        "max_source_len": max_source_len,
        "max_target_len": max_target_len,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 3),
        "steps_benchmarked": len(step_times),
        "avg_step_seconds": round(avg_step_sec, 4),
        "peak_vram_mb": peak_vram_mb,
        "nan_detected": nan_detected,
        "losses": [round(x, 4) for x in losses],
        "estimated_3_epoch_minutes": est_3_epoch_minutes,
        "avg_inference_ms": round(sum(gen_latencies_ms) / max(1, len(gen_latencies_ms)), 2),
    }


def main() -> int:
    train_path = PROJECT_ROOT / "data" / "processed" / "train.jsonl"
    if not train_path.is_file():
        raise FileNotFoundError(
            f"{train_path} not found. Run scripts/phase2_prepare_dataset.py first."
        )

    pairs = _load_sample_train_pairs(train_path, limit=20)
    train_count = _count_train_rows(train_path)

    small_res = _benchmark_candidate(
        model_name="google/flan-t5-small",
        use_lora=False,
        batch_size=4,
        max_source_len=384,
        max_target_len=192,
        pairs=pairs,
        train_dataset_size=train_count,
    )

    base_lora_res = _benchmark_candidate(
        model_name="google/flan-t5-base",
        use_lora=True,
        batch_size=2,
        max_source_len=512,
        max_target_len=256,
        pairs=pairs,
        train_dataset_size=train_count,
    )

    cuda_avail = torch.cuda.is_available()
    base_fits = (
        cuda_avail
        and (not base_lora_res["nan_detected"])
        and base_lora_res["peak_vram_mb"] < 3480.0
        and base_lora_res["estimated_3_epoch_minutes"] <= 25.0
    )

    selected = base_lora_res if base_fits else small_res
    selection_rationale = (
        f"Selected google/flan-t5-base (LoRA FP32) because peak VRAM "
        f"({base_lora_res['peak_vram_mb']} MiB < 3480 MiB) and estimated 3-epoch time "
        f"({base_lora_res['estimated_3_epoch_minutes']} min <= 25 min) fit GTX 1650 cleanly."
        if base_fits
        else f"Selected google/flan-t5-small (full FP32) because base LoRA exceeded 4 GB/time budget "
        f"(VRAM={base_lora_res['peak_vram_mb']} MiB, est_3ep={base_lora_res['estimated_3_epoch_minutes']} min, cuda={cuda_avail})."
    )

    output = {
        "cuda_available": cuda_avail,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_avail else None,
        "train_dataset_size": train_count,
        "benchmarks": {
            "flan_t5_small_full_fp32": small_res,
            "flan_t5_base_lora_fp32": base_lora_res,
        },
        "selected_primary_config": {
            "model_name": selected["model_name"],
            "use_lora": selected["use_lora"],
            "batch_size": selected["batch_size"],
            "max_source_len": selected["max_source_len"],
            "max_target_len": selected["max_target_len"],
            "rationale": selection_rationale,
        },
    }

    out_path = PROJECT_ROOT / "results" / "phase2" / "model_feasibility_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved feasibility benchmark to {out_path}")
    print(selection_rationale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
