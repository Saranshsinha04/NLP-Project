# Hardware & Runtime Environment Feasibility — ClaimPreserve

*Assessment artifacts:* [`results/phase1/hardware_assessment.json`](../results/phase1/hardware_assessment.json) (`2026-11-21T15:46:31Z`) and PyPI metadata in [`results/phase1/dataset_feasibility.json`](../results/phase1/dataset_feasibility.json) (`2026-11-21T15:54:16Z`).

---

## 1. Observed Workstation Specifications

| Resource | Observed Specification | Notes |
| :--- | :--- | :--- |
| **Operating System** | `Windows-11-10.0.26200-SP0` (AMD64) | Windows 11 desktop environment |
| **Python Runtime** | `3.13.4` (`C:\Python313\python.exe`) | Global Python currently holds CPU-only PyTorch |
| **CPU** | 6 physical cores / 12 logical threads | Capable of CPU fallback inference and small-model training |
| **System RAM** | `25.06 GB` total (`11.81 GB` available at check) | Sufficient for dataset processing, FLAN-T5-small/base, and DeBERTa-small |
| **Disk Space** | `C:` `168.68 GB` free (`510.79 GB` total); `D:` `310.22 GB` free (`862.75 GB` total) | Ample space for checkpoints, datasets, and Next.js frontend |
| **GPU** | `NVIDIA GeForce GTX 1650`, `4096 MiB` total VRAM (`3872 MiB` free), Driver `592.82` | Turing architecture (Compute Capability `7.5`, 4 GB VRAM ceiling) |
| **PyTorch CUDA Status** | `torch 2.11.0+cpu` (`cuda_available: false`, `cuda_build_version: null`) | **Action required in Phase 2** to unlock GTX 1650 GPU training |
| **Frontend / VCS Tools** | `Node v22.16.0`, `npm 11.6.0`, `git 2.49.0.windows.1` | Ready for Phase 5 Next.js + TypeScript + Tailwind frontend |

---

## 2. Installed vs. Missing Python Packages & HF Cache

### Currently Installed in Global Python 3.13.4
- Core ML/NLP & Evaluation: `torch 2.11.0` (CPU), `transformers 5.17.0`, `rouge-score 0.1.2`, `bert-score 0.3.13`, `sentence-transformers 6.1.0`, `spacy 3.8.16`, `nltk 3.10.1`.
- Backend, Parsing, Data & Testing: `fastapi 0.138.0`, `uvicorn 0.49.0`, `pydantic 2.13.4`, `pypdf 6.19.0`, `pdfplumber 0.11.10`, `scikit-learn 1.9.0`, `pandas 3.0.5`, `matplotlib 3.10.6`, `PyYAML 6.0.3`, `psutil 7.1.0`, `requests 2.32.5`, `httpx 0.28.1`, `pytest 9.1.1`.

### Missing Packages Required for Phases 2–4
- `peft` (PyPI latest: `0.22.0`, requires Python `>=3.11.0`, Apache)
- `accelerate` (PyPI latest: `1.16.0`, requires Python `>=3.11.0`, `torch>=2.6.0`, Apache)
- `datasets` (PyPI latest: `5.2.0`, requires Python `>=3.10.0`, Apache 2.0)
- `sentencepiece` (PyPI latest: `0.2.3`, requires Python `>=3.10`)
- `textstat` (PyPI latest: `0.7.13`, requires Python `>=3.6`, MIT)
- `evaluate` (optional wrapper; standard metrics `rouge-score` and `bert-score` are already present)

### Local Hugging Face Cache
- Cache root: `C:\Users\saransh sinha\.cache\huggingface\hub`
- Cached models already present: `roberta-large` (used by BERTScore) and `sentence-transformers/all-MiniLM-L6-v2`.
- No FLAN-T5 or NLI models are downloaded yet (deferred cleanly to Phases 2–4).

---

## 3. Model Sizing & GTX 1650 (4 GB VRAM) Feasibility Analysis

All candidate Hugging Face models were verified reachable (`200 OK`, `gated=False`):

| Model | Params (Observed `safetensors`) | License | GTX 1650 (4 GB VRAM) Training/Inference Strategy | CPU Fallback Feasibility |
| :--- | :--- | :--- | :--- | :--- |
| `google/flan-t5-small` | `76,961,152` (~77M) | `apache-2.0` | Full fine-tuning or LoRA in **FP32** (`batch=2–4`, `grad_accum=4–8`, `max_len=512`). Comfortably fits within 4 GB VRAM. | **Yes** — designated guaranteed CPU fallback (`batch=4`, `grad_accum=4`, `max_len=384`). |
| `google/flan-t5-base` | `247,577,856` (~248M) | `apache-2.0` | **LoRA (`r=16, alpha=32, q/v`) + gradient checkpointing in FP32** (`batch=2`, `grad_accum=8`, `max_len=512`). Full-parameter AdamW in FP32 (~4 GB optimizer+weights alone) would exceed 4 GB VRAM, whereas LoRA trains <1% of parameters. | No (impractically slow for multi-epoch fine-tuning on CPU; GPU `.venv` recommended). |
| `cross-encoder/nli-deberta-v3-small` | `141,897,731` (~142M) | `apache-2.0` | **Inference-only** in Stage C (`batch=8–16`, FP32). Separate model family & architecture from FLAN-T5 generator. | **Yes** — sentence/claim pair inference is fast on 6-core/12-thread CPU. |
| `MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c` | `141,896,962` (~142M) | `null` on card | Backup NLI cross-encoder if a binary entailment/contradiction verifier is needed for ablation. | **Yes**. |

### Critical Precision Note for GTX 1650 (Turing SM 7.5)
The NVIDIA GTX 1650 lacks hardware BF16 tensor cores, and T5/FLAN-T5 models are well documented to suffer numerical activation overflow (`NaN` loss) under standard FP16 mixed precision. Therefore, `configs/experiment_config.yaml` enforces **`precision: fp32`** combined with **LoRA + gradient checkpointing** and small micro-batches (`per_device_train_batch_size: 2`, `gradient_accumulation_steps: 8`).

---

## 4. `radgraph` Package Compatibility Assessment (Python 3.13 + `transformers 5.17.0`)

Live PyPI metadata for `radgraph` (`0.1.18`, MIT license) reports:
- `requires_python: ">=3.8"`
- `requires_dist`: `torch>=2.1.0`, `transformers>=4.39.0`, `appdirs`, `jsonpickle`, `filelock`, `h5py`, `nltk`, `dotmap`, `pytest`.

**Findings:**
1. Package metadata has **no upper version pin** excluding Python `3.13` or `transformers 5.x`, so metadata resolution itself is not blocked.
2. However, `radgraph 0.1.18` was released against earlier `transformers 4.x` APIs and pulls pretrained model checkpoints at runtime. Runtime compatibility with `transformers 5.17.0` and Python 3.13 cannot be assumed until actually installed and smoke-tested in an isolated `.venv`.
3. **Planned Mitigation:** In Phase 2/4, attempt `pip install radgraph` inside the project `.venv` and run a minimal import/inference check. If `radgraph` fails due to `transformers 5.x` breaking changes or transitive wheel issues, `src/evaluation/` will automatically fall back to a documented, deterministic **RadGraph-schema entity–relation F1 evaluator** (matching extracted anatomical entities, clinical observations, and assertion states) and log the exact fallback status in evaluation outputs—never fabricating an upstream `radgraph` score.

---

## 5. Recommended Phase 2 Environment Setup

Before training begins in Phase 2, create an isolated virtual environment inside the repository so the global Python installation remains untouched:
1. `python -m venv .venv`
2. Install CUDA-enabled PyTorch first inside `.venv` (e.g., `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126` or compatible Python 3.13 CUDA wheel) and verify `torch.cuda.is_available() == True` on the GTX 1650.
3. Install `requirements.txt` inside `.venv` (`peft`, `accelerate`, `datasets`, `sentencepiece`, `textstat`, etc.).
4. If the user prefers to stay on CPU-only compute without CUDA setup, the `cpu_fallback` profile in `configs/experiment_config.yaml` (`google/flan-t5-small`) remains fully supported.
