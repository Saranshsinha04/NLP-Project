"""Phase 1 hardware, runtime, and package feasibility assessment script.

Inspects OS, CPU, RAM, disk space, NVIDIA GPU / PyTorch CUDA state, CLI toolchains,
installed Python packages, and local Hugging Face cache, then saves a reproducible
report to results/phase1/hardware_assessment.json.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "results" / "phase1" / "hardware_assessment.json"

TRACKED_PACKAGES: list[str] = [
    "torch",
    "transformers",
    "peft",
    "accelerate",
    "datasets",
    "sentencepiece",
    "evaluate",
    "rouge-score",
    "bert-score",
    "sentence-transformers",
    "radgraph",
    "textstat",
    "spacy",
    "nltk",
    "fastapi",
    "uvicorn",
    "pydantic",
    "pypdf",
    "pdfplumber",
    "scikit-learn",
    "pandas",
    "matplotlib",
    "pytest",
    "PyYAML",
    "psutil",
    "requests",
    "httpx",
]


def _run_cli_command(cmd: list[str]) -> str | None:
    """Run a quick CLI command and return stripped stdout, or None on failure."""
    exe = shutil.which(cmd[0])
    if exe is None:
        return None
    try:
        completed = subprocess.run(
            [exe, *cmd[1:]],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if completed.returncode == 0:
            return completed.stdout.strip()
        return None
    except (OSError, subprocess.SubprocessError):
        return None


def get_system_info() -> dict[str, Any]:
    """Collect OS, Python, CPU, RAM, and disk space metrics."""
    vm = psutil.virtual_memory()
    disks: dict[str, dict[str, float]] = {}
    for drive in ("C:\\", "D:\\"):
        if os.path.exists(drive):
            usage = shutil.disk_usage(drive)
            disks[drive.rstrip("\\")] = {
                "total_gb": round(usage.total / 1e9, 2),
                "used_gb": round(usage.used / 1e9, 2),
                "free_gb": round(usage.free / 1e9, 2),
            }

    return {
        "os_platform": platform.platform(),
        "os_system": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gb": round(vm.total / 1e9, 2),
        "ram_available_gb": round(vm.available / 1e9, 2),
        "disks": disks,
    }


def get_gpu_and_torch_info() -> dict[str, Any]:
    """Collect NVIDIA GPU details via nvidia-smi and PyTorch CUDA runtime status."""
    nvidia_smi_raw = _run_cli_command(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader",
        ]
    )
    gpus: list[dict[str, str]] = []
    if nvidia_smi_raw:
        for line in nvidia_smi_raw.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 4:
                gpus.append(
                    {
                        "name": parts[0],
                        "memory_total": parts[1],
                        "memory_free": parts[2],
                        "driver_version": parts[3],
                    }
                )

    torch_info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda_available": False,
        "cuda_build_version": None,
        "cuda_device_count": 0,
        "cuda_device_name": None,
    }
    try:
        import torch  # noqa: PLC0415

        cuda_avail = bool(torch.cuda.is_available())
        torch_info = {
            "installed": True,
            "version": str(torch.__version__),
            "cuda_available": cuda_avail,
            "cuda_build_version": torch.version.cuda,
            "cuda_device_count": int(torch.cuda.device_count()) if cuda_avail else 0,
            "cuda_device_name": (
                torch.cuda.get_device_name(0) if cuda_avail else None
            ),
        }
    except ImportError:
        pass

    return {
        "nvidia_smi_available": bool(gpus),
        "gpus": gpus,
        "pytorch": torch_info,
    }


def get_cli_tools_info() -> dict[str, str | None]:
    """Check versions of Node, npm, and Git."""
    return {
        "node": _run_cli_command(["node", "--version"]),
        "npm": _run_cli_command(["npm", "--version"]),
        "git": _run_cli_command(["git", "--version"]),
    }


def get_packages_status(package_names: list[str]) -> dict[str, dict[str, Any]]:
    """Query installed distribution versions via importlib.metadata."""
    statuses: dict[str, dict[str, Any]] = {}
    for pkg in package_names:
        candidates = [pkg, pkg.replace("-", "_")]
        found_version: str | None = None
        for candidate in candidates:
            try:
                found_version = importlib.metadata.version(candidate)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
        statuses[pkg] = {
            "installed": found_version is not None,
            "version": found_version,
        }
    return statuses


def get_hf_cache_info() -> dict[str, Any]:
    """List locally cached Hugging Face Hub models/datasets without downloading."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub_dir = hf_home / "hub"
    cached_models: list[str] = []
    cached_datasets: list[str] = []
    if hub_dir.exists():
        for entry in sorted(hub_dir.iterdir()):
            if entry.is_dir() and entry.name.startswith("models--"):
                cached_models.append(entry.name.replace("models--", "").replace("--", "/"))
            elif entry.is_dir() and entry.name.startswith("datasets--"):
                cached_datasets.append(
                    entry.name.replace("datasets--", "").replace("--", "/")
                )
    return {
        "hub_dir": str(hub_dir),
        "exists": hub_dir.exists(),
        "cached_models": cached_models,
        "cached_datasets": cached_datasets,
    }


def build_model_sizing_feasibility(gpu_info: dict[str, Any]) -> list[dict[str, Any]]:
    """Return structured feasibility notes for candidate FLAN-T5 and NLI models."""
    has_4gb_gpu = any("1650" in g.get("name", "") for g in gpu_info.get("gpus", []))
    torch_cuda = bool(gpu_info.get("pytorch", {}).get("cuda_available"))

    return [
        {
            "model_id": "google/flan-t5-small",
            "params_approx": "77M",
            "disk_footprint_mb_approx": 310,
            "gtx1650_4gb_strategy": "Full fine-tuning or LoRA in FP32 (batch=2-4, grad_accum=4-8)",
            "cpu_fallback_feasible": True,
            "recommended_role": "Fast baseline, ablation checks, and guaranteed CPU fallback",
            "notes": (
                "Feasible on both CPU and 4 GB GTX 1650 once CUDA PyTorch wheel is installed."
                if has_4gb_gpu and not torch_cuda
                else "Feasible on available compute."
            ),
        },
        {
            "model_id": "google/flan-t5-base",
            "params_approx": "248M",
            "disk_footprint_mb_approx": 990,
            "gtx1650_4gb_strategy": (
                "LoRA (r=16, alpha=32, q/v) + gradient checkpointing in FP32 "
                "(batch=2, grad_accum=8, max_len=512)"
            ),
            "cpu_fallback_feasible": False,
            "recommended_role": "Primary Stage B research model (requires CUDA .venv on GTX 1650)",
            "notes": (
                "Turing GTX 1650 lacks native BF16 tensor cores and T5 models can overflow in FP16; "
                "FP32 LoRA keeps optimizer state compact within 4 GB VRAM."
            ),
        },
        {
            "model_id": "cross-encoder/nli-deberta-v3-small",
            "params_approx": "141M (44M backbone + embeddings)",
            "disk_footprint_mb_approx": 570,
            "gtx1650_4gb_strategy": "Inference-only (FP32 batch=8-16), separate from Stage B generator",
            "cpu_fallback_feasible": True,
            "recommended_role": "Stage C independent NLI contradiction/entailment verifier",
            "notes": "No training required; runs inference on sentence/claim pairs.",
        },
    ]


def main() -> None:
    system_info = get_system_info()
    gpu_info = get_gpu_and_torch_info()
    cli_info = get_cli_tools_info()
    packages = get_packages_status(TRACKED_PACKAGES)
    hf_cache = get_hf_cache_info()
    model_sizing = build_model_sizing_feasibility(gpu_info)

    missing_core = [
        pkg
        for pkg in ("peft", "accelerate", "datasets", "sentencepiece", "textstat", "evaluate")
        if not packages[pkg]["installed"]
    ]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "system": system_info,
        "gpu": gpu_info,
        "cli_tools": cli_info,
        "packages": packages,
        "missing_recommended_packages": missing_core,
        "hf_cache": hf_cache,
        "model_sizing_feasibility": model_sizing,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved hardware assessment to {OUTPUT_PATH}")
    print(
        f"System: {system_info['os_platform']} | Python {system_info['python_version']} | "
        f"CPU {system_info['cpu_physical_cores']}C/{system_info['cpu_logical_cores']}T | "
        f"RAM {system_info['ram_total_gb']} GB ({system_info['ram_available_gb']} GB avail)"
    )
    if gpu_info["gpus"]:
        for g in gpu_info["gpus"]:
            print(
                f"GPU: {g['name']} | Total VRAM: {g['memory_total']} | "
                f"Driver: {g['driver_version']}"
            )
    else:
        print("GPU: No NVIDIA GPU detected via nvidia-smi")
    pt = gpu_info["pytorch"]
    print(
        f"PyTorch: {pt['version']} | CUDA available: {pt['cuda_available']} | "
        f"CUDA build: {pt['cuda_build_version']}"
    )
    print(f"Missing recommended packages: {missing_core}")


if __name__ == "__main__":
    main()
