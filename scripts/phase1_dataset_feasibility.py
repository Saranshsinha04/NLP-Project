"""Phase 1 lightweight dataset, model, and PyPI compatibility probe.

Performs read-only HTTP HEAD and metadata JSON API requests ONLY.
Does NOT download model weights or dataset archives in Phase 1.
Outputs structured JSON to results/phase1/dataset_feasibility.json.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "results" / "phase1" / "dataset_feasibility.json"
TIMEOUT_SECONDS = 15
HEADERS = {"User-Agent": "ClaimPreserve-Phase1-Probe/0.1"}

OPENI_REPORTS_URL = "https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz"

HF_DATASETS: list[str] = [
    "ykumards/open-i",
    "cbasu/Med-EASi",
    "liliya-makhmutova/medical_texts_simplification",
    "GEM/cochrane-simplification",
]

HF_MODELS: list[str] = [
    "google/flan-t5-small",
    "google/flan-t5-base",
    "cross-encoder/nli-deberta-v3-small",
    "MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c",
]

PYPI_PACKAGES: list[str] = [
    "radgraph",
    "peft",
    "accelerate",
    "datasets",
    "sentencepiece",
    "textstat",
]


def probe_openi_head(url: str) -> dict[str, Any]:
    """Check OpenI archive availability and size via HTTP HEAD without downloading."""
    try:
        resp = requests.head(
            url, headers=HEADERS, allow_redirects=True, timeout=TIMEOUT_SECONDS
        )
        raw_len = resp.headers.get("Content-Length")
        size_bytes = int(raw_len) if raw_len and raw_len.isdigit() else None
        return {
            "url": url,
            "final_url": resp.url,
            "reachable": resp.status_code == 200,
            "status_code": resp.status_code,
            "content_length_bytes": size_bytes,
            "content_length_mb": round(size_bytes / (1024 * 1024), 3)
            if size_bytes is not None
            else None,
            "content_type": resp.headers.get("Content-Type"),
            "last_modified": resp.headers.get("Last-Modified"),
            "error": None,
        }
    except requests.RequestException as exc:
        return {
            "url": url,
            "final_url": None,
            "reachable": False,
            "status_code": None,
            "content_length_bytes": None,
            "content_length_mb": None,
            "content_type": None,
            "last_modified": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def probe_hf_dataset(repo_id: str) -> dict[str, Any]:
    """Query Hugging Face Hub dataset metadata endpoint."""
    api_url = f"https://huggingface.co/api/datasets/{repo_id}"
    try:
        resp = requests.get(api_url, headers=HEADERS, timeout=TIMEOUT_SECONDS)
        if resp.status_code != 200:
            return {
                "repo_id": repo_id,
                "api_url": api_url,
                "reachable": False,
                "status_code": resp.status_code,
                "error": resp.text[:300],
            }
        data = resp.json()
        card = data.get("cardData") or {}
        tags = data.get("tags") or []
        siblings = data.get("siblings") or []
        license_tags = [t for t in tags if t.startswith("license:")]
        size_tags = [t for t in tags if t.startswith("size_categories:")]
        return {
            "repo_id": repo_id,
            "api_url": api_url,
            "reachable": True,
            "status_code": resp.status_code,
            "gated": bool(data.get("gated", False)),
            "private": bool(data.get("private", False)),
            "disabled": bool(data.get("disabled", False)),
            "downloads": data.get("downloads"),
            "likes": data.get("likes"),
            "license": card.get("license") or license_tags or None,
            "size_categories": size_tags,
            "files_count": len(siblings),
            "sample_files": [s.get("rfilename") for s in siblings[:8]],
            "error": None,
        }
    except (requests.RequestException, ValueError) as exc:
        return {
            "repo_id": repo_id,
            "api_url": api_url,
            "reachable": False,
            "status_code": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def probe_hf_model(repo_id: str) -> dict[str, Any]:
    """Query Hugging Face Hub model metadata endpoint."""
    api_url = f"https://huggingface.co/api/models/{repo_id}"
    try:
        resp = requests.get(api_url, headers=HEADERS, timeout=TIMEOUT_SECONDS)
        if resp.status_code != 200:
            return {
                "repo_id": repo_id,
                "api_url": api_url,
                "reachable": False,
                "status_code": resp.status_code,
                "error": resp.text[:300],
            }
        data = resp.json()
        tags = data.get("tags") or []
        safetensors = data.get("safetensors") or {}
        card = data.get("cardData") or {}
        license_tags = [t for t in tags if t.startswith("license:")]
        siblings = data.get("siblings") or []
        return {
            "repo_id": repo_id,
            "api_url": api_url,
            "reachable": True,
            "status_code": resp.status_code,
            "pipeline_tag": data.get("pipeline_tag"),
            "gated": bool(data.get("gated", False)),
            "private": bool(data.get("private", False)),
            "downloads": data.get("downloads"),
            "license": card.get("license") or license_tags or None,
            "safetensors_total_params": safetensors.get("total"),
            "files_count": len(siblings),
            "error": None,
        }
    except (requests.RequestException, ValueError) as exc:
        return {
            "repo_id": repo_id,
            "api_url": api_url,
            "reachable": False,
            "status_code": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def probe_pypi_package(pkg_name: str) -> dict[str, Any]:
    """Inspect PyPI metadata for Python 3.13 and transformers 5.x compatibility."""
    api_url = f"https://pypi.org/pypi/{pkg_name}/json"
    try:
        resp = requests.get(api_url, headers=HEADERS, timeout=TIMEOUT_SECONDS)
        if resp.status_code != 200:
            return {
                "package": pkg_name,
                "api_url": api_url,
                "reachable": False,
                "status_code": resp.status_code,
                "error": resp.text[:300],
            }
        data = resp.json()
        info = data.get("info") or {}
        requires_dist = info.get("requires_dist") or []
        transformers_reqs = [
            req for req in requires_dist if req.lower().startswith("transformers")
        ]
        torch_reqs = [req for req in requires_dist if req.lower().startswith("torch")]
        allennlp_or_legacy = [
            req
            for req in requires_dist
            if any(
                k in req.lower()
                for k in ("allennlp", "dygiepp", "appdirs", "filelock", "protobuf")
            )
        ]
        return {
            "package": pkg_name,
            "api_url": api_url,
            "reachable": True,
            "status_code": resp.status_code,
            "latest_version": info.get("version"),
            "requires_python": info.get("requires_python"),
            "license": info.get("license"),
            "yanked": bool(info.get("yanked", False)),
            "transformers_constraints": transformers_reqs,
            "torch_constraints": torch_reqs,
            "notable_constraints": allennlp_or_legacy,
            "requires_dist_count": len(requires_dist),
            "requires_dist": requires_dist[:25],
            "error": None,
        }
    except (requests.RequestException, ValueError) as exc:
        return {
            "package": pkg_name,
            "api_url": api_url,
            "reachable": False,
            "status_code": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    openi = probe_openi_head(OPENI_REPORTS_URL)
    hf_datasets = [probe_hf_dataset(ds) for ds in HF_DATASETS]
    hf_models = [probe_hf_model(m) for m in HF_MODELS]
    pypi_packages = [probe_pypi_package(p) for p in PYPI_PACKAGES]

    any_network_failure = (
        not openi["reachable"]
        or any(not d["reachable"] for d in hf_datasets)
        or any(not m["reachable"] for m in hf_models)
        or any(not p["reachable"] for p in pypi_packages)
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "probe_mode": "read_only_metadata_and_head_only",
        "openi_reports": openi,
        "huggingface_datasets": hf_datasets,
        "huggingface_models": hf_models,
        "pypi_packages": pypi_packages,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Saved dataset/model feasibility probe to {OUTPUT_PATH}")
    print(
        f"OpenI XML HEAD: reachable={openi['reachable']} status={openi['status_code']} "
        f"size_mb={openi['content_length_mb']} err={openi['error']}"
    )
    for ds in hf_datasets:
        print(
            f"HF Dataset {ds['repo_id']}: reachable={ds['reachable']} "
            f"status={ds['status_code']} gated={ds.get('gated')} err={ds.get('error')}"
        )
    for m in hf_models:
        print(
            f"HF Model {m['repo_id']}: reachable={m['reachable']} "
            f"status={m['status_code']} params={m.get('safetensors_total_params')} err={m.get('error')}"
        )
    for p in pypi_packages:
        print(
            f"PyPI {p['package']}: reachable={p['reachable']} "
            f"ver={p.get('latest_version')} req_py={p.get('requires_python')} "
            f"transformers={p.get('transformers_constraints')} err={p.get('error')}"
        )

    return 1 if any_network_failure else 0


if __name__ == "__main__":
    sys.exit(main())
