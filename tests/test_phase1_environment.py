"""Phase 1 environment, configuration, artifact, and dependency verification tests."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_phase1_probe_artifacts_exist_and_valid() -> None:
    """Verify both Phase 1 JSON probes exist and include all required sections."""
    hw_path = PROJECT_ROOT / "results" / "phase1" / "hardware_assessment.json"
    ds_path = PROJECT_ROOT / "results" / "phase1" / "dataset_feasibility.json"

    assert hw_path.is_file(), f"Missing hardware assessment artifact: {hw_path}"
    assert ds_path.is_file(), f"Missing dataset feasibility artifact: {ds_path}"

    hw_data = json.loads(hw_path.read_text(encoding="utf-8"))
    ds_data = json.loads(ds_path.read_text(encoding="utf-8"))

    for key in ("system", "gpu", "packages", "hf_cache", "model_sizing_feasibility"):
        assert key in hw_data, f"Missing '{key}' in hardware_assessment.json"

    for key in (
        "openi_reports",
        "huggingface_datasets",
        "huggingface_models",
        "pypi_packages",
    ):
        assert key in ds_data, f"Missing '{key}' in dataset_feasibility.json"

    assert ds_data["openi_reports"]["reachable"] is True
    assert ds_data["openi_reports"]["status_code"] == 200
    assert len(ds_data["huggingface_datasets"]) == 4
    assert all(item["reachable"] for item in ds_data["huggingface_datasets"])
    assert len(ds_data["huggingface_models"]) == 4
    assert all(item["reachable"] for item in ds_data["huggingface_models"])
    assert len(ds_data["pypi_packages"]) == 6
    assert all(item["reachable"] for item in ds_data["pypi_packages"])


def test_experiment_config_valid() -> None:
    """Verify configs/experiment_config.yaml loads cleanly and has valid invariants."""
    cfg_path = PROJECT_ROOT / "configs" / "experiment_config.yaml"
    assert cfg_path.is_file(), f"Missing experiment config: {cfg_path}"

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)

    assert "project" in cfg and "seed" in cfg["project"]
    assert isinstance(cfg["project"]["seed"], int)

    assert "data" in cfg and "splits" in cfg["data"]
    splits = cfg["data"]["splits"]
    assert splits["method"] == "patient_uid"
    assert pytest.approx(splits["train"] + splits["val"] + splits["test"], abs=1e-6) == 1.0

    assert "hardware_profiles" in cfg
    assert "gpu_gtx1650_4gb" in cfg["hardware_profiles"]
    assert "cpu_fallback" in cfg["hardware_profiles"]
    assert cfg["hardware_profiles"]["gpu_gtx1650_4gb"]["precision"] == "fp32"

    assert "experiments" in cfg
    for exp_name in (
        "zero_shot_flan_t5",
        "baseline_ft_flan_t5",
        "ablation_findings_only_flan_t5",
        "proposed_claim_guided_flan_t5",
        "proposed_with_stage_c_verifier",
    ):
        assert exp_name in cfg["experiments"]

    assert "verification" in cfg
    assert cfg["verification"]["never_verify_on_similarity_alone"] is True


def test_phase1_documentation_and_project_files_exist() -> None:
    """Verify all Phase 1 documentation and repository configuration files are populated."""
    required_files = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / ".gitignore",
        PROJECT_ROOT / ".env.example",
        PROJECT_ROOT / "requirements.txt",
        PROJECT_ROOT / "docs" / "research_problem_statement.md",
        PROJECT_ROOT / "docs" / "literature_review.md",
        PROJECT_ROOT / "docs" / "dataset_feasibility.md",
        PROJECT_ROOT / "docs" / "hardware_feasibility.md",
        PROJECT_ROOT / "scripts" / "phase1_hardware_check.py",
        PROJECT_ROOT / "scripts" / "phase1_dataset_feasibility.py",
        PROJECT_ROOT / "src" / "__init__.py",
        PROJECT_ROOT / "src" / "claims" / "__init__.py",
        PROJECT_ROOT / "src" / "data" / "__init__.py",
        PROJECT_ROOT / "src" / "models" / "__init__.py",
        PROJECT_ROOT / "src" / "verification" / "__init__.py",
        PROJECT_ROOT / "src" / "evaluation" / "__init__.py",
        PROJECT_ROOT / "src" / "api" / "__init__.py",
    ]
    for path in required_files:
        assert path.is_file(), f"Required Phase 1 file missing: {path}"
        if path.name != "__init__.py":
            assert path.stat().st_size > 100, f"Phase 1 file appears empty: {path}"


@pytest.mark.parametrize(
    "module_name",
    [
        "torch",
        "transformers",
        "fastapi",
        "pydantic",
        "rouge_score",
        "bert_score",
        "pypdf",
        "spacy",
        "nltk",
        "sklearn",
    ],
)
def test_core_installed_libraries_importable(module_name: str) -> None:
    """Verify core pre-installed ML, NLP, PDF, and API dependencies import cleanly."""
    mod = importlib.import_module(module_name)
    assert mod is not None
