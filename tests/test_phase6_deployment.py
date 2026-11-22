"""Phase 6 deployment tests: Docker stack, one-step launchers, and all 12 research deliverables."""

from __future__ import annotations

from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_docker_stack_files_and_compose_configs_valid() -> None:
    """Verify Dockerfiles, ignore files, launchers, and Compose YAML definitions."""
    required_files = [
        PROJECT_ROOT / "Dockerfile.backend",
        PROJECT_ROOT / "Dockerfile.frontend",
        PROJECT_ROOT / "docker-compose.yml",
        PROJECT_ROOT / "docker-compose.gpu.yml",
        PROJECT_ROOT / "requirements-docker.txt",
        PROJECT_ROOT / ".dockerignore",
        PROJECT_ROOT / "frontend" / ".dockerignore",
        PROJECT_ROOT / "start.ps1",
        PROJECT_ROOT / "start.sh",
    ]
    for path in required_files:
        assert path.is_file() and path.stat().st_size > 20, f"Missing Docker artifact: {path}"

    base_compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert "services" in base_compose
    assert {"backend", "frontend"} <= set(base_compose["services"].keys())

    backend = base_compose["services"]["backend"]
    assert "8000:8000" in backend["ports"]
    assert "healthcheck" in backend
    vols = " ".join(str(v) for v in backend["volumes"])
    for expected_mount in ("./checkpoints", "./results", "./data/curated", "hf_cache"):
        assert expected_mount in vols

    frontend = base_compose["services"]["frontend"]
    assert "3000:3000" in frontend["ports"]
    assert frontend["depends_on"]["backend"]["condition"] == "service_healthy"
    assert "healthcheck" in frontend

    gpu_compose = yaml.safe_load(
        (PROJECT_ROOT / "docker-compose.gpu.yml").read_text(encoding="utf-8")
    )
    gpu_backend = gpu_compose["services"]["backend"]
    assert gpu_backend["environment"]["CLAIMPRESERVE_DEVICE"] == "cuda"
    devices = gpu_backend["deploy"]["resources"]["reservations"]["devices"]
    assert devices[0]["driver"] == "nvidia"
    assert "gpu" in devices[0]["capabilities"]

    next_cfg = (PROJECT_ROOT / "frontend" / "next.config.ts").read_text(encoding="utf-8")
    assert 'output: "standalone"' in next_cfg


def test_all_research_deliverables_present() -> None:
    """Verify all 12 Master Prompt research, model, evaluation, UI, and doc deliverables exist."""
    docs_expected = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "docs" / "research_problem_statement.md",
        PROJECT_ROOT / "docs" / "literature_review.md",
        PROJECT_ROOT / "docs" / "dataset_feasibility.md",
        PROJECT_ROOT / "docs" / "hardware_feasibility.md",
        PROJECT_ROOT / "docs" / "dataset_documentation.md",
        PROJECT_ROOT / "docs" / "claim_guided_methodology.md",
        PROJECT_ROOT / "docs" / "evaluation_and_error_analysis.md",
    ]
    for doc in docs_expected:
        assert doc.is_file() and doc.stat().st_size > 300, f"Missing doc: {doc}"

    for ckpt in (
        "baseline_flan_t5",
        "ablation_findings_only_flan_t5",
        "claim_guided_flan_t5",
    ):
        assert (PROJECT_ROOT / "checkpoints" / ckpt).is_dir()

    for rel in (
        "results/phase4/phase4_full_metrics.json",
        "results/phase4/phase4_full_metrics.csv",
        "results/phase4/stage_c_stress_test.json",
        "results/phase4/phase4_error_analysis_examples.json",
        "frontend/src/app/page.tsx",
        "frontend/src/app/results/page.tsx",
        "frontend/src/app/compare/page.tsx",
        "frontend/src/app/research/page.tsx",
        "src/api/main.py",
    ):
        assert (PROJECT_ROOT / rel).is_file()
