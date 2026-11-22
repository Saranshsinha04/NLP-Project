"""Runtime configuration for the ClaimPreserve FastAPI backend."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class APISettings(BaseSettings):
    """Typed environment settings with safe local defaults."""

    model_config = SettingsConfigDict(
        env_prefix="CLAIMPRESERVE_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "development"
    device: str = "auto"
    model_name: str = "google/flan-t5-small"
    baseline_checkpoint: str = "./checkpoints/baseline_flan_t5"
    ablation_checkpoint: str = "./checkpoints/ablation_findings_only_flan_t5"
    proposed_checkpoint: str = "./checkpoints/claim_guided_flan_t5"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    data_dir: str = "./data"
    results_dir: str = "./results"
    max_upload_mb: int = 5
    max_document_upload_mb: int = 15
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    @staticmethod
    def resolve_path(raw: str | Path) -> Path:
        path = Path(raw)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def max_document_upload_bytes(self) -> int:
        return self.max_document_upload_mb * 1024 * 1024

    @property
    def parsed_cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def data_path(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def results_path(self) -> Path:
        return self.resolve_path(self.results_dir)

    @property
    def checkpoint_paths(self) -> dict[str, Path]:
        return {
            "claim_guided": self.resolve_path(self.proposed_checkpoint),
            "baseline": self.resolve_path(self.baseline_checkpoint),
            "ablation_findings_only": self.resolve_path(self.ablation_checkpoint),
        }
