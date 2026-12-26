"""Core configuration settings for Capability OS & Autonomous AutoML Platform."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized application settings loaded from environment or .env."""

    model_config = SettingsConfigDict(
        env_prefix="CAPABILITY_OS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Capability OS"
    app_version: str = "1.0.0"
    environment: Literal["development", "testing", "staging", "production"] = "development"
    debug: bool = True

    base_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    data_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2] / "data")
    artifacts_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "data" / "artifacts"
    )
    mlflow_tracking_uri: str = Field(
        default_factory=lambda: (
            f"sqlite:///{Path(__file__).resolve().parents[2] / 'data' / 'mlflow.db'}"
        )
    )
    mlflow_artifact_root: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "data" / "mlruns"
    )
    dvc_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "data" / "dvc_snapshots"
    )

    database_url: str = Field(
        default_factory=lambda: (
            f"sqlite:///{Path(__file__).resolve().parents[2] / 'data' / 'capability_os.db'}"
        )
    )

    # Security & Encryption
    secret_key: str = "dev-capability-os-secret-key-change-in-production-32b"
    enforce_api_key: bool = False
    default_tenant_slug: str = "default-enterprise"
    default_tenant_name: str = "Default Enterprise"
    allow_localhost_egress_in_dev: bool = True

    # Execution defaults
    default_timeout_seconds: int = 300
    max_timeout_seconds: int = 3600
    default_memory_mb: int = 2048
    default_max_retries: int = 2
    enable_subprocess_sandbox: bool = True

    # AutoML & MLOps defaults
    automl_default_time_budget: int = 20
    automl_default_optuna_trials: int = 8
    automl_min_rows: int = 30
    automl_drift_share_threshold: float = 0.30
    automl_require_approval_for_deploy: bool = True
    mlops_min_quality_score: float = 0.60
    mlops_max_overfit_gap: float = 0.15
    mlops_challenger_min_lift: float = 0.005

    # Google OAuth 2.0 & Colab Remote Instance Integration
    google_client_id: str = ""
    google_client_secret: str = ""
    google_redirect_uri: str = "http://localhost:8000/api/v1/auth/google/callback"
    public_control_plane_url: str = "http://localhost:8000"
    colab_heartbeat_timeout_seconds: int = 120
    notebooks_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "data" / "notebooks"
    )

    # Rate limit
    rate_limit_requests_per_minute: int = 300

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.artifacts_dir,
            self.mlflow_artifact_root,
            self.dvc_dir,
            self.notebooks_dir,
            self.data_dir / "samples",
            self.data_dir / "uploads",
            self.data_dir / "models",
        ):
            os.makedirs(directory, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
