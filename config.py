"""Centralized configuration for the AI-Powered Personalized Recommendation System."""

from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass, field


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
SAVED_MODELS_DIR = ARTIFACTS_DIR / "saved_models"
EVAL_RESULTS_DIR = ARTIFACTS_DIR / "evaluation_results"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

for _directory in (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SAMPLE_DATA_DIR,
    SAVED_MODELS_DIR,
    EVAL_RESULTS_DIR,
    NOTEBOOKS_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)


@dataclass
class Settings:
    """Application runtime settings loaded from environment with safe defaults."""

    app_name: str = os.getenv("APP_NAME", "RecSysAI")
    app_env: str = os.getenv("APP_ENV", "development")
    secret_key: str = os.getenv(
        "SECRET_KEY", "recsys-dev-secret-key-change-in-production-2026"
    )
    database_url: str = os.getenv(
        "DATABASE_URL", f"sqlite:///{(DATA_DIR / 'recsys.db').as_posix()}"
    )
    api_host: str = os.getenv("API_HOST", "127.0.0.1")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    allow_external_download: bool = (
        os.getenv("ALLOW_EXTERNAL_DOWNLOAD", "true").lower() == "true"
    )
    random_seed: int = int(os.getenv("RANDOM_SEED", "42"))
    default_hybrid_weights: dict[str, float] = field(
        default_factory=lambda: {
            "collaborative": float(os.getenv("HYBRID_WEIGHT_CF", "0.40")),
            "content": float(os.getenv("HYBRID_WEIGHT_CONTENT", "0.30")),
            "popularity": float(os.getenv("HYBRID_WEIGHT_POPULARITY", "0.20")),
            "preference": float(os.getenv("HYBRID_WEIGHT_PREFERENCE", "0.10")),
        }
    )
    domains: tuple[str, ...] = ("movie", "book", "product")


settings = Settings()
