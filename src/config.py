"""Central configuration for the Patient Record Matching system."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    return int(raw) if raw is not None and raw.strip() != "" else default


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    return float(raw) if raw is not None and raw.strip() != "" else default


@dataclass(frozen=True)
class Settings:
    app_env: str = os.getenv("APP_ENV", "development")
    port: int = _env_int("PORT", 8000)
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    db_backend: str = os.getenv("DB_BACKEND", "sqlite")
    sqlite_path: Path = Path(
        os.getenv("SQLITE_PATH", str(BASE_DIR / "data" / "patient_matching.db"))
    )
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql://patient_user:patient_dev_pw@localhost:5432/patient_matching",
    )

    data_seed: int = _env_int("DATA_SEED", 42)
    split_seed: int = _env_int("SPLIT_SEED", 20261215)
    num_entities: int = _env_int("NUM_ENTITIES", 85000)

    model_version: str = os.getenv("MODEL_VERSION", "v2.0.0-gbdt")
    model_path: Path = Path(
        os.getenv("MODEL_PATH", str(BASE_DIR / "artifacts" / "pairwise_matcher.joblib"))
    )
    match_threshold: float = _env_float("MATCH_THRESHOLD", 0.72)
    review_low_threshold: float = _env_float("REVIEW_LOW_THRESHOLD", 0.45)
    review_high_threshold: float = _env_float("REVIEW_HIGH_THRESHOLD", 0.72)

    data_dir: Path = BASE_DIR / "data"
    artifacts_dir: Path = BASE_DIR / "artifacts"
    predictions_dir: Path = BASE_DIR / "predictions"


settings = Settings()
