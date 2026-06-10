"""Shared utilities for the sports analytics project."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
IMAGES_DIR = PROJECT_ROOT / "images"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_MATCHES_PATH = RAW_DATA_DIR / "matches.csv"
RAW_DELIVERIES_PATH = RAW_DATA_DIR / "deliveries.csv"
CLEAN_MATCHES_PATH = PROCESSED_DATA_DIR / "matches_cleaned.csv"
CLEAN_DELIVERIES_PATH = PROCESSED_DATA_DIR / "deliveries_cleaned.csv"
MATCH_FEATURES_PATH = PROCESSED_DATA_DIR / "match_features.csv"
PLAYER_FEATURES_PATH = PROCESSED_DATA_DIR / "player_features.csv"
MODEL_PATH = MODELS_DIR / "best_model.pkl"
CLASSIFICATION_METRICS_PATH = REPORTS_DIR / "classification_metrics.csv"
REGRESSION_METRICS_PATH = REPORTS_DIR / "regression_metrics.csv"
PROJECT_REPORT_PATH = REPORTS_DIR / "project_report.md"


def ensure_directories() -> None:
    """Create project folders used by the pipeline."""
    for directory in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        IMAGES_DIR,
        MODELS_DIR,
        REPORTS_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return the project logger."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger("sports_analysis_ai")


LOGGER = setup_logging()


def validate_raw_data(required_files: Iterable[Path] | None = None) -> None:
    """Validate that required Kaggle CSV files are available locally."""
    required = list(required_files or [RAW_MATCHES_PATH, RAW_DELIVERIES_PATH])
    missing = [path for path in required if not path.exists()]
    if missing:
        file_list = ", ".join(str(path.relative_to(PROJECT_ROOT)) for path in missing)
        raise FileNotFoundError(
            "Missing required Kaggle dataset file(s): "
            f"{file_list}. Download the IPL dataset from Kaggle and place "
            "matches.csv and deliveries.csv inside data/raw."
        )


def read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV file with consistent logging and error handling."""
    try:
        LOGGER.info("Loading %s", path)
        return pd.read_csv(path)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Could not read CSV file at {path}: {exc}") from exc


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    """Save a DataFrame as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    LOGGER.info("Saved %s rows to %s", len(df), path)


def save_model(model_bundle: dict, path: Path = MODEL_PATH) -> None:
    """Persist a model bundle using joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, path)
    LOGGER.info("Saved model bundle to %s", path)


def load_model(path: Path = MODEL_PATH) -> dict:
    """Load a persisted model bundle."""
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found at {path}. Run python main.py --train first."
        )
    return joblib.load(path)


def safe_divide(numerator: float, denominator: float) -> float:
    """Return a stable division result."""
    return 0.0 if denominator == 0 else numerator / denominator

