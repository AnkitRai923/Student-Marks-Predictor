"""Shared utilities for data loading, paths, persistence, and logging."""

from __future__ import annotations

import json
import logging
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import joblib
import numpy as np
import pandas as pd

from src.constants import PASS_THRESHOLD


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports" / "figures"
UCI_STUDENT_ZIP_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"
)


def configure_logging() -> None:
    """Configure concise console logging for scripts."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def ensure_directories() -> None:
    """Create project artifact directories if they do not exist."""
    for directory in [DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def save_json(payload: dict, path: Path) -> None:
    """Persist a JSON artifact with deterministic formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_json(path: Path) -> dict:
    """Load a JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_joblib(obj: object, path: Path) -> None:
    """Save a Python artifact with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_joblib(path: Path) -> object:
    """Load a joblib artifact with a clear error if it is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return joblib.load(path)


def download_uci_student_dataset() -> Path:
    """Download and extract the UCI Student Performance dataset."""
    ensure_directories()
    archive_path = DATA_RAW_DIR / "student.zip"
    if not archive_path.exists():
        logging.info("Downloading UCI Student Performance dataset.")
        urlretrieve(UCI_STUDENT_ZIP_URL, archive_path)

    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(DATA_RAW_DIR)

    csv_path = DATA_RAW_DIR / "student-mat.csv"
    if not csv_path.exists():
        raise FileNotFoundError("Expected student-mat.csv was not found after extraction.")
    return csv_path


def standardize_uci_dataset(path: Path) -> pd.DataFrame:
    """Select directly recorded UCI fields and scale target grades to 0–100."""
    raw = pd.read_csv(path, sep=";")
    study_time_labels = {
        1: "<2 hours/week",
        2: "2-5 hours/week",
        3: "5-10 hours/week",
        4: ">10 hours/week",
    }
    df = pd.DataFrame(
        {
            "gender": raw["sex"].map({"F": "female", "M": "male"}),
            "age": raw["age"],
            "study_time": raw["studytime"].map(study_time_labels),
            "absences": raw["absences"],
            "mother_education": raw["Medu"],
            "father_education": raw["Fedu"],
            "internet_access": raw["internet"].map({"yes": "yes", "no": "no"}),
            "school_support": raw["schoolsup"],
            "family_support": raw["famsup"],
            "paid_classes": raw["paid"],
            "past_failures": raw["failures"],
            "period1_grade": raw["G1"],
            "period2_grade": raw["G2"],
            "final_score": (raw["G3"] * 5).clip(0, 100),
        }
    )
    df["pass_fail"] = np.where(df["final_score"] >= PASS_THRESHOLD, 1, 0)
    return df


def load_or_create_dataset(prefer_processed: bool = True) -> pd.DataFrame:
    """Load bundled UCI data, download it if needed, and fail clearly otherwise."""
    ensure_directories()
    processed_path = DATA_PROCESSED_DIR / "student_performance_processed.csv"
    raw_standard_path = DATA_RAW_DIR / "student_performance.csv"

    if prefer_processed and processed_path.exists():
        return pd.read_csv(processed_path)
    if prefer_processed and raw_standard_path.exists():
        return pd.read_csv(raw_standard_path)

    # Prefer the checked-in UCI source file so training works offline and
    # uses the real observations instead of the synthetic fallback.
    local_uci_path = DATA_RAW_DIR / "student-mat.csv"
    if local_uci_path.exists():
        data = standardize_uci_dataset(local_uci_path)
        data.to_csv(raw_standard_path, index=False)
        return data

    try:
        uci_path = download_uci_student_dataset()
        data = standardize_uci_dataset(uci_path)
        data.to_csv(raw_standard_path, index=False)
        return data
    except Exception as exc:
        raise RuntimeError(
            "Could not load the UCI Student Performance dataset. Add data/raw/student-mat.csv "
            "or restore network access, then retry. No synthetic data was used."
        ) from exc
