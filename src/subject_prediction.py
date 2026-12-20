"""Train and use independent pass/fail models for each subject."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.constants import PASS_THRESHOLD
from src.preprocessing import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, build_preprocessor
from src.utils import DATA_RAW_DIR, standardize_uci_dataset

FEATURES = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
RECORD_COLUMNS = ["subject", *FEATURES, "final_score"]
SUBJECTS = [
    "math",
    "physics",
    "mechanics",
    "programming",
    "indian knowledge system",
    "electrical",
    "chemistry",
    "electronics",
    "communication",
    "environmental",
]
BOUNDS = {
    "age": (10, 25),
    "absences": (0, 93),
    "mother_education": (0, 4),
    "father_education": (0, 4),
    "past_failures": (0, 4),
    "period1_grade": (0, 20),
    "period2_grade": (0, 20),
    "final_score": (0, 100),
}
CATEGORIES = {
    "gender": ["female", "male"],
    "study_time": ["<2 hours/week", "2-5 hours/week", "5-10 hours/week", ">10 hours/week"],
    "internet_access": ["yes", "no"],
    "school_support": ["yes", "no"],
    "family_support": ["yes", "no"],
    "paid_classes": ["yes", "no"],
}

EDUCATION_DIFFICULTY = {
    "Standard": {"9th": 0, "10th": 1, "11th": 2, "12th": 3},
    "Undergraduate": {"1st year": 5, "2nd year": 7, "3rd year": 9, "4th year": 11},
    "Postgraduate": {"1st year": 13, "2nd year": 15},
}


@dataclass
class SubjectModel:
    """A fitted probability model and its held-out evaluation."""

    model: Pipeline
    regressor: Pipeline
    records: int
    test_accuracy: float
    test_brier: float
    data_source: str = "historical"
    residuals: np.ndarray | None = None


def validate_records(data: pd.DataFrame) -> pd.DataFrame:
    """Validate the documented CSV schema without inventing missing values."""
    missing = set(RECORD_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    frame = data[RECORD_COLUMNS].copy()
    if frame.empty or frame.isna().any().any():
        raise ValueError("Records must be nonempty and all required fields must be filled.")
    frame["subject"] = frame["subject"].astype(str).str.strip().str.casefold()
    if frame["subject"].eq("").any():
        raise ValueError("Subject names cannot be blank.")
    if frame["subject"].eq("portuguese").any():
        raise ValueError("Portuguese is no longer included in the subject predictor.")
    for column, (lower, upper) in BOUNDS.items():
        values = pd.to_numeric(frame[column], errors="coerce")
        if not values.between(lower, upper).all():
            raise ValueError(f"{column} must contain numbers between {lower} and {upper}.")
        frame[column] = values
    for column, allowed in CATEGORIES.items():
        values = frame[column].astype(str).str.strip().str.lower()
        if not values.isin(allowed).all():
            raise ValueError(f"{column} must contain one of: {', '.join(allowed)}.")
        frame[column] = values
    return frame


def read_subject_csv(source: Path | BytesIO) -> pd.DataFrame:
    """Read a CSV containing historical records in the project format."""
    return validate_records(pd.read_csv(source))


def bundled_records() -> pd.DataFrame:
    """Load bundled Math records plus optional local subject records."""
    frames = []
    for subject, filename in [("math", "student-mat.csv")]:
        path = DATA_RAW_DIR / filename
        if path.exists():
            frame = standardize_uci_dataset(path)
            frame["subject"] = subject
            frames.append(frame[RECORD_COLUMNS])
    local = DATA_RAW_DIR / "subject_records.csv"
    if local.exists():
        extra = read_subject_csv(local)
        # Local records replace bundled records for any matching subject.
        frames = [frame for frame in frames if frame["subject"].iloc[0] not in set(extra["subject"])]
        frames.append(extra)
    if not frames:
        raise ValueError("No subject datasets found in data/raw.")
    return validate_records(pd.concat(frames, ignore_index=True))


def train_subject_models(data: pd.DataFrame) -> dict[str, SubjectModel]:
    """Fit each subject independently and evaluate on a stratified holdout."""
    data = validate_records(data)
    results = {}
    for subject, group in data.groupby("subject", sort=True):
        target = (group["final_score"] >= PASS_THRESHOLD).astype(int)
        counts = target.value_counts()
        if len(group) < 20 or len(counts) < 2 or counts.min() < 5:
            raise ValueError(
                f"{subject}: provide at least 20 records, including 5 passes and 5 fails."
            )
        x_train, x_test, y_train, y_test, score_train, score_test = train_test_split(
            group[FEATURES], target, group["final_score"],
            test_size=0.2, random_state=42, stratify=target
        )
        model = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", CalibratedClassifierCV(
                estimator=LogisticRegression(max_iter=2000, random_state=42),
                method="sigmoid",
                cv=3,
            )),
        ])
        model.fit(x_train, y_train)
        regressor = Pipeline([("preprocessor", build_preprocessor()), ("model", Ridge())])
        regressor.fit(x_train, score_train)
        probabilities = model.predict_proba(x_test)[:, 1]
        results[subject] = SubjectModel(
            model=model,
            regressor=regressor,
            records=len(group),
            test_accuracy=float(accuracy_score(y_test, model.predict(x_test))),
            test_brier=float(brier_score_loss(y_test, probabilities)),
            residuals=np.asarray(score_test) - np.clip(regressor.predict(x_test), 0, 100),
        )
    return results


def predict_subject(model: SubjectModel, features: dict) -> tuple[str, float, float]:
    """Return the predicted outcome, probability of passing and final score."""
    row = pd.DataFrame([features], columns=FEATURES)
    probability = float(model.model.predict_proba(row)[0, 1])
    score = float(max(0, min(100, model.regressor.predict(row)[0])))
    return ("Pass" if probability >= 0.5 else "Fail", probability, score)


def predict_with_difficulty(
    model: SubjectModel, features: dict, adjustment: float
) -> tuple[str, float, float]:
    """Estimate a hypothetical harder outcome using held-out score errors.

    The adjustment is an assumed loss in final-score points, not an
    empirically measured effect of education level.
    """
    if adjustment < 0:
        raise ValueError("Difficulty adjustment must be nonnegative.")
    if model.residuals is None:
        raise ValueError("Retrain the model to calculate difficulty scenarios.")
    row = pd.DataFrame([features], columns=FEATURES)
    baseline = float(np.clip(model.regressor.predict(row)[0], 0, 100))
    possible_scores = baseline + model.residuals - adjustment
    # Smooth the empirical residual distribution over two score points.
    probability = float(np.mean(ndtr((possible_scores - PASS_THRESHOLD) / 2)))
    score = float(np.clip(baseline - adjustment, 0, 100))
    return ("Pass" if probability >= 0.5 else "Fail", probability, score)


STUDY_HOURS = {
    "<2 hours/week": 1.0,
    "2-5 hours/week": 3.5,
    "5-10 hours/week": 7.5,
    ">10 hours/week": 12.0,
}


def study_target(understanding: float) -> float:
    """Assumed weekly home study needed for a given understanding level."""
    if not 0 <= understanding <= 100:
        raise ValueError("Lecture understanding must be between 0 and 100.")
    return 2 + 8 * (1 - understanding / 100)


def study_gap(understanding: float, study_time: str) -> float:
    """Estimate hours below the assumed target using category midpoints."""
    if study_time not in STUDY_HOURS:
        raise ValueError("Unknown study-time category.")
    return max(0.0, study_target(understanding) - STUDY_HOURS[study_time])


def understanding_penalty(understanding: float, study_time: str = "2-5 hours/week") -> float:
    """Assume a grade penalty for unmet home study, capped at ten points."""
    return min(10.0, 1.25 * study_gap(understanding, study_time))


def estimate_from_grades(
    period1: float, period2: float, uncertainty: float = 10.0, adjustment: float = 0.0
) -> tuple[str, float, float]:
    """Illustrate pass probability using an assumed normal distribution.

    Grades use the 0–20 scale. Uncertainty is the assumed standard deviation
    in final-score points on the 0–100 scale. This is not a trained model.
    """
    if not (0 <= period1 <= 20 and 0 <= period2 <= 20 and uncertainty > 0 and adjustment >= 0):
        raise ValueError("Grades must be between 0 and 20 and uncertainty must be positive.")
    adjusted_mean = (period1 + period2) / 2 * 5 - adjustment
    score = max(0, min(100, adjusted_mean))
    probability = 0.5 * erfc((PASS_THRESHOLD - adjusted_mean) / (uncertainty * sqrt(2)))
    return ("Pass" if probability >= 0.5 else "Fail", probability, score)
