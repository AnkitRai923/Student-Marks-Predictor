"""Prediction utilities used by the Streamlit app and external callers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline

from src.feature_engineering import add_engineered_features
from src.preprocessing import clean_student_data
from src.utils import MODELS_DIR, load_joblib


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction response for one student."""

    predicted_score: float
    pass_fail: str
    pass_probability: float
    contributions: pd.DataFrame


def load_models() -> tuple[Pipeline, BaseEstimator]:
    """Load trained regression and classification pipelines."""
    regression_model = load_joblib(MODELS_DIR / "regression.pkl")
    classifier_model = load_joblib(MODELS_DIR / "classifier.pkl")
    return regression_model, classifier_model


def build_student_frame(
    age: int,
    gender: str,
    study_time: str,
    absences: int,
    mother_education: int,
    father_education: int,
    past_failures: int,
    period1_grade: float,
    period2_grade: float,
    internet_access: str = "yes",
    school_support: str = "no",
    family_support: str = "no",
    paid_classes: str = "no",
) -> pd.DataFrame:
    """Create a row using predictors that exist in the UCI source dataset."""
    return pd.DataFrame(
        [
            {
                "age": age,
                "gender": gender,
                "study_time": study_time,
                "absences": absences,
                "mother_education": mother_education,
                "father_education": father_education,
                "past_failures": past_failures,
                "period1_grade": period1_grade,
                "period2_grade": period2_grade,
                "internet_access": internet_access,
                "school_support": school_support,
                "family_support": family_support,
                "paid_classes": paid_classes,
            }
        ]
    )


def prepare_inference_frame(student_data: pd.DataFrame) -> pd.DataFrame:
    """Apply the same cleaning and feature engineering used in training."""
    cleaned = clean_student_data(student_data)
    return add_engineered_features(cleaned)


def estimate_feature_contributions(model: Pipeline, data: pd.DataFrame) -> pd.DataFrame:
    """Return no local explanation until a valid local attribution method exists."""
    del model, data
    return pd.DataFrame(columns=["feature", "contribution"])


def predict_student(student_data: pd.DataFrame) -> PredictionResult:
    """Predict final score, pass/fail label, probability, and contributions."""
    regression_model, classifier_model = load_models()
    prepared = prepare_inference_frame(student_data)

    predicted_score = float(np.clip(regression_model.predict(prepared)[0], 0, 100))
    class_prediction = int(classifier_model.predict(prepared)[0])

    if hasattr(classifier_model, "predict_proba"):
        pass_probability = float(classifier_model.predict_proba(prepared)[0][1])
    else:
        pass_probability = float(class_prediction)

    return PredictionResult(
        predicted_score=round(predicted_score, 2),
        pass_fail="Pass" if class_prediction == 1 else "Fail",
        pass_probability=round(pass_probability, 4),
        contributions=estimate_feature_contributions(regression_model, prepared),
    )
