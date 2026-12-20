"""Generate and train reproducible demonstration models for missing subjects.

All records and relationships here are simulated. They provide a working
prototype and cannot establish real-world predictive accuracy.
"""

import numpy as np
import pandas as pd

from src.subject_prediction import SUBJECTS, train_subject_models
from src.utils import MODELS_DIR, PROJECT_ROOT, save_joblib

SYNTHETIC_PATH = PROJECT_ROOT / "data" / "synthetic" / "subject_records.csv"
MODEL_PATH = MODELS_DIR / "synthetic_subject_models.joblib"


def generate_records(rows_per_subject: int = 1500) -> pd.DataFrame:
    """Simulate grades and other inputs using explicit teaching assumptions."""
    rng = np.random.default_rng(2026)
    frames = []
    for subject in SUBJECTS[1:]:
        n = rows_per_subject
        study = rng.choice(4, n, p=[0.22, 0.46, 0.23, 0.09])
        absences = np.clip(rng.poisson(5, n), 0, 93)
        failures = rng.choice(5, n, p=[0.72, 0.15, 0.07, 0.04, 0.02])
        support = rng.choice(["yes", "no"], n, p=[0.25, 0.75])
        paid = rng.choice(["yes", "no"], n, p=[0.3, 0.7])
        ability = rng.normal(11, 3.1, n)
        g1 = np.clip(ability + rng.normal(0, 1.7, n), 0, 20).round()
        g2 = np.clip(ability + rng.normal(0, 1.5, n), 0, 20).round()
        # Assumed relationships, shared across subjects for this demonstration.
        score = np.clip(
            5 * (0.25 * g1 + 0.65 * g2 + 0.10 * 11)
            + (study - 1) * 1.5 - 0.35 * (absences - 5)
            - 2.5 * failures + 0.5 * (support == "yes")
            + 0.5 * (paid == "yes") + rng.normal(0, 8, n),
            0, 100,
        ).round(2)
        frames.append(pd.DataFrame({
            "subject": subject,
            "age": rng.integers(15, 23, n),
            "absences": absences,
            "mother_education": rng.integers(0, 5, n),
            "father_education": rng.integers(0, 5, n),
            "past_failures": failures,
            "period1_grade": g1,
            "period2_grade": g2,
            "gender": rng.choice(["female", "male"], n),
            "study_time": np.array([
                "<2 hours/week", "2-5 hours/week", "5-10 hours/week", ">10 hours/week"
            ])[study],
            "internet_access": rng.choice(["yes", "no"], n, p=[0.8, 0.2]),
            "school_support": support,
            "family_support": rng.choice(["yes", "no"], n, p=[0.6, 0.4]),
            "paid_classes": paid,
            "final_score": score,
        }))
    return pd.concat(frames, ignore_index=True)


def train_demo_models(records: pd.DataFrame | None = None):
    """Train subject models and mark their provenance."""
    models = train_subject_models(generate_records() if records is None else records)
    for model in models.values():
        model.data_source = "synthetic"
    return models


def main() -> None:
    records = generate_records()
    SYNTHETIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    records.to_csv(SYNTHETIC_PATH, index=False)
    models = train_demo_models(records)
    save_joblib(models, MODEL_PATH)
    print(f"Saved {len(records)} synthetic records to {SYNTHETIC_PATH}")
    print(f"Saved {len(models)} synthetic subject models to {MODEL_PATH}")
    for subject, model in models.items():
        print(f"{subject}: simulated holdout accuracy {model.test_accuracy:.1%}")


if __name__ == "__main__":
    main()
