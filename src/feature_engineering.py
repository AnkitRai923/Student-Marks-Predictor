"""Feature helpers for student performance modeling."""

from __future__ import annotations

import pandas as pd


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    """Keep modeling inputs unchanged; all model features are source fields."""
    return data.copy()


def get_model_feature_columns(data: pd.DataFrame) -> list[str]:
    """Return source-derived predictors, excluding supervised targets."""
    targets = {"final_score", "pass_fail"}
    return [column for column in data.columns if column not in targets]
