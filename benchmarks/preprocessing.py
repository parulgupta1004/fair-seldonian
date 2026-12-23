"""Shared feature rules, fitted only on rows available for model selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

Features = np.ndarray | pd.DataFrame
CANDIDATE_RATIO = 0.4


def take_rows(X: Features, rows) -> Features:
    """Select positions, including for frames whose index contains group labels."""
    return X.iloc[rows] if isinstance(X, pd.DataFrame) else X[rows]


def candidate_count(n: int) -> int:
    """Use QSA's rounding rule, with the same split for both certified arms."""
    count = int(round(CANDIDATE_RATIO * n))
    if not 0 < count < n:
        raise ValueError(
            "certified training requires nonempty candidate and safety splits"
        )
    return count


def fit_preprocessor(X: Features) -> Pipeline:
    """Learn category vocabulary and scaling from these fit rows alone.

    Numeric columns pass through; categorical columns use one-hot encoding
    with the encoder's first fitted category dropped. Unseen categories map to all-zero
    indicators. All encoded columns are then standardized. Array inputs are
    numeric (the synthetic dataset); real-data loaders retain typed frames.
    """
    if isinstance(X, pd.DataFrame):
        numeric = list(X.select_dtypes(include="number").columns)
        categorical = [column for column in X.columns if column not in numeric]
    else:
        numeric, categorical = list(range(X.shape[1])), []
    encoder = ColumnTransformer(
        [
            ("numeric", "passthrough", numeric),
            (
                "categorical",
                OneHotEncoder(
                    drop="first", handle_unknown="ignore", sparse_output=False
                ),
                categorical,
            ),
        ],
        sparse_threshold=0,
    )
    return Pipeline([("encode", encoder), ("scale", StandardScaler())]).fit(X)
