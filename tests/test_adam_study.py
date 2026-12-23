"""Checks for the Adam experiment's population and return-rate measurements."""

import numpy as np
import pandas as pd
import pytest
import torch
from benchmarks.adam_study import (
    ADAM,
    CandidateSettings,
    balanced_accuracy_and_recall,
    fit_certified,
    population_gap,
    synthetic_summary,
)
from benchmarks.datasets import synthetic
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler


def test_population_gap_uses_raw_group_shift_after_scaling() -> None:
    # With a steep sigmoid centered at 0.4, the two group means approach the
    # probabilities above 0.4 for N(0, 1) and N(0.8, 1), respectively.
    scaler = StandardScaler().fit(np.array([[0, 2, 0], [0, 8, 0]]))
    raw_weight = 10000.0
    theta = torch.tensor([0.0, raw_weight * scaler.scale_[1], 0.0])
    intercept = torch.tensor([raw_weight * (scaler.mean_[1] - 0.4)])
    assert population_gap(scaler, theta, intercept) == pytest.approx(
        norm.cdf(0.4) - norm.cdf(-0.4), abs=1e-6
    )


def test_synthetic_unsafe_return_rate_includes_abstentions() -> None:
    rows = pd.DataFrame(
        {
            "method": [ADAM] * 3,
            "seed": [0, 1, 2],
            "returned": [True, True, False],
            "target": [0.10] * 3,
            "accuracy": [0.50, 0.55, np.nan],
            "balanced_accuracy": [0.45, 0.55, np.nan],
            "population_gap": [0.05, 0.20, np.nan],
        }
    )
    result = synthetic_summary(rows).iloc[0]
    assert result["attempts"] == 3
    assert result["returned"] == 2
    assert result["unsafe_returns"] == 1
    assert result["accuracy"] == pytest.approx(0.525)


def test_balanced_accuracy_weights_both_classes_equally() -> None:
    labels = np.array([0, 0, 0, 1])
    assert balanced_accuracy_and_recall(np.zeros(4), labels) == (0.5, 0.0)
    balanced, recall = balanced_accuracy_and_recall(
        np.array([0.2, 0.4, 0.0, 0.8]), labels
    )
    assert balanced == pytest.approx(0.8)
    assert recall == pytest.approx(0.8)


def test_policy_accuracy_candidate_goes_through_safety_bound() -> None:
    training = synthetic(n=600)
    test = synthetic(n=400, seed=1)
    settings = CandidateSettings(expected_accuracy=True, max_iter=5)
    probabilities, diagnostics = fit_certified(training, test, 0.01, settings)

    assert diagnostics["candidate_rows"] == 240
    assert np.isfinite(diagnostics["candidate_log_loss"])
    assert diagnostics["safety_bound"] > 0
    assert probabilities is None
