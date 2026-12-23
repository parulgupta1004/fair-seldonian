"""Certified benchmark arms fit feature transforms on candidate rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from benchmarks import adapters
from benchmarks.datasets import synthetic


@pytest.mark.parametrize("arm_name", ["fair_seldonian_arm", "seldonian_toolkit_arm"])
def test_certified_preprocessing_is_independent_of_held_out_features(
    monkeypatch: pytest.MonkeyPatch, arm_name: str
) -> None:
    if arm_name == "seldonian_toolkit_arm":
        pytest.importorskip("seldonian")
    arm = getattr(adapters, arm_name)
    data = synthetic(n=1000)
    n_candidate = 400
    candidate = pd.DataFrame(
        {
            "value": data.X[:n_candidate, 0],
            "category": pd.Categorical(np.tile(["a", "b"], n_candidate // 2)),
        },
        index=data.A[:n_candidate],
    )
    original_fit = adapters.fit_preprocessor
    fitted = []

    def capture_fit(X):
        pd.testing.assert_frame_equal(X, candidate, check_categorical=False)
        preprocessor = original_fit(X)
        fitted.append(preprocessor)
        return preprocessor

    monkeypatch.setattr(adapters, "fit_preprocessor", capture_fit)
    for value, category in [(100.0, "safety-only-a"), (-100.0, "safety-only-b")]:
        safety = pd.DataFrame(
            {"value": value, "category": category}, index=data.A[n_candidate:]
        )
        training = pd.concat([candidate, safety])
        # The frame retains the category metadata from every training row.
        training["category"] = pd.Categorical(training["category"])
        outcome = arm(training, data.Y, data.A, 0.9, 0.05)
        assert not outcome.abstained
        test = pd.DataFrame({"value": [1000.0], "category": ["test-only"]})
        assert np.isfinite(outcome.predict(test, np.array([0]))).all()

    assert len(fitted) == 2
    for preprocessor in fitted:
        encoder = preprocessor["encode"].named_transformers_["categorical"]
        np.testing.assert_array_equal(encoder.categories_[0], ["a", "b"])
        np.testing.assert_allclose(
            preprocessor["scale"].mean_, [candidate["value"].mean(), 0.5]
        )
    np.testing.assert_array_equal(
        fitted[0].transform(candidate), fitted[1].transform(candidate)
    )
