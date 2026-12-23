"""Regressions for evaluating the policy that each benchmark arm deploys."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from benchmarks import adapters, run
from benchmarks.datasets import Dataset, synthetic

from fair_seldonian.algorithms import qsa


def test_certified_policy_is_not_thresholded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A certified gap of .02 must not turn into a label gap of 1."""
    A = np.tile([0, 1], 10000)
    X = (2 * A - 1).reshape(-1, 1).astype(float)
    theta = torch.tensor([np.log(0.51 / 0.49)])
    intercept = torch.zeros(1, dtype=torch.float64)
    optimum = SimpleNamespace(status=0, nit=0, nfev=0, message="fixed candidate")
    monkeypatch.setattr(
        qsa, "get_cand_solution", lambda *args: (theta, intercept, optimum)
    )

    outcome = adapters.fair_seldonian_arm(X, A, A, epsilon=0.15, delta=0.05)
    assert not outcome.abstained  # The real safety bound certifies this policy.
    probabilities = outcome.predict(X, A)
    np.testing.assert_allclose(probabilities, 0.49 + 0.02 * A)
    assert run.parity_gap(probabilities, A) == pytest.approx(0.02)
    assert run.parity_gap((probabilities > 0.5).astype(int), A) == 1.0
    assert run.expected_accuracy(probabilities, A) == pytest.approx(0.51)


def test_expected_accuracy_agrees_with_deterministic_accuracy() -> None:
    labels = np.array([0, 1, 1, 0])
    predictions = np.array([0, 1, 0, 1])
    assert run.expected_accuracy(predictions, labels) == 0.5


def test_runner_reports_probability_policy_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exercise serialization as well as the metric helpers."""
    A = np.tile([0, 1], 50)
    data = Dataset(A[:, None].astype(float), A, A, "fixed", "1", ("0", "1"))
    monkeypatch.setattr(run, "LOADERS", {"fixed": lambda: data})
    monkeypatch.setattr(
        run,
        "ARMS",
        {
            "probability-policy": lambda *args: adapters.Outcome(
                "test", "Bernoulli", False, predict=lambda X, A: 0.49 + 0.02 * A
            )
        },
    )
    out = tmp_path / "comparison.json"
    monkeypatch.setattr(
        sys, "argv", ["run", "--dataset", "fixed", "--seeds", "1", "--out", str(out)]
    )
    run.main()
    payload = json.loads(out.read_text())
    assert payload["schema_version"] == 3
    assert "positive-label probability" in payload["protocol"]["prediction_semantics"]
    row = payload["runs"]["probability-policy"][0]
    assert row["test_gap"] == pytest.approx(0.02)
    assert not row["violated"]
    assert row["expected_accuracy"] == pytest.approx(0.51)
    summary = payload["summary"]["probability-policy"]
    assert summary["expected_accuracy"] == pytest.approx(0.51)
    assert "accuracy" not in row


def test_toolkit_adapter_preserves_model_probabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("seldonian")
    from seldonian.seldonian_algorithm import SeldonianAlgorithm

    solution = np.array([0.0, np.log(0.51 / 0.49)])  # Intercept first.

    def fixed_candidate(self, **kwargs):
        self.cs_has_been_run = True
        self.cs_result = {
            "candidate_solution": solution,
            "f_vals": [0.69],
            "g_vals": [[-0.13]],
            "best_g": [-0.13],
        }
        return solution

    monkeypatch.setattr(SeldonianAlgorithm, "run_candidate_selection", fixed_candidate)
    A = np.tile([0, 1], 50)
    X = (2 * A - 1).reshape(-1, 1).astype(float)
    outcome = adapters.seldonian_toolkit_arm(X, A, A, epsilon=0.15, delta=0.05)
    np.testing.assert_allclose(outcome.predict(X, A), 0.49 + 0.02 * A)


def test_fairlearn_adapter_integrates_its_randomized_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("fairlearn")
    from fairlearn.reductions import ExponentiatedGradient

    fitted = []
    original_fit = ExponentiatedGradient.fit

    def capture_fit(self, X, *args, **kwargs):
        result = original_fit(self, X, *args, **kwargs)
        fitted.append((self, X))
        return result

    monkeypatch.setattr(ExponentiatedGradient, "fit", capture_fit)
    data = synthetic(n=2000)
    outcome = adapters.fairlearn_arm(data.X, data.Y, data.A, epsilon=0.01, delta=0.05)
    probabilities = outcome.predict(data.X, data.A)
    # This is the probability distribution that eg.predict() samples from.
    model, transformed = fitted[0]
    np.testing.assert_allclose(probabilities, model._pmf_predict(transformed)[:, 1])
    assert np.any((probabilities > 0) & (probabilities < 1))
    np.testing.assert_array_equal(probabilities, outcome.predict(data.X, data.A))
