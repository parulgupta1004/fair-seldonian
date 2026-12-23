"""Toolkit numerical failures must not masquerade as safety abstentions."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from benchmarks import adapters, run
from benchmarks.datasets import synthetic
from sklearn.preprocessing import StandardScaler


def test_toolkit_initialization_uses_only_candidate_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("seldonian")
    original = adapters._toolkit_initial_solution
    calls = []

    def observed(model, X, Y):
        calls.append((X.copy(), Y.copy()))
        return original(model, X, Y)

    monkeypatch.setattr(adapters, "_toolkit_initial_solution", observed)
    data = synthetic(n=10000)
    outcome = adapters.seldonian_toolkit_arm(data.X, data.Y, data.A, 0.15, 0.05)
    assert not outcome.abstained
    assert len(calls) == 1
    expected = StandardScaler().fit_transform(data.X[:4000])
    np.testing.assert_allclose(calls[0][0], expected)
    np.testing.assert_array_equal(calls[0][1], data.Y[:4000])
    assert outcome.diagnostics["initialization_succeeded"]
    assert outcome.diagnostics["optimizer_iterations"] == 200
    assert outcome.diagnostics["optimizer_trajectory_finite"]
    assert outcome.diagnostics["safety_test_ran"]
    assert outcome.diagnostics["safety_upper_bound"] <= 0


def test_toolkit_numerical_failure_retains_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("seldonian")
    from seldonian.seldonian_algorithm import SeldonianAlgorithm

    def failed_candidate(self, **kwargs):
        warnings.warn("nan or inf in gradient descent", RuntimeWarning)
        self.cs_has_been_run = True
        self.cs_result = {
            "candidate_solution": "NSF",
            "f_vals": [0.69, np.nan],
            "g_vals": [[-0.15], [np.inf]],
            "best_g": [-0.15],
        }
        return "NSF"

    monkeypatch.setattr(SeldonianAlgorithm, "run_candidate_selection", failed_candidate)
    data = synthetic(n=100)
    with pytest.raises(adapters.BenchmarkRunError) as raised:
        adapters.seldonian_toolkit_arm(data.X, data.Y, data.A, 0.15, 0.05)
    error = raised.value
    assert error.failure_mode == "optimizer_numerical_failure"
    assert error.diagnostics["optimizer_iterations"] == 2
    assert not error.diagnostics["safety_test_ran"]
    assert "nan or inf in gradient descent" in error.diagnostics["warnings"]
    json.dumps(error.diagnostics, allow_nan=False)


def test_toolkit_safety_rejection_remains_an_abstention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("seldonian")
    from seldonian.seldonian_algorithm import SeldonianAlgorithm

    def unfair_candidate(self, **kwargs):
        solution = np.array([-1.0, 0.0, 2.0, 0.0])
        self.cs_has_been_run = True
        self.cs_result = {
            "candidate_solution": solution,
            "f_vals": [0.69],
            "g_vals": [[0.2]],
            "best_g": [0.2],
        }
        return solution

    monkeypatch.setattr(SeldonianAlgorithm, "run_candidate_selection", unfair_candidate)
    data = synthetic(n=1000)
    outcome = adapters.seldonian_toolkit_arm(data.X, data.Y, data.A, 0.0, 0.05)
    assert outcome.abstained
    assert outcome.note == "safety_test_rejected"
    assert outcome.diagnostics["optimizer_trajectory_finite"]
    assert outcome.diagnostics["safety_test_ran"]
    assert outcome.diagnostics["safety_upper_bound"] > 0


def test_toolkit_initializer_failure_does_not_silently_use_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("seldonian")

    def bad_initializer(*args):
        raise ValueError("candidate initialization failed")

    monkeypatch.setattr(adapters, "_toolkit_initial_solution", bad_initializer)
    data = synthetic(n=1000)
    with pytest.raises(adapters.BenchmarkRunError) as raised:
        adapters.seldonian_toolkit_arm(data.X, data.Y, data.A, 0.15, 0.05)
    assert raised.value.failure_mode == "initialization_failed"
    assert (
        "candidate initialization failed"
        in raised.value.diagnostics["initialization_error"]
    )


@pytest.mark.parametrize("bound", [float("nan"), -float("inf"), float("inf")])
def test_nonfinite_safety_bounds_cannot_deploy_a_model(
    monkeypatch: pytest.MonkeyPatch,
    bound: float,
) -> None:
    pytest.importorskip("seldonian")
    from seldonian.seldonian_algorithm import SeldonianAlgorithm

    monkeypatch.setattr(
        SeldonianAlgorithm, "get_st_upper_bounds", lambda self: {"DP": bound}
    )
    data = synthetic(n=10000)
    if bound == np.inf:
        outcome = adapters.seldonian_toolkit_arm(data.X, data.Y, data.A, 0.15, 0.05)
        assert outcome.abstained
        assert outcome.diagnostics["safety_bound_state"] == "positive_infinity"
        assert outcome.diagnostics["safety_upper_bound"] is None
    else:
        with pytest.raises(adapters.BenchmarkRunError) as raised:
            adapters.seldonian_toolkit_arm(data.X, data.Y, data.A, 0.15, 0.05)
        assert raised.value.failure_mode == "safety_numerical_failure"
        json.dumps(raised.value.diagnostics, allow_nan=False)


def test_runner_counts_execution_failure_as_error_not_abstention(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(run, "LOADERS", {"synthetic": lambda: synthetic(n=100)})

    def failed(*args):
        raise adapters.BenchmarkRunError(
            "optimizer_numerical_failure",
            {"optimizer_iterations": 2, "warnings": ["nan or inf"]},
        )

    monkeypatch.setattr(run, "ARMS", {"seldonian-toolkit": failed})
    out = tmp_path / "comparison.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["run", "--dataset", "synthetic", "--seeds", "1", "--out", str(out)],
    )
    run.main()
    payload = json.loads(out.read_text())
    assert payload["status"] == "incomplete"
    summary = payload["summary"]["seldonian-toolkit"]
    assert summary["errors"] == 1
    assert summary["abstentions"] == 0
    assert summary["returned_a_model"] == 0
    assert np.isfinite(summary["seconds_per_run"])
    row = payload["runs"]["seldonian-toolkit"][0]
    assert row["failure_mode"] == "optimizer_numerical_failure"
    assert row["diagnostics"]["warnings"] == ["nan or inf"]
