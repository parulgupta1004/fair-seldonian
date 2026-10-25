"""Check that Fairlearn is asked to solve the benchmark's pairwise constraint."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from benchmarks import adapters, run
from benchmarks.datasets import Dataset, synthetic


@pytest.mark.parametrize("fraction_one", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("gap", [-0.25, -0.15, 0.0, 0.15, 0.25])
def test_fairlearn_feasible_policies_match_pairwise_constraint(
    fraction_one: float, gap: float
) -> None:
    pytest.importorskip("fairlearn")
    from fairlearn.reductions import DemographicParity

    A = np.zeros(100, dtype=int)
    A[: int(100 * fraction_one)] = 1
    probabilities = 0.5 + gap * A
    epsilon = 0.15
    moment = DemographicParity(
        difference_bound=adapters.fairlearn_difference_bound(A, epsilon)
    )
    moment.load_data(A[:, None], A, sensitive_features=A)
    deviations = moment.gamma(lambda X: probabilities)
    fairlearn_feasible = bool((deviations <= moment.bound() + 1e-12).all())
    benchmark_feasible = run.parity_gap(probabilities, A) <= epsilon + 1e-12
    assert fairlearn_feasible == benchmark_feasible
    assert deviations.max() == pytest.approx(
        max(fraction_one, 1 - fraction_one) * abs(gap)
    )


@pytest.mark.parametrize("groups", [[], [0, 0], [1, 1], [0, 1, 2], [[0, 1]]])
def test_conversion_rejects_splits_without_two_binary_groups(groups: list) -> None:
    with pytest.raises(ValueError, match="both groups 0 and 1"):
        adapters.fairlearn_difference_bound(np.asarray(groups), 0.15)


@pytest.mark.parametrize("epsilon", [-0.1, float("nan"), float("inf")])
def test_conversion_rejects_invalid_epsilon(epsilon: float) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        adapters.fairlearn_difference_bound(np.array([0, 1]), epsilon)


def test_fairlearn_fit_meets_the_pairwise_target() -> None:
    pytest.importorskip("fairlearn")
    data = synthetic(n=2000)
    epsilon = 0.15
    baseline = adapters.unconstrained_arm(data.X, data.Y, data.A, epsilon, 0.05)
    assert run.parity_gap(baseline.predict(data.X, data.A), data.A) > epsilon
    mitigated = adapters.fairlearn_arm(data.X, data.Y, data.A, epsilon, 0.05)
    assert run.parity_gap(mitigated.predict(data.X, data.A), data.A) <= epsilon + 1e-6


@pytest.mark.parametrize("gap, flagged", [(0.1, False), (0.25, True)])
def test_runner_checks_fairlearn_target_instead_of_baseline_equality(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gap: float, flagged: bool
) -> None:
    A = np.tile([0, 1], 50)
    data = Dataset(A[:, None], A, A, "fixed", "1", ("0", "1"))
    monkeypatch.setattr(run, "LOADERS", {"fixed": lambda: data})

    def arm(*args):
        return adapters.Outcome(
            "test", "fixed-policy", False, predict=lambda X, A: 0.2 + gap * A
        )

    # All arms deliberately match the baseline. Only Fairlearn promises to
    # target epsilon in training; Reweighing has no such optimization target.
    monkeypatch.setattr(
        run, "ARMS", dict.fromkeys(["unconstrained", "fairlearn", "aif360"], arm)
    )
    out = tmp_path / "comparison.json"
    monkeypatch.setattr(
        sys, "argv", ["run", "--dataset", "fixed", "--seeds", "1", "--out", str(out)]
    )
    run.main()
    payload = json.loads(out.read_text())
    assert payload["status"] == "preliminary"  # One seed has inadequate resolution.
    target_issues = [
        issue for issue in payload["known_issues"] if issue.startswith("fairlearn:")
    ]
    assert len(target_issues) == int(flagged)
    if flagged:
        assert "fairlearn: seed 0" in target_issues[0]
