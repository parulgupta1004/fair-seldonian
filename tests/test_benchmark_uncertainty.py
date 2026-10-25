"""Distinguish sample variation from evidence about a violation probability."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from benchmarks import adapters, run
from benchmarks.datasets import synthetic


def test_zero_violations_in_twenty_trials_is_not_evidence_of_a_five_percent_rate() -> (
    None
):
    summary = run.summarise_arm("certified", [{"abstained": True}] * 20)
    assert summary["violation_rate"] == 0
    assert summary["violation_rate_ci"] == pytest.approx([0, 0.16843347098308528])
    assert summary["abstention_rate_ci"] == pytest.approx([0.8315665290169146, 1])
    assert summary["conditional_violation_rate_ci"] is None


@pytest.mark.parametrize("delta, alpha", [(0.05, 0.05), (0.01, 0.05), (0.05, 0.1)])
def test_planning_minimum_is_exact_for_zero_violations(
    delta: float, alpha: float
) -> None:
    n = run.minimum_zero_violation_trials(delta, alpha)
    enough = run.summarise_arm("certified", [{"abstained": True}] * n, alpha)
    too_few = run.summarise_arm("certified", [{"abstained": True}] * (n - 1), alpha)
    assert enough["violation_rate_ci"][1] <= delta
    assert too_few["violation_rate_ci"][1] > delta


def test_missing_trials_have_no_joint_confidence_interval() -> None:
    summary = run.summarise_arm("failed", [{"error": "numerical failure"}])
    assert summary["violation_rate_ci"] is None
    assert summary["abstention_rate_ci"] is None
    assert summary["conditional_violation_rate_ci"] is None


def test_gap_near_threshold_is_unresolved_by_a_small_test_sample() -> None:
    A = np.tile([0, 1], 50)
    probabilities = 0.2 + 0.15 * A
    lo, hi = run.parity_gap_interval(probabilities, A, alpha=0.05)
    assert lo < 0.15 < hi
    assert 0 <= lo <= hi <= 1


@pytest.mark.parametrize("reverse_groups", [False, True])
def test_large_sample_gap_interval_can_resolve_a_small_gap(
    reverse_groups: bool,
) -> None:
    A = np.tile([0, 1], 10000)
    probabilities = 0.49 + 0.02 * A
    if reverse_groups:
        A = 1 - A
    lo, hi = run.parity_gap_interval(probabilities, A, alpha=0.05)
    assert lo <= 0.02 <= hi < 0.15


@pytest.mark.parametrize(
    "probabilities", [[np.nan, 0.5], [-0.1, 0.5], [0.5, 1.1], [[0.5, 0.5]]]
)
def test_invalid_probabilities_cannot_be_classified_as_nonviolating(
    probabilities: list,
) -> None:
    with pytest.raises(ValueError):
        run.parity_gap_interval(np.asarray(probabilities), np.array([0, 1]), 0.05)


@pytest.mark.parametrize("seeds, expected_status", [(1, "preliminary"), (72, "ok")])
def test_runner_marks_insufficient_trials_and_serializes_intervals(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    seeds: int,
    expected_status: str,
) -> None:
    monkeypatch.setattr(run, "LOADERS", {"synthetic": lambda: synthetic(n=100)})
    monkeypatch.setattr(
        run,
        "ARMS",
        {"certified": lambda *args: adapters.Outcome("test", "refuse", True)},
    )
    out = tmp_path / "comparison.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["run", "--dataset", "synthetic", "--seeds", str(seeds), "--out", str(out)],
    )
    run.main()
    payload = json.loads(out.read_text())
    assert payload["status"] == expected_status
    assert payload["protocol"]["minimum_zero_violation_trials"] == 72
    assert payload["protocol"]["confidence_level"] == 0.95
    assert payload["summary"]["certified"]["violation_rate_ci"] is not None
    assert any("insufficient trials" in issue for issue in payload["known_issues"]) == (
        seeds < 72
    )


@pytest.mark.parametrize(
    "arguments",
    [["--seeds", "0"], ["--alpha", "0"], ["--delta", "1"], ["--epsilon", "nan"]],
)
def test_invalid_cli_parameters_fail_before_loading_data(
    monkeypatch: pytest.MonkeyPatch,
    arguments: list[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["run", *arguments])
    monkeypatch.setattr(
        run, "LOADERS", {"compas": lambda: pytest.fail("loader called")}
    )
    with pytest.raises(SystemExit) as raised:
        run.main()
    assert raised.value.code == 2
