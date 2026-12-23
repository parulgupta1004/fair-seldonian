"""The guarantee's event is returning a violating model in any trial."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from benchmarks import adapters, run
from benchmarks.datasets import synthetic


def returned(violated: bool) -> dict:
    return {
        "abstained": False,
        "violated": violated,
        "expected_accuracy": 0.7,
        "train_gap": 0.1,
        "test_gap": 0.2 if violated else 0.1,
        "seconds": 1.0,
    }


def test_abstentions_stay_in_the_all_trial_denominator() -> None:
    rows = [returned(True), returned(False), returned(False)]
    rows += [{"abstained": True, "seconds": 1.0} for _ in range(7)]
    summary = run.summarise_arm("certified", rows)
    assert summary["violations"] == 1
    assert summary["violation_rate"] == 0.1
    assert summary["violation_rate_denominator"] == 10
    assert summary["conditional_violation_rate"] == pytest.approx(1 / 3)
    assert summary["conditional_violation_rate_denominator"] == 3
    assert summary["completed_runs"] == 10
    assert summary["abstentions"] == 7


def test_all_abstentions_mean_zero_joint_violations_and_no_conditional_rate() -> None:
    summary = run.summarise_arm("certified", [{"abstained": True}] * 10)
    assert summary["violation_rate"] == 0.0
    assert summary["violation_rate_denominator"] == 10
    assert summary["conditional_violation_rate"] is None
    assert summary["conditional_violation_rate_denominator"] == 0
    assert summary["expected_accuracy"] is None


def test_rates_agree_when_every_trial_returns_a_model() -> None:
    summary = run.summarise_arm("empirical", [returned(True), returned(False)])
    assert summary["violation_rate"] == summary["conditional_violation_rate"] == 0.5
    assert summary["violation_rate_denominator"] == 2
    assert summary["conditional_violation_rate_denominator"] == 2


def test_execution_errors_cannot_reduce_the_joint_violation_rate() -> None:
    rows = [returned(True), {"abstained": True}, {"error": "optimizer failed"}]
    summary = run.summarise_arm("certified", rows)
    assert summary["runs"] == 3
    assert summary["completed_runs"] == 2
    assert summary["errors"] == 1
    assert summary["abstentions"] == 1
    assert summary["violation_rate"] is None
    assert summary["violation_rate_denominator"] is None
    assert summary["conditional_violation_rate"] == 1.0
    assert summary["conditional_violation_rate_denominator"] == 1
    json.dumps(summary, allow_nan=False)


def test_no_trials_does_not_mean_zero_violations() -> None:
    summary = run.summarise_arm("empty", [])
    assert summary["violation_rate"] is None
    assert summary["conditional_violation_rate"] is None
    assert summary["seconds_per_run"] is None


def test_runner_serializes_both_rates_and_denominators(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(run, "LOADERS", {"synthetic": lambda: synthetic(n=100)})
    calls = 0

    def arm(*args):
        nonlocal calls
        calls += 1
        if calls > 3:
            return adapters.Outcome("test", "refuse", True, note="safety_test_rejected")
        gap = 1.0 if calls == 1 else 0.0
        return adapters.Outcome("test", "policy", False, predict=lambda X, A: gap * A)

    monkeypatch.setattr(run, "ARMS", {"certified": arm})
    out = tmp_path / "comparison.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["run", "--dataset", "synthetic", "--seeds", "10", "--out", str(out)],
    )
    run.main()
    payload = json.loads(out.read_text())
    assert payload["schema_version"] == 3
    summary = payload["summary"]["certified"]
    assert summary["violation_rate"] == 0.1
    assert summary["violation_rate_denominator"] == 10
    assert summary["conditional_violation_rate"] == pytest.approx(1 / 3)
    assert summary["conditional_violation_rate_denominator"] == 3
