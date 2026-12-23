import numpy as np
import pytest
import torch

from fair_seldonian.algorithms import qsa
from fair_seldonian.algorithms.qsa import QSA, safety_test, split_candidate_safety
from fair_seldonian.config import DEFAULT_CONFIG, SeldonianConfig
from fair_seldonian.constraints.expression_tree import constraint_groups
from fair_seldonian.constraints.fairness import demographic_parity
from fair_seldonian.constraints.inequalities import Inequality
from fair_seldonian.data.synthetic import data_split, get_data
from fair_seldonian.models.logistic_regression import simple_logistic


def _split(
    n: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = get_data(
        N=n, features=5, t_ratio=0.5, tp0_ratio=0.4, tp1_ratio=0.6, random_seed=42
    )
    return data_split(frac=0.5, all_data=data, random_state=1, m_test=0.2)


def test_qsa() -> None:
    Xt, Yt, Tt, _, _, _ = _split()
    theta, theta1, passed, _ = QSA(Xt, Yt, Tt, "base", None, None)
    assert theta.shape[0] == 5 and theta1.shape[0] == 1 and isinstance(passed, bool)


def test_qsa_returns_tuple() -> None:
    Xt, Yt, Tt, _, _, _ = _split()
    result = QSA(Xt, Yt, Tt, "base", None, None)
    assert isinstance(result, tuple) and len(result) == 4


def test_qsa_opt() -> None:
    Xt, Yt, Tt, _, _, _ = _split()
    theta, theta1, _, _ = QSA(Xt, Yt, Tt, "opt", None, None)
    assert theta is not None and theta1 is not None


def test_safety_test_all_modes() -> None:
    Xt, Yt, Tt, _, _, _ = _split(n=500)
    theta, theta1 = simple_logistic(Xt, Yt)
    for mode in ["base", "mod", "bound", "const", "opt"]:
        assert isinstance(safety_test(theta, theta1, Xt, Yt, Tt, mode), bool)


def test_qsa_custom_config() -> None:
    config = SeldonianConfig(delta=0.01, candidate_ratio=0.5)
    Xt, Yt, Tt, _, _, _ = _split()
    theta, theta1, passed, _ = QSA(Xt, Yt, Tt, "base", None, None, config)
    assert theta is not None and theta1 is not None and isinstance(passed, bool)


def test_qsa_ttest_config() -> None:
    config = SeldonianConfig(inequality=Inequality.T_TEST)
    Xt, Yt, Tt, _, _, _ = _split()
    theta, theta1, passed, _ = QSA(Xt, Yt, Tt, "base", None, None, config)
    assert isinstance(passed, bool)


def test_safety_test_custom_config() -> None:
    config = SeldonianConfig(delta=0.10)
    Xt, Yt, Tt, _, _, _ = _split(n=500)
    theta, theta1 = simple_logistic(Xt, Yt)
    assert isinstance(safety_test(theta, theta1, Xt, Yt, Tt, "base", config), bool)


@pytest.mark.parametrize("mode", ["base", "opt", "affine"])
def test_safety_test_agrees_with_the_verdict_qsa_reports(mode: str) -> None:
    """``safety_test`` and ``QSA`` must apply the same pass criterion.

    ``QSA`` does not call ``safety_test``; it evaluates the bound itself. So the
    rule lived in two places and could drift, leaving a model that
    ``safety_test`` certifies but ``QSA`` reports as rejected.
    """
    Xt, Yt, Tt, _, _, _ = _split()
    result = QSA(Xt, Yt, Tt, mode, None, None)
    cand_X, safe_X, cand_Y, safe_Y, cand_T, safe_T = split_candidate_safety(
        Xt, Yt, Tt, DEFAULT_CONFIG.candidate_ratio
    )
    direct = safety_test(result.theta, result.theta1, safe_X, safe_Y, safe_T, mode)
    assert direct == result.passed_safety
    assert (result.diagnostics.failure_mode == "solution_found") == result.passed_safety


def test_qsa_rejects_a_group_the_data_does_not_contain() -> None:
    """An upcast ``T`` used to look like an ordinary "no solution found".

    Group labels are matched as strings, so a float column makes every mask empty
    and the bound fails closed to ``+inf``. That is a type error, not a fairness
    result, and it should not be reported as one.
    """
    Xt, Yt, Tt, _, _, _ = _split(n=400)
    with pytest.raises(ValueError, match="appear in no row of T"):
        QSA(Xt, Yt, np.asarray(Tt, dtype=float), "base", None, None)


def test_constraint_groups_reads_every_group_the_constraint_names() -> None:
    assert constraint_groups("TP(1) TP(0) - abs 0.1 -") == ["0", "1"]
    assert constraint_groups("TPR(F) TPR(M) - abs 0.05 -") == ["F", "M"]
    # Constants and operators contribute no groups, and repeats collapse.
    assert constraint_groups("PR(1) PR(1) - abs 0.2 -") == ["1"]


def test_gradient_optimizer_runs_and_fits_better_than_powell() -> None:
    """Compare fit on the same data and candidate split."""
    from dataclasses import replace

    from fair_seldonian import f_hat

    Xt, Yt, Tt, _, _, _ = _split()
    powell = SeldonianConfig(delta=0.05)
    adam = replace(powell, optimizer="adam", max_iter=100, learning_rate=0.05)

    r_p = QSA(Xt, Yt, Tt, "opt", None, None, powell)
    r_a = QSA(Xt, Yt, Tt, "opt", None, None, adam)
    loss = lambda r: -float(f_hat(r.theta, r.theta1, Xt, Yt))  # noqa: E731
    assert loss(r_a) < loss(r_p), (
        f"gradient path should fit better: adam={loss(r_a):.4f} powell={loss(r_p):.4f}"
    )
    assert r_a.diagnostics.optimizer_iterations == 100


@pytest.mark.parametrize(
    ("initial", "budget", "expected"),
    [(0.020, 1, 0.020), (0.065, 4, 0.015)],
    ids=["feasible-initialization", "feasible-after-last-restoration-step"],
)
def test_adam_keeps_feasible_points_that_miss_the_margin(
    monkeypatch: pytest.MonkeyPatch, initial: float, budget: int, expected: float
) -> None:
    monkeypatch.setattr(qsa, "ghat", lambda theta, *_: theta[0] - 0.025)
    monkeypatch.setattr(qsa, "f_hat", lambda theta, *_: -(theta[0] - 0.2).square())
    X, Y, T, *_ = _split()
    theta = torch.full((X.shape[1],), initial, dtype=torch.float64)
    intercept = torch.tensor([0.0], dtype=torch.float64)
    config = SeldonianConfig(optimizer="adam", max_iter=budget)

    result = QSA(X, Y, T, "opt", theta, intercept, config)

    assert result.theta[0].item() == pytest.approx(expected, abs=1e-8)
    assert result.diagnostics.optimizer_status == 0
    assert result.diagnostics.optimizer_iterations == budget
    assert result.diagnostics.optimizer_evaluations == budget + 1


def test_adam_uses_leftover_restoration_steps_and_checks_final_iterate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    visited = []

    def bound(theta, *_):
        visited.append(theta[0].item())
        return theta[0] * 0 - 1

    monkeypatch.setattr(qsa, "ghat", bound)
    monkeypatch.setattr(qsa, "f_hat", lambda theta, *_: -(theta[0] - 1).square())
    X, Y, T, *_ = _split()
    theta = torch.zeros(X.shape[1], dtype=torch.float64)
    intercept = torch.tensor([0.0], dtype=torch.float64)
    config = SeldonianConfig(optimizer="adam", max_iter=4)

    result = QSA(X, Y, T, "opt", theta, intercept, config)

    assert result.diagnostics.optimizer_iterations == 4
    assert result.diagnostics.optimizer_evaluations == len(visited) == 5
    assert result.theta[0].item() == max(visited) == visited[-1]


def test_adam_reports_nonfinite_bound_and_returns_previous_feasible_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def bound(theta, *_):
        if theta[0].item() > 0:
            return -float("inf")
        return theta[0] - 0.02

    monkeypatch.setattr(qsa, "ghat", bound)
    monkeypatch.setattr(qsa, "f_hat", lambda theta, *_: -(theta[0] - 1).square())
    X, Y, T, *_ = _split()
    theta = torch.zeros(X.shape[1], dtype=torch.float64)
    intercept = torch.tensor([0.0], dtype=torch.float64)
    config = SeldonianConfig(optimizer="adam", max_iter=10)

    result = QSA(X, Y, T, "opt", theta, intercept, config)

    torch.testing.assert_close(result.theta, theta)
    assert result.diagnostics.optimizer_status == 1
    assert result.diagnostics.optimizer_iterations == 1
    assert result.diagnostics.optimizer_evaluations == 2
    assert "non-finite" in result.diagnostics.optimizer_message


def test_adam_stops_before_an_update_with_a_nonfinite_gradient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qsa, "ghat", lambda theta, *_: theta[0] - 0.02)
    monkeypatch.setattr(qsa, "f_hat", lambda theta, *_: -theta[0].square().sqrt())
    X, Y, T, *_ = _split()
    theta = torch.zeros(X.shape[1], dtype=torch.float64)
    intercept = torch.tensor([0.0], dtype=torch.float64)
    config = SeldonianConfig(optimizer="adam", max_iter=10)

    result = QSA(X, Y, T, "opt", theta, intercept, config)

    torch.testing.assert_close(result.theta, theta)
    assert result.diagnostics.optimizer_status == 1
    assert result.diagnostics.optimizer_iterations == 0
    assert result.diagnostics.optimizer_evaluations == 1
    assert "non-finite gradient" in result.diagnostics.optimizer_message


def test_adam_can_certify_a_candidate_that_misses_the_predicted_bound() -> None:
    X, Y, T, *_ = _split(n=6000)
    config = SeldonianConfig(
        optimizer="adam", max_iter=100, constraint=demographic_parity(0.2)
    )

    result = QSA(X, Y, T, "opt", None, None, config)

    assert result.diagnostics.optimizer_status == 2
    assert result.diagnostics.safety_upper_bound <= 0
    assert result.passed_safety


def test_gradient_optimizer_refuses_affine() -> None:
    """The affine bound returns a float, so there is no gradient to follow."""
    from dataclasses import replace

    Xt, Yt, Tt, _, _, _ = _split(n=400)
    config = replace(SeldonianConfig(), optimizer="adam", max_iter=5)
    with pytest.raises(ValueError, match="does not support"):
        QSA(Xt, Yt, Tt, "affine", None, None, config)
