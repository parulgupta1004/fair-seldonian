from __future__ import annotations

import logging
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import torch
from scipy.optimize import minimize

from ..config import DEFAULT_CONFIG, SeldonianConfig
from ..constraints.expression_tree import constraint_groups
from ..constraints.inequalities import check_constraint_groups
from ..models.logistic_regression import eval_ghat, f_hat, ghat, simple_logistic

#: The names this module contributes to the public API. autodoc documents
#: exactly these, so the API reference stays the surface users are meant to
#: call rather than every helper that happens to lack a leading underscore.
__all__ = [
    "Diagnostics",
    "QSA",
    "QSAResult",
    "get_cand_solution",
    "safety_test",
    "split_candidate_safety",
]

logger = logging.getLogger(__name__)


def passes_safety(upper_bound: float) -> bool:
    """The safety test's decision rule.

    Defined once because three places need it - :func:`QSA`, :func:`safety_test`
    and :attr:`Diagnostics.failure_mode` - and a criterion that drifts between
    them would report a model as certified in one and rejected in another.
    """
    return bool(upper_bound <= 0.0)


class Diagnostics(NamedTuple):
    """Why a run ended the way it did.

    Both upper bounds evaluate the returned candidate, each on its own split.
    Candidate selection uses a separate predicted safety bound. Only the held-out
    safety bound determines whether QSA returns a certified solution.
    """

    candidate_upper_bound: float
    safety_upper_bound: float
    optimizer_status: int
    optimizer_iterations: int
    optimizer_evaluations: int
    optimizer_message: str

    @property
    def failure_mode(self) -> str:
        if passes_safety(self.safety_upper_bound):
            return "solution_found"
        if self.candidate_upper_bound > 0.0:
            return "candidate_infeasible"
        return "safety_test_rejected"


class QSAResult(NamedTuple):
    theta: torch.Tensor
    theta1: torch.Tensor
    passed_safety: bool
    diagnostics: Diagnostics


def split_candidate_safety(
    X: np.ndarray, Y: np.ndarray, T: np.ndarray, candidate_ratio: float
) -> tuple[np.ndarray, ...]:
    """Split into candidate and safety sets at a single, shared index.

    Splitting ``X``/``Y`` and ``T`` through two different code paths - say
    ``train_test_split(test_size=1 - candidate_ratio)`` for one and ``np.split``
    at ``int(candidate_ratio * n)`` for the other - relies on two rounding rules
    agreeing, and they round opposite ways. They disagree by a row at some
    ratios (0.7 and 0.44 among them, though not the 0.4 default), which leaves
    ``T`` a different length from the predictions and raises ``IndexError`` from
    the group mask. Computing the boundary once removes the possibility.

    Rows are *not* shuffled here - callers are responsible for supplying data in
    exchangeable order. On a dataset with meaningful row order (UCI Adult is not
    shuffled) an unshuffled split makes the candidate and safety sets
    non-exchangeable, which breaks the i.i.d. premise the guarantee rests on.
    """
    n_candidate = int(round(candidate_ratio * len(X)))
    return (
        X[:n_candidate],
        X[n_candidate:],
        Y[:n_candidate],
        Y[n_candidate:],
        T[:n_candidate],
        T[n_candidate:],
    )


def QSA(
    X: np.ndarray,
    Y: np.ndarray,
    T: np.ndarray,
    seldonian_type: str,
    init_sol: torch.Tensor | None,
    init_sol1: torch.Tensor | None,
    config: SeldonianConfig = DEFAULT_CONFIG,
) -> QSAResult:
    """
    Run the quasi-Seldonian algorithm.

    :param X: The features of the dataset
    :param Y: The corresponding labels of the dataset
    :param T: The corresponding sensitive attributes of the dataset
    :param seldonian_type: The mode used in the experiment
    :param init_sol: Initial theta values for the model. Must not depend on data
        that ends up in the safety split - the guarantee requires the candidate
        solution to be independent of the safety set.
    :param init_sol1: The additional initial theta values for the model
    :param config: Algorithm configuration
    :return: :class:`QSAResult`
    """
    # Fail loudly on a group the constraint names but T does not contain. Without
    # this the masks come back empty, the bound fails closed to +inf and the run
    # reports an ordinary "no solution found" instead of the type error it is.
    check_constraint_groups(constraint_groups(config.constraint), T)

    cand_X, safe_X, cand_Y, safe_Y, cand_T, safe_T = split_candidate_safety(
        X, Y, T, config.candidate_ratio
    )

    theta, theta1, opt = get_cand_solution(
        cand_X, cand_Y, cand_T, seldonian_type, init_sol, init_sol1, config
    )

    candidate_upper_bound = float(
        eval_ghat(theta, theta1, cand_X, cand_Y, cand_T, seldonian_type, config)
    )
    safety_upper_bound = float(
        eval_ghat(theta, theta1, safe_X, safe_Y, safe_T, seldonian_type, config)
    )
    diagnostics = Diagnostics(
        candidate_upper_bound=candidate_upper_bound,
        safety_upper_bound=safety_upper_bound,
        optimizer_status=int(getattr(opt, "status", -1)),
        optimizer_iterations=int(getattr(opt, "nit", -1)),
        optimizer_evaluations=int(getattr(opt, "nfev", -1)),
        optimizer_message=str(getattr(opt, "message", "")),
    )
    logger.debug(
        "candidate u=%.6f safety u=%.6f mode=%s optimizer=%s nit=%d nfev=%d",
        candidate_upper_bound,
        safety_upper_bound,
        diagnostics.failure_mode,
        diagnostics.optimizer_message,
        diagnostics.optimizer_iterations,
        diagnostics.optimizer_evaluations,
    )
    return QSAResult(theta, theta1, passes_safety(safety_upper_bound), diagnostics)


def safety_test(
    theta: torch.Tensor,
    theta1: torch.Tensor,
    safe_data_X: np.ndarray,
    safe_data_Y: np.ndarray,
    safe_data_T: np.ndarray,
    seldonian_type: str,
    config: SeldonianConfig = DEFAULT_CONFIG,
) -> bool:
    """
    This function does the safety test.

    :param theta: The optimal theta values for the model
    :param theta1: The additional optimal theta values for the model
    :param safe_data_X: The features of the safety dataset
    :param safe_data_Y: The corresponding labels of the safety dataset
    :param safe_data_T: The corresponding sensitive attributes of the safety dataset
    :param seldonian_type: The mode used in the experiment
    :param config: Algorithm configuration
    :return: Whether the candidate solution passed the safety test.
    """
    upper_bound = eval_ghat(
        theta, theta1, safe_data_X, safe_data_Y, safe_data_T, seldonian_type, config
    )
    logger.debug(f"Safety test upperbound: {upper_bound}")
    return passes_safety(float(upper_bound))


class _GradientResult:
    """Stands in for a SciPy ``OptimizeResult`` so ``Diagnostics`` is unchanged."""

    __slots__ = ("status", "nit", "nfev", "message")

    def __init__(self, status: int, nit: int, nfev: int, message: str) -> None:
        self.status = status
        self.nit = nit
        self.nfev = nfev
        self.message = message


#: Fraction of the epoch budget spent reaching feasibility before accuracy is
#: considered at all.
_RESTORATION_FRACTION = 0.3

#: Aim for slack in the predicted safety bound during restoration.
_FEASIBILITY_MARGIN = 0.01


def gradient_candidate(
    cand_data_X: np.ndarray,
    cand_data_Y: np.ndarray,
    cand_data_T: np.ndarray,
    seldonian_type: str,
    init_sol: torch.Tensor,
    init_sol1: torch.Tensor,
    config: SeldonianConfig = DEFAULT_CONFIG,
    *,
    candidate_loss: Callable[
        [torch.Tensor, torch.Tensor, np.ndarray, np.ndarray], torch.Tensor
    ]
    | None = None,
) -> tuple[torch.Tensor, torch.Tensor, _GradientResult]:
    """Restore feasibility, then improve log loss using the predicted safety bound.

    Restoration takes bound-only steps towards ``-_FEASIBILITY_MARGIN``. Descent
    uses log loss plus a penalty for crossing that margin. Both phases can supply
    the returned candidate, and an iterate qualifies as feasible at a bound of
    zero. If no iterate meets that threshold, the best penalized-loss iterate
    goes to the independent safety test.

    A candidate-only loss can be supplied by experiments that compare objectives.

    :raises ValueError: if the constraint bound does not support differentiation.
    """
    if seldonian_type == "affine":
        raise ValueError(
            "optimizer='adam' does not support seldonian_type='affine': its bound "
            "returns a float rather than a tensor, so there is no gradient. Use a "
            "tree variant ('opt' is the closest), or keep the default optimizer."
        )

    theta = init_sol.detach().clone().requires_grad_(True)
    theta1 = init_sol1.detach().clone().requires_grad_(True)
    optimiser = torch.optim.Adam([theta, theta1], lr=config.learning_rate)

    steps = 0
    evaluations = 0
    bad_gradient = False
    best_feasible: tuple[float, tuple[torch.Tensor, torch.Tensor]] | None = None
    best_penalized: tuple[float, tuple[torch.Tensor, torch.Tensor]] | None = None

    def snapshot() -> tuple[torch.Tensor, torch.Tensor]:
        return theta.detach().clone(), theta1.detach().clone()

    initial = snapshot()

    def evaluate() -> tuple[torch.Tensor, torch.Tensor, bool]:
        nonlocal evaluations, best_feasible, best_penalized

        bound = ghat(
            theta,
            theta1,
            cand_data_X,
            cand_data_Y,
            cand_data_T,
            config.candidate_ratio,
            seldonian_type,
            config,
        )
        if not torch.is_tensor(bound):
            if np.isfinite(bound):
                raise ValueError(
                    f"seldonian_type={seldonian_type!r} produced a "
                    f"{type(bound).__name__} rather than a tensor, so "
                    "optimizer='adam' cannot differentiate it."
                )
            bound = theta.new_tensor(bound)

        if candidate_loss is None:
            loss = -f_hat(theta, theta1, cand_data_X, cand_data_Y)
        else:
            loss = candidate_loss(theta, theta1, cand_data_X, cand_data_Y)
        objective = loss + config.penalty * torch.clamp(
            bound + _FEASIBILITY_MARGIN, min=0.0
        )
        evaluations += 1
        finite = bool(torch.isfinite(bound) & torch.isfinite(objective))
        if finite:
            score = float(loss.detach())
            penalized = float(objective.detach())
            if float(bound.detach()) <= 0.0 and (
                best_feasible is None or score < best_feasible[0]
            ):
                best_feasible = score, snapshot()
            if best_penalized is None or penalized < best_penalized[0]:
                best_penalized = penalized, snapshot()
        return bound, objective, finite

    def step(objective: torch.Tensor) -> bool:
        nonlocal steps, bad_gradient

        optimiser.zero_grad()
        objective.backward()
        bad_gradient = any(
            p.grad is not None and not torch.isfinite(p.grad).all()
            for p in (theta, theta1)
        )
        if bad_gradient:
            return False
        optimiser.step()
        steps += 1
        return True

    def restart(point: tuple[torch.Tensor, torch.Tensor]) -> None:
        nonlocal optimiser

        with torch.no_grad():
            theta.copy_(point[0])
            theta1.copy_(point[1])
        optimiser = torch.optim.Adam([theta, theta1], lr=config.learning_rate)

    restoration_budget = int(config.max_iter * _RESTORATION_FRACTION)
    bound, objective, finite = evaluate()
    lowest_bound = float("inf")
    restoration_point = initial
    while finite:
        value = float(bound.detach())
        if value < lowest_bound:
            lowest_bound, restoration_point = value, snapshot()
        if (
            value <= -_FEASIBILITY_MARGIN
            or steps >= restoration_budget
            or not bound.requires_grad
            or not step(bound)
        ):
            break
        bound, objective, finite = evaluate()

    # Zero coefficients give a constant policy. For demographic parity this
    # eliminates the empirical rate gap. Compare bounds because other
    # constraints can be better served by the point found during restoration.
    if (
        steps < config.max_iter
        and not bad_gradient
        and finite
        and float(bound.detach()) > 0.0
    ):
        if best_feasible is not None:
            restart(best_feasible[1])
            bound, objective, finite = evaluate()
        else:
            restart((torch.zeros_like(theta), torch.zeros_like(theta1)))
            bound, objective, finite = evaluate()
            if not finite or float(bound.detach()) > lowest_bound:
                restart(restoration_point)
                bound, objective, finite = evaluate()

    for _ in range(config.max_iter - steps):
        if bad_gradient or not finite or not step(objective):
            break
        _, objective, finite = evaluate()

    chosen = best_feasible or best_penalized
    params = chosen[1] if chosen is not None else initial
    if bad_gradient:
        status, message = 1, "adam: stopped on a non-finite gradient"
    elif not finite:
        status, message = 1, "adam: stopped on a non-finite objective"
    elif best_feasible is not None:
        metric = "log loss" if candidate_loss is None else "candidate loss"
        status, message = 0, f"adam: feasible, {metric} {best_feasible[0]:.4f}"
    else:
        status, message = 2, "adam: no iterate met the candidate bound"

    return params[0], params[1], _GradientResult(status, steps, evaluations, message)


def get_cand_solution(
    cand_data_X: np.ndarray,
    cand_data_Y: np.ndarray,
    cand_data_T: np.ndarray,
    seldonian_type: str,
    init_sol: torch.Tensor | None,
    init_sol1: torch.Tensor | None,
    config: SeldonianConfig = DEFAULT_CONFIG,
) -> tuple[torch.Tensor, torch.Tensor, object]:
    """
    This function provides the candidate solution.

    Uses :func:`gradient_candidate` when ``config.optimizer`` is ``"adam"``, and
    otherwise hands the objective to SciPy.

    :return: ``(theta, theta1, optimizer_result)``.
    """
    if init_sol is None or init_sol1 is None:
        init_sol, init_sol1 = simple_logistic(cand_data_X, cand_data_Y)
    if config.optimizer.lower() == "adam":
        return gradient_candidate(
            cand_data_X,
            cand_data_Y,
            cand_data_T,
            seldonian_type,
            init_sol,
            init_sol1,
            config,
        )
    init_theta = np.concatenate((init_sol.detach().numpy(), init_sol1.detach().numpy()))
    res = minimize(
        cand_obj,
        x0=init_theta,
        method=config.optimizer,
        options={"disp": False, "maxiter": config.max_iter},
        args=(cand_data_X, cand_data_Y, cand_data_T, seldonian_type, config),
    )
    theta = torch.tensor(np.atleast_1d(res.x)[:-1])
    theta1 = torch.tensor(np.array([np.atleast_1d(res.x)[-1]]))
    return theta, theta1, res


def cand_obj(
    theta: np.ndarray,
    cand_data_X: np.ndarray,
    cand_data_Y: np.ndarray,
    cand_data_T: np.ndarray,
    seldonian_type: str,
    config: SeldonianConfig,
) -> float:
    """
    Objective minimised by candidate selection: ``log_loss + penalty * max(0, u)``.

    Continuous everywhere, order 1, and equal to the log loss on the feasible side.
    See :attr:`~fair_seldonian.config.SeldonianConfig.penalty` for why a
    discontinuous barrier defeats the optimizer.
    """
    theta0 = torch.tensor(theta[:-1])
    theta1 = torch.tensor(np.array([theta[-1]]))

    log_loss = -float(f_hat(theta0, theta1, cand_data_X, cand_data_Y))
    upper_bound = float(
        ghat(
            theta0,
            theta1,
            cand_data_X,
            cand_data_Y,
            cand_data_T,
            config.candidate_ratio,
            seldonian_type,
            config,
        )
    )
    if not np.isfinite(upper_bound):
        # Degenerate split (e.g. a group vanished from this subsample): steer the
        # optimizer away rather than poisoning the search with inf/NaN.
        return float(log_loss + config.penalty)
    return float(log_loss + config.penalty * max(0.0, upper_bound))
