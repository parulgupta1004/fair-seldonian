"""One adapter per library, each reduced to the same contract.

Every arm takes a training split and returns an :class:`Outcome`: either a
predictor, or an abstention. Only the two certified methods can abstain --
Fairlearn and AIF360 always return a model, which is the asymmetry the benchmark
exists to measure, not a defect.

Keeping the adapters here, apart from the protocol in ``run.py``, means each
library's fiddly setup is written down once and the comparison itself stays
readable.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .preprocessing import (
    CANDIDATE_RATIO,
    Features,
    candidate_count,
    fit_preprocessor,
    take_rows,
)

warnings.filterwarnings("ignore")

#: ``(X, A) -> P(predicted label = 1 | X, A)`` for the deployed policy.
#: A deterministic classifier returns 0/1; a randomized classifier returns its
#: positive-label probabilities. These are policy probabilities, which need not
#: be an estimator's predicted probability of the *true* label.
Predictor = Callable[[Features, np.ndarray], np.ndarray]


@dataclass
class Outcome:
    """What one library did with one training split.

    ``predict`` returns a one-dimensional array of positive-label probabilities.
    Fairness and expected accuracy integrate over prediction randomization,
    rather than drawing labels or thresholding a certified randomized policy.
    """

    library: str
    method: str
    abstained: bool
    predict: Predictor | None = None
    note: str = ""
    diagnostics: dict = field(default_factory=dict)


class BenchmarkRunError(RuntimeError):
    """An execution failure, carrying diagnostics for the result artifact."""

    def __init__(self, failure_mode: str, diagnostics: dict) -> None:
        super().__init__(failure_mode)
        self.failure_mode = failure_mode
        self.diagnostics = diagnostics


def _toolkit_initial_solution(model, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Fit on the candidate split; Toolkit places the intercept first."""
    from sklearn.linear_model import LogisticRegression

    fit = LogisticRegression(max_iter=1000).fit(X, Y)
    return np.concatenate([fit.intercept_, fit.coef_[0]])


def unconstrained_arm(X, Y, A, epsilon: float, delta: float) -> Outcome:
    """No mitigation at all. The reference point for both other columns.

    Without it the accuracy figures have no scale -- a mitigated model at 0.51
    means nothing until you know what was available -- and the gap column has no
    baseline to show the mitigations moving away from.
    """
    from sklearn.linear_model import LogisticRegression

    preprocessor = fit_preprocessor(X)
    model = LogisticRegression(max_iter=1000).fit(preprocessor.transform(X), Y)
    return Outcome(
        "baseline",
        "LogisticRegression",
        False,
        predict=lambda Xn, An: model.predict(preprocessor.transform(Xn)).astype(int),
    )


def fair_seldonian_arm(X, Y, A, epsilon: float, delta: float) -> Outcome:
    """This library: certify demographic parity or refuse."""
    from fair_seldonian import QSA, SeldonianConfig, demographic_parity, predict

    config = SeldonianConfig(
        constraint=demographic_parity(epsilon, groups=("1", "0")),
        delta=delta,
        candidate_ratio=CANDIDATE_RATIO,
    )
    n_candidate = candidate_count(len(X))
    preprocessor = fit_preprocessor(take_rows(X, slice(0, n_candidate)))
    result = QSA(
        preprocessor.transform(X),
        Y.astype(float),
        A.astype(str),
        "opt",
        None,
        None,
        config,
    )
    if not result.passed_safety:
        return Outcome(
            "fair-seldonian",
            "QSA (opt)",
            True,
            note=result.diagnostics.failure_mode,
        )
    theta, theta1 = result.theta, result.theta1
    return Outcome(
        "fair-seldonian",
        "QSA (opt)",
        False,
        predict=lambda Xn, An: predict(theta, theta1, preprocessor.transform(Xn))
        .detach()
        .numpy(),
    )


def seldonian_toolkit_arm(X, Y, A, epsilon: float, delta: float) -> Outcome:
    """The reference implementation, on the same constraint."""
    from seldonian.dataset import SupervisedDataSet, SupervisedMetaData
    from seldonian.models import objectives
    from seldonian.models.models import BinaryLogisticRegressionModel
    from seldonian.parse_tree.parse_tree import ParseTree
    from seldonian.seldonian_algorithm import SeldonianAlgorithm
    from seldonian.spec import SupervisedSpec

    n_candidate = candidate_count(len(X))
    preprocessor = fit_preprocessor(take_rows(X, slice(0, n_candidate)))
    transformed = preprocessor.transform(X)
    S = np.column_stack([(A == 0).astype(int), (A == 1).astype(int)])
    meta = SupervisedMetaData(
        sub_regime="classification",
        all_col_names=[f"f{i}" for i in range(transformed.shape[1])]
        + ["A0", "A1", "label"],
        feature_col_names=[f"f{i}" for i in range(transformed.shape[1])],
        label_col_names=["label"],
        sensitive_col_names=["A0", "A1"],
    )

    def make_dataset(rows):
        return SupervisedDataSet(
            features=transformed[rows],
            labels=Y[rows],
            sensitive_attrs=S[rows],
            num_datapoints=len(Y[rows]),
            meta=meta,
        )

    dataset = make_dataset(slice(None))
    tree = ParseTree(
        delta=delta,
        regime="supervised_learning",
        sub_regime="classification",
        columns=["A0", "A1"],
    )
    tree.build_tree(f"abs((PR | [A1]) - (PR | [A0])) - {epsilon}")

    model = BinaryLogisticRegressionModel()
    initialization = {}

    def initialize(candidate_model, candidate_X, candidate_Y):
        # Toolkit catches initializer exceptions and falls back to zero. Track
        # this explicitly so that fallback cannot silently become a finding.
        try:
            theta = _toolkit_initial_solution(candidate_model, candidate_X, candidate_Y)
        except Exception as exc:
            initialization["error"] = f"{type(exc).__name__}: {exc}"
            raise
        initialization["succeeded"] = True
        return theta

    spec = SupervisedSpec(
        dataset=dataset,
        model=model,
        parse_trees=[tree],
        sub_regime="classification",
        frac_data_in_safety=1 - CANDIDATE_RATIO,
        candidate_dataset=make_dataset(slice(0, n_candidate)),
        safety_dataset=make_dataset(slice(n_candidate, None)),
        primary_objective=objectives.binary_logistic_loss,
        initial_solution_fn=initialize,
    )
    # Preserve the reference defaults while disabling per-epoch console output.
    spec.optimization_hyperparams = dict(spec.optimization_hyperparams, verbose=False)
    algorithm = SeldonianAlgorithm(spec)
    run_error = None
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            passed, solution = algorithm.run()
        except Exception as exc:
            run_error = exc

    cs = algorithm.get_cs_result() if algorithm.cs_has_been_run else {}
    trajectory = [
        np.asarray(cs.get(key, []))
        for key in ("f_vals", "g_vals", "lamb_vals", "L_vals")
    ]
    finite_trajectory = all(np.isfinite(values).all() for values in trajectory)
    best_g = cs.get("best_g")
    candidate_bound = (
        float(np.max(best_g))
        if best_g is not None and np.size(best_g) and np.isfinite(best_g).all()
        else None
    )
    diagnostics = {
        "initialization": "candidate_logistic_regression",
        "initialization_succeeded": bool(initialization.get("succeeded")),
        "optimizer_iterations": len(cs.get("f_vals", [])),
        "optimizer_iteration_budget": spec.optimization_hyperparams["num_iters"],
        "optimizer_trajectory_finite": bool(finite_trajectory),
        "candidate_upper_bound": candidate_bound,
        "safety_test_ran": bool(algorithm.st_has_been_run),
        "warnings": list(dict.fromkeys(str(w.message) for w in captured)),
    }
    if not initialization.get("succeeded"):
        diagnostics["initialization_error"] = initialization.get(
            "error", "initializer was not called"
        )
        raise BenchmarkRunError("initialization_failed", diagnostics)
    if run_error is not None:
        diagnostics["exception"] = f"{type(run_error).__name__}: {run_error}"
        raise BenchmarkRunError("toolkit_execution_error", diagnostics) from run_error
    if not finite_trajectory:
        raise BenchmarkRunError("optimizer_numerical_failure", diagnostics)
    candidate = cs.get("candidate_solution")
    if isinstance(candidate, str) or candidate is None:
        raise BenchmarkRunError("candidate_selection_failed", diagnostics)
    if not np.isfinite(candidate).all():
        raise BenchmarkRunError("optimizer_numerical_failure", diagnostics)
    if not algorithm.st_has_been_run:
        raise BenchmarkRunError("safety_test_not_run", diagnostics)
    upper_bound = float(next(iter(algorithm.get_st_upper_bounds().values())))
    diagnostics["safety_upper_bound"] = (
        upper_bound if np.isfinite(upper_bound) else None
    )
    diagnostics["safety_bound_state"] = (
        "finite"
        if np.isfinite(upper_bound)
        else "positive_infinity"
        if upper_bound == np.inf
        else "invalid"
    )
    if np.isnan(upper_bound) or upper_bound == -np.inf:
        raise BenchmarkRunError("safety_numerical_failure", diagnostics)
    if not bool(passed) or upper_bound > 0:
        return Outcome(
            "seldonian-toolkit",
            "SeldonianAlgorithm",
            True,
            note="safety_test_rejected",
            diagnostics=diagnostics,
        )
    if isinstance(solution, str) or not np.isfinite(solution).all():
        raise BenchmarkRunError("optimizer_numerical_failure", diagnostics)
    return Outcome(
        "seldonian-toolkit",
        "SeldonianAlgorithm",
        False,
        predict=lambda Xn, An: np.asarray(
            model.predict(solution, preprocessor.transform(Xn))
        ),
        diagnostics=diagnostics,
    )


def fairlearn_difference_bound(A: np.ndarray, epsilon: float) -> float:
    """Translate a two-group pairwise gap into Fairlearn's population gap.

    If group fractions are w0 and w1 and their positive rates are r0 and r1,
    the overall rate is w0*r0 + w1*r1. The largest group-to-overall deviation
    is max(w0, w1)*abs(r1-r0). Thus this bound gives exactly the same feasible
    policies as the benchmark's pairwise bound, including imbalanced groups.
    """
    A = np.asarray(A)
    if A.ndim != 1 or not np.array_equal(np.unique(A), [0, 1]):
        raise ValueError("Fairlearn pairwise comparison requires both groups 0 and 1")
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    return float(epsilon * max(np.mean(A == 0), np.mean(A == 1)))


def fairlearn_arm(X, Y, A, epsilon: float, delta: float) -> Outcome:
    """Reduction targeting the same pairwise training gap; never refuses."""
    from fairlearn.reductions import DemographicParity, ExponentiatedGradient
    from sklearn.linear_model import LogisticRegression

    eg = ExponentiatedGradient(
        LogisticRegression(max_iter=1000),
        DemographicParity(difference_bound=fairlearn_difference_bound(A, epsilon)),
    )
    preprocessor = fit_preprocessor(X)
    eg.fit(preprocessor.transform(X), Y, sensitive_features=A)

    def _predict(Xn, An):
        # Public mixture weights describe the same randomized policy as
        # eg.predict(). Integrate over that policy so repeated evaluations do
        # not introduce random draws into the measured parity gap.
        transformed = preprocessor.transform(Xn)
        probabilities = np.zeros(len(Xn), dtype=float)
        for index, weight in eg.weights_.items():
            if weight:
                probabilities += weight * np.asarray(
                    eg.predictors_[index].predict(transformed)
                )
        return probabilities

    return Outcome(
        "fairlearn",
        "ExponentiatedGradient",
        False,
        predict=_predict,
    )


def aif360_arm(X, Y, A, epsilon: float, delta: float) -> Outcome:
    """Pre-processing. Reweights the sample, then fits normally; never refuses.

    A deliberately different family from Fairlearn's reduction -- AIF360 also
    wraps that same reduction, and using it would just reproduce Fairlearn's
    numbers under another name.
    """
    import pandas as pd
    from aif360.sklearn.preprocessing import Reweighing, ReweighingMeta
    from sklearn.linear_model import LogisticRegression

    preprocessor = fit_preprocessor(X)
    transformed = preprocessor.transform(X)
    columns = [f"f{i}" for i in range(transformed.shape[1])]
    frame = pd.DataFrame(transformed, columns=columns)
    frame.index = pd.Index(A, name="A")
    model = ReweighingMeta(
        estimator=LogisticRegression(max_iter=1000), reweigher=Reweighing("A")
    )
    model.fit(frame, pd.Series(Y, index=frame.index))

    def _predict(Xn, An):
        f = pd.DataFrame(preprocessor.transform(Xn), columns=columns)
        f.index = pd.Index(An, name="A")
        return np.asarray(model.predict(f)).astype(int)

    return Outcome("aif360", "Reweighing", False, predict=_predict)


#: Every arm, in the order the results table reports them: the two that can
#: refuse first, then the two that cannot.
ARMS = {
    "unconstrained": unconstrained_arm,
    "fair-seldonian": fair_seldonian_arm,
    "seldonian-toolkit": seldonian_toolkit_arm,
    "fairlearn": fairlearn_arm,
    "aif360": aif360_arm,
}
