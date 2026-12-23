"""Protocol for the matched-split Adam benchmark notebook."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.integrate import quad
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from fair_seldonian import (
    QSA,
    SeldonianConfig,
    demographic_parity,
    eval_ghat,
    f_hat,
    ghat,
    predict,
    simple_logistic,
)
from fair_seldonian.algorithms.qsa import (
    get_cand_solution,
    gradient_candidate,
    passes_safety,
    split_candidate_safety,
)
from fair_seldonian.experiments.results import clopper_pearson

from .adapters import aif360_arm, fairlearn_arm, unconstrained_arm
from .datasets import SYNTHETIC_GROUP_SHIFT, Dataset, synthetic
from .preprocessing import CANDIDATE_RATIO, fit_preprocessor, take_rows
from .run import expected_accuracy, parity_gap

TARGET = 0.15
DELTA = 0.05
MAX_ITER = 1000
DEVELOPMENT_SEEDS = range(3)
REPLICATION_SEEDS = range(3, 15)
TARGETS = (0.05, 0.10, TARGET, 0.20, 0.25)
ADAM = "Fair-Seldonian + Adam"
POWELL = "Fair-Seldonian + Powell"
LOGISTIC = "Logistic regression"
EMPIRICAL = {
    LOGISTIC: unconstrained_arm,
    "Fairlearn": fairlearn_arm,
    "AIF360 reweighing": aif360_arm,
}


@dataclass(frozen=True)
class CandidateSettings:
    optimizer: str = "adam"
    bound: str = "opt"
    candidate_ratio: float = CANDIDATE_RATIO
    expected_accuracy: bool = False
    max_iter: int = MAX_ITER
    safety_variant: str | None = None


STANDARD = CandidateSettings()
POWELL_SETTINGS = CandidateSettings(optimizer="Powell")
ABLATIONS = {
    "Adam, opt, 40% (reference)": STANDARD,
    "Adam, opt, 30%": CandidateSettings(candidate_ratio=0.3),
    "Adam, opt, 60%": CandidateSettings(candidate_ratio=0.6),
    "Adam, base search, opt safety": CandidateSettings(
        bound="base", safety_variant="opt"
    ),
    "Adam, policy accuracy, 40%": CandidateSettings(expected_accuracy=True),
    "Adam, opt, 40%, 10k steps": CandidateSettings(max_iter=10000),
    "Powell, opt, 40%": POWELL_SETTINGS,
    "Powell, affine, 40%": CandidateSettings(optimizer="Powell", bound="affine"),
}


def split_trial(data: Dataset, seed: int) -> tuple[Dataset, Dataset]:
    """Random halves with the same row selection for each method."""
    order = np.random.default_rng(seed).permutation(len(data.X))
    return tuple(
        Dataset(
            take_rows(data.X, rows),
            data.Y[rows],
            data.A[rows],
            data.name,
            data.positive_label,
            data.group_names,
        )
        for rows in np.split(order, [len(order) // 2])
    )


def policy_error(theta, intercept, X, y):
    probabilities = predict(theta, intercept, X)
    return torch.where(
        torch.as_tensor(y, device=theta.device) == 1, 1 - probabilities, probabilities
    ).mean()


def fit_ablation(candidate, safety, settings, config):
    """Select using the ablation settings and apply one held-out safety test."""
    if settings.expected_accuracy:
        initial = simple_logistic(*candidate[:2])
        theta, intercept, optimizer = gradient_candidate(
            *candidate, settings.bound, *initial, config, candidate_loss=policy_error
        )
    else:
        theta, intercept, optimizer = get_cand_solution(
            *candidate, settings.bound, None, None, config
        )
    variant = settings.safety_variant or settings.bound
    bound = float(eval_ghat(theta, intercept, *safety, variant, config))
    return theta, intercept, bound, optimizer.status


def population_gap(scaler: StandardScaler, theta, intercept) -> float:
    """Integrate the synthetic Gaussian logits against a standard normal."""
    weights = theta.detach().numpy() / scaler.scale_
    mean = float(intercept.detach().item() - scaler.mean_ @ weights)
    std = np.linalg.norm(weights)
    shift = SYNTHETIC_GROUP_SHIFT * weights[1]

    def integrand(z):
        logit = mean + std * z
        return (expit(logit + shift) - expit(logit)) * np.exp(-z * z / 2)

    # Gaussian probability outside this range is smaller than the tolerance.
    points = (
        [point for point in (-mean / std, -(mean + shift) / std) if -12 < point < 12]
        if std
        else ()
    )
    gap, _ = quad(integrand, -12, 12, points=points, epsabs=1e-10)
    return float(abs(gap) / np.sqrt(2 * np.pi))


def fit_certified(
    train: Dataset,
    test: Dataset,
    target: float,
    settings: CandidateSettings,
    *,
    synthetic_population: bool = False,
) -> tuple[np.ndarray | None, dict]:
    config = SeldonianConfig(
        optimizer=settings.optimizer,
        candidate_ratio=settings.candidate_ratio,
        max_iter=settings.max_iter,
        constraint=demographic_parity(target),
        delta=DELTA,
    )
    n_candidate = round(config.candidate_ratio * len(train.X))
    transform = fit_preprocessor(take_rows(train.X, slice(0, n_candidate)))
    X = transform.transform(train.X)
    y, groups = train.Y.astype(float), train.A.astype(str)
    Xc, Xs, yc, ys, ac, group_safety = split_candidate_safety(
        X, y, groups, config.candidate_ratio
    )
    candidate = Xc, yc, ac
    if settings.expected_accuracy or settings.safety_variant is not None:
        theta, intercept, safety_bound, status = fit_ablation(
            candidate, (Xs, ys, group_safety), settings, config
        )
    else:
        result = QSA(X, y, groups, settings.bound, None, None, config)
        theta, intercept = result.theta, result.theta1
        safety_bound = result.diagnostics.safety_upper_bound
        status = result.diagnostics.optimizer_status

    diagnostics = {
        "candidate_log_loss": float(-f_hat(theta, intercept, Xc, yc).detach()),
        "predicted_bound": float(
            ghat(
                theta,
                intercept,
                *candidate,
                config.candidate_ratio,
                settings.bound,
                config,
            )
        ),
        "safety_bound": safety_bound,
        "optimizer_status": status,
        "candidate_rows": n_candidate,
    }
    if synthetic_population:
        diagnostics["population_gap"] = (
            population_gap(transform["scale"], theta, intercept)
            if passes_safety(safety_bound)
            else np.nan
        )
    if not passes_safety(safety_bound):
        return None, diagnostics
    probabilities = predict(theta, intercept, transform.transform(test.X))
    return probabilities.detach().numpy(), diagnostics


def balanced_accuracy_and_recall(probabilities, labels):
    """Equal-weight class accuracy and positive recall for a randomized policy."""
    positive = labels == 1
    negative = labels == 0
    recall = float(probabilities[positive].mean()) if positive.any() else np.nan
    specificity = (
        float(1 - probabilities[negative].mean()) if negative.any() else np.nan
    )
    return (recall + specificity) / 2, recall


def score(
    train: Dataset,
    test: Dataset,
    seed: int,
    target: float,
    method: str,
    settings: CandidateSettings | None = None,
    *,
    synthetic_population: bool = False,
) -> dict:
    diagnostics = {}
    if settings is not None:
        probabilities, diagnostics = fit_certified(
            train, test, target, settings, synthetic_population=synthetic_population
        )
    else:
        outcome = EMPIRICAL[method](train.X, train.Y, train.A, target, DELTA)
        assert outcome.predict is not None
        probabilities = outcome.predict(test.X, test.A)

    returned = probabilities is not None
    gap = parity_gap(probabilities, test.A) if returned else np.nan
    balanced, recall = (
        balanced_accuracy_and_recall(probabilities, test.Y)
        if returned
        else (np.nan, np.nan)
    )
    return {
        "dataset": train.name,
        "seed": seed,
        "method": method,
        "target": target,
        "accuracy": expected_accuracy(probabilities, test.Y) if returned else np.nan,
        "balanced_accuracy": balanced,
        "positive_recall": recall,
        "test_gap": gap,
        "returned": returned,
        "at_target": bool(returned and gap <= target),
        **diagnostics,
    }


def real_trials(datasets, seeds, targets=(TARGET,), *, ablations=False) -> pd.DataFrame:
    rows = []
    for data in datasets:
        for seed in seeds:
            train, test = split_trial(data, seed)
            if ablations:
                rows.extend(
                    score(train, test, seed, TARGET, name, settings)
                    for name, settings in ABLATIONS.items()
                )
                continue
            references = [
                score(train, test, seed, TARGET, method)
                for method in (LOGISTIC, "AIF360 reweighing")
            ]
            for target in targets:
                rows.extend(
                    {
                        **row,
                        "target": target,
                        "at_target": bool(
                            row["returned"] and row["test_gap"] <= target
                        ),
                    }
                    for row in references
                )
                rows.append(score(train, test, seed, target, ADAM, STANDARD))
                rows.append(score(train, test, seed, target, POWELL, POWELL_SETTINGS))
                rows.append(score(train, test, seed, target, "Fairlearn"))
    return pd.DataFrame(rows)


def synthetic_trials(n_trials=80) -> pd.DataFrame:
    """Use fresh independent training and evaluation draws for every trial."""
    rows = []
    for seed in range(n_trials):
        train = synthetic(n=6000, seed=2 * seed + 10000)
        test = synthetic(n=10000, seed=2 * seed + 10001)
        for name, settings in ((ADAM, STANDARD), (POWELL, POWELL_SETTINGS)):
            rows.append(
                score(
                    train, test, seed, 0.10, name, settings, synthetic_population=True
                )
            )
    return pd.DataFrame(rows)


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    return (
        rows.groupby(["dataset", "target", "method"], sort=False)
        .agg(
            attempts=("seed", "size"),
            returned=("returned", "sum"),
            at_target=("at_target", "sum"),
            accuracy=("accuracy", "mean"),
            balanced_accuracy=("balanced_accuracy", "mean"),
            positive_recall=("positive_recall", "mean"),
            test_gap=("test_gap", "mean"),
        )
        .reset_index()
    )


def synthetic_summary(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.assign(
        unsafe_return=rows["returned"] & (rows["population_gap"] > rows["target"])
    )
    summary = rows.groupby("method", sort=False).agg(
        attempts=("seed", "size"),
        returned=("returned", "sum"),
        unsafe_returns=("unsafe_return", "sum"),
        accuracy=("accuracy", "mean"),
        balanced_accuracy=("balanced_accuracy", "mean"),
        population_gap=("population_gap", "mean"),
    )
    summary["unsafe_return_95_upper"] = [
        clopper_pearson(row.unsafe_returns, row.attempts, 0.05)[1]
        for row in summary.itertuples()
    ]
    return summary.reset_index()
