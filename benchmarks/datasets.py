"""Datasets the benchmark runs on, reduced to a plain ``(X, Y, A)`` triple.

Every arm receives exactly the same arrays, so any encoding decision has to be
made once, here, rather than four times inside the adapters.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

warnings.filterwarnings("ignore")


@dataclass
class Dataset:
    X: np.ndarray  # float features, sensitive attribute excluded
    Y: np.ndarray  # 0/1 outcome
    A: np.ndarray  # 0/1 sensitive attribute
    name: str
    positive_label: str
    group_names: tuple[str, str]  # (A == 0, A == 1)
    note: str = ""


def synthetic(n: int = 20000, seed: int = 0) -> Dataset:
    """Two groups with different base rates and features that leak membership.

    Useful for a fast sanity check; the real comparison should use ``compas``,
    where the disparity is not one we invented.
    """
    rng = np.random.default_rng(seed)
    A = rng.integers(0, 2, n)
    X = np.column_stack(
        [rng.normal(size=n), rng.normal(size=n) + 0.8 * A, rng.normal(size=n)]
    )
    p = 0.25 + 0.35 * A + 0.10 * (X[:, 0] > 0)
    Y = (rng.random(n) < np.clip(p, 0, 1)).astype(int)
    return Dataset(X, Y, A, "synthetic", "y=1", ("group 0", "group 1"))


def compas(seed: int = 0) -> Dataset:
    """ProPublica's COMPAS recidivism data, via AIF360's loader.

    Restricted to the two groups ProPublica compared. The label is *Recidivated
    within two years*, and the base rates genuinely differ between the groups --
    0.52 against 0.39 -- which is what makes this a real test rather than a
    disparity we manufactured.

    Two encoding decisions worth stating:

    * **race is dropped from the features.** Leaving it in lets every model read
      the sensitive attribute directly, which measures something else entirely.
      The remaining columns still correlate with it, which is the actual problem
      a mitigation has to solve.
    * **``c_charge_desc`` is dropped.** 365 free-text categories; one-hot
      encoding it would swamp the ten real features and mostly fit noise.

    Downloads on first use and caches. Nothing else in the benchmark needs the
    network.
    """
    import pandas as pd
    from aif360.sklearn.datasets import fetch_compas

    frame, target = fetch_compas(binary_race=True)

    # Verified, not assumed: the categories come back ordered
    # ['Survived', 'Recidivated'], so code 1 is the positive class. Alphabetical
    # order would give the opposite, and silently invert every result.
    categories = list(target.cat.categories)
    if categories != ["Survived", "Recidivated"]:
        raise RuntimeError(
            f"COMPAS label categories changed to {categories}; the 0/1 encoding "
            "below assumes ['Survived', 'Recidivated'] and would be inverted."
        )
    Y = target.cat.codes.to_numpy().astype(int)

    race = pd.Series(frame.index.get_level_values("race"), dtype="object")
    A = (race == "African-American").to_numpy().astype(int)

    features = frame.drop(columns=["race", "c_charge_desc"])
    numeric = features.select_dtypes(include="number")
    categorical = pd.get_dummies(
        features.select_dtypes(exclude="number"), drop_first=True
    )
    X = pd.concat([numeric, categorical], axis=1).to_numpy(dtype=float)
    # Standardise: the arms use different optimizers, and raw priors_count
    # (0-36) beside binary indicators makes several of them converge badly.
    X = (X - X.mean(axis=0)) / np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))

    return Dataset(
        X,
        Y,
        A,
        "compas",
        "recidivated within two years",
        ("Caucasian", "African-American"),
        note=f"{len(X)} rows, {X.shape[1]} features, race excluded from features",
    )


def adult(max_rows: int = 12000, seed: int = 0) -> Dataset:
    """UCI Adult income, via AIF360's loader, split on sex.

    A larger and starker disparity than COMPAS: 31% of men in this data earn
    over 50K against 11% of women, so an unconstrained model has much more
    incentive to be unfair, and a parity constraint costs more to satisfy.

    Encoding follows the same rules as :func:`compas`:

    * **both protected attributes are dropped from the features.** ``sex`` is the
      one being constrained; ``race`` is dropped too rather than handed to the
      model as an ordinary predictor.
    * ``native-country`` is dropped -- 41 categories, ~90% one value, so one-hot
      encoding it adds forty near-empty columns.

    Subsampled to ``max_rows`` by default. The full 45k rows with one-hot
    features puts candidate selection in a few hundred dimensions, where the
    derivative-free optimizer becomes the bottleneck rather than the statistics.
    Pass ``max_rows=0`` for everything.
    """
    import pandas as pd
    from aif360.sklearn.datasets import fetch_adult

    frame, target = fetch_adult()[:2]

    categories = list(target.cat.categories)
    if categories != ["<=50K", ">50K"]:
        raise RuntimeError(
            f"Adult label categories changed to {categories}; the 0/1 encoding "
            "below assumes ['<=50K', '>50K'] and would be inverted."
        )
    Y = target.cat.codes.to_numpy().astype(int)

    sex = pd.Series(frame.index.get_level_values("sex"), dtype="object")
    A = (sex == "Female").to_numpy().astype(int)

    features = frame.drop(columns=["sex", "race", "native-country"])
    numeric = features.select_dtypes(include="number")
    categorical = pd.get_dummies(
        features.select_dtypes(exclude="number"), drop_first=True
    )
    X = pd.concat([numeric, categorical], axis=1).to_numpy(dtype=float)
    X = (X - X.mean(axis=0)) / np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))

    if max_rows and len(X) > max_rows:
        keep = np.random.default_rng(seed).choice(len(X), max_rows, replace=False)
        X, Y, A = X[keep], Y[keep], A[keep]

    return Dataset(
        X,
        Y,
        A,
        "adult",
        "earns more than 50K",
        ("Male", "Female"),
        note=f"{len(X)} rows, {X.shape[1]} features, sex and race excluded",
    )


LOADERS = {"compas": compas, "adult": adult, "synthetic": synthetic}
