"""Run every arm on the same splits and measure what held out of sample.

The protocol is deliberately plain, because the result only means anything if
each library sees exactly the same data:

1. draw a dataset with a real disparity between the two groups;
2. split into train and test, the same split for every arm;
3. hand each arm the training split and the same ``epsilon`` and ``delta``;
4. evaluate whatever it returns on the *test* split.

What gets reported per arm, over ``--seeds`` repetitions:

* ``expected_accuracy`` -- accuracy averaged over prediction randomization;
* ``violation`` -- the test-sample demographic-parity gap minus epsilon, per
  returned model. Positive means the test-sample gap exceeds the threshold;
* ``violation_rate`` -- the fraction of all trials that returned a model whose
  test-sample gap exceeds epsilon. Abstentions stay in the denominator; the
  rate is unavailable if any trial errors;
* ``conditional_violation_rate`` -- the fraction of returned models whose
  test-sample gap exceeds epsilon. This is not bounded by the Seldonian guarantee;
* ``abstained`` -- how often the arm declined to return a model at all.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from benchmarks.adapters import ARMS  # noqa: E402
from benchmarks.datasets import LOADERS  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"


def parity_gap(pred: np.ndarray, A: np.ndarray) -> float:
    """Between-group gap in mean positive-label probability on this split."""
    if not (A == 1).any() or not (A == 0).any():
        return float("nan")
    return abs(float(pred[A == 1].mean()) - float(pred[A == 0].mean()))


def expected_accuracy(prob: np.ndarray, Y: np.ndarray) -> float:
    """Expected fraction correct when labels are drawn from Bernoulli(prob).

    For deterministic policies (prob is 0/1), this is ordinary accuracy. For
    randomized policies it evaluates the same probabilities used by the parity
    constraint, with no additional Monte Carlo noise.
    """
    return float(np.where(Y == 1, prob, 1 - prob).mean())


def summarise_arm(name: str, rows: list[dict]) -> dict:
    """Report both the joint violation event and the conditional diagnostic.

    Abstaining is a valid algorithm outcome and contributes no violation.
    Execution errors are missing outcomes, so an incomplete sweep cannot
    estimate the all-trial event by treating errors as safe or discarding them.
    Conditional metrics describe only the models actually observed.
    """
    kept = [r for r in rows if not r.get("abstained") and "error" not in r]
    errors = sum("error" in r for r in rows)
    violations = sum(bool(r["violated"]) for r in kept)
    denominator = len(rows) if rows and not errors else None
    timed = [r["seconds"] for r in rows if "seconds" in r]
    return {
        "method": name,
        "runs": len(rows),
        "completed_runs": len(rows) - errors,
        "abstentions": sum(bool(r.get("abstained")) for r in rows if "error" not in r),
        "errors": errors,
        "returned_a_model": len(kept),
        "violations": violations,
        "expected_accuracy": float(np.mean([r["expected_accuracy"] for r in kept]))
        if kept
        else None,
        "mean_train_gap": float(np.mean([r["train_gap"] for r in kept]))
        if kept
        else None,
        "mean_test_gap": float(np.mean([r["test_gap"] for r in kept]))
        if kept
        else None,
        "violation_rate": violations / denominator if denominator is not None else None,
        "violation_rate_denominator": denominator,
        "conditional_violation_rate": violations / len(kept) if kept else None,
        "conditional_violation_rate_denominator": len(kept),
        "seconds_per_run": float(np.mean(timed)) if timed else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="compas", choices=sorted(LOADERS))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--epsilon", type=float, default=0.15)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--smoke", action="store_true", help="one seed, small n")
    ap.add_argument("--out", default=str(RESULTS / "comparison.json"))
    args = ap.parse_args()
    if args.smoke:
        args.seeds = 1

    data = LOADERS[args.dataset]()
    print(
        f"  {data.name}: {len(data.X)} rows, {data.X.shape[1]} features, "
        f"predicting '{data.positive_label}'"
    )
    print(
        f"  groups: {data.group_names[0]} n={(data.A == 0).sum()}, "
        f"{data.group_names[1]} n={(data.A == 1).sum()}"
    )
    for g, label in enumerate(data.group_names):
        print(f"    base rate {label:<20} {data.Y[data.A == g].mean():.3f}")

    per_arm: dict[str, list[dict]] = {name: [] for name in ARMS}
    for seed in range(args.seeds):
        # A fresh split per seed. The data is fixed, so the seed varies which
        # half each arm trains on -- which is the sampling variation that the
        # out-of-sample violation rate is measuring.
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(data.X))
        X, Y, A = data.X[order], data.Y[order], data.A[order]
        cut = len(X) // 2
        tr = slice(0, cut)
        te = slice(cut, None)
        for name, arm in ARMS.items():
            started = time.perf_counter()
            try:
                outcome = arm(X[tr], Y[tr], A[tr], args.epsilon, args.delta)
            except Exception as exc:  # noqa: BLE001 - record, do not abort the sweep
                per_arm[name].append(
                    {
                        "seed": seed,
                        "error": f"{type(exc).__name__}: {exc}"[:200],
                        "failure_mode": getattr(exc, "failure_mode", "execution_error"),
                        "diagnostics": getattr(exc, "diagnostics", {}),
                        "seconds": time.perf_counter() - started,
                    }
                )
                print(f"  seed {seed} {name:<18} ERROR {type(exc).__name__}")
                continue
            elapsed = time.perf_counter() - started
            row: dict = {
                "seed": seed,
                "abstained": outcome.abstained,
                "seconds": elapsed,
            }
            if outcome.diagnostics:
                row["diagnostics"] = outcome.diagnostics
            if outcome.abstained:
                row["note"] = outcome.note
                row["failure_mode"] = outcome.note
                print(
                    f"  seed {seed} {name:<18} abstained "
                    f"({outcome.note})  {elapsed:.1f}s"
                )
            else:
                pred = outcome.predict(X[te], A[te])
                gap = parity_gap(pred, A[te])
                # Measure achieved training disparity separately from test
                # disparity. Reweighing does not enforce epsilon; Fairlearn
                # targets it but its approximate optimizer can miss it.
                train_gap = parity_gap(outcome.predict(X[tr], A[tr]), A[tr])
                row.update(
                    expected_accuracy=expected_accuracy(pred, Y[te]),
                    train_gap=train_gap,
                    test_gap=gap,
                    violation=gap - args.epsilon,
                    violated=bool(gap > args.epsilon),
                )
                print(
                    f"  seed {seed} {name:<18} exp_acc={row['expected_accuracy']:.3f} "
                    f"train_gap={train_gap:.4f} test_gap={gap:.4f} "
                    f"{'VIOLATES' if row['violated'] else 'ok':<8} {elapsed:.1f}s"
                )
            per_arm[name].append(row)

    summary = {name: summarise_arm(name, rows) for name, rows in per_arm.items()}

    # Fairlearn can legitimately keep a baseline that is already feasible.
    # Flag missed training targets per seed: averaging gaps could hide failures
    # behind other seeds that achieved smaller gaps. Do not infer an adapter
    # fault; the reduction's optimization is approximate.
    suspect = []
    for row in per_arm.get("fairlearn", []):
        if row.get("train_gap", 0.0) > args.epsilon + 1e-6:
            suspect.append(
                f"fairlearn: seed {row['seed']} training pairwise gap "
                f"{row['train_gap']:.6f} exceeds epsilon {args.epsilon:g}; "
                "the empirical optimization target was not met"
            )

    payload = {
        "schema_version": 3,
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "incomplete"
        if any(s["errors"] for s in summary.values())
        else "preliminary"
        if suspect
        else "ok",
        "known_issues": suspect,
        "protocol": {
            "dataset": data.name,
            "dataset_note": data.note,
            "rows": len(data.X),
            "seeds": args.seeds,
            "epsilon": args.epsilon,
            "delta": args.delta,
            "constraint": "demographic parity",
            "constraint_expression": "abs(mean(p | A=1) - mean(p | A=0)) <= epsilon",
            "fairlearn_difference_bound": "epsilon * max(training group fractions)",
            "prediction_semantics": "positive-label probability of deployed policy",
            "accuracy_semantics": "expected accuracy over prediction randomization",
            "violation_rate_semantics": (
                "violating returned models / all trials including abstentions; "
                "null if any trial errors"
            ),
            "conditional_violation_rate_semantics": (
                "violating returned models / observed returned models"
            ),
        },
        "summary": summary,
        "runs": per_arm,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"\nwrote {out}")
    for issue in suspect:
        print(f"  SUSPECT ARM  {issue}")

    print(
        f"\n  {'arm':<20}{'exp acc':>8}{'train gap':>11}{'test gap':>10}"
        f"{'viol/all':>11}{'viol/ret':>11}{'abstain':>9}{'errors':>8}"
    )
    for name, s in summary.items():
        acc = (
            f"{s['expected_accuracy']:.3f}"
            if s["expected_accuracy"] is not None
            else "-"
        )
        tg = f"{s['mean_train_gap']:.4f}" if s["mean_train_gap"] is not None else "-"
        gap = f"{s['mean_test_gap']:.4f}" if s["mean_test_gap"] is not None else "-"
        vr = f"{s['violation_rate']:.2f}" if s["violation_rate"] is not None else "-"
        conditional = (
            f"{s['conditional_violation_rate']:.2f}"
            if s["conditional_violation_rate"] is not None
            else "-"
        )
        print(
            f"  {name:<20}{acc:>8}{tg:>11}{gap:>10}{vr:>11}{conditional:>11}"
            f"{s['abstentions']:>5}/{s['runs']}{s['errors']:>8}"
        )


if __name__ == "__main__":
    main()
