"""Run every arm on the same splits and measure what held out of sample.

The protocol is deliberately plain, because the result only means anything if
each library sees exactly the same data:

1. draw a dataset with a real disparity between the two groups;
2. split into train and test, the same split for every arm;
3. hand each arm the training split and the same ``epsilon`` and ``delta``;
4. evaluate whatever it returns on the *test* split.

What gets reported per arm, over ``--seeds`` repetitions:

* ``accuracy`` -- what the mitigation cost in utility;
* ``violation`` -- the true demographic-parity gap minus epsilon, on test data,
  averaged over the runs that returned a model. Positive means unfair;
* ``violation_rate`` -- the fraction of returned models that were unfair out of
  sample. For the certified arms this is the number that must sit at or below
  delta; the others make no such claim;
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

RESULTS = Path(__file__).resolve().parent / "results"


def make_data(n: int, seed: int):
    """Two groups with different base rates, and features that leak membership.

    The leakage is the point: it is what makes an unconstrained classifier
    unfair, and therefore what the mitigations have to work against.
    """
    rng = np.random.default_rng(seed)
    A = rng.integers(0, 2, n)
    X = np.column_stack(
        [rng.normal(size=n), rng.normal(size=n) + 0.8 * A, rng.normal(size=n)]
    )
    p = 0.25 + 0.35 * A + 0.10 * (X[:, 0] > 0)
    Y = (rng.random(n) < np.clip(p, 0, 1)).astype(int)
    return X, Y, A


def parity_gap(pred: np.ndarray, A: np.ndarray) -> float:
    """|P(pred=1 | A=1) - P(pred=1 | A=0)| on whatever split it is given."""
    if not (A == 1).any() or not (A == 0).any():
        return float("nan")
    return abs(float(pred[A == 1].mean()) - float(pred[A == 0].mean()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n", type=int, default=20000, help="rows per draw")
    ap.add_argument("--epsilon", type=float, default=0.15)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--smoke", action="store_true", help="one seed, small n")
    ap.add_argument("--out", default=str(RESULTS / "comparison.json"))
    args = ap.parse_args()
    if args.smoke:
        args.seeds, args.n = 1, 4000

    per_arm: dict[str, list[dict]] = {name: [] for name in ARMS}
    for seed in range(args.seeds):
        X, Y, A = make_data(args.n, seed)
        cut = len(X) // 2
        tr = slice(0, cut)
        te = slice(cut, None)
        for name, arm in ARMS.items():
            started = time.perf_counter()
            try:
                outcome = arm(X[tr], Y[tr], A[tr], args.epsilon, args.delta)
            except Exception as exc:  # noqa: BLE001 - record, do not abort the sweep
                per_arm[name].append(
                    {"seed": seed, "error": f"{type(exc).__name__}: {exc}"[:200]}
                )
                print(f"  seed {seed} {name:<18} ERROR {type(exc).__name__}")
                continue
            elapsed = time.perf_counter() - started
            row: dict = {
                "seed": seed,
                "abstained": outcome.abstained,
                "seconds": elapsed,
            }
            if outcome.abstained:
                row["note"] = outcome.note
                print(
                    f"  seed {seed} {name:<18} abstained "
                    f"({outcome.note})  {elapsed:.1f}s"
                )
            else:
                pred = outcome.predict(X[te], A[te])
                gap = parity_gap(pred, A[te])
                row.update(
                    accuracy=float((pred == Y[te]).mean()),
                    test_gap=gap,
                    violation=gap - args.epsilon,
                    violated=bool(gap > args.epsilon),
                )
                print(
                    f"  seed {seed} {name:<18} acc={row['accuracy']:.3f} "
                    f"gap={gap:.4f} "
                    f"{'VIOLATES' if row['violated'] else 'ok':<8} {elapsed:.1f}s"
                )
            per_arm[name].append(row)

    summary = {}
    for name, rows in per_arm.items():
        kept = [r for r in rows if not r.get("abstained") and "error" not in r]
        errored = [r for r in rows if "error" in r]
        summary[name] = {
            "method": name,
            "runs": len(rows),
            "abstentions": sum(1 for r in rows if r.get("abstained")),
            "errors": len(errored),
            "returned_a_model": len(kept),
            "accuracy": float(np.mean([r["accuracy"] for r in kept])) if kept else None,
            "mean_test_gap": float(np.mean([r["test_gap"] for r in kept]))
            if kept
            else None,
            # The headline: of the models actually deployed, how many were unfair
            # on data the algorithm never saw.
            "violation_rate": float(np.mean([r["violated"] for r in kept]))
            if kept
            else None,
            "seconds_per_run": float(
                np.mean([r["seconds"] for r in rows if "seconds" in r])
            )
            if rows
            else None,
        }

    payload = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "seeds": args.seeds,
            "rows_per_draw": args.n,
            "epsilon": args.epsilon,
            "delta": args.delta,
            "constraint": "demographic parity",
        },
        "summary": summary,
        "runs": per_arm,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {out}")

    print(f"\n  {'arm':<20}{'acc':>7}{'gap':>8}{'viol rate':>11}{'abstain':>9}")
    for name, s in summary.items():
        acc = f"{s['accuracy']:.3f}" if s["accuracy"] is not None else "-"
        gap = f"{s['mean_test_gap']:.4f}" if s["mean_test_gap"] is not None else "-"
        vr = f"{s['violation_rate']:.2f}" if s["violation_rate"] is not None else "-"
        print(f"  {name:<20}{acc:>7}{gap:>8}{vr:>11}{s['abstentions']:>5}/{s['runs']}")


if __name__ == "__main__":
    main()
