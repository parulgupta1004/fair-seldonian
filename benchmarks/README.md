# Four-way fairness benchmark

Compares `fair-seldonian` against the reference Seldonian Toolkit, Fairlearn and
AIF360 on the axis that separates them: **whether the constraint still holds on
data the algorithm never saw.**

This lives outside the main package and its test suite. The libraries disagree
about dependency versions badly enough to need their own environment (see
below), and running four training algorithms over many seeds is far too slow for
the ordinary suite.

## Why this comparison and not an accuracy table

The four tools do not solve the same problem, and a naive "who is more accurate"
table would be both unfair and uninformative.

* **Fairlearn** (`ExponentiatedGradient`) and **AIF360** (`Reweighing`) mitigate
  the disparity *observed in the training sample*. They always return a model.
  Neither claims anything about a future sample, and neither is defective for
  not doing so — it is a different problem.
* **fair-seldonian** and the **Seldonian Toolkit** return a model only when a
  held-out safety set certifies the constraint at confidence `1 - delta`,
  and otherwise refuse.

So the benchmark measures what that difference buys and what it costs:

| Metric | What it answers |
|---|---|
| test accuracy | what the mitigation costs in utility |
| true constraint value, out of sample | did the constraint actually hold on unseen data |
| **out-of-sample violation rate** | over N seeds, how often was the deployed model unfair |
| abstention rate | how often the certified methods declined (only they can) |

The expected result — which the harness measures rather than assumes — is that
the empirical mitigators satisfy the constraint in-sample but violate it out of
sample well above `delta`, while the certified methods stay at or below `delta`
and pay for it in accuracy and abstentions.

## Environment

**Python 3.10.** Not a preference — `seldonian-engine` pins `matplotlib==3.5.1`,
which has no wheel for 3.12 and fails to compile against a current SDK. Even on
3.10 the pin has to be bypassed:

```bash
uv venv .venv-bench --python 3.10
uv pip install --python .venv-bench/bin/python -r benchmarks/requirements.txt
# seldonian-engine last: --no-deps skips the matplotlib pin, which it needs only
# for plotting helpers this benchmark never calls.
uv pip install --python .venv-bench/bin/python --no-deps seldonian-engine==0.8.11
```

Verified working together: `fair-seldonian`, `fairlearn==0.14.0`,
`aif360==0.6.1`, `seldonian-engine==0.8.11`, `matplotlib 3.10`, `numpy 2.2`,
`scikit-learn 1.7`.

`aif360` prints warnings about absent optional backends (tensorflow,
inFairness). They are irrelevant here and can be ignored.

## Running it

```bash
.venv-bench/bin/python -m benchmarks.run --smoke      # one seed, sanity check
.venv-bench/bin/python -m benchmarks.run --seeds 20   # the real thing
```

Results are written to `benchmarks/results/` and committed, so the documentation
can render them without anyone re-running four training algorithms.

## Known issue: the Fairlearn arm is not mitigating

**Do not read the Fairlearn rows in `results/` as findings.** On Adult its
accuracy, in-sample gap and out-of-sample gap are *identical* to the
unconstrained baseline (0.845 / 0.1908 / 0.1764), so `ExponentiatedGradient` is
returning the unmitigated model. That is a fault in the adapter here, not in
Fairlearn.

Ruled out so far: the gap is unchanged across `predict()`,
`predict(random_state=0)` and a thresholded `_pmf_predict`, and unchanged at
`eps` of 0.15, 0.05 and 0.01. The reduction converges — eight predictors — but
to a solution that violates its own `difference_bound`. The leading suspicion is
that taking a point prediction from the ensemble discards the randomisation the
guarantee depends on.

The `run.py` summary flags any arm whose in-sample gap matches the baseline, and
writes `status: preliminary` plus a `known_issues` list into the result file, so
a stale artifact cannot be mistaken for a clean result.

The AIF360 arm, by contrast, demonstrably works: on Adult it moves the in-sample
gap from 0.1908 to 0.0995 at a cost of 0.004 accuracy.
