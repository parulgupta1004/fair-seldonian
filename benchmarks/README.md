# Four-way fairness benchmark

Compares `fair-seldonian` against the reference Seldonian Toolkit, Fairlearn and
AIF360 on the axis that separates them: **whether the constraint still holds on
data the algorithm never saw.**

This lives outside the main package. The libraries disagree
about dependency versions badly enough to need their own environment (see
below), and running four training algorithms over many seeds is far too slow for
the ordinary suite. Small prediction and metric regression tests live in
`tests/test_benchmark_predictions.py`; optional adapter checks run when the
benchmark libraries are installed.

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
| expected test accuracy | what the mitigation costs in utility |
| estimated constraint value, out of sample | did the constraint hold on the test sample |
| **out-of-sample violation rate** | over N seeds, how often was the deployed model unfair |
| abstention rate | how often the certified methods declined (only they can) |

## Prediction semantics

Every adapter returns `p(x) = P(predicted label = 1 | x)` for the policy it
deploys. Fairness is the gap between the groups' means of `p(x)`. Both Seldonian
libraries certify these probabilities, so evaluation uses them directly.
Thresholding at `0.5` would create a different policy: group probabilities of
`0.49` and `0.51` have a gap of `0.02`, but thresholding creates a gap of `1.0`.

Fairlearn's policy is a randomized mixture of deterministic classifiers. Its
adapter computes the weighted positive-label probability, integrating over the
mixture instead of drawing random predictions. The unconstrained and AIF360
policies are deterministic; their probabilities are their `0/1` predictions.

`expected_accuracy` is the mean of `p(x)` for positive true labels and `1-p(x)`
for negative true labels. It is ordinary accuracy for deterministic policies
and expected accuracy over the prediction randomness for randomized policies.
It does not measure the accuracy of a thresholded Seldonian model. This
integration removes prediction randomness; finite test-sample uncertainty
remains.

New artifacts use `schema_version: 2` and record prediction and accuracy
semantics in `protocol`. The committed results currently use the old
thresholded predictions and are marked `status: invalid`; their numbers cannot
be compared with new runs.

## Equivalent Fairlearn constraint

The benchmark bounds the pairwise gap `abs(r1 - r0) <= epsilon`, where `rg` is
the mean positive-label probability in group `g`. Fairlearn's
`DemographicParity(difference_bound=b)` bounds each group's deviation from the
overall population mean instead.

For training group fractions `w0` and `w1`, the largest group-to-population
deviation is `max(w0, w1) * abs(r1 - r0)`. The adapter therefore sets
`b = epsilon * max(w0, w1)` using only the training split. This is an exact
conversion for two groups: balanced groups use `epsilon / 2`, while a 90/10
split uses `0.9 * epsilon`. Splits must contain both binary groups.

Fairlearn's optimizer is approximate. The runner records each returned model's
achieved training gap and flags a missed pairwise target (beyond a `1e-6`
numerical tolerance) as preliminary, including the seed. A baseline that
already satisfies the target can legitimately remain unchanged. AIF360
Reweighing does not enforce an `epsilon` target and is not subject to this check.

## Toolkit initialization and failures

The Toolkit adapter supplies a logistic-regression initializer that Toolkit
fits using only its candidate split (40% of the training rows). The intercept
comes first in Toolkit's parameter vector. Its remaining optimizer settings
retain the reference defaults: Adam, 200 iterations, and the default step sizes.
The safety split remains separate and is used only for certification.

Zero initialization gives every row the same probability, which can produce
undefined gradients in Toolkit's variance-based bounds. The adapter records
initializer success, iterations completed, whether the optimizer trajectory
was finite, candidate and safety bounds, and warnings in each run's
`diagnostics`. An initializer failure cannot silently fall back to zero.

A finite candidate rejected by the safety test is an abstention with
`failure_mode: safety_test_rejected`. Initializer failures, non-finite
optimization, and missing or invalid safety results are execution errors with
separate failure modes. An infinite positive safety bound rejects the model;
an undefined bound cannot certify it. Non-finite bounds are represented by
`null` plus `safety_bound_state`, rather than nonstandard JSON numbers.

Errors count separately from abstentions in the table and artifact. Any
execution error makes the sweep `status: incomplete`, and its diagnostics and
elapsed time are retained. Full results must be regenerated after all remaining
comparison issues are fixed.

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

## Remaining comparison issues

Prediction semantics, Fairlearn's constraint, and Toolkit initialization and
failure reporting have been corrected, but the comparison still needs:

* An unconditional violation rate across trials, including abstentions, to
  compare with `delta`. The current `violation_rate` conditions on returning a
  model and is not bounded by the Seldonian guarantee.
* Full sweeps with uncertainty estimates. The committed one-seed artifacts
  cannot establish violation probabilities.

These issues must be addressed before interpreting results as findings. A
generated artifact's `status` detects execution errors and missed Fairlearn targets;
it does not certify that the benchmark methodology is complete.
