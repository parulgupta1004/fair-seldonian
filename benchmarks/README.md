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
| **all-trial violation rate** | over N seeds, how often was a model returned with a test gap above epsilon |
| conditional violation rate | among returned models, how often was the test gap above epsilon |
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

New artifacts use `schema_version: 3` and record prediction and accuracy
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

## Violation-rate denominators

For `N` trials, `R` returned models, and `V` returned models whose test-sample
gap exceeds `epsilon`, schema version 3 reports:

* `violation_rate = V / N`, including abstentions in `N`.
* `conditional_violation_rate = V / R`, with `null` when no model was returned.
* `violations`, `violation_rate_denominator`, and
  `conditional_violation_rate_denominator`, so the counts behind both rates
  are explicit. The console labels these rates `viol/all` and `viol/ret`.

For example, one violating model, two other returned models, and seven
abstentions give an all-trial rate of `1/10` and a conditional rate of `1/3`.
If every trial abstains, the all-trial rate is zero and the conditional rate
is undefined. Accuracy and mean gaps remain conditional on returned models.

An execution error is a missing outcome. If any trial errors, the all-trial
rate and its denominator are `null` and the sweep is `incomplete`. The runner
reports `completed_runs` and the observed conditional metrics separately;
errors cannot dilute the headline rate or be counted as safety abstentions.

The Seldonian guarantee bounds the joint event of returning a model whose
**population** constraint is violated. It does not bound the conditional rate
among returned models. The benchmark uses test-sample gaps to estimate that
event; finite test-sample error and trial-count uncertainty still need to be
accounted for before comparing results with `delta`. Older schema versions'
`violation_rate` meant the conditional rate and must not be read as the new
all-trial metric.

## Statistical uncertainty

`--alpha` (default `0.05`) controls reporting intervals at confidence
`1-alpha`; it is separate from the algorithm's safety parameter `delta`.
The summary reports two-sided Clopper-Pearson intervals for all-trial and
conditional violation rates, and for the abstention rate. Missing or incomplete
all-trial estimates also have `null` intervals. The console displays the
all-trial interval alongside each arm's summary.

Zero violations in 20 trials gives a 95% interval of `[0, 0.1684]`, which cannot
resolve a `delta=0.05` target. At zero violations, the upper endpoint is
`1-(alpha/2)**(1/N)`. With the defaults, at least 72 trials are needed to bring
it below `delta`; 100 trials give an upper endpoint of about `0.0362`. This is
a planning minimum, not sufficient evidence for every observed result. Runs
below that minimum, including smoke runs, are marked `preliminary` and record
an insufficient-trials issue. The default sweep now uses 100 trials.

Each returned model also has a `test_gap_interval` from bounded Hoeffding
intervals for the two groups, and a `test_gap_assessment` of `above_epsilon`,
`below_epsilon`, or `unresolved`. The console shows that assessment. These
intervals assume the trained policy is independent of an IID test sample;
they are per-model intervals, not simultaneous coverage over all seeds and
arms. Prediction or evaluation failures count as execution errors.

The point-estimate `violated` flag still counts whether the **observed** test
gap exceeds epsilon. Its binomial interval describes that repeated-split test
event, not the unobserved population constraint. Trials currently reuse one
fixed dataset, so the intervals across trials describe the random-split
protocol conditional on that dataset. Fresh independent training samples and
an independent evaluation population are needed for population-level studies.

## Feature preprocessing

Each trial splits raw features before fitting a one-hot encoder and a
standard scaler. Logistic regression, Fairlearn, and AIF360 fit their
preprocessing on the training half. Fair-Seldonian and Toolkit fit theirs on
the first `round(0.4 * training_rows)` shuffled training rows, the candidate
split used by both methods. The certified methods reuse that fitted transform
for safety evaluation, and all methods reuse their fitted transform at test
time. The encoder ignores unseen categories. Scaling uses the fit rows'
statistics for all encoded columns, including indicators.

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
.venv-bench/bin/python -m benchmarks.run --seeds 100  # exploratory repeated-split sweep
```

Results are written to `benchmarks/results/` and committed, so the documentation
can render them without anyone re-running four training algorithms.

## Remaining comparison issues

The comparison still needs:

* A reproducible clean benchmark environment and recorded package versions.
* Fresh synthetic training trials and independent evaluation samples for
  population-level claims; real-data split results have a narrower scope.
* Full sweeps after these fixes. The committed one-seed artifacts remain
  invalid and cannot establish violation probabilities.

These issues must be addressed before interpreting results as findings. A
generated artifact's `status` detects execution errors, missed Fairlearn targets,
and inadequate trial resolution;
it does not certify that the benchmark methodology is complete.
