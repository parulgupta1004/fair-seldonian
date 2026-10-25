# Committed benchmark results live here, written by `python -m benchmarks.run`.
# Only full sweeps belong in git -- a --smoke run is one seed and proves nothing.

The existing JSON files are historical one-seed checks marked `status: invalid`.
They thresholded certified probability predictions and used sampled Fairlearn
predictions. New schema version 3 runs evaluate deployed-policy probabilities
and expected accuracy, and report both all-trial and conditional violation
rates; regenerate full results after the remaining comparison
issues in `benchmarks/README.md` are fixed.
