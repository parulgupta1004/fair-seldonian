# Committed benchmark results live here, written by `python -m benchmarks.run`.
# Only full sweeps belong in git -- a --smoke run is one seed and proves nothing.

The existing JSON files are historical one-seed checks marked `status: invalid`.
They predate the prediction and preprocessing fixes. Current runs evaluate
deployed-policy probabilities and fit preprocessing within each method's
training boundary. See the remaining comparison issues in
`benchmarks/README.md` before regenerating full results.
