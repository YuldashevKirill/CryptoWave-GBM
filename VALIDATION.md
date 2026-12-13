# Submission verification

Verified on 2026-12-12. Model: CryptoWave-GBM v1 (unchanged E12 LightGBM 8k noE3).

## Results

- Dependencies installed successfully in a new Python 3.11 environment using uv sync --locked --no-dev.
- The required CLI completed a full day (2026-07-15) from a working directory outside the package.
- Input fixtures contained only market observations and metadata for that day and 2026-07-14. No targets or research feature caches were included.
- Output schema, finite values, unique (ts, instrument), complete 500 ms grid and 691,200 rows passed.
- All 12 task predictions matched the unchanged research model exactly at float32 output precision: 2,073,600 compared values, zero mismatches.
- Full-day predictions were compared with separate fresh-process runs truncated at 00:01:15.529 and 02:01:57.289 UTC. Every prediction at or before each cutoff matched exactly (zero mismatches).
- A copy of the package outside the research tree ran in the clean environment and reproduced the short-case output exactly.
- Six packaged unit/integrity tests passed, including a completely missing requested day and causal wavelet prefix/future-mutation checks.
- Frozen model/map checksums match. 16 original notebooks and 218 snapshotted Python source files were unchanged.

## Scope

The full end-to-end equivalence test covers one complete validation day and two truncation points. The existing recorded 62-day validation Score is unchanged; the full 62-day evaluation was not repeated for packaging. No models were retrained.

The earlier feature audit additionally passed 37 regression tests and 144 real-source prefix comparisons over the end of training and validation. Those tests are separate from the end-to-end submission checks above.

The clean install and CLI were executed on Windows with Python 3.11.9. Linux/macOS execution was not tested here. Daily bucket geometry and collector timestamps follow the supplied dataset contract; upstream data construction and production latency are outside this verification.

## Re-run package checks

python -B -m unittest discover -s tests -v

For an end-to-end causality check, run predict.py on a complete day, truncate current-day market tables at any T while keeping the preceding day for warmup, run again in a fresh process, and compare rows with ts <= T exactly.

Research verification evidence remains outside this submission directory under reports/submission_checks in the original workspace. It is not required for inference.
