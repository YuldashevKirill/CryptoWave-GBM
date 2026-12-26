# CryptoWave-GBM v2

Short-horizon return forecasts for Binance crypto perpetuals. This directory is the self-contained submission repository; submit its contents, not the surrounding research project.

You can read the full problem statement in Short_Term_Perpetual_Predictions_EN.pdf

Final presentation of this project you can see in hft_research_progress.pdf

## Install

Python 3.11 is required. Install [uv](https://docs.astral.sh/uv/), then run:

```bash
uv sync --locked --no-dev
```

This creates an isolated environment. Activate it (`.venv/Scripts/activate` on Windows or `source .venv/bin/activate` on Linux/macOS), or prefix the command below with `uv run --locked`.

Linux may require the system OpenMP runtime (`libgomp1`) for LightGBM. The lockfile pins Python dependencies; it does not install system libraries.

## Required interface

```bash
python predict.py --data-dir <DIR> --date <YYYY-MM-DD> --out <PATH>.parquet
```

Optional: `--threads 4` (default: 4). Run separately for each UTC day. No state persists across invocations and no network access is needed for inference.

The input directory must use the assignment layout:

```text
<DIR>/
  meta/instruments.parquet
  meta/daily.parquet
  book/<instrument>/<date>.parquet
  bbo/<instrument>/<date>.parquet
  trades/<instrument>/<date>.parquet
  stable/<date>.parquet
```

Supply the requested day and the preceding day for warmup. No targets, training data, research feature caches, project-specific paths or external market data are required. Metadata includes the provided instrument-day bucket geometry.

Output is a zstd-compressed Parquet with exactly 691,200 rows: 172,800 timestamps per instrument, on the full 500 ms UTC grid. Columns:

| Column | Type |
| --- | --- |
| ts | int64 UTC milliseconds |
| instrument | string |
| pred_500ms | float32 |
| pred_2s | float32 |
| pred_8s | float32 |

Instruments: BTCUSDT_PERP, ETHUSDT_PERP, SOLUSDT_PERP, 1000PEPEUSDT_PERP. Missing own-book rows receive zero predictions. A completely unavailable requested day produces a zero-filled full grid.

## Approach

Twelve independent LightGBM regression models, one per instrument/horizon. Trained on 16,000 sampled rows per instrument/day over 2025-09-15 through 2026-07-14. The exported models are the frozen E16 LightGBM models trained without E3.

Features include odd OI powers, multi-scale order/trade-flow and book signals, peer perpetual and alternative-market signals, depth geometry, volatility interactions, and causal undecimated Haar wavelet features. The E3 piecewise-feature block is excluded. Each model retains 267–297 input columns. Missing-value handling, normalizations, reference volumes and wavelet clipping parameters are frozen from training.

E16 reused the per-task tree counts selected for E12 on three chronological inner folds. Training used nested hourly samples and streamed daily batches into LightGBM. The target is the assignment's log mid-price return over 500 ms / 2 s / 8 s, starting 10 ms after the prediction timestamp. Training used a target scale of 10,000; inference reverses this scale.

Recorded secondary-validation Score: **0.23609396161512264**, on 2026-07-15 through 2026-09-14, using the mean daily Pearson averaged across all 12 tasks. This is a research validation result, not an unseen-test result. Secondary validation was inspected in earlier experiments.

## Causality

Quotes are aligned backward using observations with timestamp at or before the prediction time. Trade bars are right-closed: (ts - 100 ms, ts]. Windows and lags use only current/past observations. Wavelets use causal Haar filters and a 65-second warmup. Normalization is never fitted on the requested day.

The calculation may skip the unobserved suffix of a truncated day; output remains the full grid with zeros where the own book is unavailable. The available-data horizon is not a feature. End-to-end truncation verification is documented in VALIDATION.md.

## Files

- `predict.py`: required command-line entry point.
- `cryptowave/`: inference-only feature calculations.
- `models/`: 12 saved Boosters, frozen maps and ordered feature metadata.
- `model_manifest.json`: model identity and SHA256 provenance.
- `pyproject.toml`, `uv.lock`: reproducible dependency definitions.
- `VALIDATION.md`: submission checks and their scope.

No model is trained when running the submission. The original research notebooks and artifacts remain in the parent project and are not dependencies of this package.
