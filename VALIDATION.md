# CryptoWave-GBM v2 verification

Verified on 26 December 2026 on Windows with Python 3.11.9 and LightGBM 4.6.0.

## Model and score

The package contains the 12 frozen E16 LightGBM models. Training sampled 16,000 observations per instrument per day and excluded E3. The models reuse the original feature order, preprocessing maps and tree counts.

The E16 research run scored **0.236094** across 62 secondary validation days from 15 July to 14 September 2026. The score averages daily Pearson correlations over four instruments and three forecast horizons. We inspected this period in earlier experiments. Hidden-test performance is unknown.

## Package checks

- Installed the locked dependencies in a fresh Python 3.11 environment using uv with its local cache. All six unit and integrity tests passed.
- Checked SHA256 digests for the packaged artifacts and the original research files listed in the manifest.
- Ran the CLI from outside the package on 15 July 2026 with 14 July as warmup. The input contained market data and metadata only.
- Verified 691,200 unique instrument and timestamp pairs, the full 500 ms UTC grid, the required column names and types, and finite predictions.
- Compared all 2,073,600 float32 predictions with a separate run of the E16 research pipeline on that day. All values matched exactly. The reference run rebuilt the two missing daily feature caches from market data.
- Truncated the requested day's input at two UTC cutoffs and reran the CLI in fresh processes. All 1,824 values through 00:01:15.529 and all 175,620 values through 02:01:57.289 matched the corresponding full-day outputs exactly.
- Copied the package outside the research tree and reproduced the first truncated run exactly.

The end-to-end checks cover one day and two cutoffs. The 62-day score comes from the original E16 evaluation. Packaging involved no retraining. Linux and macOS were not tested.

## Repeat the unit checks

After installing the dependencies, run the following command from the repository root.

```bash
uv run --locked python -B -m unittest discover -s tests -v
```

To repeat the truncation check, run the CLI on a complete day, then remove current-day market observations after a cutoff while keeping the previous day intact. Run the CLI in a new process and compare the predictions at or before that cutoff.
