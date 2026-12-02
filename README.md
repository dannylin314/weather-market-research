# Weather market research

**Project dates:** April to September 2026. Published here on 2 December 2026 as a single cleaned snapshot, so the commit history does not show the working period.

Research code from an experiment in pricing daily temperature prediction markets, and from the audit I then ran on my own backtests. The short version: the backtests looked good, the audit found they were leaking information from the future, and the methods here are what I built to test results properly.

This repository holds the model, the validation methods and the audit write-ups. It does not include the market or weather data, so the validation scripts are here to be read, not run.

## What the model does

A market asks whether a city's daily high will fall above a threshold, below one, or inside a range. The model turns an ensemble weather forecast into a probability for that outcome.

- **Distribution.** The daily high is modelled as Gaussian, with the mean and spread taken from the forecast ensemble (non-homogeneous Gaussian regression, also called EMOS): `mu = a + b * ensemble_mean`, `sigma = sqrt(c + d * ensemble_variance)`. See `src/weather_trader/ngr.py`.
- **Fitting.** The four coefficients are fitted for each city and lead time by maximum likelihood on whether each threshold was exceeded. See `validation/fit_ngr.py`.
- **Bias correction.** Each forecast model gets an additive correction per city, lead time and season, always taken from the most recent correction available before the forecast date.
- **Calibration.** An optional isotonic step maps raw probabilities to observed frequencies, falling back from city-and-lead level to a global curve when data is thin. See `src/weather_trader/calibration.py`.
- **Sizing and limits.** Fractional Kelly sizing (`risk/kelly.py`) and exposure limits across correlated cities (`correlation.py`).
- **Fill simulation.** Walks an order book to estimate a realistic fill price and whether an order would have filled (`execution/`).

## What the audit found

Full detail is in `docs/AUDIT_DATA_INTEGRITY.md` and `docs/OOS_HOLDOUT.md`.

- **Calibration leakage.** The isotonic calibrator had been fitted on outcomes that overlapped the test period. 206 of 530 out-of-sample cells (38.9%) were in its fitting set, and on the worst day 73.8% were.
- **Fees understated.** The backtest grid charged a flat 3% of notional where the real fee depends on price, understating fees by about 12 times on low-priced outcomes.
- **Filter drift.** A "candidate" flag in the data recorded whichever filter was active when each row was written, so it meant different things on different days.
- **A calibration bug.** Before 14 May 2026 the Gaussian path returned the probability of "above threshold" for every market type, which is wrong for ranges and inverted for "below" markets.
- **Raw beat calibrated.** On 872 settled markets, the raw probabilities scored better (Brier score and log loss) than either calibration method.

After nine configuration changes in ten days, I froze a holdout window (13 to 26 May 2026) to be read once.

## Validation methods

All in `validation/`. They read a local database that is not published.

| Script | What it does |
|---|---|
| `walk_forward_replay.py` | Rebuilds each probability using only forecasts and bias corrections that existed at that moment |
| `backtest_cpcv.py` | Combinatorial purged cross-validation: 6 time-ordered folds, 2 held out, 15 paths, a 1-day embargo, purged by target date |
| `backtest_cpcv_with_refit.py` | The same, refitting the isotonic curve inside each training set so calibration cannot leak |
| `backtest_block_bootstrap_dsr.py` | Block-bootstrap confidence intervals on daily simulated results, and the deflated Sharpe ratio |
| `deflated_sharpe_clean.py` | Deflated Sharpe ratio across the 2,160 configurations of the walk-forward grid, compared with the leaky run |
| `fit_ngr.py` | Fits the model coefficients |

## Running the tests

The library code has no dependencies outside the standard library.

```
pip install pytest
python -m pytest -q
```

Set `PYTHONPATH=src` first, or install the package with `pip install -e .`. There are 60 tests.

## Notes

- Parts of the audit were carried out with an AI coding assistant; the audit document records which. I reviewed the findings and the conclusions are mine.
- One later correction is recorded in the audit document: an early claim that a forecast-spread column was empty turned out to be wrong.
- Nothing here is financial advice, and the experiment did not find an edge that survived honest testing.
