# Data Integrity Audit — grid search on `data/weather.db`

Date: 2026-05-27. Auditor: claude-opus-4-7.

> Edited for publication. Passages about order execution, and file references
> to code that is not part of this copy, were removed or reworded. No research
> number was changed. The backtest engine (`backtest_lib.py`), the grid driver
> (`grid_search.py`), the leakage-audit script and the database are not
> included in this copy. Section numbering follows the original.

## VERDICT: DIRTY (one BLOCKING leak, one BLOCKING data gap, one HIGH fee bug)

The raw price/forecast/snapshot data is clean. The signal pipeline is contaminated by isotonic calibrator leakage and by the `is_candidate` filter (which encodes the configuration that was current at scan time and only exists for the last 6 days). Fix items #1, #5, #6 before treating grid results as alpha.

---

## 1. Lookahead leakage in `snapshots.model_prob` — CLEAN (the column itself)

- The snapshot writer stores `model_prob = forecast_data["weighted_prob"]`. That value is the weighted-ensemble Gaussian probability built from the ensemble forecast only. No reference to `historical_actuals` or `observed_high_f`.
- The feature code confirms: `model_prob` = sum over models of `fc.probability_in_bin(lo,hi)` * weight. Uses forecast objects available at scan time.
- The climatology gate uses ERA5 5y climatology, not the target_date outcome.

CONCLUSION: `snapshots.model_prob` is the raw uncalibrated forecast prob captured at scan time. NO outcome leakage in the snapshot column itself.

Severity: clean.

## 2. `historical_pm_prices.ts_unix` — CLEAN

- Type INTEGER, value range `1776202240 .. 1779799567` → `2026-04-14 .. 2026-05-25` UTC seconds.
- Sample of 5 random rows: all converted to plausible UTC datetimes, all precede their market's `target_date` (verified miami 5/7 ts=5/6, milan 5/23 ts=5/22, sf 4/15 ts=4/15, etc).
- The backtest engine treats it as seconds via `datetime.fromtimestamp(ts, tz=timezone.utc)` — matches.

Severity: clean.

## 3. (omitted)

A cross-check of the hourly price bars against individual trade prints. Verdict in the original: CLEAN. Omitted from this copy.

## 4. `historical_actuals` plausibility — MEDIUM (two known gaps)

- Source: 3,738 rows IEM ASOS, 130 rows ERA5. Sample (nyc 4/16=86F, london 4/29=61F, madrid 4/21=79F) plausible vs typical spring climatology.
- **GAP — hong_kong observed_high_f is NULL** for 2026-05-22..05-26 (4+ days). Source row exists but only `observed_low_f` populated. The market resolves HK on the HKO Observatory reading, not VHHH (IEM). The backtest will silently drop HK markets via `obs is None` — no incorrect outcomes, but loses sample.
- **GAP — recently-added cities have only 11 rows** (atlanta, paris, milan, toronto, chengdu, jakarta, manila, moscow, taipei, wellington, etc.) — covers 2026-05-14..05-25 only. Backtest on these cities will be a sliver of the period.
- Panama City actuals present 2026-03..05-25, but the pipeline historically used MPTO whereas the market resolves on MPMG — the backfill source is `iem_asos`, which may have used the wrong station before the 2026-05-27 fix. Not verified here; flag for spot-check.

Severity: medium. Fix: backfill HK from HKO Observatory before running HK in grid; either backfill Panama from MPMG or exclude from grid until done; restrict grid to cities with full coverage or document the truncated window.

## 5. `candidates.is_candidate=1` filter — BLOCKING

- The flag is set at SCAN time. It bakes in whichever filter set was active at that moment, NOT a stable spec.
- `candidates.is_candidate=1` has **51,938 rows total** — and only **6 days exist** (`MIN=2026-05-21, MAX=2026-05-27`). Pre-5/21 the table was either filtered, archived, or `is_candidate` was 0 — the grid driver's `WHERE c.is_candidate=1` collapses the entire 4/14..5/20 sweep window to zero.
- Within those 6 days, yes_price distribution: 15-30% range = 29,714 rows; 30-50% = 18,985; 50-70% = 1,608; 70-85% = 800; 85%+ = 871. The configuration current at audit time sets `MIN_NO_PRICE=0.65` (→ yes_price ≤ 0.35), so 22k+ of those `is_candidate=1` rows would NOT pass it (`yes_price > 0.35`). Conversely the 0.15-0.35 rows reflect a config snapshot from before a 5/26 change re-opened the band — so the population is a moving target.
- The scan-time flag skips the edge ceiling and several gates that are hard-skipped later in the pipeline, so `is_candidate=1` is a SUPERSET of what actually passes. Backtest filtering on it is biased upward.

Severity: BLOCKING. Fix: stop using `candidates.is_candidate=1` as the universe. Either:
(a) load ALL candidates (`is_candidate IN (0,1)`) and apply filters in the grid harness, OR
(b) re-derive eligibility per-row from the persisted columns (yes_price, mispricing, cal_prob, forecast_std_f, wind_speed_mph, lead_label) using a single canonical filter function.

## 6. Fee discrepancy — HIGH

Different numbers in different places:

| Source | Fee | Applied to |
|---|---|---|
| Backtest engine `Config.fee_pct=0.05` | 5% taker | NO buy entry |
| Grid driver, walk-forward leg, flat constant `0.03` | 3% | Per-trade pnl in walk-forward grid |
| Grid driver, simulation leg, `SIM_FEE_PCT=0.0` | 0% | Sim leg of grid |

The venue's taker fee is **5% of `shares × price × (1-price)`** (binary fee). The grid driver applies a flat 3% of NOTIONAL — both the magnitude (3 vs 5) and the formula (notional vs binary-curve) are wrong vs reality.

Net effect on grid PnL: the grid driver uses `fee = cost × 0.03` ($0.39 on $13 size). The actual fee at no_price=0.30 (entry) is `13/0.30 × 0.05 × 0.30 × 0.70 = $4.55`. Grid is **understating fee by ~12×** on deep-tail buys.

Severity: HIGH (changes ROI conclusions, not direction). Fix: make the grid driver call the same binary fee function (`fee_rate=0.05`) as the rest of the pipeline, OR at minimum set its fee constant to 0.05 and switch the formula to `shares × fee_pct × no_p × yp`.

## 7. BONUS — Isotonic calibration leakage (when `calib_mode='iso'`) — BLOCKING

The backtest can run with `cfg.calib_mode='iso'`, which loads `data/emos_calibrators.json` and applies the same calibration the forecasting pipeline uses. The calibrator was fit on settled outcomes through 2026-05-26:

- Fit cells: 410 distinct (city, target_date).
- Eval universe (4/14..5/26): 1,398 cells.
- **fit ∩ eval = 410 cells (100% of fit cells are inside eval, 29.3% of eval cells are in fit)**.
- OOS portion (≥5/13): **206/530 = 38.9% leaked**. Worst single days: 5/17 (73.8%), 5/23 (70.7%), 5/16 (64.3%).

The iso curve has seen the outcome for these markets. Any grid result run with `calib_mode='iso'` against the 5/13..5/26 window is partly memorization. Already documented by the calibration-leakage audit script and its log (not included in this copy).

Severity: BLOCKING for any iso-mode grid. Fix: refit `emos_calibrators.json` strictly on data with `target_date < grid window start`, save as e.g. `emos_calibrators_iso_<cutoff>.json`, load via env var in `calibration.py:_load_calibrators`. Better: walk-forward with daily refit baked into the grid driver (precedent: `validation/backtest_cpcv_with_refit.py`).

## 8. BONUS — backtest forecast_std fallback — MEDIUM

`historical_forecasts.forecast_std_high/low` is NULL for the entire table (taken from an earlier project note, not re-queried in this audit). The NGR/iso path silently substitutes `std=1.5`. The scan-time pipeline sees the ensemble's real std. The backtest will under/over-fire relative to it on filters that depend on std (e.g. `STD_SKIP_BELOW`, `STD_SKIP_ABOVE`, the deadband). Already flagged as a "faithfulness gap" in a code comment.

Severity: medium. Fix: backfill `historical_forecasts.forecast_std_high/low`.

> Correction recorded the same day in the project's backtest synthesis
> (2026-05-27): the claim that `historical_forecasts.forecast_std_high` was
> all NULL was found to be FALSE — verified 6954/6954 non-null.

---

## Recommended pre-grid checklist

1. **(BLOCKING) Re-fit `emos_calibrators.json` on data strictly before grid window start; do NOT use the existing file for `calib_mode='iso'`**.
2. **(BLOCKING) Replace the `is_candidate=1` filter in the grid driver's `load_candidates` with a re-derived eligibility from raw candidate columns**. Validate that the count of passing candidates is stable across config changes.
3. **(HIGH) Unify fee model**: use one binary fee function everywhere; remove the flat `0.03` constant and `SIM_FEE_PCT=0.0`.
4. **(MEDIUM) Backfill HK actuals from HKO Observatory** or exclude HK from the grid.
5. **(MEDIUM) Backfill `historical_forecasts.forecast_std_high/low`** before running any std-band gate sweeps (see the correction under section 8).
6. **(LOW) Confirm Panama City actuals come from MPMG, not MPTO**, or exclude.

Timestamps and the raw `model_prob` column are clean. The risks are calibration leakage (only via `iso` mode, not raw model_prob), the HK/recent-add data gaps, the `is_candidate` filter, and the fee number.
