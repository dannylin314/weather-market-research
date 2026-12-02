# Frozen Out-of-Sample Holdout

**Created: 2026-05-26 14:00 UTC**
**Status: FROZEN — DO NOT QUERY FOR PARAMETER TUNING**

> Edited for publication. Passages about order execution were removed or
> reworded, and one per-trade dollar figure in the audit trail was omitted.
> The scripts named below are not included in this copy. "Cut" means a
> configuration revision; cuts were lettered (Cut F, G, H, I, J).

## What's frozen

The contiguous 14-day window of `historical_pm_prices`, `markets`, and `historical_actuals` for **target_date in [2026-05-13, 2026-05-26]**.

Any market with `target_date` in this range is OOS. The **historical record** of these markets cannot be touched by any parameter sweep, grid search, calibration refit, or other tuning operation.

## What this means in practice

- `_replay_is_oos.py` and `_walk_forward.py` train/test on `target_date <= 2026-05-12`. Test windows in walk-forward that fall after 2026-05-12 are **OOS validation only, not training**.
- `_baseline_no_forecast.py` and `_research_all.py` are already evaluated on this window for one-time confirmation; rerunning them with **different params is forbidden**.
- The frozen window includes the window in which Cut I was the current configuration (5/23-5/26).
- New cuts may be proposed but **must be evaluated on this window exactly once** before adoption. Re-running with adjusted params is fitting to the holdout.

## How to extend

The frozen window expands as new data accumulates. Any time the system has been running for 14 days under a stable config, that 14-day window becomes the new OOS holdout. The previous holdout becomes IS.

Rule: do not refresh the holdout boundary based on PnL outcomes. Refresh on a fixed schedule (e.g., every 4 weeks).

## Why

Per the review of 2026-05-26: 9 cuts were made in 10 days, on ~28 days of data from the running system. Without a frozen holdout, every parameter probe contributes to selection bias. The reported PnL of Cut I (and any successor) on data that participated in tuning is in-sample by definition.

## Audit trail

- 2026-05-26 14:00 UTC: window frozen at [2026-05-13, 2026-05-26]
- Cut I evaluated on this window over 597 trades (e6 hold-to-settle). This is the **one-time** OOS read. (Per-trade figure omitted from this copy.)
- Any subsequent Cut I evaluation on this window using different params constitutes overfitting.
