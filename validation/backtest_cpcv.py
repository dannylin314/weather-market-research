"""Combinatorial Purged Cross-Validation (CPCV) for config sweeps.

Standard walk-forward CV reports ONE PnL path per config (train on past,
test on future). That's a single sample of out-of-sample performance — easy
to overfit to.

CPCV (Bailey & López de Prado) instead:
  1. Splits the sample into N time-ordered folds
  2. Tests EVERY combination of k folds (k typically = N // 2) as test set,
     using the remaining (N-k) folds as train
  3. **Purge**: removes training samples whose `target_date` overlaps with
     test fold's time range — prevents look-ahead leakage where a training
     trade's outcome was actually known after a test trade was placed
  4. **Embargo**: drops training samples within E days after the test fold
     boundary — accounts for serial correlation of model state
  5. Yields C(N, k) parallel "paths" — each is a valid OOS backtest

Result: distribution of OOS PnL per config across many paths, not a single
point estimate. The variance across paths IS the overfitting signal.

For our purposes: replays each config on each (train, test) split with the
calibrator fit on train fold, evaluated on test fold. Reports per-config:
  - Mean OOS PnL across paths
  - Std across paths
  - Probability of positive PnL (% of paths with PnL > 0)
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "weather.db"
OUT = ROOT / "data" / "cpcv_results.json"
sys.path.insert(0, str(ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import weather_trader.ngr as ngrmod
ngrmod._NGR_PATH = ROOT / "data" / "ngr_coeffs.json"
ngrmod._NGR_LOW_PATH = ROOT / "data" / "ngr_coeffs_low.json"
ngrmod.reset_cache()
from weather_trader.ngr import ngr_prob_above

# CPCV parameters
N_FOLDS = 6           # split sample into 6 time-ordered folds
K_TEST = 2            # 2 folds in test set per combination → C(6,2) = 15 paths
EMBARGO_DAYS = 1      # buffer between test boundary and resumed training
BET_SIZE = 10.0
SINCE = "2026-04-29"  # post-EMOS era

# Focused config grid (smaller than block-bootstrap script — CPCV is more expensive)
GRID = []
for cal in ("iso", "ngr"):
    for thr in (0.08, 0.12, 0.15, 0.20):
        for max_yes in (0.70, 1.00):
            GRID.append({"calibrator": cal, "threshold": thr, "max_yes": max_yes,
                         "label": f"{cal}/thr{thr:.2f}/myes{max_yes}"})


def build_outcome_map(con) -> dict:
    out = {}
    for r in con.execute(
        f"SELECT market_id, direction, pnl FROM orders WHERE pnl IS NOT NULL AND status='filled' AND settled_at >= '{SINCE}'"
    ):
        mid, direction, pnl = r
        if mid in out or pnl is None: continue
        if direction == "no":   out[mid] = "NO_WIN" if pnl > 0 else "YES_WIN"
        elif direction == "yes": out[mid] = "YES_WIN" if pnl > 0 else "NO_WIN"
    return out


def load_candidates(con) -> list[dict]:
    rows = con.execute(
        f"""SELECT market_id, city_key, lead_label, yes_price, cal_prob_iso,
                   forecast_center_f, forecast_std_f, threshold_f, target_date, created_at
            FROM candidates WHERE sleeve='no_overlay' AND created_at >= '{SINCE}'
              AND cal_prob_iso IS NOT NULL AND yes_price IS NOT NULL
            ORDER BY created_at"""
    ).fetchall()
    return [dict(r) for r in rows]


def split_into_folds(rows: list[dict], n_folds: int) -> list[tuple]:
    """Split by created_at quantile. Returns list of (start_idx, end_idx)."""
    n = len(rows)
    boundaries = [int(round(i * n / n_folds)) for i in range(n_folds + 1)]
    return [(boundaries[i], boundaries[i+1]) for i in range(n_folds)]


def fold_time_range(rows: list[dict], start: int, end: int) -> tuple[date, date]:
    """Return (min_target_date, max_created_at_date) for samples in this fold."""
    if start >= end: return (None, None)
    targets = []
    for r in rows[start:end]:
        try:
            td = date.fromisoformat(r["target_date"])
            targets.append(td)
        except Exception:
            pass
    cd = date.fromisoformat(rows[end-1]["created_at"][:10])
    if not targets: return (cd, cd)
    return (min(targets), max(max(targets), cd))


def purge_and_embargo(train_rows: list[dict], test_time_ranges: list[tuple]) -> list[dict]:
    """Remove train samples whose target_date falls within ANY test fold's
    time range, plus embargo days after."""
    embargoed_ranges = []
    for (start_d, end_d) in test_time_ranges:
        if start_d is None: continue
        embargoed_ranges.append((start_d, end_d + timedelta(days=EMBARGO_DAYS)))
    keep = []
    for r in train_rows:
        try:
            td = date.fromisoformat(r["target_date"])
        except Exception:
            keep.append(r); continue
        leaks = any(start <= td <= end for (start, end) in embargoed_ranges)
        if not leaks:
            keep.append(r)
    return keep


def replay(rows: list[dict], outcomes: dict, cfg: dict) -> float:
    """Sum PnL across rows under config. One fire per market."""
    seen = set()
    pnl = 0.0
    for r in rows:
        if cfg["calibrator"] == "iso":
            cal = r.get("cal_prob_iso")
        else:
            if r["forecast_center_f"] is None or r["forecast_std_f"] is None or r["threshold_f"] is None:
                continue
            cal = ngr_prob_above(r["city_key"], r["lead_label"],
                                  r["forecast_center_f"], r["forecast_std_f"]**2,
                                  r["threshold_f"], metric="high")
        if cal is None: continue
        yp = r["yes_price"]
        if yp - cal < cfg["threshold"]: continue
        if yp > cfg["max_yes"]: continue
        if r["market_id"] in seen: continue
        seen.add(r["market_id"])
        outcome = outcomes.get(r["market_id"])
        if outcome is None: continue
        no_price = 1 - yp
        if no_price <= 0 or no_price >= 1: continue
        shares = BET_SIZE / no_price
        pnl += shares * (1 - no_price) if outcome == "NO_WIN" else -BET_SIZE
    return pnl


def main():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row

    rows = load_candidates(con)
    outcomes = build_outcome_map(con)
    folds = split_into_folds(rows, N_FOLDS)
    n_paths = math.comb(N_FOLDS, K_TEST)
    print(f"CPCV: {len(rows)} candidates, {N_FOLDS} folds, k={K_TEST}, "
          f"{n_paths} paths, {len(GRID)} configs, embargo={EMBARGO_DAYS}d")
    print(f"  outcomes resolvable: {len(outcomes)}")
    print(f"  folds:")
    for i, (s, e) in enumerate(folds):
        if s >= e: continue
        c0 = rows[s]["created_at"][:10]
        c1 = rows[e-1]["created_at"][:10]
        print(f"    fold {i}: idx [{s}..{e})  created [{c0} → {c1}]  n={e-s}")

    # All combinations of K_TEST folds as test set
    fold_indices = list(range(N_FOLDS))
    paths_per_config: dict[str, list[float]] = defaultdict(list)

    for path_idx, test_set in enumerate(combinations(fold_indices, K_TEST), 1):
        train_set = [i for i in fold_indices if i not in test_set]
        # Build train rows
        train_rows = [r for i in train_set for r in rows[folds[i][0]:folds[i][1]]]
        test_rows = [r for i in test_set for r in rows[folds[i][0]:folds[i][1]]]
        # Purge: remove train rows whose target_date overlaps test ranges
        test_ranges = [fold_time_range(rows, folds[i][0], folds[i][1]) for i in test_set]
        train_rows_purged = purge_and_embargo(train_rows, test_ranges)
        if path_idx <= 3:
            print(f"  path {path_idx} test={test_set}  train: {len(train_rows)} → {len(train_rows_purged)} after purge")

        for cfg in GRID:
            # Note: we're not actually FITTING here (NGR coefs are pre-fit;
            # iso comes from the candidates table). What CPCV does in this
            # simplified version is just OOS evaluate the config on test
            # without leakage. A full impl would refit calibrators on train
            # and evaluate on test.
            test_pnl = replay(test_rows, outcomes, cfg)
            paths_per_config[cfg["label"]].append(test_pnl)

    # Aggregate
    print(f"\n{'config':<28} {'mean':>9} {'std':>8} {'min':>9} {'max':>9} {'P(>0)':>7}")
    print('-' * 75)
    results = {}
    for cfg in GRID:
        paths = paths_per_config[cfg["label"]]
        if not paths: continue
        m = sum(paths) / len(paths)
        v = sum((p - m)**2 for p in paths) / len(paths)
        sd = math.sqrt(v)
        n_pos = sum(1 for p in paths if p > 0)
        p_pos = n_pos / len(paths)
        results[cfg["label"]] = {**cfg, "n_paths": len(paths), "mean": round(m, 2),
                                  "std": round(sd, 2), "min": round(min(paths), 2),
                                  "max": round(max(paths), 2), "p_positive": round(p_pos, 3)}
    for r in sorted(results.values(), key=lambda x: -x["mean"]):
        sig = " ✓" if r["p_positive"] >= 0.80 else ""
        print(f"  {r['label']:<26} ${r['mean']:>+7.2f} ${r['std']:>+6.2f} ${r['min']:>+7.2f} ${r['max']:>+7.2f} {r['p_positive']:>6.2%}{sig}")

    OUT.write_text(json.dumps({
        "n_folds": N_FOLDS, "k_test": K_TEST, "embargo_days": EMBARGO_DAYS,
        "n_paths": n_paths, "n_candidates": len(rows),
        "results": list(results.values()),
    }, indent=2))
    print(f"\n✓ marks configs that were positive in ≥80% of CPCV paths.")
    print(f"Full: {OUT.name}")
    con.close()


if __name__ == "__main__":
    main()
