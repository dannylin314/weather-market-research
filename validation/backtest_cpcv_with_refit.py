"""CPCV with isotonic calibrator REFIT per fold.

Extends backtest_cpcv.py: instead of using pre-stored cal_prob_iso from the
candidates table (which was computed from the production curve fit on
ALL data), we refit ISO on each train fold and evaluate on test.

This is the rigorous version. For NGR we'd also need to refit per fold
(probit MLE on probit_predictions ~ outcomes) — punted to future work
since it requires importing scipy + the fit_ngr machinery.

Output: per-config CPCV PnL distribution with refit ISO. Compare to the
non-refit version (backtest_cpcv.py) to see if refitting changes the picture.
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from collections import defaultdict
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "weather.db"
OUT = ROOT / "data" / "cpcv_refit_results.json"
sys.path.insert(0, str(ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

N_FOLDS = 6
K_TEST = 2
EMBARGO_DAYS = 1
BET_SIZE = 10.0
SINCE = "2026-04-29"

# Iso-only grid (NGR refit punted)
GRID = []
for thr in (0.05, 0.08, 0.10, 0.12, 0.15, 0.20):
    for max_yes in (0.70, 1.00):
        GRID.append({"calibrator": "iso_refit", "threshold": thr, "max_yes": max_yes,
                     "label": f"iso_refit/thr{thr:.2f}/myes{max_yes}"})


def isotonic_pava(x: list[float], y: list[float]) -> list[tuple[float, float]]:
    """Pool-Adjacent-Violators isotonic regression. Returns sorted (x, fitted_y).
    Standard implementation; same as compare_calibrators.py."""
    if not x: return []
    order = sorted(range(len(x)), key=lambda i: x[i])
    xs = [x[i] for i in order]
    ys = [y[i] for i in order]
    stack = []
    for xi, yi in zip(xs, ys):
        cur_mean = float(yi); cur_w = 1.0; cur_x = xi
        while stack and stack[-1][1] >= cur_mean:
            px, pm, pw = stack.pop()
            cur_mean = (pm * pw + cur_mean * cur_w) / (pw + cur_w)
            cur_w += pw
            cur_x = px
        stack.append((cur_x, cur_mean, cur_w))
    return [(x, m) for (x, m, _) in stack]


def predict_iso(curve: list[tuple[float, float]], x: float) -> float:
    """Linear interpolation between fitted PAVA breakpoints."""
    if not curve: return x  # passthrough
    if x <= curve[0][0]: return curve[0][1]
    if x >= curve[-1][0]: return curve[-1][1]
    for i in range(len(curve) - 1):
        x0, y0 = curve[i]; x1, y1 = curve[i + 1]
        if x0 <= x <= x1:
            if x1 == x0: return y0
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return curve[-1][1]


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
        f"""SELECT market_id, city_key, lead_label, yes_price, model_prob,
                   forecast_center_f, forecast_std_f, threshold_f, target_date, created_at
            FROM candidates WHERE sleeve='no_overlay' AND created_at >= '{SINCE}'
              AND model_prob IS NOT NULL AND yes_price IS NOT NULL
            ORDER BY created_at"""
    ).fetchall()
    return [dict(r) for r in rows]


def fit_iso_curve(train_rows: list[dict], outcomes: dict) -> list[tuple[float, float]]:
    """Fit ISO calibrator on train: model_prob → empirical YES outcome."""
    xs, ys = [], []
    for r in train_rows:
        outcome = outcomes.get(r["market_id"])
        if outcome is None: continue
        if r["model_prob"] is None: continue
        xs.append(r["model_prob"])
        ys.append(1 if outcome == "YES_WIN" else 0)
    if len(xs) < 10: return []  # Insufficient sample for fit
    return isotonic_pava(xs, ys)


def replay(rows, outcomes, cfg, iso_curve) -> float:
    seen = set()
    pnl = 0.0
    for r in rows:
        if r["model_prob"] is None: continue
        cal = predict_iso(iso_curve, r["model_prob"])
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


def split_into_folds(rows, n_folds):
    n = len(rows)
    boundaries = [int(round(i * n / n_folds)) for i in range(n_folds + 1)]
    return [(boundaries[i], boundaries[i+1]) for i in range(n_folds)]


def fold_time_range(rows, start, end):
    if start >= end: return (None, None)
    targets = []
    for r in rows[start:end]:
        try:
            targets.append(date.fromisoformat(r["target_date"]))
        except Exception: pass
    if not targets: return (None, None)
    return (min(targets), max(targets))


def purge(train_rows, test_ranges):
    embargoed = []
    for (s, e) in test_ranges:
        if s is None: continue
        embargoed.append((s, e + timedelta(days=EMBARGO_DAYS)))
    keep = []
    for r in train_rows:
        try:
            td = date.fromisoformat(r["target_date"])
        except Exception:
            keep.append(r); continue
        if not any(s <= td <= e for (s, e) in embargoed):
            keep.append(r)
    return keep


def main():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row

    rows = load_candidates(con)
    outcomes = build_outcome_map(con)
    folds = split_into_folds(rows, N_FOLDS)
    n_paths = math.comb(N_FOLDS, K_TEST)
    print(f"CPCV-with-refit: {len(rows)} candidates, {N_FOLDS} folds, k={K_TEST}, "
          f"{n_paths} paths, {len(GRID)} configs")
    print(f"  outcomes: {len(outcomes)}")

    paths_per_config: dict[str, list[float]] = defaultdict(list)
    fold_indices = list(range(N_FOLDS))
    n_skipped = 0
    n_fitted = 0

    for path_idx, test_set in enumerate(combinations(fold_indices, K_TEST), 1):
        train_set = [i for i in fold_indices if i not in test_set]
        train_rows = [r for i in train_set for r in rows[folds[i][0]:folds[i][1]]]
        test_rows = [r for i in test_set for r in rows[folds[i][0]:folds[i][1]]]
        test_ranges = [fold_time_range(rows, folds[i][0], folds[i][1]) for i in test_set]
        train_purged = purge(train_rows, test_ranges)

        # Refit ISO on (purged) train fold
        iso_curve = fit_iso_curve(train_purged, outcomes)
        if not iso_curve:
            n_skipped += 1
            continue
        n_fitted += 1

        if path_idx <= 3:
            print(f"  path {path_idx} test={test_set}  train: {len(train_rows)}→{len(train_purged)} purged, iso_curve {len(iso_curve)} pts")

        for cfg in GRID:
            test_pnl = replay(test_rows, outcomes, cfg, iso_curve)
            paths_per_config[cfg["label"]].append(test_pnl)

    print(f"\n  Fitted iso curves: {n_fitted}/{n_paths} paths (skipped {n_skipped} for insufficient train data)")

    # Aggregate
    print(f"\n{'config':<35} {'mean':>9} {'std':>8} {'min':>9} {'max':>9} {'P(>0)':>7}")
    print('-' * 82)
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
        print(f"  {r['label']:<33} ${r['mean']:>+7.2f} ${r['std']:>+6.2f} ${r['min']:>+7.2f} ${r['max']:>+7.2f} {r['p_positive']:>6.2%}{sig}")

    OUT.write_text(json.dumps({
        "n_folds": N_FOLDS, "k_test": K_TEST, "embargo_days": EMBARGO_DAYS,
        "n_candidates": len(rows),
        "n_paths_attempted": n_paths,
        "n_paths_with_iso_fit": n_fitted,
        "results": list(results.values()),
    }, indent=2))
    print(f"\nFull: {OUT.name}")
    con.close()


if __name__ == "__main__":
    main()
