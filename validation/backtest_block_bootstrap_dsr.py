"""Block-bootstrap CIs + Deflated Sharpe Ratio for config sweeps.

Two improvements to grid_search's existing fold-bootstrap:

1. **Block bootstrap** — resamples *contiguous time blocks* not individual
   trades. Preserves autocorrelation (a winning streak today is correlated
   with one tomorrow because both depend on the same regime). Standard
   bootstrap underestimates variance for time-series data.
   Block size = sqrt(n) per Politis-Romano 1994.

2. **Deflated Sharpe Ratio** (Bailey & López de Prado 2014) — corrects the
   observed Sharpe for multiple-comparison inflation when you've tested N
   variants. The "best" Sharpe of N configs is biased upward; DSR adjusts
   for that and yields the probability the true Sharpe exceeds zero.

   Formula:
     z = (SR_obs - SR_threshold) * sqrt(T - 1) / sqrt(1 - g3*SR_obs + g4*SR_obs^2/4)
     where SR_threshold ≈ E[max SR | N configs, true SR=0]
                       ≈ sqrt(2 ln N) - 0.5772/sqrt(2 ln N)  (Bailey 2014 eq.4)

Inputs: candidates table (settled outcomes via outcome map) + a config grid
defined inline. Replays each config, computes per-day PnL series, runs both
analyses.

Outputs JSON to data/dsr_results.json.
"""
from __future__ import annotations

import json
import math
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "weather.db"
OUT = ROOT / "data" / "dsr_results.json"
sys.path.insert(0, str(ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Use NEW NGR coeffs (the merged production file)
import weather_trader.ngr as ngrmod
ngrmod._NGR_PATH = ROOT / "data" / "ngr_coeffs.json"
ngrmod._NGR_LOW_PATH = ROOT / "data" / "ngr_coeffs_low.json"
ngrmod.reset_cache()
from weather_trader.ngr import ngr_prob_above

BET_SIZE = 10.0
N_REPS = 500   # bootstrap replicates
SEED = 42


# Config grid: minimal, focused on threshold + calibrator + max_yes
GRID = []
for cal in ("iso", "ngr"):
    for thr in (0.05, 0.08, 0.10, 0.12, 0.15, 0.20):
        for max_yes in (0.70, 1.00):
            GRID.append({"calibrator": cal, "threshold": thr, "max_yes": max_yes,
                         "label": f"{cal}/thr{thr:.2f}/myes{max_yes}"})


def build_outcome_map(con, since: str) -> dict:
    out = {}
    for r in con.execute(
        "SELECT market_id, direction, pnl FROM orders WHERE pnl IS NOT NULL AND status='filled' AND settled_at >= ?",
        (since,),
    ):
        mid, direction, pnl = r
        if mid in out or pnl is None: continue
        if direction == "no":   out[mid] = "NO_WIN" if pnl > 0 else "YES_WIN"
        elif direction == "yes": out[mid] = "YES_WIN" if pnl > 0 else "NO_WIN"
    return out


def replay_config(rows, outcomes, cfg):
    """Run one config across all candidates. Returns per-day PnL series + stats."""
    seen = set()
    by_day: dict[str, float] = defaultdict(float)
    n_fires = 0
    n_wins = 0
    for r in rows:
        cal_field = "cal_prob_iso" if cfg["calibrator"] == "iso" else None
        cal = r.get(cal_field) if cal_field else None
        if cfg["calibrator"] == "ngr":
            # Compute fresh NGR from coefs
            if r["forecast_center_f"] is None or r["forecast_std_f"] is None or r["threshold_f"] is None:
                continue
            cal = ngr_prob_above(r["city_key"], r["lead_label"],
                                  r["forecast_center_f"], r["forecast_std_f"] ** 2,
                                  r["threshold_f"], metric="high")
        if cal is None: continue
        yp = r["yes_price"]
        if yp - cal < cfg["threshold"]: continue
        if yp > cfg["max_yes"]: continue
        if r["market_id"] in seen: continue
        seen.add(r["market_id"])
        n_fires += 1
        outcome = outcomes.get(r["market_id"])
        if outcome is None: continue
        no_price = 1 - yp
        if no_price <= 0 or no_price >= 1: continue
        shares = BET_SIZE / no_price
        pnl = shares * (1 - no_price) if outcome == "NO_WIN" else -BET_SIZE
        by_day[r["created_at"][:10]] += pnl
        if pnl > 0: n_wins += 1
    return {
        "n_fires": n_fires, "n_wins": n_wins,
        "daily_pnl": dict(by_day),
        "total_pnl": sum(by_day.values()),
    }


def block_bootstrap(daily_series: list[float], n_reps: int = N_REPS,
                    block_size: int | None = None) -> dict:
    """Block bootstrap CI on cumulative PnL.

    Resamples contiguous blocks (not individual days) to preserve any
    autocorrelation between adjacent days (e.g., regime persistence).
    Block size defaults to sqrt(n) per Politis & Romano 1994.
    """
    n = len(daily_series)
    if n < 3:
        return {"n_days": n, "ci_low": None, "ci_high": None,
                "median": None, "block_size": None}
    if block_size is None:
        block_size = max(2, int(round(math.sqrt(n))))

    rng = random.Random(SEED)
    sums = []
    n_blocks = max(1, math.ceil(n / block_size))
    for _ in range(n_reps):
        # Pick n_blocks random starts (with replacement) and concat
        boot = []
        for _b in range(n_blocks):
            start = rng.randrange(0, n)
            for i in range(block_size):
                boot.append(daily_series[(start + i) % n])
                if len(boot) >= n: break
            if len(boot) >= n: break
        sums.append(sum(boot[:n]))

    sums.sort()
    return {
        "n_days": n,
        "block_size": block_size,
        "n_reps": n_reps,
        "ci_low": round(sums[int(n_reps * 0.025)], 2),
        "median": round(sums[n_reps // 2], 2),
        "ci_high": round(sums[int(n_reps * 0.975)], 2),
        "mean": round(sum(sums) / n_reps, 2),
    }


def sharpe(daily_series: list[float]) -> float:
    """Daily Sharpe (mean / std). Annualized later if needed."""
    if len(daily_series) < 2: return 0.0
    mean = sum(daily_series) / len(daily_series)
    var = sum((x - mean) ** 2 for x in daily_series) / (len(daily_series) - 1)
    sd = math.sqrt(var)
    return mean / sd if sd > 0 else 0.0


def deflated_sharpe(sr_obs: float, n_configs: int, n_days: int,
                    skew: float = 0.0, kurt: float = 3.0) -> dict:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio.

    Returns p-value for H0: true Sharpe = 0, after adjusting for the
    multiple-comparison inflation of picking the best of N configs.

    skew, kurt = sample moments of the daily PnL series. Defaults assume
    Gaussian (skew=0, kurt=3) — overstates DSR if returns are leptokurtic.
    """
    if n_configs < 2 or n_days < 3:
        return {"sr_obs": round(sr_obs, 4), "sr_threshold": None,
                "dsr_z": None, "dsr_p": None}

    # Expected max Sharpe under H0 (true SR=0) over N independent trials
    em_const = 0.5772  # Euler-Mascheroni
    log_n = math.log(n_configs)
    sr_threshold = (math.sqrt(2 * log_n)
                    - em_const / math.sqrt(2 * log_n))

    # Variance of SR estimator (accounts for higher moments per Bailey eq.5)
    # Var[SR] ≈ (1 - skew*SR + (kurt-1)/4 * SR^2) / (T-1)
    excess_kurt = kurt - 3.0
    var_factor = 1.0 - skew * sr_obs + ((excess_kurt + 2.0) / 4.0) * sr_obs ** 2
    if var_factor <= 0: var_factor = 0.001  # safety
    se = math.sqrt(var_factor / (n_days - 1))

    z = (sr_obs - sr_threshold) / se if se > 0 else 0.0
    # P(SR_true > 0 | observed) — one-sided
    # Use erf approximation for normal CDF
    p_value = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return {
        "sr_obs": round(sr_obs, 4),
        "sr_threshold": round(sr_threshold, 4),
        "dsr_z": round(z, 4),
        "dsr_p": round(p_value, 4),
        "var_factor": round(var_factor, 4),
    }


def moments(series: list[float]) -> tuple:
    """Sample skew and kurtosis."""
    n = len(series)
    if n < 4: return (0.0, 3.0)
    mean = sum(series) / n
    m2 = sum((x - mean) ** 2 for x in series) / n
    if m2 <= 0: return (0.0, 3.0)
    m3 = sum((x - mean) ** 3 for x in series) / n
    m4 = sum((x - mean) ** 4 for x in series) / n
    return (m3 / m2 ** 1.5, m4 / m2 ** 2)


def main():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    SINCE = "2026-05-04"
    UNTIL = "2027-01-01"
    outcomes = build_outcome_map(con, SINCE)
    rows = list(con.execute(
        """SELECT market_id, city_key, lead_label, yes_price, cal_prob_iso,
                  forecast_center_f, forecast_std_f, threshold_f, created_at
           FROM candidates WHERE sleeve='no_overlay' AND created_at >= ? AND created_at < ?
             AND cal_prob_iso IS NOT NULL AND yes_price IS NOT NULL""",
        (SINCE, UNTIL)).fetchall())
    rows = [dict(r) for r in rows]
    print(f"candidates: {len(rows)}  outcomes: {len(outcomes)}  configs: {len(GRID)}")

    results = []
    for cfg in GRID:
        rep = replay_config(rows, outcomes, cfg)
        if not rep["daily_pnl"]:
            results.append({**cfg, "n_fires": rep["n_fires"], "skipped": True})
            continue
        days = sorted(rep["daily_pnl"].keys())
        series = [rep["daily_pnl"][d] for d in days]
        bs = block_bootstrap(series)
        sr = sharpe(series)
        sk, ku = moments(series)
        dsr = deflated_sharpe(sr, len(GRID), len(series), skew=sk, kurt=ku)
        results.append({
            **cfg, "n_fires": rep["n_fires"], "n_wins": rep["n_wins"],
            "wr": round(100 * rep["n_wins"] / rep["n_fires"], 1) if rep["n_fires"] else 0,
            "total_pnl": round(rep["total_pnl"], 2),
            "n_days": len(series),
            "block_bootstrap": bs,
            "sharpe": round(sr, 4),
            "deflated_sharpe": dsr,
        })

    # Print tabular
    print(f"\n{'config':<28} {'n':>5} {'WR':>5} {'PnL':>9} {'BS_CI':<22} {'SR':>7} {'DSR_p':>7}")
    for r in sorted(results, key=lambda x: -x.get("total_pnl", -1e9)):
        if r.get("skipped"):
            print(f"  {r['label']:<26} {r['n_fires']:>5} (no fires)")
            continue
        bs = r["block_bootstrap"]
        ci = f"[{bs['ci_low']:>+6.0f}, {bs['ci_high']:>+6.0f}]"
        dsr_p = r['deflated_sharpe']['dsr_p']
        sig = " ✓" if dsr_p and dsr_p > 0.95 else ""
        print(f"  {r['label']:<26} {r['n_fires']:>5} {r['wr']:>4.0f}% ${r['total_pnl']:>+7.0f} {ci:<22} {r['sharpe']:>+6.2f} {dsr_p or 0:>6.3f}{sig}")

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nFull results written to {OUT.name}")
    con.close()


if __name__ == "__main__":
    main()
