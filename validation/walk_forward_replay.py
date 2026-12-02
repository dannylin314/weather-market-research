"""Reconstruct snapshot model_prob using walk-forward calibrators.

For each snapshot S at timestamp T:
  1. Look up market (city, target_date, metric, threshold_f, threshold2_f)
  2. For each model in [gfs, ecmwf, icon, aifs, gem]:
     a. Get most-recent forecast_high_f from forecast_history before T (lead=1)
        OR from historical_forecasts if before forecast_history coverage.
     b. Apply walk-forward bias from data/walk_forward/{date(T)}/bias_v2.json
     c. Compute p(in bucket | corrected_forecast, std) via Gaussian.
  3. Simple-average across models (ensemble weighting skipped for now).
  4. Store as reconstructed_mp in pickle keyed by snapshot id.

Only writes to data/walk_forward/snapshots_replay.pkl, does NOT modify DB.
"""
from __future__ import annotations

import json
import math
import pickle
import sqlite3
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "weather.db"
WF_DIR = ROOT / "data" / "walk_forward"
OUT_PICKLE = WF_DIR / "snapshots_replay.pkl"

MODELS = ["gfs", "ecmwf", "icon", "aifs", "gem"]
MODEL_TO_FULL = {
    "gfs": "gfs_seamless",
    "ecmwf": "ecmwf_ifs025",
    "icon": "icon_seamless",
    "aifs": "ecmwf_aifs025_ensemble",
    "gem": "gem_seamless",
}


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _gaussian_prob(lo: float, hi: float, mean: float, std: float) -> float:
    if std is None or std <= 0:
        std = 1.5
    a = (min(lo, hi) - mean) / std
    b = (max(lo, hi) - mean) / std
    return _norm_cdf(b) - _norm_cdf(a)


def season_for_date(d: date) -> str:
    m = d.month
    if m in (12, 1, 2): return "winter"
    if m in (3, 4, 5): return "spring"
    if m in (6, 7, 8): return "summer"
    return "fall"


def load_walk_forward_bias() -> dict:
    """Load all walk-forward V2 bias files into {date: hybrid_dict}."""
    out = {}
    for d in sorted(WF_DIR.iterdir()):
        if not d.is_dir(): continue
        try:
            D = date.fromisoformat(d.name)
        except Exception:
            continue
        hybrid_path = d / "hybrid.json"
        if hybrid_path.exists():
            out[D] = json.loads(hybrid_path.read_text())
    return out


def get_bias(hybrid: dict, city: str, model_short: str,
              target_date: date) -> float:
    """Lookup bias_f from hybrid (uses V2 cells with V1 fallback)."""
    model_full = MODEL_TO_FULL.get(model_short, model_short)
    season = season_for_date(target_date)
    try:
        cell = hybrid["cities"][city]["models"][model_full]["lead_1d"][season]
        return float(cell["bias_f"])
    except (KeyError, TypeError, ValueError):
        return 0.0


def get_forecast_at_scan(con: sqlite3.Connection, city: str,
                          target_date: str, model_short: str,
                          scan_ts: str) -> tuple[float, float] | None:
    """Get (forecast_high_f, std) closest BEFORE scan_ts for (city, target_date, model, lead=1).

    Falls back to historical_forecasts if no forecast_history row available.
    """
    # forecast_history first (lead=1, observed_at < scan_ts)
    r = con.execute("""
        SELECT mean_high_f, std_high_f FROM forecast_history
        WHERE city_key=? AND target_date=? AND model_id=? AND lead_days=1
          AND observed_at < ?
        ORDER BY observed_at DESC LIMIT 1
    """, (city, target_date, model_short, scan_ts)).fetchone()
    if r and r[0] is not None:
        return float(r[0]), float(r[1] or 1.5)
    # Fallback: historical_forecasts (no scan-time check, snapshot data)
    # Try short model first, then full
    for mid in [model_short, MODEL_TO_FULL.get(model_short, model_short)]:
        r = con.execute("""
            SELECT forecast_high_f, forecast_std_high FROM historical_forecasts
            WHERE city_key=? AND target_date=? AND model_id=? AND lead_days=1
        """, (city, target_date, mid)).fetchone()
        if r and r[0] is not None:
            return float(r[0]), float(r[1] or 1.5)
    return None


def main():
    print("[wf-replay] loading walk-forward bias files...", flush=True)
    wf_bias = load_walk_forward_bias()
    print(f"[wf-replay] loaded {len(wf_bias)} per-day bias files", flush=True)

    con = sqlite3.connect(DB)

    # Get all snapshots with their market metadata, restrict to backtest window
    # Snapshot timestamp from string. Markets from join.
    print("[wf-replay] querying snapshots...", flush=True)
    rows = con.execute("""
        SELECT s.id, s.market_id, s.timestamp, s.model_prob,
               m.city_key, m.target_date, m.threshold_f, m.threshold2_f, m.metric
        FROM snapshots s
        JOIN markets m ON m.market_id = s.market_id
        WHERE s.model_prob IS NOT NULL
          AND s.timestamp >= '2026-05-14'
          AND s.timestamp <= '2026-05-29'
    """).fetchall()
    print(f"[wf-replay] {len(rows):,} snapshots to replay", flush=True)

    # Cache forecast lookups: (city, target_date, model, scan_date_iso) -> (fc, std)
    fc_cache: dict = {}

    out = {}  # snapshot_id -> reconstructed_mp
    n_processed = 0
    n_unchanged = 0
    n_missing_data = 0

    for snap_id, mkt_id, ts_str, orig_mp, city, td, t1, t2, metric in rows:
        n_processed += 1
        if n_processed % 5000 == 0:
            print(f"  {n_processed}/{len(rows)} processed, {n_missing_data} missing forecast data", flush=True)

        # Parse scan timestamp
        try:
            scan_dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            scan_date = scan_dt.date()
        except Exception:
            continue
        # Lookup walk-forward bias for scan_date
        # Use closest available WF date <= scan_date
        avail_dates = [d for d in wf_bias if d <= scan_date]
        if not avail_dates:
            continue
        hybrid = wf_bias[max(avail_dates)]

        # Parse target_date
        try:
            target_dt = date.fromisoformat(td)
        except Exception:
            continue

        # Bucket bounds
        if t2 is not None:
            lo, hi = min(t1, t2), max(t1, t2)
        else:
            lo, hi = t1, t1 + 100  # >=t1 (open-ended top)

        # Compute new per-model probabilities
        model_probs = []
        any_fc = False
        for m_short in MODELS:
            cache_key = (city, td, m_short, scan_date.isoformat())
            if cache_key in fc_cache:
                fc_data = fc_cache[cache_key]
            else:
                fc_data = get_forecast_at_scan(con, city, td, m_short, ts_str)
                fc_cache[cache_key] = fc_data
            if fc_data is None:
                continue
            raw_fc, std = fc_data
            bias = get_bias(hybrid, city, m_short, target_dt)
            corrected = raw_fc + bias
            if metric == "low":
                # For low metric: same bucket logic but uses observed_low; we
                # approximate by treating forecast_high as proxy. Skip for now.
                # TODO: pull forecast_low_f separately
                continue
            p = _gaussian_prob(lo, hi, corrected, std)
            model_probs.append(p)
            any_fc = True
        if not model_probs:
            n_missing_data += 1
            continue

        new_mp = sum(model_probs) / len(model_probs)
        # Clamp to [0.02, 0.95] mirroring the forecast model's probability_in_bin clamp
        new_mp = max(0.02, min(0.95, new_mp))

        # Only track if differs from original (to keep pickle small)
        diff = abs(new_mp - orig_mp)
        if diff > 0.01:
            out[snap_id] = round(new_mp, 4)
        else:
            n_unchanged += 1

    # Save pickle FIRST in case print crashes on unicode
    WF_DIR.mkdir(exist_ok=True)
    with open(OUT_PICKLE, "wb") as f:
        pickle.dump(out, f)
    print(f"[wf-replay] wrote {OUT_PICKLE} ({len(out)} entries)", flush=True)
    print(f"[wf-replay] processed {n_processed}, {n_missing_data} missing fc, "
          f"{n_unchanged} unchanged (delta_mp<0.01), {len(out)} reconstructed", flush=True)


if __name__ == "__main__":
    main()
