#!/usr/bin/env python3
"""Fit NGR (Non-homogeneous Gaussian Regression) EMOS coefficients per
(city, lead_label) from settled binary outcomes.

Standard EMOS wants (forecast_mean, forecast_var, actual_temp) tuples and
fits via CRPS minimization. We only have binary outcomes (won/lost on a
threshold) — so we maximize the log-likelihood of those outcomes under

    mu(x)    = a + b * x          where x = ensemble_mean
    sigma(s) = sqrt(c + d * s^2)  where s = ensemble_std
    p_pred   = 1 - Phi((threshold - mu) / sigma)
    L        = sum [ y * log(p) + (1 - y) * log(1 - p) ]

(Probit-like regression with NGR variance link.) The recorded order direction
matters: if direction='no', the fitted p_pred is for YES, and the actual
binary outcome y is "YES won" not "trade won" — see `_outcome_yes` below.

Output: data/ngr_coeffs.json with one entry per (city, lead) cell where
n_samples >= --min-samples (default 40).

Usage:
    python validation/fit_ngr.py --min-samples 40
    python validation/fit_ngr.py --db data/weather.db --out data/ngr_coeffs.json

The database it reads is not published with this copy.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

# Optional numpy/scipy — fallback to pure-Python optimizer if missing.
try:
    import numpy as np
    from scipy.optimize import minimize
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = PROJECT_ROOT / "data" / "weather.db"
DEFAULT_OUT = PROJECT_ROOT / "data" / "ngr_coeffs.json"

log = logging.getLogger("fit_ngr")


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _outcome_yes(direction: str, won: int) -> int:
    """Map (trade direction, trade-won flag) back to YES side outcome.

    NO trade won -> YES side lost -> y=0
    NO trade lost -> YES side won -> y=1
    YES trade won -> y=1; YES trade lost -> y=0.
    """
    d = (direction or "").lower()
    if d in ("no", "below", "down"):
        return 0 if won else 1
    return 1 if won else 0


def _negloglik(params, means, stds2, thrs, y):
    """Negative log-likelihood for one (city, lead) cell."""
    a, b, c, d = params
    n = len(means)
    nll = 0.0
    eps = 1e-9
    for i in range(n):
        mu = a + b * means[i]
        sig2 = c + d * stds2[i]
        if sig2 < 1e-6:
            return 1e9  # reject degenerate fits
        sigma = sig2 ** 0.5
        z = (thrs[i] - mu) / sigma
        p_yes = 1.0 - _phi(z)
        p_yes = min(max(p_yes, eps), 1.0 - eps)
        nll -= y[i] * math.log(p_yes) + (1 - y[i]) * math.log(1.0 - p_yes)
    return nll


def fit_cell(rows, label: str) -> dict | None:
    """Fit NGR (a,b,c,d) for one (city, lead) cell."""
    if not _HAVE_SCIPY:
        log.error("scipy not available — install numpy/scipy or use isotonic only")
        return None

    means = np.array([r[0] for r in rows], dtype=float)
    stds2 = np.array([r[1] ** 2 if r[1] else 1.0 for r in rows], dtype=float)
    thrs = np.array([r[2] for r in rows], dtype=float)
    y = np.array([r[3] for r in rows], dtype=float)

    # Initial guess: mu = ensemble_mean (a=0, b=1); sigma^2 = ensemble_var (c=0, d=1).
    x0 = np.array([0.0, 1.0, 0.0, 1.0])

    # Bounds: a small, b around 1, c >= 0, d >= 0.
    bounds = [(-20.0, 20.0), (0.1, 3.0), (0.0, 100.0), (0.0, 5.0)]

    try:
        res = minimize(
            lambda p: _negloglik(p, means, stds2, thrs, y),
            x0, method="L-BFGS-B", bounds=bounds,
        )
    except Exception as exc:
        log.warning("[%s] fit failed: %s", label, exc)
        return None
    if not res.success:
        log.warning("[%s] fit did not converge: %s", label, res.message)

    a, b, c, d = res.x
    return {
        "a": float(round(a, 4)),
        "b": float(round(b, 4)),
        "c": float(round(c, 4)),
        "d": float(round(d, 4)),
        "n_samples": int(len(rows)),
        "neg_log_lik": float(round(res.fun, 3)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--min-samples", type=int, default=40,
                    help="min samples per (city, lead) cell to fit")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if not _HAVE_SCIPY:
        log.error("This script requires numpy + scipy. pip install numpy scipy")
        return

    con = sqlite3.connect(args.db)
    c = con.cursor()
    rows = c.execute(
        """SELECT city_key, lead_label, forecast_center_f, forecast_std_f,
                  threshold_f, direction, CASE WHEN pnl>0 THEN 1 ELSE 0 END
           FROM orders
           WHERE settled_at IS NOT NULL AND status='filled'
             AND forecast_center_f IS NOT NULL
             AND forecast_std_f IS NOT NULL
             AND threshold_f IS NOT NULL
             AND lead_label IS NOT NULL"""
    ).fetchall()
    con.close()

    by_cell: dict[tuple[str, str], list] = defaultdict(list)
    for city, lead, fc_mean, fc_std, thr, direction, won in rows:
        if fc_mean is None or fc_std is None or thr is None:
            continue
        y = _outcome_yes(direction, int(won))
        by_cell[(city, lead)].append((float(fc_mean), float(fc_std), float(thr), y))

    cells_fit: list[dict] = []
    for (city, lead), data in sorted(by_cell.items()):
        if len(data) < args.min_samples:
            log.info("[%s/%s] n=%d < min=%d, skipping",
                     city, lead, len(data), args.min_samples)
            continue
        coeff = fit_cell(data, f"{city}/{lead}")
        if not coeff:
            continue
        log.info("[%s/%s] n=%d  a=%.3f b=%.3f c=%.3f d=%.3f  nll=%.2f",
                 city, lead, coeff["n_samples"], coeff["a"], coeff["b"],
                 coeff["c"], coeff["d"], coeff["neg_log_lik"])
        cells_fit.append({
            "city": city,
            "lead_label": lead,
            **coeff,
        })

    output = {
        "computed_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "min_samples": args.min_samples,
        "n_cells": len(cells_fit),
        "n_total_samples": sum(c["n_samples"] for c in cells_fit),
        "cells": cells_fit,
    }
    # Safety: never overwrite an existing fit with FEWER cells. Operational
    # fit (this script) reads orders table and may yield 0 cells when no
    # settled orders have the new schema columns yet — without this guard
    # the nightly cron would clobber a 30-cell backfill with an empty file.
    if args.out.exists():
        try:
            existing = json.loads(args.out.read_text())
            existing_n = existing.get("n_cells", 0)
            if existing_n > len(cells_fit):
                log.warning(
                    "Refusing to overwrite %s: existing has %d cells, this run produced %d. "
                    "Regenerate from historical data instead.",
                    args.out, existing_n, len(cells_fit),
                )
                return
        except Exception:
            pass
    args.out.write_text(json.dumps(output, indent=2))
    log.info("wrote %s — %d cells, %d samples total",
             args.out, len(cells_fit), output["n_total_samples"])


if __name__ == "__main__":
    main()
