"""NGR (Non-homogeneous Gaussian Regression) EMOS calibration.

Replaces (or augments) the isotonic calibrator in `calibration.py` with a
parametric Gaussian model of the predictive distribution:

    mu_pred    = a + b * ensemble_mean
    sigma_pred = sqrt( max(c + d * ensemble_var, eps) )
    P(T > thr) = 1 - Phi((thr - mu_pred) / sigma_pred)

Coefficients (a, b, c, d) are fit per-(city, lead_label) by maximum likelihood
on observed binary outcomes — see `validation/fit_ngr.py`. When no coefficients
exist for a (city, lead) cell, the function returns None so callers can fall
back to the isotonic curve.

Default: disabled until coefficients are fit and validated. Toggle via
`config.model.use_ngr`.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

_NGR_PATH = Path(__file__).resolve().parents[2] / "data" / "ngr_coeffs.json"
_NGR_LOW_PATH = Path(__file__).resolve().parents[2] / "data" / "ngr_coeffs_low.json"

# Cache per metric. {(city, lead_label): {"a": .., "b": .., ...}}
_cache: dict[str, dict[tuple[str, str], dict]] = {}
_cache_ts: dict[str, float] = {}  # monotonic time of last load per metric
# TTL: reload coeffs from disk every hour so refits are picked up without a
# process restart. Was previously load-once-cache-forever. Added 2026-05-10.
_CACHE_TTL_SEC = 3600.0


def _load_coeffs_for(metric: str) -> dict[tuple[str, str], dict]:
    """Load fitted NGR coefficients for a metric. Returns {} on missing file.

    metric='high' → data/ngr_coeffs.json
    metric='low'  → data/ngr_coeffs_low.json

    Cached for _CACHE_TTL_SEC (1h). Stale cache silently triggers reload —
    callers don't need to think about freshness.
    """
    import time
    now = time.monotonic()
    if metric in _cache and (now - _cache_ts.get(metric, 0)) < _CACHE_TTL_SEC:
        return _cache[metric]
    path = _NGR_LOW_PATH if metric == "low" else _NGR_PATH
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        _cache[metric] = {}
        return _cache[metric]
    except Exception as exc:
        log.warning("%s load failed: %s", path.name, exc)
        _cache[metric] = {}
        return _cache[metric]

    out: dict[tuple[str, str], dict] = {}
    for entry in data.get("cells", []):
        city = entry.get("city")
        lead = entry.get("lead_label")
        if not city or not lead:
            continue
        out[(city, lead)] = {
            "a": float(entry["a"]),
            "b": float(entry["b"]),
            "c": float(entry["c"]),
            "d": float(entry["d"]),
            "n": int(entry.get("n_samples", 0)),
        }
    _cache[metric] = out
    _cache_ts[metric] = now
    log.info("Loaded NGR coeffs (metric=%s): %d (city, lead) cells from %s",
             metric, len(out), path.name)
    return out


def _load_coeffs() -> dict[tuple[str, str], dict]:
    """Backward-compat: return high-temp coeffs (legacy single-metric callers)."""
    return _load_coeffs_for("high")


def _phi_cdf(z: float) -> float:
    """Standard normal CDF via erf — pure Python, no numpy needed."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def ngr_prob_above(
    city: str,
    lead_label: str,
    ensemble_mean: float,
    ensemble_var: float,
    threshold: float,
    metric: str = "high",
) -> Optional[float]:
    """Compute calibrated P(temp > threshold) via NGR.

    metric='high' uses high-temp coefficients; metric='low' uses low-temp.
    Returns None if no coefficients exist for (city, lead_label) under the
    requested metric, or if the fitted sigma collapses. Caller should fall
    back to isotonic calibration in that case.
    """
    coeffs = _load_coeffs_for(metric).get((city, lead_label))
    if not coeffs:
        return None
    mu = coeffs["a"] + coeffs["b"] * ensemble_mean
    sig2 = coeffs["c"] + coeffs["d"] * max(ensemble_var, 0.0)
    if sig2 <= 1e-6:
        return None
    sigma = math.sqrt(sig2)
    z = (threshold - mu) / sigma
    return 1.0 - _phi_cdf(z)


def ngr_prob_below(
    city: str,
    lead_label: str,
    ensemble_mean: float,
    ensemble_var: float,
    threshold: float,
    metric: str = "high",
) -> Optional[float]:
    """Compute calibrated P(temp <= threshold)."""
    p_above = ngr_prob_above(city, lead_label, ensemble_mean, ensemble_var,
                              threshold, metric=metric)
    return None if p_above is None else 1.0 - p_above


def reset_cache() -> None:
    """Drop the in-process coeffs cache. Used by hot-reload paths and tests."""
    _cache.clear()
    _cache_ts.clear()
