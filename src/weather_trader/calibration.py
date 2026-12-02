"""EMOS-light: per-sleeve isotonic calibration of model_prob.

Loads `data/emos_calibrators.json` (built by a fitting script that is not part of this copy) and
applies a calibration curve to a raw model_prob before strategy-level edge
computation.

Calibration hierarchy:
  1. Per-(sleeve, city, leadtime) curve, when samples allow.
  2. Per-(sleeve, city) curve.
  3. Per-sleeve global curve.
  4. Identity (return raw_prob unchanged).

Why per-sleeve: the strategies select buckets in different ways (ladder buys
peak, no_overlay buys NO on tail, tail_snipe buys cheap asymmetric), so the
same raw model_prob means different things for each.

Why per-city: a globally-fitted curve over-corrects cities whose forecasts
are actually well-calibrated. Diagnosed 2026-04-28: for NYC the global
no_overlay curve was tempering raw mp 0.86 → cal ~0.5 with YES priced at 0.7,
but YES was actually winning ~70%.

Why per-leadtime: forecast skill drops sharply with horizon. Same model_prob
at T-0 (today) and T-2 (lead_2d) imply very different empirical win rates.
Added 2026-04-30.

Built 2026-04-26 (per-sleeve global). Per-city override added 2026-04-29.
Per-(city, leadtime) added 2026-04-30.
"""

from __future__ import annotations

import json
import logging
from datetime import date as _date
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

import os as _os
# Allow override via env var so grid/backtest can swap in a clean pre-window
# calibrator (e.g. emos_calibrators_pre_2026-05-13.json) without overwriting
# the default nightly-refit file. See docs/AUDIT_DATA_INTEGRITY.md #7 (2026-05-27).
_CAL_FILE = _os.environ.get("EMOS_CALIBRATORS_FILE", "emos_calibrators.json")
_CAL_PATH = Path(__file__).resolve().parents[2] / "data" / _CAL_FILE

# Cache shape: {sleeve: {"global": curve,
#                         "by_city": {city: curve},
#                         "by_city_lead": {city: {lead_label: curve}}}}
_cache: Optional[dict[str, dict]] = None


def lead_label_for_target_date(target_date_str: Optional[str]) -> str:
    """Map a forecast target_date (ISO string) to lead-time bucket.

    Buckets: today / lead_1d / lead_2d / lead_3d. Anything past lead_3d
    collapses to lead_3d. Falls back to 'today' on parse failure.
    """
    if not target_date_str:
        return "today"
    try:
        td = _date.fromisoformat(str(target_date_str))
    except Exception:
        return "today"
    delta = (td - _date.today()).days
    if delta <= 0:
        return "today"
    if delta == 1:
        return "lead_1d"
    if delta == 2:
        return "lead_2d"
    return "lead_3d"


def _load_calibrators() -> dict[str, dict]:
    """Load per-sleeve curves + per-city + per-(city, leadtime) overrides.

    Returns {} on missing file. On-disk schema (from fit_emos.py):
        {sleeve: {curve, by_city: {city: {curve, by_leadtime: {lead: {curve}}}}}}
    Flattened to:
        {sleeve: {global, by_city: {city: curve}, by_city_lead: {city: {lead: curve}}}}
    """
    global _cache
    if _cache is not None:
        return _cache
    try:
        data = json.loads(_CAL_PATH.read_text())
    except FileNotFoundError:
        _cache = {}
        return _cache

    out: dict[str, dict] = {}
    city_count = 0
    lead_count = 0
    for sleeve, payload in data.items():
        if not isinstance(payload, dict):
            continue
        sleeve_entry: dict = {"global": None, "by_city": {}, "by_city_lead": {}}
        curve = payload.get("curve")
        if curve:
            sleeve_entry["global"] = [(float(p[0]), float(p[1])) for p in curve]
        for city, cpayload in (payload.get("by_city") or {}).items():
            if not isinstance(cpayload, dict):
                continue
            ccurve = cpayload.get("curve")
            if ccurve:
                sleeve_entry["by_city"][city] = [
                    (float(p[0]), float(p[1])) for p in ccurve
                ]
                city_count += 1
            lead_map = cpayload.get("by_leadtime") or {}
            city_leads: dict[str, list] = {}
            for lead, lpayload in lead_map.items():
                lcurve = lpayload.get("curve") if isinstance(lpayload, dict) else None
                if lcurve:
                    city_leads[lead] = [
                        (float(p[0]), float(p[1])) for p in lcurve
                    ]
                    lead_count += 1
            if city_leads:
                sleeve_entry["by_city_lead"][city] = city_leads
        out[sleeve] = sleeve_entry

    _cache = out
    log.info(
        "Loaded EMOS calibrators: %d sleeves, %d per-city, %d per-(city,leadtime) from %s",
        len(out), city_count, lead_count, _CAL_PATH.name,
    )
    return _cache


def _apply(curve: list[tuple[float, float]], raw_prob: float) -> float:
    """Step interpolation: largest anchor <= raw_prob. Below smallest, return first value."""
    for anchor, value in reversed(curve):
        if anchor <= raw_prob:
            return value
    return curve[0][1]


def _isotonic_only(
    sleeve: str,
    raw_prob: float,
    city: Optional[str] = None,
    target_date: Optional[str] = None,
    lead_label: Optional[str] = None,
) -> float:
    """Pure isotonic path (no NGR). Hierarchy: (sleeve,city,lead) → (sleeve,city) → sleeve global → raw.

    `lead_label`, when given, overrides the now-relative lead computation —
    needed by backtests that replay historical target_dates (which would all
    collapse to "today" under lead_label_for_target_date).
    """
    sleeve_entry = _load_calibrators().get(sleeve)
    if not sleeve_entry:
        return raw_prob
    if city and target_date:
        lead = lead_label or lead_label_for_target_date(target_date)
        city_lead_curves = sleeve_entry["by_city_lead"].get(city) or {}
        lcurve = city_lead_curves.get(lead)
        if lcurve:
            return _apply(lcurve, raw_prob)
    if city:
        city_curve = sleeve_entry["by_city"].get(city)
        if city_curve:
            return _apply(city_curve, raw_prob)
    global_curve = sleeve_entry["global"]
    if global_curve:
        return _apply(global_curve, raw_prob)
    return raw_prob


def _ngr_only(
    city: Optional[str],
    target_date: Optional[str],
    forecast_center_f: Optional[float],
    forecast_std_f: Optional[float],
    threshold_f: Optional[float],
    metric: str = "high",
    hi_f: Optional[float] = None,
    kind: str = "above",
    lead_label: Optional[str] = None,
) -> Optional[float]:
    """Pure NGR path — returns calibrated P(YES wins) for the bucket.

    YES semantics depend on `kind`:
      - "range":  YES = lo_f <= temp < hi_f   -> P(>lo) - P(>hi)
      - "above":  YES = temp > threshold       -> P(>threshold)
      - "below":  YES = temp < threshold       -> P(<=threshold)

    Pre-2026-05-14 bug: this always returned ngr_prob_above(threshold_f),
    which is only correct for kind="above". For "range" buckets it
    overcounted (missed the -P(>hi) term); for "below" it was inverted.
    With USE_NGR=1 this miscalibrated value was used directly.

    Returns None if any input missing or coeffs unavailable.
    """
    if not (city and target_date
            and forecast_center_f is not None
            and forecast_std_f is not None
            and threshold_f is not None):
        return None
    try:
        from weather_trader.ngr import ngr_prob_above, ngr_prob_below
        lead = lead_label or lead_label_for_target_date(target_date)
        mean = float(forecast_center_f)
        var = float(forecast_std_f) ** 2
        lo = float(threshold_f)

        if kind == "range" and hi_f is not None:
            p_above_lo = ngr_prob_above(city, lead, mean, var, lo, metric=metric)
            p_above_hi = ngr_prob_above(city, lead, mean, var, float(hi_f), metric=metric)
            if p_above_lo is None or p_above_hi is None:
                return None
            ngr_p = p_above_lo - p_above_hi
        elif kind == "below":
            ngr_p = ngr_prob_below(city, lead, mean, var, lo, metric=metric)
        else:  # "above" (or "range" missing hi_f — degrade gracefully)
            ngr_p = ngr_prob_above(city, lead, mean, var, lo, metric=metric)

        if ngr_p is None:
            return None
        return max(0.0, min(1.0, ngr_p))
    except Exception:
        return None


def calibrate_breakdown(
    sleeve: str,
    raw_prob: float,
    city: Optional[str] = None,
    target_date: Optional[str] = None,
    forecast_center_f: Optional[float] = None,
    forecast_std_f: Optional[float] = None,
    threshold_f: Optional[float] = None,
    metric: str = "high",
    hi_f: Optional[float] = None,
    kind: str = "above",
    lead_label: Optional[str] = None,
) -> tuple[float, float, Optional[float]]:
    """Compute (used, iso, ngr) for shadow-logging.

    `used` = whatever calibrate() would have returned (NGR if env-gated, else iso).
    `iso` = isotonic-only result (always present).
    `ngr` = NGR-only result, or None if coeffs/inputs missing.

    Both are computed every call so candidates table can record both for
    head-to-head Brier analysis without changing behavior.

    `hi_f` + `kind` make the NGR path bucket-aware — required for correct
    P(YES) on range and below buckets (see _ngr_only docstring).
    `lead_label` overrides now-relative lead computation (for backtests).

    `used` selection (priority order):
      1. CALIBRATION_MODE env: "raw" | "iso" | "ngr" — explicit override.
         "raw" bypasses calibration entirely (= raw_prob unchanged).
      2. legacy USE_NGR env: ngr if set, else iso.
    iso/ngr are ALWAYS computed regardless, for shadow-logging.

    2026-05-14: CALIBRATION_MODE=raw added after a Brier/LogLoss validation
    on n=872 settled markets showed RAW beats both iso and ngr
    decisively — including through the 5/12-5/14 regime miss.
    """
    iso = _isotonic_only(sleeve, raw_prob, city, target_date, lead_label=lead_label)
    ngr = _ngr_only(city, target_date, forecast_center_f, forecast_std_f,
                    threshold_f, metric, hi_f=hi_f, kind=kind, lead_label=lead_label)
    import os
    calib_mode = os.environ.get("CALIBRATION_MODE", "").lower()
    if calib_mode == "raw":
        used = raw_prob
    elif calib_mode == "iso":
        used = iso
    elif calib_mode == "ngr":
        used = ngr if ngr is not None else iso
    else:
        use_ngr = os.environ.get("USE_NGR", "").lower() in ("1", "true", "yes")
        used = ngr if (use_ngr and ngr is not None) else iso
    return used, iso, ngr


def calibrate(
    sleeve: str,
    raw_prob: float,
    city: Optional[str] = None,
    target_date: Optional[str] = None,
    forecast_center_f: Optional[float] = None,
    forecast_std_f: Optional[float] = None,
    threshold_f: Optional[float] = None,
    metric: str = "high",
    hi_f: Optional[float] = None,
    kind: str = "above",
    lead_label: Optional[str] = None,
) -> float:
    """Backwards-compatible wrapper. Returns just the `used` value."""
    used, _, _ = calibrate_breakdown(
        sleeve, raw_prob, city=city, target_date=target_date,
        forecast_center_f=forecast_center_f, forecast_std_f=forecast_std_f,
        threshold_f=threshold_f, metric=metric, hi_f=hi_f, kind=kind,
        lead_label=lead_label,
    )
    return used
