"""Tests for the isotonic / NGR calibration layer."""

import json
from datetime import date, timedelta

import pytest

import weather_trader.calibration as cal
import weather_trader.ngr as ngr


@pytest.fixture
def curves(monkeypatch):
    """Install an in-memory calibrator set (bypasses the JSON file)."""
    monkeypatch.setattr(cal, "_cache", {
        "s": {
            "global": [(0.0, 0.2)],
            "by_city": {"nyc": [(0.0, 0.4)]},
            "by_city_lead": {"nyc": {"lead_1d": [(0.0, 0.7)]}},
        }
    })


@pytest.fixture
def identity_ngr(tmp_path, monkeypatch):
    """NGR coefficients with mu = mean and sigma^2 = var for (nyc, today)."""
    path = tmp_path / "ngr_coeffs.json"
    path.write_text(json.dumps({"cells": [
        {"city": "nyc", "lead_label": "today", "a": 0.0, "b": 1.0, "c": 0.0, "d": 1.0, "n_samples": 50},
    ]}))
    monkeypatch.setattr(ngr, "_NGR_PATH", path)
    ngr.reset_cache()
    yield
    ngr.reset_cache()


@pytest.fixture
def no_mode_env(monkeypatch):
    monkeypatch.delenv("CALIBRATION_MODE", raising=False)
    monkeypatch.delenv("USE_NGR", raising=False)


class TestLeadLabel:
    def test_missing_or_bad_input_is_today(self):
        assert cal.lead_label_for_target_date(None) == "today"
        assert cal.lead_label_for_target_date("") == "today"
        assert cal.lead_label_for_target_date("not-a-date") == "today"

    def test_buckets(self):
        today = date.today()
        iso = lambda d: (today + timedelta(days=d)).isoformat()
        assert cal.lead_label_for_target_date(iso(-1)) == "today"
        assert cal.lead_label_for_target_date(iso(0)) == "today"
        assert cal.lead_label_for_target_date(iso(1)) == "lead_1d"
        assert cal.lead_label_for_target_date(iso(2)) == "lead_2d"
        assert cal.lead_label_for_target_date(iso(3)) == "lead_3d"
        assert cal.lead_label_for_target_date(iso(9)) == "lead_3d"


class TestApply:
    def test_step_lookup_uses_largest_anchor_at_or_below(self):
        curve = [(0.0, 0.1), (0.5, 0.6)]
        assert cal._apply(curve, 0.3) == 0.1
        assert cal._apply(curve, 0.5) == 0.6
        assert cal._apply(curve, 0.9) == 0.6

    def test_below_smallest_anchor_returns_first_value(self):
        assert cal._apply([(0.2, 0.1), (0.5, 0.6)], 0.05) == 0.1


class TestIsotonicHierarchy:
    def test_unknown_sleeve_is_identity(self, curves):
        assert cal._isotonic_only("other", 0.33) == 0.33

    def test_global_curve(self, curves):
        assert cal._isotonic_only("s", 0.5) == 0.2
        assert cal._isotonic_only("s", 0.5, city="paris") == 0.2

    def test_city_curve_overrides_global(self, curves):
        assert cal._isotonic_only("s", 0.5, city="nyc") == 0.4

    def test_city_lead_curve_overrides_city(self, curves):
        got = cal._isotonic_only("s", 0.5, city="nyc", target_date="2026-01-01",
                                 lead_label="lead_1d")
        assert got == 0.7

    def test_missing_lead_falls_back_to_city(self, curves):
        got = cal._isotonic_only("s", 0.5, city="nyc", target_date="2026-01-01",
                                 lead_label="lead_2d")
        assert got == 0.4


class TestLoadCalibrators:
    def test_flattens_on_disk_schema(self, tmp_path, monkeypatch):
        path = tmp_path / "emos.json"
        path.write_text(json.dumps({
            "s": {
                "curve": [[0, 0.2]],
                "by_city": {"nyc": {"curve": [[0, 0.4]],
                                    "by_leadtime": {"lead_1d": {"curve": [[0, 0.7]]}}}},
            }
        }))
        monkeypatch.setattr(cal, "_CAL_PATH", path)
        monkeypatch.setattr(cal, "_cache", None)
        loaded = cal._load_calibrators()
        assert loaded["s"]["global"] == [(0.0, 0.2)]
        assert loaded["s"]["by_city"]["nyc"] == [(0.0, 0.4)]
        assert loaded["s"]["by_city_lead"]["nyc"]["lead_1d"] == [(0.0, 0.7)]

    def test_missing_file_gives_empty(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cal, "_CAL_PATH", tmp_path / "nope.json")
        monkeypatch.setattr(cal, "_cache", None)
        assert cal._load_calibrators() == {}
        assert cal._isotonic_only("s", 0.42) == 0.42


class TestNgrPath:
    def test_above(self, identity_ngr):
        p = cal._ngr_only("nyc", "2026-01-01", 70.0, 2.0, 72.0, kind="above", lead_label="today")
        assert p == pytest.approx(0.158655, abs=1e-6)

    def test_below(self, identity_ngr):
        p = cal._ngr_only("nyc", "2026-01-01", 70.0, 2.0, 72.0, kind="below", lead_label="today")
        assert p == pytest.approx(0.841345, abs=1e-6)

    def test_range_is_difference_of_tails(self, identity_ngr):
        # P(68 < T < 72) with mean 70, sigma 2 = Phi(1) - Phi(-1)
        p = cal._ngr_only("nyc", "2026-01-01", 70.0, 2.0, 68.0, hi_f=72.0, kind="range",
                          lead_label="today")
        assert p == pytest.approx(0.682689, abs=1e-6)

    def test_missing_inputs_return_none(self, identity_ngr):
        assert cal._ngr_only(None, "2026-01-01", 70.0, 2.0, 72.0) is None
        assert cal._ngr_only("nyc", "2026-01-01", None, 2.0, 72.0, lead_label="today") is None
        assert cal._ngr_only("nyc", "2026-01-01", 70.0, None, 72.0, lead_label="today") is None

    def test_no_coefficients_returns_none(self, identity_ngr):
        assert cal._ngr_only("paris", "2026-01-01", 70.0, 2.0, 72.0, lead_label="today") is None


class TestModeSelection:
    ARGS = dict(city="nyc", target_date="2026-01-01", forecast_center_f=70.0,
                forecast_std_f=2.0, threshold_f=72.0, kind="above", lead_label="today")

    def test_default_uses_isotonic_but_reports_both(self, curves, identity_ngr, no_mode_env):
        used, iso, ngr_p = cal.calibrate_breakdown("s", 0.5, **self.ARGS)
        assert iso == 0.4                      # city curve (no "today" lead curve)
        assert ngr_p == pytest.approx(0.158655, abs=1e-6)
        assert used == iso

    def test_raw_mode_bypasses_calibration(self, curves, identity_ngr, no_mode_env, monkeypatch):
        monkeypatch.setenv("CALIBRATION_MODE", "raw")
        used, iso, _ = cal.calibrate_breakdown("s", 0.5, **self.ARGS)
        assert used == 0.5
        assert iso == 0.4

    def test_ngr_mode(self, curves, identity_ngr, no_mode_env, monkeypatch):
        monkeypatch.setenv("CALIBRATION_MODE", "ngr")
        used, _, ngr_p = cal.calibrate_breakdown("s", 0.5, **self.ARGS)
        assert used == ngr_p

    def test_ngr_mode_falls_back_to_iso_without_coefficients(self, curves, identity_ngr,
                                                              no_mode_env, monkeypatch):
        monkeypatch.setenv("CALIBRATION_MODE", "ngr")
        args = dict(self.ARGS, city="paris")
        used, iso, ngr_p = cal.calibrate_breakdown("s", 0.5, **args)
        assert ngr_p is None
        assert used == iso == 0.2

    def test_legacy_use_ngr_flag(self, curves, identity_ngr, no_mode_env, monkeypatch):
        monkeypatch.setenv("USE_NGR", "1")
        used, _, ngr_p = cal.calibrate_breakdown("s", 0.5, **self.ARGS)
        assert used == ngr_p

    def test_calibrate_returns_used_value(self, curves, identity_ngr, no_mode_env):
        assert cal.calibrate("s", 0.5, **self.ARGS) == 0.4
