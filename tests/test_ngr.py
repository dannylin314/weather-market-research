"""Tests for the NGR predictive-probability functions."""

import json

import pytest

import weather_trader.ngr as ngr


def _write_coeffs(path, cells):
    path.write_text(json.dumps({"cells": cells}))


@pytest.fixture
def coeffs(tmp_path, monkeypatch):
    """Point the module at temporary coefficient files and clear its cache."""
    high = tmp_path / "ngr_coeffs.json"
    low = tmp_path / "ngr_coeffs_low.json"
    _write_coeffs(high, [
        # identity cell: mu = mean, sigma^2 = var
        {"city": "nyc", "lead_label": "today", "a": 0.0, "b": 1.0, "c": 0.0, "d": 1.0, "n_samples": 50},
        # shifted / scaled cell: mu = 1 + 1*mean, sigma^2 = 1 + 2*var
        {"city": "nyc", "lead_label": "lead_1d", "a": 1.0, "b": 1.0, "c": 1.0, "d": 2.0, "n_samples": 50},
        # degenerate cell: sigma^2 = 0
        {"city": "flat", "lead_label": "today", "a": 0.0, "b": 1.0, "c": 0.0, "d": 0.0, "n_samples": 50},
    ])
    _write_coeffs(low, [
        {"city": "nyc", "lead_label": "today", "a": -2.0, "b": 1.0, "c": 0.0, "d": 1.0, "n_samples": 50},
    ])
    monkeypatch.setattr(ngr, "_NGR_PATH", high)
    monkeypatch.setattr(ngr, "_NGR_LOW_PATH", low)
    ngr.reset_cache()
    yield
    ngr.reset_cache()


def test_phi_cdf_known_values():
    assert ngr._phi_cdf(0.0) == pytest.approx(0.5)
    assert ngr._phi_cdf(1.0) == pytest.approx(0.841345, abs=1e-6)
    assert ngr._phi_cdf(-1.0) == pytest.approx(0.158655, abs=1e-6)


def test_threshold_at_mean_is_half(coeffs):
    assert ngr.ngr_prob_above("nyc", "today", 70.0, 4.0, 70.0) == pytest.approx(0.5)


def test_one_sigma_above_mean(coeffs):
    # sigma = sqrt(4) = 2, threshold = mean + 1 sigma
    p = ngr.ngr_prob_above("nyc", "today", 70.0, 4.0, 72.0)
    assert p == pytest.approx(0.158655, abs=1e-6)


def test_affine_mean_and_variance_link(coeffs):
    # mu = 1 + 70 = 71, sigma^2 = 1 + 2*4 = 9 -> sigma = 3; threshold = mu + 1 sigma
    p = ngr.ngr_prob_above("nyc", "lead_1d", 70.0, 4.0, 74.0)
    assert p == pytest.approx(0.158655, abs=1e-6)


def test_below_is_complement(coeffs):
    above = ngr.ngr_prob_above("nyc", "today", 70.0, 4.0, 71.0)
    below = ngr.ngr_prob_below("nyc", "today", 70.0, 4.0, 71.0)
    assert above + below == pytest.approx(1.0)


def test_low_metric_uses_low_file(coeffs):
    # low-file cell has a = -2, so mu = 68 and threshold 68 gives 0.5
    assert ngr.ngr_prob_above("nyc", "today", 70.0, 4.0, 68.0, metric="low") == pytest.approx(0.5)


def test_unknown_cell_returns_none(coeffs):
    assert ngr.ngr_prob_above("paris", "today", 70.0, 4.0, 70.0) is None
    assert ngr.ngr_prob_below("paris", "today", 70.0, 4.0, 70.0) is None


def test_collapsed_sigma_returns_none(coeffs):
    assert ngr.ngr_prob_above("flat", "today", 70.0, 4.0, 70.0) is None


def test_negative_variance_is_clamped_to_zero(coeffs):
    # d * max(var, 0) = 0 for the identity cell -> sigma^2 = 0 -> None
    assert ngr.ngr_prob_above("nyc", "today", 70.0, -1.0, 70.0) is None


def test_missing_file_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(ngr, "_NGR_PATH", tmp_path / "does_not_exist.json")
    ngr.reset_cache()
    try:
        assert ngr.ngr_prob_above("nyc", "today", 70.0, 4.0, 70.0) is None
    finally:
        ngr.reset_cache()
