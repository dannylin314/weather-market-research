"""Tests for the Kelly sizing helpers."""

import pytest

from weather_trader.risk.kelly import kelly_bet, kelly_fraction


class TestKellyFraction:
    def test_even_odds(self):
        # f* = (p*b - q) / b = (0.6 - 0.4) / 1
        assert kelly_fraction(0.6, 1.0) == pytest.approx(0.2)

    def test_negative_when_no_edge(self):
        assert kelly_fraction(0.4, 1.0) == pytest.approx(-0.2)

    @pytest.mark.parametrize("p,b", [(0.0, 1.0), (1.0, 1.0), (0.5, 0.0), (0.5, -1.0)])
    def test_degenerate_inputs_return_zero(self, p, b):
        assert kelly_fraction(p, b) == 0.0


class TestKellyBet:
    def test_uncapped_bet(self):
        out = kelly_bet(0.6, 0.5, 1000.0, kelly_mult=0.15, max_pos_pct=0.05, min_bet=1.0)
        assert out["kelly_f_full"] == pytest.approx(0.2)
        assert out["kelly_f_used"] == pytest.approx(0.03)
        assert out["bet_usd"] == pytest.approx(30.0)
        assert out["edge"] == pytest.approx(0.1)
        assert out["ev_per_dollar"] == pytest.approx(0.2)
        assert out["capped"] is False

    def test_capped_at_max_position(self):
        out = kelly_bet(0.6, 0.5, 1000.0, kelly_mult=1.0, max_pos_pct=0.05, min_bet=1.0)
        assert out["bet_usd"] == pytest.approx(50.0)
        assert out["capped"] is True

    def test_no_edge_gives_zero(self):
        out = kelly_bet(0.4, 0.5, 1000.0)
        assert out["bet_usd"] == 0.0
        assert "no edge" in out["reason"]

    def test_below_minimum_gives_zero(self):
        out = kelly_bet(0.6, 0.5, 10.0, kelly_mult=0.15, max_pos_pct=0.05, min_bet=1.0)
        assert out["bet_usd"] == 0.0
        assert "below minimum" in out["reason"]
