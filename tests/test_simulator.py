"""Tests for simulation helpers."""

import pytest
from weather_trader.execution.simulated_liquidity import (
    estimate_maker_fill_probability,
    apply_liquidity_decay,
)
from weather_trader.execution.orderbook import (
    simulate_orderbook_fill,
    normalize_book_levels,
)


class TestMakerFillProbability:
    def test_high_volume_high_prob(self):
        prob = estimate_maker_fill_probability(
            queue_depth_usd=50, our_size_usd=10,
            expected_volume_usd=500, hours_to_close=12,
        )
        assert prob > 0.8

    def test_low_volume_low_prob(self):
        prob = estimate_maker_fill_probability(
            queue_depth_usd=100, our_size_usd=10,
            expected_volume_usd=20, hours_to_close=1,
        )
        assert prob < 0.3

    def test_zero_volume(self):
        prob = estimate_maker_fill_probability(
            queue_depth_usd=50, our_size_usd=10,
            expected_volume_usd=0, hours_to_close=12,
        )
        assert prob == 0.0


class TestLiquidityDecay:
    def test_full_depth_at_24h(self):
        result = apply_liquidity_decay(100.0, 24.0)
        assert result == pytest.approx(100.0, abs=1.0)

    def test_reduced_at_close(self):
        result = apply_liquidity_decay(100.0, 1.0)
        assert result < 50.0
        assert result > 0

    def test_near_zero_at_expiry(self):
        result = apply_liquidity_decay(100.0, 0.0)
        assert result == pytest.approx(10.0, abs=1.0)


class TestOrderbookFill:
    def test_full_fill(self):
        levels = [(0.25, 100.0), (0.26, 100.0)]
        fill = simulate_orderbook_fill(
            levels=levels, requested_shares=50.0,
            reference_price=0.25, wants_buy=True,
            min_fill_ratio=0.9, max_slippage_pct=5.0,
        )
        assert fill.fillable
        assert fill.fill_ratio == pytest.approx(1.0)

    def test_partial_fill(self):
        levels = [(0.25, 20.0)]
        fill = simulate_orderbook_fill(
            levels=levels, requested_shares=50.0,
            reference_price=0.25, wants_buy=True,
            min_fill_ratio=0.9, max_slippage_pct=5.0,
        )
        assert not fill.fillable
        assert fill.reason == "insufficient_depth"

    def test_normalize_levels(self):
        raw = [
            {"price": "0.25", "size": "100"},
            {"price": "0.26", "size": "50"},
            {"price": "0.24", "size": "75"},
        ]
        levels = normalize_book_levels(raw)
        assert levels[0][0] == 0.24
        assert levels[-1][0] == 0.26
