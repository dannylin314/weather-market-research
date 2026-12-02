"""Tests for the exposure / concentration tracker in correlation.py."""

import pytest

from weather_trader.correlation import ExposureTracker

DAY = "2026-01-01"


@pytest.fixture
def tracker():
    # With a notional of 1000: event cap 30, city-day cap 70, ladder 700, no_overlay 300.
    return ExposureTracker(bankroll=1000.0)


def test_starts_empty(tracker):
    assert tracker.total_exposure == 0.0
    assert tracker.get_event_exposure("e1") == 0.0
    assert tracker.can_add("e1", "nyc", DAY, "ladder", 25.0) == (True, "")


def test_event_cap(tracker):
    tracker.add_exposure("e1", "nyc", DAY, "ladder", 25.0)
    ok, reason = tracker.can_add("e1", "nyc", DAY, "ladder", 10.0)
    assert not ok
    assert reason.startswith("event exposure")


def test_city_day_cap_across_events(tracker):
    tracker.add_exposure("e1", "nyc", DAY, "ladder", 25.0)
    tracker.add_exposure("e2", "nyc", DAY, "ladder", 25.0)
    ok, reason = tracker.can_add("e3", "nyc", DAY, "ladder", 25.0)
    assert not ok
    assert reason.startswith("city-day exposure")
    # A different day for the same city is a separate bucket.
    assert tracker.can_add("e3", "nyc", "2026-01-02", "ladder", 25.0)[0]


def test_sleeve_budget(tracker):
    # Spread across events and cities so only the no_overlay sleeve cap (300) binds.
    for i in range(10):
        tracker.add_exposure(f"e{i}", f"city{i}", DAY, "no_overlay", 30.0)
    ok, reason = tracker.can_add("e99", "city99", DAY, "no_overlay", 10.0)
    assert not ok
    assert reason.startswith("no_overlay budget")
    assert tracker.get_sleeve_exposure("no_overlay") == pytest.approx(300.0)


def test_tail_snipe_uses_only_its_own_budget(tracker):
    # Event already at its cap; tail_snipe ignores the event cap.
    tracker.add_exposure("e1", "nyc", DAY, "ladder", 30.0)
    assert tracker.can_add("e1", "nyc", DAY, "tail_snipe", 40.0)[0]
    tracker.add_exposure("e1", "nyc", DAY, "tail_snipe", 40.0)
    ok, reason = tracker.can_add("e1", "nyc", DAY, "tail_snipe", 20.0)  # 60 > 5% of 1000
    assert not ok
    assert reason.startswith("tail_snipe budget")


def test_tail_snipe_absolute_cap_overrides_pct():
    t = ExposureTracker(bankroll=1000.0, sleeve_tail_snipe_usd=5.0)
    assert t.can_add("e1", "nyc", DAY, "tail_snipe", 5.0)[0]
    assert not t.can_add("e1", "nyc", DAY, "tail_snipe", 6.0)[0]


def test_tail_snipe_unlimited_when_both_caps_zero():
    t = ExposureTracker(bankroll=1000.0, sleeve_tail_snipe_pct=0.0, sleeve_tail_snipe_usd=0.0)
    assert t.can_add("e1", "nyc", DAY, "tail_snipe", 10_000.0) == (True, "")


def test_metar_arb_budget(tracker):
    assert tracker.can_add("e1", "nyc", DAY, "metar_arb", 100.0)[0]      # 10% of 1000
    assert not tracker.can_add("e1", "nyc", DAY, "metar_arb", 101.0)[0]


def test_add_and_remove_roundtrip(tracker):
    tracker.add_exposure("e1", "nyc", DAY, "ladder", 20.0)
    assert tracker.total_exposure == pytest.approx(20.0)
    assert tracker.get_event_exposure("e1") == pytest.approx(20.0)
    assert tracker.get_city_date_exposure("nyc", DAY) == pytest.approx(20.0)
    assert tracker.get_sleeve_exposure("ladder") == pytest.approx(20.0)

    tracker.remove_exposure("e1", "nyc", DAY, "ladder", 50.0)  # over-removal floors at zero
    assert tracker.total_exposure == 0
    assert tracker.get_event_exposure("e1") == 0
    assert tracker.get_city_date_exposure("nyc", DAY) == 0
    assert tracker.get_sleeve_exposure("ladder") == 0
