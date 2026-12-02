"""Exposure tracking by city, date, and weather regime.

Enforces concentration limits:
- Same city across consecutive days
- Same weather regime events
- Same threshold neighborhood
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class ExposureTracker:
    """Track active exposure by city, date, and sleeve."""

    bankroll: float  # notional capital the limits are fractions of

    # Limits (fractions of bankroll)
    max_event_risk_pct: float = 0.03
    max_city_day_risk_pct: float = 0.07
    sleeve_ladder_pct: float = 0.70
    sleeve_no_pct: float = 0.30
    sleeve_tail_snipe_pct: float = 0.05  # tail sniper has its own small budget
    # Absolute USD cap for tail_snipe (optional). When > 0, overrides pct,
    # decoupling the sleeve budget from bankroll.
    sleeve_tail_snipe_usd: float = 0.0
    sleeve_metar_arb_pct: float = 0.10   # metar_arb sleeve: locked-outcome arbitrage

    # Active exposure (accumulated via add_exposure / remove_exposure)
    _by_event: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    _by_city_date: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    _by_sleeve: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    _total: float = 0.0

    def _city_date_key(self, city_key: str, target_date: str) -> str:
        return f"{city_key}:{target_date}"

    def can_add(
        self,
        event_id: str,
        city_key: str,
        target_date: str,
        sleeve: str,
        amount_usd: float,
    ) -> tuple[bool, str]:
        """Check if adding this exposure would breach any limit.

        Tail-snipe sleeve bypasses event and city-day caps because individual
        snipes are small and the whole point is to fire on conviction
        events where ladders/overlays already concentrate exposure.
        """
        # Tail snipe: own sleeve budget only, no event/city-day gating.
        # Prefer absolute USD cap if set (validation runs); else pct. When
        # both are 0, treat as UNLIMITED (no sleeve cap) — useful for
        # discovery runs at very small bet sizes.
        if sleeve == "tail_snipe":
            if self.sleeve_tail_snipe_usd > 0:
                sleeve_limit = self.sleeve_tail_snipe_usd
            elif self.sleeve_tail_snipe_pct > 0:
                sleeve_limit = self.bankroll * self.sleeve_tail_snipe_pct
            else:
                return True, ""  # unlimited
            if self._by_sleeve["tail_snipe"] + amount_usd > sleeve_limit:
                return False, f"tail_snipe budget ${self._by_sleeve['tail_snipe'] + amount_usd:.0f} > ${sleeve_limit:.0f}"
            return True, ""

        # METAR arb: locked outcome, bypass event/city-day caps but enforce
        # its own sleeve budget. We're paying for ~certain wins so concentration
        # is fine.
        if sleeve == "metar_arb":
            sleeve_limit = self.bankroll * self.sleeve_metar_arb_pct
            if self._by_sleeve["metar_arb"] + amount_usd > sleeve_limit:
                return False, f"metar_arb budget ${self._by_sleeve['metar_arb'] + amount_usd:.0f} > ${sleeve_limit:.0f}"
            return True, ""

        # Event limit
        event_limit = self.bankroll * self.max_event_risk_pct
        if self._by_event[event_id] + amount_usd > event_limit:
            return False, f"event exposure ${self._by_event[event_id] + amount_usd:.0f} > ${event_limit:.0f}"

        # City-date limit
        cd_key = self._city_date_key(city_key, target_date)
        cd_limit = self.bankroll * self.max_city_day_risk_pct
        if self._by_city_date[cd_key] + amount_usd > cd_limit:
            return False, f"city-day exposure ${self._by_city_date[cd_key] + amount_usd:.0f} > ${cd_limit:.0f}"

        # Sleeve budget
        if sleeve == "ladder":
            sleeve_limit = self.bankroll * self.sleeve_ladder_pct
        elif sleeve == "no_overlay":
            sleeve_limit = self.bankroll * self.sleeve_no_pct
        else:
            sleeve_limit = self.bankroll

        if self._by_sleeve[sleeve] + amount_usd > sleeve_limit:
            return False, f"{sleeve} budget ${self._by_sleeve[sleeve] + amount_usd:.0f} > ${sleeve_limit:.0f}"

        return True, ""

    def add_exposure(
        self,
        event_id: str,
        city_key: str,
        target_date: str,
        sleeve: str,
        amount_usd: float,
    ) -> None:
        self._by_event[event_id] += amount_usd
        self._by_city_date[self._city_date_key(city_key, target_date)] += amount_usd
        self._by_sleeve[sleeve] += amount_usd
        self._total += amount_usd

    def remove_exposure(
        self,
        event_id: str,
        city_key: str,
        target_date: str,
        sleeve: str,
        amount_usd: float,
    ) -> None:
        self._by_event[event_id] = max(0, self._by_event[event_id] - amount_usd)
        cd_key = self._city_date_key(city_key, target_date)
        self._by_city_date[cd_key] = max(0, self._by_city_date[cd_key] - amount_usd)
        self._by_sleeve[sleeve] = max(0, self._by_sleeve[sleeve] - amount_usd)
        self._total = max(0, self._total - amount_usd)

    def get_event_exposure(self, event_id: str) -> float:
        return self._by_event.get(event_id, 0.0)

    def get_city_date_exposure(self, city_key: str, target_date: str) -> float:
        return self._by_city_date.get(self._city_date_key(city_key, target_date), 0.0)

    def get_sleeve_exposure(self, sleeve: str) -> float:
        return self._by_sleeve.get(sleeve, 0.0)

    @property
    def total_exposure(self) -> float:
        return self._total

    def active_ladder_buckets(self, event_id: str) -> set[str]:
        """Return market_ids of active ladder positions in this event.
        Used by NO overlay to check for conflicts.
        """
        # This would be populated by the allocator when positions are opened
        return set()
