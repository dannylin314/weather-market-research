"""Orderbook walking helpers for paper trading and fill simulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass
class OrderbookFill:
    requested_shares: float
    filled_shares: float
    avg_fill_price: float
    reference_price: float
    fill_ratio: float
    slippage_pct: float
    fillable: bool
    levels_used: int
    reason: str


def normalize_book_levels(
    levels: Iterable[Any],
    *,
    reverse: bool = False,
) -> list[tuple[float, float]]:
    """Normalize raw price/size levels into sorted float tuples."""
    normalized: list[tuple[float, float]] = []
    for raw in levels:
        if not isinstance(raw, dict):
            continue
        try:
            price = float(raw.get("price", 0.0))
            size = float(raw.get("size", 0.0))
        except (TypeError, ValueError, AttributeError):
            continue
        if price > 0 and size > 0:
            normalized.append((price, size))
    normalized.sort(key=lambda item: item[0], reverse=reverse)
    return normalized


def simulate_orderbook_fill(
    *,
    levels: Iterable[tuple[float, float]],
    requested_shares: float,
    reference_price: float,
    wants_buy: bool,
    min_fill_ratio: float,
    max_slippage_pct: float,
) -> OrderbookFill:
    """Walk sorted book levels and return a consistent simulated fill result."""
    reference = float(reference_price or 0.0)
    if requested_shares <= 0:
        return OrderbookFill(0.0, 0.0, reference, reference, 0.0, 0.0, False, 0, "no_shares")
    if reference <= 0:
        return OrderbookFill(requested_shares, 0.0, 0.0, reference, 0.0, 0.0, False, 0, "invalid_reference")

    remaining = float(requested_shares)
    filled = 0.0
    total_notional = 0.0
    levels_used = 0
    for price, size in levels:
        if remaining <= 1e-9:
            break
        if price <= 0 or size <= 0:
            continue
        # Check if adding this level would push avg slippage past the cap.
        # If so, stop walking and accept the partial fill we have so far.
        take = min(size, remaining)
        cand_filled = filled + take
        cand_notional = total_notional + take * price
        cand_avg = cand_notional / cand_filled
        if reference > 0:
            cand_slip = ((cand_avg - reference) / reference * 100.0) if wants_buy else ((reference - cand_avg) / reference * 100.0)
        else:
            cand_slip = 0.0
        if cand_slip > max_slippage_pct and filled > 0:
            # Already have something filled within tolerance — stop here.
            break
        filled = cand_filled
        total_notional = cand_notional
        remaining -= take
        levels_used += 1

    avg_fill = (total_notional / filled) if filled > 0 else reference
    fill_ratio = (filled / requested_shares) if requested_shares > 0 else 0.0
    if wants_buy:
        slippage_pct = ((avg_fill - reference) / reference * 100.0) if reference > 0 else 0.0
    else:
        slippage_pct = ((reference - avg_fill) / reference * 100.0) if reference > 0 else 0.0

    reason = "ok"
    fillable = True
    if fill_ratio < min_fill_ratio:
        fillable = False
        reason = "insufficient_depth"
    elif slippage_pct > max_slippage_pct:
        # Defensive: should not happen now that we stop early, but kept as guard.
        fillable = False
        reason = "slippage_cap"

    return OrderbookFill(
        requested_shares=round(requested_shares, 6),
        filled_shares=round(filled, 6),
        avg_fill_price=round(avg_fill, 6),
        reference_price=round(reference, 6),
        fill_ratio=round(fill_ratio, 6),
        slippage_pct=round(slippage_pct, 4),
        fillable=fillable,
        levels_used=levels_used,
        reason=reason,
    )


def simulate_orderbook_fill_from_book(
    *,
    book: dict[str, Any],
    requested_shares: float,
    reference_price: float,
    side: str,
    min_fill_ratio: float,
    max_slippage_pct: float,
) -> OrderbookFill:
    wants_buy = side.lower() != "sell"
    normalized = normalize_book_levels(
        book.get("asks" if wants_buy else "bids", []),
        reverse=not wants_buy,
    )
    return simulate_orderbook_fill(
        levels=normalized,
        requested_shares=requested_shares,
        reference_price=reference_price,
        wants_buy=wants_buy,
        min_fill_ratio=min_fill_ratio,
        max_slippage_pct=max_slippage_pct,
    )
