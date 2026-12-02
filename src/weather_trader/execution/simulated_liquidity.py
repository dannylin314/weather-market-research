"""Simulated-liquidity helpers for paper/simulate trading modes.

Includes:
- Queue position modeling for maker orders
- Time-to-close liquidity decay
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class SimulatedLiquidityResult:
    approved: bool
    adjusted_entry: float | None
    fill_ratio: float
    avg_fill_price: float
    slippage_pct: float
    available_shares: float
    shares_needed: float
    fillable: bool
    source: str
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_simulated_liquidity(
    *,
    client: Any,
    token_id: str,
    bet_usd: float,
    entry_price: float,
    side: str = "buy",
    min_fill_ratio: float = 0.90,
    max_slippage_pct: float = 2.0,
) -> SimulatedLiquidityResult | None:
    """Walk the current book and decide whether a simulated fill is acceptable."""
    if client is None or not token_id or bet_usd <= 0 or entry_price <= 0:
        return None

    liq = client.check_liquidity(
        token_id=token_id,
        bet_usd=bet_usd,
        price=entry_price,
        side=side,
    )
    shares_needed = float(liq.shares_needed or 0.0)
    available_shares = float(liq.available_shares or 0.0)
    fill_ratio = available_shares / shares_needed if shares_needed > 0 else 1.0
    avg_fill_price = float(liq.avg_fill_price or 0.0) or float(entry_price)
    slippage_pct = float(liq.slippage_pct or 0.0)
    fillable = bool(liq.fillable)

    reason = None
    approved = True
    if fill_ratio < min_fill_ratio or not fillable:
        approved = False
        reason = "insufficient_depth"
    elif slippage_pct > max_slippage_pct:
        approved = False
        reason = "slippage_cap"

    return SimulatedLiquidityResult(
        approved=approved,
        adjusted_entry=avg_fill_price if approved else None,
        fill_ratio=fill_ratio,
        avg_fill_price=avg_fill_price,
        slippage_pct=slippage_pct,
        available_shares=available_shares,
        shares_needed=shares_needed,
        fillable=fillable,
        source=str(getattr(liq, "source", "clob")),
        reason=reason,
    )


def estimate_maker_fill_probability(
    *,
    queue_depth_usd: float,
    our_size_usd: float,
    expected_volume_usd: float,
    hours_to_close: float,
) -> float:
    """Estimate fill probability for a maker order based on queue position.

    Models: our order sits at back of queue_depth_usd. Expected volume
    that trades through our price level must exceed queue_depth + our_size
    for a full fill. Returns probability in [0, 1].
    """
    if expected_volume_usd <= 0 or our_size_usd <= 0:
        return 0.0

    need_to_clear = queue_depth_usd + our_size_usd
    # Volume decays as we approach close (liquidity thins)
    decay = max(0.1, min(1.0, hours_to_close / 6.0))
    adjusted_volume = expected_volume_usd * decay

    if adjusted_volume <= 0:
        return 0.0

    # Simple sigmoid: P(fill) = 1 - exp(-volume / need)
    ratio = adjusted_volume / need_to_clear
    return 1.0 - math.exp(-ratio)


def apply_liquidity_decay(
    depth_usd: float,
    hours_to_close: float,
) -> float:
    """Apply time-decay multiplier to available depth.

    Spreads widen and depth thins as events approach resolution.
    """
    if hours_to_close <= 0:
        return depth_usd * 0.1  # near-zero liquidity at close
    # Linear decay from full depth at 24h+ to 20% at close
    decay = min(1.0, 0.2 + 0.8 * (hours_to_close / 24.0))
    return depth_usd * decay


def log_rejected_liquidity(
    *,
    logger: logging.Logger,
    prefix: str,
    slug: str,
    side: str,
    result: SimulatedLiquidityResult,
    max_slippage_pct: float,
) -> None:
    if result.reason == "insufficient_depth":
        logger.info(
            "[%s] %s - insufficient %s depth (fill_ratio=%.2f, shares=%.2f/%.2f), skip",
            prefix, slug, side.upper(),
            result.fill_ratio, result.available_shares, result.shares_needed,
        )
    elif result.reason == "slippage_cap":
        logger.info(
            "[%s] %s - %s slippage %.2f%% > %.2f%%, skip",
            prefix, slug, side.upper(),
            result.slippage_pct, max_slippage_pct,
        )
