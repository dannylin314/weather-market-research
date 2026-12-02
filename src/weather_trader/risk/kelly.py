"""Kelly Criterion position sizer for binary prediction markets."""

from __future__ import annotations

DEFAULT_KELLY_FRACTION = 0.15   # conservative fractional Kelly
DEFAULT_MAX_POS_PCT = 0.05      # 5% of bankroll per position
DEFAULT_MIN_BET = 1.0


def kelly_fraction(p: float, b: float) -> float:
    """Full Kelly fraction f* for a binary bet.
    p = win probability, b = net odds (profit per $1 wagered).
    """
    if p <= 0 or p >= 1 or b <= 0:
        return 0.0
    q = 1.0 - p
    return (p * b - q) / b


def kelly_bet(
    p_model: float,
    market_price: float,
    bankroll: float,
    kelly_mult: float = DEFAULT_KELLY_FRACTION,
    max_pos_pct: float = DEFAULT_MAX_POS_PCT,
    min_bet: float = DEFAULT_MIN_BET,
) -> dict:
    """Calculate recommended bet size for a binary prediction market."""
    edge = p_model - market_price
    b = (1.0 / market_price) - 1.0 if market_price > 0 else 0.0
    f_full = kelly_fraction(p_model, b)
    f_used = f_full * kelly_mult
    ev_per_dollar = (p_model * (1.0 / market_price)) - 1.0

    if f_used <= 0:
        return {
            "bet_usd": 0.0,
            "kelly_f_full": round(f_full, 6),
            "kelly_f_used": 0.0,
            "net_odds_b": round(b, 4),
            "edge": round(edge, 4),
            "ev_per_dollar": round(ev_per_dollar, 4),
            "capped": False,
            "reason": "negative Kelly - no edge",
        }

    raw_bet = bankroll * f_used
    max_bet = bankroll * max_pos_pct
    capped = raw_bet > max_bet
    bet = min(raw_bet, max_bet)

    if bet < min_bet:
        return {
            "bet_usd": 0.0,
            "kelly_f_full": round(f_full, 6),
            "kelly_f_used": round(f_used, 6),
            "net_odds_b": round(b, 4),
            "edge": round(edge, 4),
            "ev_per_dollar": round(ev_per_dollar, 4),
            "capped": capped,
            "reason": f"bet ${bet:.2f} below minimum ${min_bet:.2f}",
        }

    reason = (
        f"{kelly_mult:.0%} Kelly of ${bankroll:,.0f} = ${raw_bet:.2f}"
        + (f" -> capped at {max_pos_pct:.0%} = ${max_bet:.2f}" if capped else "")
    )

    return {
        "bet_usd": round(bet, 2),
        "kelly_f_full": round(f_full, 6),
        "kelly_f_used": round(f_used, 6),
        "net_odds_b": round(b, 4),
        "edge": round(edge, 4),
        "ev_per_dollar": round(ev_per_dollar, 4),
        "capped": capped,
        "reason": reason,
    }
