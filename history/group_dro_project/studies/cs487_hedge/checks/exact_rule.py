"""The order rule in exact rational arithmetic on the published decimal prices.

Standard library only; imports nothing from src. Prices are read from the raw
Coinbase pages as exact decimals, orders are k/1000 and holdings are
5 * count / 1,000,000, all as fractions. The mean of squared hourly changes is
then exact, so this is the rule itself, free of floating-point rounding.
"""
import datetime as dt
import json
from fractions import Fraction
from pathlib import Path

HOUR = 3600
GRID = [Fraction(k, 1000) for k in range(-100, 101)]
SCALE = Fraction(5, 1_000_000)


def epoch(stamp):
    return int(dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp())


def load_closes(raw: Path):
    """Close time (epoch seconds) -> exact close, for BTC-USD and ETH-USD."""
    out = {}
    for product in ("BTC-USD", "ETH-USD"):
        series = {}
        for f in sorted((raw / "coinbase" / product).glob("*.json")):
            for candle in json.loads(f.read_text(encoding="utf-8"), parse_float=Fraction):
                series[candle[0] + HOUR] = Fraction(candle[4])
        out[product] = series
    return out


def moves(closes, decision_epoch, first_hour, last_hour):
    """Exact (B, E) changes for the hours first_hour..last_hour relative to the decision close (hour 0)."""
    btc, eth = closes["BTC-USD"], closes["ETH-USD"]
    return [(btc[decision_epoch + HOUR * h] - btc[decision_epoch + HOUR * (h - 1)],
             eth[decision_epoch + HOUR * h] - eth[decision_epoch + HOUR * (h - 1)]) for h in range(first_hour, last_hour + 1)]


def history(closes, decision_epoch):
    return moves(closes, decision_epoch, -167, 0)  # the 168 changes ending at the decision close


def scoring(closes, decision_epoch):
    return moves(closes, decision_epoch, 1, 24)  # the 24 changes after it


def moments(window):
    n = len(window)
    return (sum(b * b for b, _e in window) / n, sum(e * e for _b, e in window) / n, sum(b * e for b, e in window) / n)


def account_scores(q, c, mom):
    """Exact mean squared hourly change of A, B and C: the mean of squares expands into the moments."""
    s_b, s_e, s_eb = mom
    return (s_e + 2 * q * s_eb + q * q * s_b, s_e - 2 * q * s_eb + q * q * s_b, (c + q) * (c + q) * s_b)


def risk(q, c, mom):
    return max(account_scores(q, c, mom))


def choose_order(c, mom):
    """Lowest score, then smaller absolute order, then earlier grid position. Returns (order, decided by position)."""
    score = [risk(q, c, mom) for q in GRID]
    best = min(range(len(GRID)), key=lambda i: (score[i], abs(GRID[i]), i))
    by_position = any(i != best and score[i] == score[best] and abs(GRID[i]) == abs(GRID[best]) for i in range(len(GRID)))
    return GRID[best], by_position


def continuous_optimum(c, mom):
    """The minimizer of the risk over all real orders in [-0.1, 0.1].

    A and B together are best at zero. If C is not the riskiest account at zero,
    zero is optimal. Otherwise the order moves against C's holding until C's
    score meets the larger of A's and B's.
    """
    s_b, s_e, s_eb = mom
    if c * c * s_b <= s_e:
        return Fraction(0)
    t = (c * c * s_b - s_e) / (2 * (abs(c) * s_b + abs(s_eb)))
    t = min(t, Fraction(1, 10))
    return -t if c > 0 else t
