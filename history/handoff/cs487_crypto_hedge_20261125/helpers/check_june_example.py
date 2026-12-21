"""Reproduce the proposal's June 14, 2023 example offline with Python 3."""

import csv
from datetime import datetime, timedelta, timezone
from math import sqrt
from pathlib import Path
from statistics import mean


def account_scores(q, c, moves):
    """Return mean squared hourly dollar changes for A, B, and C."""
    return (
        mean((eth + q * btc) ** 2 for btc, eth in moves),
        mean((-eth + q * btc) ** 2 for btc, eth in moves),
        mean(((c + q) * btc) ** 2 for btc, eth in moves),
    )


def main():
    with Path(__file__).with_name("june_2023_closes.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    start = datetime(2023, 6, 7, 12, tzinfo=timezone.utc)
    times = [datetime.strptime(r["close_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) for r in rows]
    assert times == [start + timedelta(hours=i) for i in range(170)]
    prices = [(float(r["btc_usd"]), float(r["eth_usd"])) for r in rows]
    moves = [(b1 - b0, e1 - e0) for (b0, e0), (b1, e1) in zip(prices, prices[1:])]
    history, example_hour = moves[:168], moves[168]
    grid = [k / 1000 for k in range(-100, 101)]
    public, later = 2397 - 7625, 1859 - 7634
    assert (public, later, later - public) == (-5228, -5775, -547)
    for label, count, expected_c in (("Public", public, 2.67), ("Later", later, 2.94)):
        c = 5 * count / 1_000_000
        scores = account_scores(0, c, history)
        swings = tuple(round(sqrt(score), 2) for score in scores)
        order = min(grid, key=lambda q: (max(account_scores(q, c, history)), abs(q)))
        assert swings == (7.19, 7.19, expected_c) and order == 0
        print(f"{label} count {count} | unhedged hourly RMS ($) {swings} | order {order:.3f} BTC")
    btc, eth = example_hour
    assert (round(btc, 2), round(eth, 2)) == (43.54, -0.14)
    c = 5 * later / 1_000_000
    for q, expected in ((0, (-0.14, 0.14, -1.26)), (0.01, (0.30, 0.58, -0.82))):
        changes = tuple(round(p, 2) for p in (eth + q * btc, -eth + q * btc, (c + q) * btc))
        assert changes == expected
        print(f"Noon to 13:00, order {q:.3f} BTC | hourly changes ($) {changes}")


if __name__ == "__main__":
    main()
