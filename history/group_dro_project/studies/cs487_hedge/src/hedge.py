"""Hourly dollar changes, risk scores and the order rule (protocol section 5)."""
from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

import numpy as np

GRID = np.array([k / 1000 for k in range(-100, 101)])  # H4
HOUR = 3600
CAP = 0.1  # the largest absolute order on the grid


def holding(count: float) -> float:
    """H1: five times a count divided by one million, in BTC."""
    return 5 * count / 1_000_000


class Closes:
    """Hourly closes labeled by close time, from closes_hourly.csv."""

    def __init__(self, closes_csv: Path):
        with open(closes_csv, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.first = self._epoch(rows[0]["close_utc"])
        assert all(self._epoch(r["close_utc"]) == self.first + HOUR * i for i, r in enumerate(rows)), "closes are not on an hourly grid"
        self.btc = np.array([float(r["btc_usd"]) if r["btc_usd"] else np.nan for r in rows])
        self.eth = np.array([float(r["eth_usd"]) if r["eth_usd"] else np.nan for r in rows])

    @staticmethod
    def _epoch(stamp: str) -> int:
        return int(dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp())

    def changes(self, decision_utc: str):
        """H2: (B, E) over the 168 hours ending at the decision, and over the 24 hours after it."""
        i = (self._epoch(decision_utc) - self.first) // HOUR
        b, e = self.btc[i - 168: i + 25], self.eth[i - 168: i + 25]
        assert len(b) == 193 and np.isfinite(b).all() and np.isfinite(e).all(), f"missing close around {decision_utc}"
        db, de = np.diff(b), np.diff(e)
        return (db[:168], de[:168]), (db[168:], de[168:])

    def btc_close(self, decision_utc: str) -> float:
        return float(self.btc[(self._epoch(decision_utc) - self.first) // HOUR])


def account_scores(q, c: float, b: np.ndarray, e: np.ndarray):
    """H3: mean squared hourly dollar change of A, B and C for each order in q."""
    q = np.atleast_1d(np.asarray(q, dtype=float))[:, None]
    return (np.mean((e + q * b) ** 2, axis=1), np.mean((-e + q * b) ** 2, axis=1), np.mean(((c + q) * b) ** 2, axis=1))


def risk(q, c: float, b: np.ndarray, e: np.ndarray) -> np.ndarray:
    """H3: the largest of the three account scores, for each order in q."""
    return np.maximum.reduce(account_scores(q, c, b, e))


def choose_order(c: float, b: np.ndarray, e: np.ndarray):
    """H4: lowest score, then smaller absolute order, then earlier grid position.

    Returns the order and whether grid position decided it.
    """
    score = risk(GRID, c, b, e)
    best = min(range(len(GRID)), key=lambda i: (score[i], abs(GRID[i]), i))
    by_position = any(i != best and score[i] == score[best] and abs(GRID[i]) == abs(GRID[best]) for i in range(len(GRID)))
    return float(GRID[best]), bool(by_position)


def c_is_riskiest(c: float, b: np.ndarray, e: np.ndarray) -> bool:
    """S2: unhedged, does C's score exceed the A and B score on this window?"""
    a_score, b_score, c_score = (float(s[0]) for s in account_scores(0.0, c, b, e))
    return c_score > max(a_score, b_score)
