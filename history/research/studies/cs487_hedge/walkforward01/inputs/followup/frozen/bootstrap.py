"""Block-resampling interval for a mean of weekly values (protocol H7 and S17).

The weekly values sit at their calendar positions; an excluded week is NaN.
A draw takes ceil(W / block) blocks of consecutive calendar weeks with
replacement and averages the non-missing values in them.
"""
from __future__ import annotations

import numpy as np

DRAWS = 10_000
SEED = 20261130


def block_starts(n_weeks: int, block: int = 4, circular: bool = False, draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    """One integer array of shape (draws, ceil(n_weeks / block)) of block start positions."""
    per_draw = -(-n_weeks // block)
    high = n_weeks if circular else n_weeks - block + 1
    return np.random.default_rng(seed).integers(0, high, size=(draws, per_draw))


def picked_values(values: np.ndarray, starts: np.ndarray, block: int = 4) -> np.ndarray:
    """Values of every drawn block, shape (draws, blocks per draw, block). Positions wrap for circular starts."""
    return values[(starts[:, :, None] + np.arange(block)[None, None, :]) % len(values)]


def draw_means(values: np.ndarray, starts: np.ndarray, block: int = 4) -> np.ndarray:
    """Mean of the non-missing values in each draw."""
    picked = picked_values(values, starts, block)
    present = np.isfinite(picked)
    count = present.sum(axis=(1, 2))
    assert (count > 0).all(), "a draw holds no eligible week"
    return np.where(present, picked, 0.0).sum(axis=(1, 2)) / count


def summarize(values: np.ndarray, block: int = 4, circular: bool = False) -> dict:
    """Mean, counts and the 2.5th to 97.5th percentile interval of the block-resampled mean."""
    values = np.asarray(values, dtype=float)
    present = values[np.isfinite(values)]
    out = {"n": int(len(present)), "mean": float(present.mean()), "positive": int((present > 0).sum()),
           "negative": int((present < 0).sum()), "zero": int((present == 0).sum()), "block": block, "circular": circular}
    if not (present != 0).any():  # H9: every week ties, no interval
        out.update(all_zero=True, lower=None, upper=None, contains_zero=None)
        return out
    starts = block_starts(len(values), block, circular)
    picked = picked_values(values, starts, block)
    means = draw_means(values, starts, block)
    lower, upper = (float(v) for v in np.percentile(means, [2.5, 97.5]))
    positions = range(len(values) if circular else len(values) - block + 1)
    nonzero = np.isfinite(values) & (values != 0)
    out.update(
        all_zero=False, lower=lower, upper=upper, contains_zero=bool(lower <= 0.0 <= upper),  # closed interval (H9)
        width=upper - lower, bootstrap_mean=float(means.mean()),
        share_of_draws_all_zero=float((~(np.isfinite(picked) & (picked != 0)).any(axis=(1, 2))).mean()),
        blocks=len(positions),
        blocks_with_a_nonzero_week=int(sum(bool(nonzero[[(s + j) % len(values) for j in range(block)]].any()) for s in positions)),
    )
    return out
