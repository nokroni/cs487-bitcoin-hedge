"""Unit checks of src/hedge.py and src/model.py before any outcome exists.

1. The handoff's June 14, 2023 example: swings, orders and the worked hour.
2. SYNTHETIC fixtures (seeded random numbers, not market data): the grid order
   of src/hedge.py equals the exact-arithmetic rule and lies within one grid
   step of the continuous optimum; a symmetric case is decided by grid position.
3. SYNTHETIC fixture: the ridge closed form recovers known weights and equals
   an augmented least-squares solution.
4. The test split is locked while no model-freeze file exists.

Usage:
    python -I -B check_hedge.py --handoff <handoff dir> --weeks <weeks.csv> --out <result.json>
"""
import argparse
import csv
import json
import sys
from fractions import Fraction
from math import sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import exact_rule as X  # noqa: E402
import hedge as H  # noqa: E402
import model as M  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--handoff", required=True, type=Path)
    ap.add_argument("--weeks", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    problems = []

    # 1. handoff example
    rows = list(csv.DictReader(open(a.handoff / "helpers" / "june_2023_closes.csv", encoding="utf-8", newline="")))
    btc, eth = np.array([float(r["btc_usd"]) for r in rows]), np.array([float(r["eth_usd"]) for r in rows])
    b, e = np.diff(btc)[:168], np.diff(eth)[:168]
    example = {}
    for label, count, expected in (("public", 2397 - 7625, 2.67), ("later", 1859 - 7634, 2.94)):
        c = H.holding(count)
        swings = tuple(round(sqrt(float(s[0])), 2) for s in H.account_scores(0.0, c, b, e))
        order, _tie = H.choose_order(c, b, e)
        example[label] = {"swings": swings, "order": order}
        if swings != (7.19, 7.19, expected) or order != 0.0:
            problems.append(f"handoff example, {label} count")
    db, de, c = float(np.diff(btc)[168]), float(np.diff(eth)[168]), H.holding(1859 - 7634)
    hour = {q: tuple(round(v, 2) for v in (de + q * db, -de + q * db, (c + q) * db)) for q in (0.0, 0.01)}
    if hour != {0.0: (-0.14, 0.14, -1.26), 0.01: (0.30, 0.58, -0.82)}:
        problems.append("handoff example, worked hour")

    # 2. synthetic fixtures for the order rule
    rng = np.random.default_rng(487)
    cases = nonzero = 0
    for _ in range(400):
        bs = np.round(rng.normal(0, rng.uniform(50, 400), 168), 2)
        es = np.round(0.03 * bs * rng.uniform(-1, 1) + rng.normal(0, rng.uniform(2, 30), 168), 2)
        c = round(float(rng.uniform(-0.15, 0.15)), 6)
        order, _tie = H.choose_order(c, bs, es)
        window = [(Fraction(str(x)), Fraction(str(y))) for x, y in zip(bs.tolist(), es.tolist())]
        mom = X.moments(window)
        exact_order, _ = X.choose_order(Fraction(str(c)), mom)
        optimum = X.continuous_optimum(Fraction(str(c)), mom)
        cases, nonzero = cases + 1, nonzero + (order != 0.0)
        if Fraction(round(order * 1000), 1000) != exact_order:
            problems.append("synthetic: floating-point order differs from the exact rule")
        if abs(exact_order - optimum) > Fraction(1, 1000):
            problems.append("synthetic: grid order is more than one step from the continuous optimum")
        if H.c_is_riskiest(c, bs, es) != (Fraction(str(c)) ** 2 * mom[0] > mom[1]):
            problems.append("synthetic: riskiest flag differs from the exact rule")
    sym_b, sym_e = np.array([1.0, -1.0, 1.0, -1.0]), np.array([1.0, 1.0, -1.0, -1.0])  # mean(E*B) = 0
    _order, tie = H.choose_order(0.0, sym_b, sym_e)
    order_c, tie_c = H.choose_order(3.0, sym_b, sym_e)  # C far riskiest: the grid edge -0.1 is the unique best
    if tie or (order_c, tie_c) != (-0.1, False):
        problems.append("synthetic: tie handling")

    # 3. synthetic fixture for the ridge fit
    z = rng.normal(size=(300, 4))
    target = 3.0 + z @ np.array([2.0, -1.0, 0.5, 0.0])
    b0, w0 = M.ridge_fit(z, target, 0.0)
    if not (np.isclose(b0, 3.0) and np.allclose(w0, [2.0, -1.0, 0.5, 0.0], atol=1e-9)):
        problems.append("synthetic: ridge with zero penalty does not recover the weights")
    lam, n = 0.1, len(target)
    zc, tc = z - z.mean(axis=0), target - target.mean()
    aug_x = np.vstack([zc, sqrt(n * lam) * np.eye(4)])
    aug_y = np.concatenate([tc, np.zeros(4)])
    w_ls = np.linalg.lstsq(aug_x, aug_y, rcond=None)[0]
    b1, w1 = M.ridge_fit(z, target, lam)
    if not (np.allclose(w1, w_ls, atol=1e-10) and np.isclose(b1, target.mean() - w_ls @ z.mean(axis=0))):
        problems.append("synthetic: ridge closed form differs from augmented least squares")

    # 4. the test split is locked
    locked = False
    try:
        M.load_weeks(a.weeks, ["test"], model_freeze=a.weeks.parent / "no_such_freeze.json")
    except AssertionError:
        locked = True
    if not locked:
        problems.append("the test split loaded without a model freeze")

    result = {"check": "check_hedge", "handoff_example": {k: {"swings": list(v["swings"]), "order": v["order"]} for k, v in example.items()},
              "worked_hour": {str(q): list(v) for q, v in hour.items()},
              "synthetic_order_cases": cases, "synthetic_cases_with_nonzero_order": nonzero,
              "test_split_locked": locked, "problems": problems, "passed": not problems}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
