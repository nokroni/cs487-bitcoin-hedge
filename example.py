"""A short, independent calculation behind the paper's January 8 example and figure.

All risks are mean squared hourly dollar moves. Buys are positive. Intervals
in the CSVs use contracts. Convert to BTC with SCALE before solving the hedge.
"""
import argparse
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "study"
SCALE = 5 / 1_000_000
TICK = 0.001


def table(path):
    with (DATA / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def panel():
    raw = json.loads(gzip.decompress((DATA / "data/panels.json.gz").read_bytes()))
    return raw["crypto"]["rows"]


def forecast(day="2025-01-08"):
    """Fit the weekly ridge model by the normal equations with lambda = 1."""
    rows = panel()
    row, = [r for r in rows if r["t"][:10] == day]
    assert day >= "2022-01-05"
    t = datetime.fromisoformat(row["t"])
    train = [r for r in rows if datetime.fromisoformat(r["t"]) < t and datetime.fromisoformat(r["release"]) <= t]
    X = np.array([r["x"] for r in train])
    residual = np.array([r["actual"] for r in train]) - X[:, 0]
    mu, sd = X.mean(axis=0), X.std(axis=0)
    use = sd > 0
    Z = (X[:, use] - mu[use]) / sd[use]
    z = (np.array(row["x"])[use] - mu[use]) / sd[use]
    slope = np.linalg.solve(Z.T @ Z + len(train) * np.eye(len(z)), Z.T @ (residual - residual.mean()))
    correction = residual.mean() + z @ slope
    last = row["x"][0]
    weekly = float(last + correction)
    # Calibration uses only past errors available at the current decision.
    history = [r for r in table("data/forecasts.csv")
               if r["asset"] == "crypto" and r["date"] < day and datetime.fromisoformat(r["target_release"]) <= t][-52:]
    assert len(history) == 52
    errors = [max(0., min(float(r["weekly"]), float(r["last"])) - float(r["actual"]),
                  float(r["actual"]) - max(float(r["weekly"]), float(r["last"]))) for r in history]
    pad = sorted(errors)[47]
    interval = (min(last, weekly) - pad, max(last, weekly) + pad)
    ref, = [r for r in table("baseline/forecasts.csv") if r["date"] == day]
    np.testing.assert_allclose([weekly, pad, *interval], [float(ref[k]) for k in ["weekly", "P_pad", "P_low", "P_high"]],
                               rtol=0, atol=1e-7)
    return row, len(train), last, weekly, pad, interval


def adverse(hourly):
    """At total variation 1/7 the largest daily loss replaces the smallest."""
    days = np.asarray(hourly).reshape(7, 24).mean(axis=1)
    return float((days.sum() + days.max() - days.min()) / 7)


def plan(row, interval, q):
    """Maximize over endpoints and days separately for each objective."""
    b, e = [np.array(row[s][:168]) for s in ("b", "e")]
    a = (e + q*b)**2
    b_client = (-e + q*b)**2
    c = [((q + SCALE*u)*b)**2 for u in interval]
    # The equal-client objective must use one common adverse day distribution.
    average = max(adverse((a + b_client + v)/3) for v in c)
    risks = [adverse(a), adverse(b_client), max(adverse(v) for v in c)]
    return [*risks, max(risks), average]


def realized(row, q):
    """The actual count enters only after the order has been fixed."""
    b, e = [np.array(row[s][168:168 + row["n"]]) for s in ("b", "e")]
    return np.array([np.mean(z*z) for z in (e+q*b, -e+q*b, (q+SCALE*row["actual"])*b)])


def next_cutoff(row, q):
    """Size of the next short-position cutoff, in contracts, at a given buy q."""
    a, b = plan(row, (0, 0), q + TICK)[:2]
    btc = adverse(np.array(row["b"][:168])**2)
    return (q + np.sqrt(max(a, b)/btc)) / SCALE


def jan8():
    row, n, last, weekly, pad, interval = forecast()
    # Beyond max(|endpoints|), moving farther away can only raise H and C.
    # Include the first grid point beyond the interval. No fixed trading cap.
    bound = int(np.ceil(SCALE * max(map(abs, interval)) / TICK))
    scores = {j: plan(row, interval, j*TICK) for j in range(-bound, bound + 1)}
    ticks = [min(scores, key=lambda j: (scores[j][column], abs(j))) for column in [3, 4]]
    assert ticks == [32, 37] and n == 255 and last == -20064
    for ref in json.loads((DATA / "accounts/account_verification.json").read_bytes())["january_8_planning"]:
        expect = [ref[k] for k in ["A", "B", "C", "plan_worst", "plan_average"]]
        np.testing.assert_allclose(scores[round(ref["q"] / TICK)], expect, rtol=0, atol=1e-7)
    print(f"Weekly ridge {weekly:.2f}, padding {pad:.2f}, interval [{interval[0]:.2f}, {interval[1]:.2f}]")
    print(f"Cutoffs for buys of 32 and 33 ticks: {next_cutoff(row,.031):.2f} and {next_cutoff(row,.032):.2f}")
    print("  Buy     A         B          C       Maximum   Average")
    for j in (27, 31, 32, 33, 37, 41):
        print(f"{j*TICK:.3f} " + "".join(f"{v:10.2f}" for v in scores[j]))
    return scores


def tex_curves(scores):
    """Output the plotted ticks in dollars squared, without any TeX dependencies."""
    lines = ["% Regenerate with python -I -B example.py --tex curves.tex"]
    for column, name in [(3, "worst"), (4, "mean")]:
        points = " ".join(f"({j},{scores[j][column]:.6f})" for j in range(27, 42))
        lines.append(r"\def" + "\\" + name + "curve{" + points + "}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", type=Path, help="Save the two January 8 curves to a new TeX file.")
    args = parser.parse_args()
    values = jan8()
    if args.tex:
        with args.tex.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(tex_curves(values))
