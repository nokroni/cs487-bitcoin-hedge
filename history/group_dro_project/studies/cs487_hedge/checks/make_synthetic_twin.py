"""Build a SYNTHETIC twin of a data run for rehearsing analysis code.

The twin keeps the real calendar structure (weeks, splits, eligibility, release
dates, missing hours) and replaces every position and every price with seeded
random numbers. Analysis scripts can then be debugged end to end without
producing or showing any real outcome. Nothing from the twin is evidence.

Reads the real weekly table for its structural columns only and prints no value.

Usage:
    python -I -B make_synthetic_twin.py --data-dir <real data dir> --out <new folder> [--seed 1]
"""
import argparse
import csv
import datetime as dt
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HOUR = 3600
VALUE_COLUMNS = ["label_long", "label_short", "label_net", "public_long", "public_short", "x_last_count", "x_change",
                 "avg_last2", "avg_last4", "avg_last8", "x_ret7d", "x_vol_hourly"]


def epoch(stamp):
    return int(dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp())


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def to_csv(rows, fields):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--position-scale", type=float, default=1.0,
                    help="multiplies the synthetic positions: small values make every order zero, large ones reach the 0.100 cap")
    ap.add_argument("--position-noise", type=float, default=0.0,
                    help="standard deviation of independent noise added to each report's count: large values favor longer averaging windows")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    derived = a.data_dir / "derived"
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out / "SYNTHETIC.txt", "SYNTHETIC FIXTURE. Positions and prices in this folder are seeded random numbers, "
                                   f"not market data (seed {a.seed}). Nothing here is evidence.\n")

    # calendar: copied unchanged (dates only)
    calendar_text = (derived / "release_calendar.csv").read_text(encoding="utf-8")
    write(a.out / "derived" / "release_calendar.csv", calendar_text)
    report_dates = [r["report_date"] for r in csv.DictReader(io.StringIO(calendar_text))]

    # synthetic positions: a drifting random walk in contracts
    steps = rng.normal(-45.0, 650.0, len(report_dates))
    level = -3000.0 + np.cumsum(steps) + rng.normal(0.0, 1.0, len(report_dates)) * a.position_noise
    net = dict(zip(report_dates, np.round(a.position_scale * level).astype(int).tolist()))
    write(a.out / "raw" / "cftc" / "tff_futures_only_133741.json", json.dumps([
        {"report_date_as_yyyy_mm_dd": d + "T00:00:00.000", "lev_money_positions_long": str(max(v, 0) + 1000),
         "lev_money_positions_short": str(max(v, 0) + 1000 - v)} for d, v in net.items()]))

    # synthetic prices on the real hour grid, keeping the real missing hours
    grid_text = (derived / "closes_hourly.csv").read_text(encoding="utf-8")
    grid = list(csv.DictReader(io.StringIO(grid_text)))
    n = len(grid)
    common = rng.normal(0, 0.004, n)
    btc = np.round(30000.0 * np.exp(np.cumsum(common + rng.normal(0, 0.002, n))), 2)
    eth = np.round(2000.0 * np.exp(np.cumsum(1.1 * common + rng.normal(0, 0.004, n))), 2)
    pages = {"BTC-USD": [], "ETH-USD": []}
    for i, row in enumerate(grid):
        start = epoch(row["close_utc"]) - HOUR
        for col, product, series in (("btc_usd", "BTC-USD", btc), ("eth_usd", "ETH-USD", eth)):
            if row[col] != "":  # the real series has a close for this hour
                row[col] = repr(float(series[i]))
                pages[product].append([start, float(series[i]), float(series[i]), float(series[i]), float(series[i]), 1.0])
            else:
                series[i] = np.nan
    write(a.out / "derived" / "closes_hourly.csv", to_csv(grid, ["close_utc", "btc_usd", "eth_usd"]))
    write(a.out / "derived" / "price_gaps.csv", (derived / "price_gaps.csv").read_text(encoding="utf-8"))
    for product, candles in pages.items():
        write(a.out / "raw" / "coinbase" / product / "synthetic.json", json.dumps(candles[::-1]))
    first = epoch(grid[0]["close_utc"])

    # weekly table: structure kept, values replaced
    with open(derived / "weeks.csv", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        weeks = []
        for r in reader:
            for col in VALUE_COLUMNS:
                blank = r[col] == ""
                r[col] = "" if blank else "?"
            weeks.append(r)
    position = {d: i for i, d in enumerate(report_dates)}
    for r in weeks:
        if r["label_net"] == "?":
            value = net[r["label_report_date"]]
            r["label_net"], r["label_long"], r["label_short"] = value, max(value, 0) + 1000, max(value, 0) + 1000 - value
        last = net[r["public_report_date"]]
        r["x_last_count"], r["public_long"], r["public_short"] = last, max(last, 0) + 1000, max(last, 0) + 1000 - last
        r["x_change"] = last - net[r["prev_public_report_date"]]
        end = position[r["public_report_date"]]
        for k in (2, 4, 8):
            r[f"avg_last{k}"] = repr(float(np.mean([net[d] for d in report_dates[end - k + 1: end + 1]])))
        if r["x_ret7d"] == "?":
            i = (epoch(r["decision_utc"]) - first) // HOUR
            window = btc[i - 168: i + 1]
            r["x_ret7d"] = repr(float(window[-1] / window[0] - 1.0))
            r["x_vol_hourly"] = repr(float(np.std(window[1:] / window[:-1] - 1.0, ddof=1)))
    assert not any(v == "?" for r in weeks for v in r.values())
    write(a.out / "derived" / "weeks.csv", to_csv(weeks, fields))
    print(f"synthetic twin written: {len(weeks)} weeks, {len(report_dates)} reports, {n} hours")


if __name__ == "__main__":
    main()
