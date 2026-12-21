"""Audit the Coinbase hourly closes against a second source. Standard library only.

1. Raw Coinbase candles: structure, ordering, the list of missing hours.
2. Binance BTCUSDT and ETHUSDT one-hour klines (checksummed monthly files):
   time alignment (correlation of hourly returns at lags -1, 0, +1), level
   agreement by year, and whether the market traded in each hour Coinbase lacks.

Binance supplies no study input. Level differences reflect the venue and the
USDT quote, so they are reported, not used to exclude anything.

Usage:
    python -I -B check_prices.py --data-dir <data dir> --derived <derived dir> --out <result.json>
"""
import argparse
import csv
import datetime as dt
import io
import json
import math
import statistics
import sys
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HOUR = 3600
FIRST = int(dt.datetime(2019, 12, 25, 1, tzinfo=dt.timezone.utc).timestamp())
LAST = int(dt.datetime(2026, 1, 1, 12, tzinfo=dt.timezone.utc).timestamp())


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def corr(x, y):
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(math.fsum((a - mx) ** 2 for a in x) * math.fsum((b - my) ** 2 for b in y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--derived", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    raw = a.data_dir / "raw"
    problems, result = [], {"check": "check_prices"}

    coinbase = {}
    for product in ("BTC-USD", "ETH-USD"):
        series, bad = {}, 0
        for f in sorted((raw / "coinbase" / product).glob("*.json")):
            for t, low, high, open_, close, volume in json.loads(f.read_text(encoding="utf-8")):
                if t + HOUR in series or t % HOUR or not (0 < low <= min(open_, close) and max(open_, close) <= high) or volume < 0:
                    bad += 1
                series[t + HOUR] = close
        if bad:
            problems.append(f"{product}: {bad} malformed or duplicate candles")
        if min(series) < FIRST or max(series) > LAST:
            problems.append(f"{product}: candle outside the requested range")
        coinbase[product] = series
    missing = sorted((iso(t), p) for p, s in coinbase.items() for t in range(FIRST, LAST + 1, HOUR) if t not in s)
    listed = sorted((r["close_utc"], r["product"]) for r in csv.DictReader(open(a.derived / "price_gaps.csv", encoding="utf-8", newline="")) if r["close_utc"])
    if missing != listed:
        problems.append("price_gaps.csv differs from the gaps found in the raw candles")
    result["coinbase_closes"] = {p: len(s) for p, s in coinbase.items()}
    result["coinbase_missing_hours"] = len(missing)

    binance = {}
    for symbol in ("BTCUSDT", "ETHUSDT"):
        series, volume = {}, {}
        for z in sorted((raw / "binance" / symbol).glob("*.zip")):
            with zipfile.ZipFile(z) as archive:
                member = archive.infolist()[0]
                for line in io.TextIOWrapper(archive.open(member), encoding="ascii"):
                    cells = line.split(",")
                    if not cells[0].isdigit():
                        continue
                    opened = int(cells[0])
                    opened = opened // 1_000_000 if opened > 10 ** 14 else opened // 1000  # microseconds from 2025
                    series[opened + HOUR] = float(cells[4])
                    volume[opened + HOUR] = float(cells[5])
        binance[symbol] = (series, volume)
    result["binance_closes_in_range"] = {s: sum(FIRST <= t <= LAST for t in v[0]) for s, v in binance.items()}

    pairs = {"BTC-USD": "BTCUSDT", "ETH-USD": "ETHUSDT"}
    result["alignment"], result["level_ratio_coinbase_over_binance"] = {}, {}
    for product, symbol in pairs.items():
        cb, bn = coinbase[product], binance[symbol][0]
        ret = {}
        for name, s in (("cb", cb), ("bn", bn)):
            ret[name] = {t: math.log(s[t] / s[t - HOUR]) for t in s if t - HOUR in s and FIRST <= t <= LAST}
        lags = {}
        for lag in (-1, 0, 1):
            common = [t for t in ret["cb"] if t + lag * HOUR in ret["bn"]]
            lags[str(lag)] = round(corr([ret["cb"][t] for t in common], [ret["bn"][t + lag * HOUR] for t in common]), 4)
        result["alignment"][product] = lags
        if not (lags["0"] > 0.95 and lags["0"] > lags["-1"] + 0.5 and lags["0"] > lags["1"] + 0.5):
            problems.append(f"{product}: hourly returns are not aligned with Binance at lag 0")
        by_year = {}
        for t in cb:
            if t in bn:
                by_year.setdefault(iso(t)[:4], []).append(cb[t] / bn[t] - 1.0)
        result["level_ratio_coinbase_over_binance"][product] = {
            y: {"hours": len(v), "median_pct": round(100 * statistics.median(v), 3),
                "p99_abs_pct": round(100 * sorted(abs(x) for x in v)[int(0.99 * len(v))], 3),
                "max_abs_pct": round(100 * max(abs(x) for x in v), 3)}
            for y, v in sorted(by_year.items())}
    result["coinbase_gaps_seen_on_binance"] = [
        {"close_utc": stamp, "product": product,
         "binance_has_candle": (t := int(dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp())) in binance[pairs[product]][0],
         "binance_traded": binance[pairs[product]][1].get(t, 0.0) > 0}
        for stamp, product in missing]
    result["binance_missing_hours_in_range"] = {s: sum(1 for t in range(FIRST, LAST + 1, HOUR) if t not in v[0]) for s, v in binance.items()}
    result.update(problems=problems, passed=not problems)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
