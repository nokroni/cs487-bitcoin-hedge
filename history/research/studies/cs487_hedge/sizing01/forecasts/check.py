"""Replay the last-count, weekly ridge and joint orders starting in 2022.

This retrospective check keeps the archived Wednesday eligibility flags. Run
python -B check.py --fetch once to pin the missing March 2023 closing prices.
Subsequent runs use only the saved inputs and the local study archive.
"""

import argparse
import csv
import hashlib
import json
import runpy
import sys
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np


HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]


def march_prices(books, fetch):
    folder = HERE / "inputs"
    folder.mkdir(exist_ok=True)
    first_open = int(datetime(2023, 3, 4, 16, tzinfo=timezone.utc).timestamp())
    for product in ("BTC-USD", "ETH-USD"):
        url = (f"https://api.exchange.coinbase.com/products/{product}/candles"
               "?granularity=3600&start=2023-03-04T16:00:00Z&end=2023-03-04T22:00:00Z")
        path = folder / f"{product}.json"
        meta = folder / f"{product}.source.json"
        if fetch and not path.exists():
            with urlopen(Request(url, headers={"User-Agent": "cs487-hedge-study"}), timeout=20) as response:
                payload = response.read()
                info = {"request_url": url, "response_date": response.headers.get("Date"),
                        "sha256": hashlib.sha256(payload).hexdigest()}
            path.write_bytes(payload)
            meta.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        data = path.read_bytes()
        info = json.loads(meta.read_bytes())
        assert info["request_url"] == url and info["sha256"] == hashlib.sha256(data).hexdigest()
        quotes = {t + 3600: Fraction(close) for t, _, _, _, close, _ in json.loads(data, parse_float=Decimal)
                  if first_open <= t <= first_open + 6 * 3600}
        assert set(quotes) == set(range(first_open + 3600, first_open + 8 * 3600, 3600))
        book = books["2025"][product]  # The original archive also covers 2020-24.
        missing = sorted(set(quotes) - set(book))
        assert missing == [first_open + k * 3600 for k in (3, 4, 5)]
        assert all(book[t] == quotes[t] for t in set(quotes) & set(book))
        book.update(quotes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    study = args.study.resolve()
    wf = runpy.run_path(str(study / "walkforward01/study.py"))
    audit = runpy.run_path(str(study / "walkforward01/verify.py"))
    sys.path.insert(0, str(study / "horizon01"))
    horizon = runpy.run_path(str(study / "horizon01/score.py"))
    original, later = wf["original_and_followup"](study, study / "walkforward01/inputs/followup")
    stamp = wf["stamp"]
    eligible = sorted((r for r in original + later if r["eligible"] == "1"), key=lambda r: stamp(r["decision_utc"]))
    dated = [(r, stamp(r["decision_utc"]), stamp(r["label_release_utc"])) for r in eligible]
    archive = {r["decision_utc"]: r for r in wf["csv_rows"](study / "horizon01/weekly.csv")}
    cols = audit["XCOLS"]

    def predict(fit, row, penalty):
        features = np.array([float(row[k]) for k in cols])
        return audit["refit"](fit, features, penalty)[0]

    def tuning_rows(year):
        end = stamp(f"{year + 1}-01-01T00:00:00Z")
        return [r for r, _, released in dated if r["decision_utc"][:4] == str(year) and released < end]

    train, valid = tuning_rows(2020), tuning_rows(2021)
    rmse = {}
    for penalty in (0.001, 0.01, 0.1, 1.0):
        errors = [predict(train, r, penalty) - int(r["label_net"]) for r in valid]
        rmse[penalty] = float(np.sqrt(np.mean(np.square(errors))))
    penalty = min(rmse, key=lambda p: (rmse[p], -p))
    books, _, _ = horizon["prices"](study)
    march_prices(books, args.fetch)
    records = []
    for row, t, target_release in dated:
        date = row["decision_utc"]
        if date[:4] < "2022":
            continue
        assert stamp(row["public_release_utc"]) <= t < target_release
        past = [r for r, decision, released in dated if decision < t and released <= t]
        book = books["2026" if row["split"] == "followup" else "2025"]
        n = min((target_release - t) // 3600, 168)
        assert 24 <= n <= 168
        paths = [[book[product][t + h * 3600] for h in range(-168, n + 1)] for product in ("BTC-USD", "ETH-USD")]
        db, de = map(wf["changes"], paths)
        pre = wf["moments"](db[:168], de[:168])
        b, e = np.array(db[:168], dtype=float), np.array(de[:168], dtype=float)
        last = int(row["x_last_count"])
        weekly = predict(past, row, penalty)
        candidates = {"last": [last], "weekly": [weekly], "joint": [last, weekly]}
        ticks = {}
        for key, counts in candidates.items():
            ticks[key] = wf["order"]([wf["exposure"](f) for f in counts], pre)
            assert ticks[key] == audit["enumerate_orders"](b, e, counts)
        actual = int(row["label_net"])
        result = {"decision_utc": date, "target_release_utc": row["label_release_utc"], "training_n": len(past),
                  "in_original_97": int(date in archive), "last_forecast": last, "weekly_forecast": weekly,
                  "actual_count": actual, "release_window_hours": n}
        for method, tick in ticks.items():
            result[method + "_order_btc"] = f"{tick / 1000:.3f}"
            for label, h in (("release", n), ("24h", 24)):
                risks = horizon["account_scores"](db[168:168+h], de[168:168+h], tick, actual)
                result[f"{method}_{label}_risk"] = float(max(risks))
        if date in archive:
            old = archive[date]
            forecast_old = predict(past, row, 0.001)
            assert abs(forecast_old - float(old["weekly_forecast"])) < 1e-6
            assert ticks["last"] == int(old["last_ticks"]) and n == int(old["primary_hours"])
            assert abs(result["last_release_risk"] - float(old["last_primary_risk"])) < 1e-8
            for key, counts in (("weekly", [forecast_old]), ("joint", [last, forecast_old])):
                assert audit["enumerate_orders"](b, e, counts) == int(old[key + "_ticks"])
        records.append(result)
    assert len(archive) == sum(r["in_original_97"] for r in records) == 97
    with (HERE / "weekly.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print("2020 tuning fit:", len(train), "2021 validation:", len(valid), "RMSE:", rmse, "penalty:", penalty)
    for year in ("2022", "2023", "2024", "2025", "2026", "added", "original dates", "all"):
        if year == "added":
            rows = [r for r in records if not r["in_original_97"]]
        elif year == "original dates":
            rows = [r for r in records if r["in_original_97"]]
        elif year == "all":
            rows = records
        else:
            rows = [r for r in records if r["decision_utc"].startswith(year)]
        change = sum(r["weekly_order_btc"] != r["joint_order_btc"] for r in rows)
        any_order = sum(any(float(r[p + "_order_btc"]) for p in ("last", "weekly", "joint")) for r in rows)
        print(year, "weeks:", len(rows), "training range:", (rows[0]["training_n"], rows[-1]["training_n"]),
              "any trade:", any_order, "joint changed weekly order:", change)


if __name__ == "__main__":
    main()
