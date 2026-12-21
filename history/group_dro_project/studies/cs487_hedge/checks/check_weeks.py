"""Independent rebuild of the weekly table. Standard library only; imports nothing from src.

Recomputes every column of weeks.csv from the raw snapshots and the release
calendar, compares them, and checks the proposal's worked week and the handoff
closes. Prints counts and field names only, never a 2025 value.

Usage:
    python -I -B check_weeks.py --data-dir <data dir> --derived <derived dir> --handoff <handoff dir> --out <result.json>
"""
import argparse
import csv
import datetime as dt
import json
import math
import statistics
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HOUR = 3600
PRECEDENCE = ["label_not_tuesday", "label_missing", "release_unverified", "label_cutoff",
              "public_history_short", "price_gap_pre", "price_gap_post"]


def epoch(stamp):
    return int(dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--derived", required=True, type=Path)
    ap.add_argument("--handoff", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    raw = a.data_dir / "raw"
    problems = []

    positions = {}
    for r in json.loads((raw / "cftc" / "tff_futures_only_133741.json").read_text(encoding="utf-8")):
        positions[r["report_date_as_yyyy_mm_dd"][:10]] = (int(r["lev_money_positions_long"]), int(r["lev_money_positions_short"]))
    calendar = list(csv.DictReader(open(a.derived / "release_calendar.csv", encoding="utf-8", newline="")))
    assert [c["report_date"] for c in calendar] == sorted(positions)
    released = [(c["report_date"], epoch(c["release_utc"]), c["release_basis"], c["release_verified"], c["release_utc"])
                for c in calendar]
    planned = [(c["report_date"], epoch(c["planned_release_utc"])) for c in calendar]

    closes = {"btc": {}, "eth": {}}
    for product, key in (("BTC-USD", "btc"), ("ETH-USD", "eth")):
        for f in sorted((raw / "coinbase" / product).glob("*.json")):
            for candle in json.loads(f.read_text(encoding="utf-8")):
                closes[key][candle[0] + HOUR] = float(candle[4])
    table_closes = 0
    for row in csv.DictReader(open(a.derived / "closes_hourly.csv", encoding="utf-8", newline="")):
        t = epoch(row["close_utc"])
        for key, col in (("btc", "btc_usd"), ("eth", "eth_usd")):
            have = closes[key].get(t)
            if (row[col] == "") != (have is None) or (have is not None and float(row[col]) != have):
                problems.append(f"closes_hourly {row['close_utc']} {col}")
            table_closes += row[col] != ""
    if table_closes != len(closes["btc"]) + len(closes["eth"]):
        problems.append("closes_hourly does not hold every raw close")

    weeks = list(csv.DictReader(open(a.derived / "weeks.csv", encoding="utf-8", newline="")))
    if len(weeks) != 313:
        problems.append(f"{len(weeks)} weeks, expected 313")
    first_val, first_test = epoch("2024-01-03T12:00:00Z"), epoch("2025-01-08T12:00:00Z")
    compared = 0
    for n, w in enumerate(weeks):
        tuesday = dt.date(2020, 1, 7) + dt.timedelta(days=7 * n)
        decision = int(dt.datetime(tuesday.year, tuesday.month, tuesday.day, 12, tzinfo=dt.timezone.utc).timestamp()) + 24 * HOUR
        split = "train" if tuesday.year <= 2023 else "validation" if tuesday.year == 2024 else "test"
        exp, flags = {"week": str(tuesday), "split": split}, []
        exp["decision_utc"] = dt.datetime.fromtimestamp(decision, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        key = str(tuesday)
        if key in positions:
            lg, sh = positions[key]
            rel = next(x for x in released if x[0] == key)
            exp.update(label_report_date=key, report_dated_other_day="", label_long=str(lg), label_short=str(sh),
                       label_net=str(lg - sh), label_release_basis=rel[2], label_release_utc=rel[4])
            if not rel[1] > decision:
                problems.append(f"{key}: label public at its own decision")
            if (split == "train" and not rel[1] < first_val) or (split == "validation" and not rel[1] < first_test):
                flags.append("label_cutoff")
        else:
            near = [d for d in positions if str(tuesday - dt.timedelta(days=3)) <= d < key]
            flags.append("label_not_tuesday" if near else "label_missing")
            exp.update(label_report_date="", report_dated_other_day=near[-1] if near else "", label_long="", label_short="",
                       label_net="", label_release_basis="", label_release_utc="")
        public = [x for x in released if x[1] < decision]
        exp["public_report_date_by_plan"] = [d for d, t in planned if t < decision][-1]
        exp["public_release_utc"] = public[-1][4]
        if len(public) < 8:
            flags.append("public_history_short")
        nets = [positions[x[0]][0] - positions[x[0]][1] for x in public]
        last = public[-1]
        exp.update(n_public_reports=str(len(public)), public_report_date=last[0], public_release_basis=last[2],
                   public_long=str(positions[last[0]][0]), public_short=str(positions[last[0]][1]),
                   prev_public_report_date=public[-2][0], x_last_count=str(nets[-1]), x_change=str(nets[-1] - nets[-2]),
                   x_age_days=str((tuesday + dt.timedelta(days=1) - dt.date.fromisoformat(last[0])).days))
        floats = {f"avg_last{k}": statistics.fmean(nets[-k:]) for k in (2, 4, 8)}
        lo = str(tuesday + dt.timedelta(days=1) - dt.timedelta(days=70))
        if any(x[3] != "1" and lo < x[0] <= str(tuesday + dt.timedelta(days=1)) for x in released):
            flags.append("release_unverified")
        pre = {k: [closes[k].get(decision - HOUR * j) for j in range(168, -1, -1)] for k in closes}
        post = {k: [closes[k].get(decision + HOUR * j) for j in range(1, 25)] for k in closes}
        for k in closes:
            exp[f"n_pre_{k}"] = str(sum(v is not None for v in pre[k]))
            exp[f"n_post_{k}"] = str(sum(v is not None for v in post[k]))
        if exp["n_pre_btc"] != "169" or exp["n_pre_eth"] != "169":
            flags.append("price_gap_pre")
        if exp["n_post_btc"] != "24" or exp["n_post_eth"] != "24":
            flags.append("price_gap_post")
        if exp["n_pre_btc"] == "169":
            b = pre["btc"]
            floats["x_ret7d"] = b[-1] / b[0] - 1.0
            floats["x_vol_hourly"] = statistics.stdev([b[i + 1] / b[i] - 1.0 for i in range(168)])
        else:
            exp["x_ret7d"] = exp["x_vol_hourly"] = ""
        ordered = [f for f in PRECEDENCE if f in flags]
        exp.update(eligible=str(int(not ordered)), exclusion_reason=ordered[0] if ordered else "", all_flags=";".join(ordered))
        for field, value in exp.items():
            compared += 1
            if w[field] != value:
                problems.append(f"{key}: {field}")
        for field, value in floats.items():
            compared += 1
            if w[field] == "" or not math.isclose(float(w[field]), value, rel_tol=1e-12, abs_tol=1e-15):
                problems.append(f"{key}: {field}")
        if not epoch(w["public_release_utc"]) < decision:
            problems.append(f"{key}: public report released after the decision")
        if w["label_release_utc"] and not epoch(w["label_release_utc"]) > decision:
            problems.append(f"{key}: label released before the decision")

    # the proposal's worked week, a 2023 training week
    june = next(w for w in weeks if w["week"] == "2023-06-13")
    worked = {
        "decision_utc": june["decision_utc"] == "2023-06-14T12:00:00Z",
        "public report 2023-06-06, 2,397 long, 7,625 short": (june["public_report_date"], june["public_long"], june["public_short"]) == ("2023-06-06", "2397", "7625"),
        "last count -5,228": june["x_last_count"] == "-5228",
        "change -454": june["x_change"] == "-454",
        "age 8 days": june["x_age_days"] == "8",
        "seven-day return -3.45%": round(100 * float(june["x_ret7d"]), 2) == -3.45,
        "hourly volatility 0.39%": round(100 * float(june["x_vol_hourly"]), 2) == 0.39,
        "label 1,859 long, 7,634 short, net -5,775": (june["label_long"], june["label_short"], june["label_net"]) == ("1859", "7634", "-5775"),
        "eligible": june["eligible"] == "1",
    }
    problems += [f"worked week: {name}" for name, ok in worked.items() if not ok]

    handoff = list(csv.DictReader(open(a.handoff / "helpers" / "june_2023_closes.csv", encoding="utf-8", newline="")))
    same = sum(closes["btc"].get(epoch(r["close_utc"])) == float(r["btc_usd"]) and
               closes["eth"].get(epoch(r["close_utc"])) == float(r["eth_usd"]) for r in handoff)
    if (len(handoff), same) != (170, 170):
        problems.append(f"handoff closes: {same} of {len(handoff)} equal the snapshot")

    result = {"check": "check_weeks", "weeks": len(weeks), "fields_compared": compared, "worked_week": worked,
              "handoff_closes_equal": f"{same} of {len(handoff)}", "problems": problems, "passed": not problems}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
