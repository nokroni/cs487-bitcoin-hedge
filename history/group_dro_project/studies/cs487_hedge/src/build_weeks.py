"""Build the hourly close table and the weekly table (one row per Tuesday, 2020 to 2025).

Reads the raw snapshots and the release calendar. Prints counts and dates only:
no position or price input of any week is printed (protocol D13).

Usage:
    python -I -B build_weeks.py --data-dir <data dir> --out <derived dir>
"""
from __future__ import annotations

import argparse
import bisect
import csv
import datetime as dt
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script folder
import common as C  # noqa: E402

UTC = dt.timezone.utc
FIRST_CLOSE = dt.datetime(2019, 12, 25, 1, tzinfo=UTC)
LAST_CLOSE = dt.datetime(2026, 1, 1, 12, tzinfo=UTC)
FIRST_TUESDAY, LAST_TUESDAY = dt.date(2020, 1, 7), dt.date(2025, 12, 30)
SPLITS = {2020: "train", 2021: "train", 2022: "train", 2023: "train", 2024: "validation", 2025: "test"}
FIRST_VALIDATION_DECISION = dt.datetime(2024, 1, 3, 12, tzinfo=UTC)
FIRST_TEST_DECISION = dt.datetime(2025, 1, 8, 12, tzinfo=UTC)
REASONS = ["label_not_tuesday", "label_missing", "release_unverified", "label_cutoff",
           "public_history_short", "price_gap_pre", "price_gap_post"]
PRODUCTS = {"btc_usd": "BTC-USD", "eth_usd": "ETH-USD"}


def load_closes(raw: Path, product: str) -> dict[int, str]:
    """Close time (epoch seconds) -> close price exactly as the API wrote it."""
    out: dict[int, str] = {}
    for f in sorted((raw / "coinbase" / product).glob("*.json")):
        for row in json.loads(f.read_bytes(), parse_float=str, parse_int=str):
            close_time = int(row[0]) + 3600
            assert close_time not in out, f"duplicate candle in {f.name}"
            out[close_time] = row[4]
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    C.write_new_text(path, buf.getvalue())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    raw = args.data_dir / "raw"

    # hourly closes
    first, last = int(FIRST_CLOSE.timestamp()), int(LAST_CLOSE.timestamp())
    hours = (last - first) // 3600 + 1
    literal = {col: load_closes(raw, product) for col, product in PRODUCTS.items()}
    for col, series in literal.items():
        assert all(first <= t <= last and (t - first) % 3600 == 0 for t in series), f"{col}: close outside the hour grid"
    close_rows, gap_rows = [], []
    price = {col: np.full(hours, np.nan) for col in PRODUCTS}
    for i in range(hours):
        t = first + 3600 * i
        stamp = C.fmt_utc(dt.datetime.fromtimestamp(t, UTC))
        row = {"close_utc": stamp}
        for col in PRODUCTS:
            value = literal[col].get(t, "")
            row[col] = value
            if value == "":
                gap_rows.append({"close_utc": stamp, "product": PRODUCTS[col]})
            else:
                price[col][i] = float(value)
        close_rows.append(row)
    write_csv(args.out / "closes_hourly.csv", close_rows)
    write_csv(args.out / "price_gaps.csv", gap_rows or [{"close_utc": "", "product": ""}])

    # reports and their release times
    net, long_short = {}, {}
    for r in json.loads((raw / "cftc" / "tff_futures_only_133741.json").read_bytes()):
        d = dt.date.fromisoformat(r["report_date_as_yyyy_mm_dd"][:10])
        lg, sh = int(r["lev_money_positions_long"]), int(r["lev_money_positions_short"])
        net[d], long_short[d] = lg - sh, (lg, sh)
    calendar = list(csv.DictReader(io.StringIO((args.out / "release_calendar.csv").read_text(encoding="utf-8"))))
    report_dates = [dt.date.fromisoformat(r["report_date"]) for r in calendar]
    assert report_dates == sorted(net), "calendar and positions list different reports"
    cal = {dt.date.fromisoformat(r["report_date"]): r for r in calendar}
    release = [C.parse_utc(r["release_utc"]) for r in calendar]
    planned = [C.parse_utc(r["planned_release_utc"]) for r in calendar]
    assert release == sorted(release) and planned == sorted(planned)
    unverified = [d for d in report_dates if cal[d]["release_verified"] != "1"]

    rows = []
    tuesday = FIRST_TUESDAY
    while tuesday <= LAST_TUESDAY:
        decision = dt.datetime(tuesday.year, tuesday.month, tuesday.day, 12, tzinfo=UTC) + dt.timedelta(days=1)
        split = SPLITS[tuesday.year]
        flags = []
        row = {"week": str(tuesday), "split": split, "decision_utc": C.fmt_utc(decision)}

        # label
        has_label = tuesday in net
        other_day = [d for d in report_dates if tuesday - dt.timedelta(days=6) <= d < tuesday]
        if not has_label:
            flags.append("label_not_tuesday" if other_day and other_day[-1] > tuesday - dt.timedelta(days=4) else "label_missing")
        row["label_report_date"] = str(tuesday) if has_label else ""
        row["report_dated_other_day"] = "" if has_label or not other_day else str(other_day[-1])
        row["label_release_utc"] = cal[tuesday]["release_utc"] if has_label else ""
        row["label_release_basis"] = cal[tuesday]["release_basis"] if has_label else ""
        row["label_long"], row["label_short"] = long_short[tuesday] if has_label else ("", "")
        row["label_net"] = net[tuesday] if has_label else ""
        if has_label:
            label_release = C.parse_utc(cal[tuesday]["release_utc"])
            assert label_release > decision, f"label of {tuesday} was public at its own decision"
            cutoff = {"train": FIRST_VALIDATION_DECISION, "validation": FIRST_TEST_DECISION}.get(split)
            if cutoff is not None and not label_release < cutoff:
                flags.append("label_cutoff")

        # public reports at the decision
        n_public = bisect.bisect_left(release, decision)
        public = report_dates[:n_public]
        n_public_planned = bisect.bisect_left(planned, decision)
        row["n_public_reports"] = n_public
        if n_public < 8:
            flags.append("public_history_short")
        last_public = public[-1]
        row["public_report_date"] = str(last_public)
        row["public_release_utc"] = cal[last_public]["release_utc"]
        row["public_release_basis"] = cal[last_public]["release_basis"]
        row["public_long"], row["public_short"] = long_short[last_public]
        row["prev_public_report_date"] = str(public[-2])
        row["public_report_date_by_plan"] = str(report_dates[n_public_planned - 1])
        row["x_last_count"] = net[last_public]
        row["x_change"] = net[last_public] - net[public[-2]]
        row["x_age_days"] = (decision.date() - last_public).days
        for k in (2, 4, 8):
            row[f"avg_last{k}"] = repr(float(np.mean([net[d] for d in public[-k:]])))
        window_start = decision.date() - dt.timedelta(days=70)
        if any(window_start < d <= decision.date() for d in unverified):
            flags.append("release_unverified")

        # prices
        i = (int(decision.timestamp()) - first) // 3600
        pre = {col: price[col][i - 168: i + 1] for col in PRODUCTS}
        post = {col: price[col][i + 1: i + 25] for col in PRODUCTS}
        for col in PRODUCTS:
            row[f"n_pre_{col[:3]}"] = int(np.isfinite(pre[col]).sum())
            row[f"n_post_{col[:3]}"] = int(np.isfinite(post[col]).sum())
        if any(row[f"n_pre_{c}"] != 169 for c in ("btc", "eth")):
            flags.append("price_gap_pre")
        if any(row[f"n_post_{c}"] != 24 for c in ("btc", "eth")):
            flags.append("price_gap_post")
        if row["n_pre_btc"] == 169:
            btc = pre["btc_usd"]
            row["x_ret7d"] = repr(float(btc[-1] / btc[0] - 1.0))
            row["x_vol_hourly"] = repr(float(np.std(btc[1:] / btc[:-1] - 1.0, ddof=1)))
        else:
            row["x_ret7d"] = row["x_vol_hourly"] = ""

        ordered = [f for f in REASONS if f in flags]
        row["eligible"] = int(not ordered)
        row["exclusion_reason"] = ordered[0] if ordered else ""
        row["all_flags"] = ";".join(ordered)
        rows.append(row)
        tuesday += dt.timedelta(days=7)

    write_csv(args.out / "weeks.csv", rows)

    by_split = {}
    for split in ("train", "validation", "test"):
        part = [r for r in rows if r["split"] == split]
        by_split[split] = {
            "calendar_weeks": len(part),
            "tuesday_records": sum(1 for r in part if r["label_report_date"]),
            "eligible": sum(r["eligible"] for r in part),
            "excluded_by_reason": dict(Counter(r["exclusion_reason"] for r in part if not r["eligible"])),
            "age_days_counts": dict(sorted(Counter(r["x_age_days"] for r in part).items())),
        }
    summary = {
        "weeks": len(rows),
        "hour_grid": {"first_close": C.fmt_utc(FIRST_CLOSE), "last_close": C.fmt_utc(LAST_CLOSE), "hours": hours,
                      "closes_present": {PRODUCTS[c]: len(literal[c]) for c in PRODUCTS},
                      "closes_missing": {PRODUCTS[c]: hours - len(literal[c]) for c in PRODUCTS}},
        "by_split": by_split,
        "excluded_weeks": [{k: r[k] for k in ("week", "split", "decision_utc", "exclusion_reason", "all_flags",
                                               "report_dated_other_day", "n_pre_btc", "n_pre_eth", "n_post_btc", "n_post_eth")}
                           for r in rows if not r["eligible"]],
        "weeks_where_plan_and_observed_release_give_different_public_reports": [
            {k: r[k] for k in ("week", "decision_utc", "public_report_date", "public_report_date_by_plan")}
            for r in rows if r["public_report_date"] != r["public_report_date_by_plan"]],
        "weeks_with_age_not_8": [{k: r[k] for k in ("week", "split", "public_report_date", "x_age_days")}
                                 for r in rows if r["x_age_days"] != 8],
    }
    C.write_new_text(args.out / "weeks_summary.json", json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
