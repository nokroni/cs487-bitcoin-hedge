"""Write the coverage table, the per-week availability list and the manifest of a data run.

Shows dates and counts only (protocol D13). Requires the four check results.

Usage:
    python -I -B finalize_data.py --data-dir <data dir> --run-id <id>
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import platform
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script folder
import common as C  # noqa: E402

CHECKS = {
    "check_weeks": "Every column of the weekly table recomputed from the raw snapshots by separate standard-library code; "
                   "the proposal's June 14, 2023 week; the 170 handoff closes",
    "check_release_calendar": "Each release time follows the stated rule; every report the study uses has an observed timestamp "
                              "on its release day and none earlier; each notice-based date is backed by a passage of the saved "
                              "CFTC page; the public report at all 313 decisions, rebuilt from observed timestamps alone",
    "check_archive_values": "Leveraged Funds long and short counts in the API equal those printed in each archived weekly report "
                            "(compared by digest, values not displayed)",
    "check_prices": "Raw candle structure and gaps; hourly returns line up with Binance at lag 0; level agreement by year",
}
REASON_TEXT = {"label_not_tuesday": "report dated Monday", "price_gap_pre": "price gap before the decision"}


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    data, derived = a.data_dir, a.data_dir / "derived"
    weeks = read_csv(derived / "weeks.csv")
    calendar = {r["report_date"]: r for r in read_csv(derived / "release_calendar.csv")}
    cal_summary = json.loads((derived / "release_calendar_summary.json").read_text(encoding="utf-8"))
    wk_summary = json.loads((derived / "weeks_summary.json").read_text(encoding="utf-8"))
    gaps = [g for g in read_csv(derived / "price_gaps.csv") if g["close_utc"]]
    checks = {name: json.loads((data / "checks" / f"{name}.json").read_text(encoding="utf-8")) for name in CHECKS}
    assert all(c["passed"] for c in checks.values()), "a check did not pass"
    study = cal_summary["study_reports_from_2019_11_05"]

    # per-week availability list: dates and counts only
    keep = ["week", "split", "decision_utc", "label_report_date", "label_release_utc", "label_release_basis",
            "public_report_date", "public_release_utc", "public_release_basis", "x_age_days", "n_public_reports",
            "n_pre_btc", "n_pre_eth", "n_post_btc", "n_post_eth", "eligible", "exclusion_reason"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=keep, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    w.writerows(weeks)
    C.write_new_text(derived / "coverage_weeks.csv", buf.getvalue())

    # 1. weeks by split
    reasons = sorted({r["exclusion_reason"] for r in weeks if r["exclusion_reason"]})
    assert set(reasons) <= set(REASON_TEXT), f"unexpected exclusion reasons {reasons}"
    rows1, total = [], Counter()
    for split, years in (("train", "2020 to 2023"), ("validation", "2024"), ("test", "2025")):
        part = [r for r in weeks if r["split"] == split]
        counts = [len(part), sum(1 for r in part if r["label_report_date"]), sum(int(r["eligible"]) for r in part)]
        counts += [sum(1 for r in part if r["exclusion_reason"] == k) for k in REASON_TEXT]
        rows1.append([split, years] + counts)
        total.update(dict(enumerate(counts)))
    rows1.append(["all", "2020 to 2025"] + [total[i] for i in range(len(REASON_TEXT) + 3)])
    eligible_total = total[2]

    # 2. excluded weeks
    def epoch(stamp: str) -> int:
        return int(C.parse_utc(stamp).timestamp())

    rows2, gap_week = [], {}
    for r in weeks:
        if r["eligible"] == "1":
            continue
        if r["exclusion_reason"] == "label_not_tuesday":
            detail = f"the week's report is dated Monday {r['report_dated_other_day']}"
        else:
            d = epoch(r["decision_utc"])
            hit = [g for g in gaps if d - 168 * 3600 <= epoch(g["close_utc"]) <= d + 24 * 3600]
            for g in hit:
                gap_week[(g["close_utc"], g["product"])] = r["week"]
            hours = sorted({g["close_utc"] for g in hit})
            detail = (f"Coinbase lacks {len(hours)} hourly close{'s' if len(hours) > 1 else ''} "
                      f"({hours[0][:16].replace('T', ' ')}" + (f" to {hours[-1][11:16]}" if len(hours) > 1 else "") + " UTC); "
                      f"closes present: BTC {r['n_pre_btc']} of 169, ETH {r['n_pre_eth']} of 169")
        rows2.append([r["week"], r["split"], r["decision_utc"][:16].replace("T", " "), REASON_TEXT[r["exclusion_reason"]], detail])
    assert len(gap_week) == len(gaps), "a missing close falls in no excluded week's window"

    # 3. which report was public
    rows3 = []
    for r in weeks:
        if r["x_age_days"] == "8":
            continue
        decision_day = r["decision_utc"][:10]
        waiting = [d for d, c in calendar.items() if r["public_report_date"] < d < decision_day and c["release_utc"] >= r["decision_utc"]]
        if calendar[r["public_report_date"]]["report_weekday"] == "Mon" and len(waiting) == 1:
            cause = "the newest public report is dated Monday"
        else:
            cause = f"{len(waiting)} reports dated after it were still unreleased (normally one)"
            if "2023-02-01" <= decision_day <= "2023-03-22":
                cause += "; ION outage, CFTC notices of February 2 to March 21, 2023"
            elif "2025-10-01" <= decision_day <= "2025-12-31":
                cause += "; lapse in appropriations and backlog, CFTC notices of November 18 and December 9, 2025"
            if r["public_report_date"] != r["public_report_date_by_plan"]:
                late = calendar[r["public_report_date_by_plan"]]
                cause += (f". The report dated {late['report_date']} appeared at {late['release_utc'][:16].replace('T', ' ')} UTC, "
                          f"after the decision. The notice had listed {late['planned_date']}")
        rows3.append([r["week"], r["split"], r["public_report_date"], r["public_release_utc"][:16].replace("T", " "), r["x_age_days"], cause])
    normal = sum(1 for r in weeks if r["x_age_days"] == "8")
    max_age = {s: max(int(r["x_age_days"]) for r in weeks if r["split"] == s) for s in ("train", "validation", "test")}

    # 4. release evidence and cutoffs
    study_rows = [c for d, c in calendar.items() if d >= "2019-11-05"]
    basis = Counter(c["release_basis"] for c in study_rows)
    offsets = [(C.parse_utc(c["archive_modified_utc"]) - C.parse_utc(c["planned_release_utc"])).total_seconds()
               for c in study_rows if c["archive_modified_utc"]]
    offsets = [x for x in offsets if abs(x) <= 6 * 3600]
    last_label = {s: max((r for r in weeks if r["split"] == s and r["label_report_date"]), key=lambda r: r["week"]) for s in ("train", "validation")}
    differ = study["planned_and_api_disagree"]

    # 5. prices
    grid = wk_summary["hour_grid"]
    px = checks["check_prices"]
    rows5 = [[stamp[:16].replace("T", " "), " and ".join(sorted(p for (s, p) in gap_week if s == stamp)), gap_week[(stamp, sorted(p for (s, p) in gap_week if s == stamp)[0])]]
             for stamp in sorted({s for s, _p in gap_week})]
    seen_on_binance = sum(1 for g in px["coinbase_gaps_seen_on_binance"] if g["binance_traded"])
    ratio_rows = []
    for year in ("2020", "2021", "2022", "2023", "2024", "2025"):
        b, e = px["level_ratio_coinbase_over_binance"]["BTC-USD"][year], px["level_ratio_coinbase_over_binance"]["ETH-USD"][year]
        ratio_rows.append([year, b["median_pct"], b["p99_abs_pct"], b["max_abs_pct"], e["median_pct"], e["p99_abs_pct"], e["max_abs_pct"]])

    assert checks["check_release_calendar"]["notices_naming_market_133741"] == 0
    assert max(abs(b["median_pct"]) for b in px["level_ratio_coinbase_over_binance"]["BTC-USD"].values()) < 1
    stamps = sorted(json.loads(line)["retrieved_utc"] for log in (data / "raw").rglob("fetch_log.jsonl")
                    for line in log.read_text(encoding="utf-8").splitlines())

    text = f"""# Coverage of the weekly dataset

Run `{a.run_id}`. Raw snapshots were retrieved between {stamps[0][:16].replace("T", " ")} and {stamps[-1][:16].replace("T", " ")} UTC. This page shows dates and counts only. It shows no position and no price input of any week, so it can be read before the model freeze (protocol D13). The values are in [derived/weeks.csv](derived/weeks.csv).

One week is one Tuesday from 2020-01-07 to 2025-12-30 together with the decision at 12:00 UTC on the following Wednesday. A week is eligible when its report is dated that Tuesday, its release times are verified, its label passes the publication cutoff, and Coinbase supplies all 169 hourly closes up to the decision and all 24 after it for both coins.

## 1. Weeks by split

{table(["Split", "Years", "Calendar weeks", "Tuesday reports", "Eligible", "Excluded: report dated Monday", "Excluded: price gap before the decision"], rows1)}

The Tuesday-report counts equal the proposal's 206, 53 and 51. Every method uses the same {eligible_total} eligible weeks. No week is excluded for a missing report, an unverified release, a late label, short public history or a price gap after the decision.

## 2. Excluded weeks

{table(["Week (Tuesday)", "Split", "Decision (UTC)", "Reason", "Detail"], rows2)}

## 3. Which report was public at each decision

At {normal} of {len(weeks)} decisions the newest public report was dated eight days earlier. The other {len(rows3)} decisions saw an older report:

{table(["Week (Tuesday)", "Split", "Newest public report", "Its release (UTC)", "Age (days)", "Cause"], rows3)}

The oldest public report is {max_age["train"]} days old in training, {max_age["validation"]} in validation and {max_age["test"]} in the test year. Excluded weeks appear in this table when their public report was older than eight days. The full list is [derived/coverage_weeks.csv](derived/coverage_weeks.csv).

## 4. Release-time evidence

The study can use {len(study_rows)} reports: those dated 2019-11-05 or later, which covers the eight most recent public reports at the first decision.

{table(["Release time taken from", "Reports"], [
    ["CFTC API row creation time (observed)", basis["api_created"]],
    ["Official schedule date at 15:30 Eastern, with the archived file's timestamp within six hours", basis["schedule"]],
    ["CFTC notice date at 15:30 Eastern, with the archived file's timestamp within six hours", basis["notice"]],
])}

- Planned dates come from the official schedule for {study["planned_basis"]["schedule"]} reports and from a dated notice for {study["planned_basis"]["notice"]}: seven for the 2023 ION outage, thirteen for the 2025 backlog, and one each for 2020-12-21, 2021-06-15 and 2025-01-07.
- The observed time and the planned time agree within six hours for {study["planned_vs_api"]["agree"]} of the {basis["api_created"]} reports that have an observed time. They differ for the report dated {differ[0]["report_date"]}: planned {differ[0]["planned_release_utc"][:16].replace("T", " ")} UTC, API row created {differ[0]["api_created_utc"][:19].replace("T", " ")} UTC, archived file last modified {differ[0]["archive_modified_utc"][:19].replace("T", " ")} UTC. The study uses the observed time. [DEVIATIONS.md](../protocol01/DEVIATIONS.md) records this as DEV-01.
- No report has a timestamp more than six hours before its release time. Of the {len(offsets)} archived files stamped within six hours of their planned 15:30 Eastern release, {sum(1 for x in offsets if abs(x) <= 180)} are stamped within three minutes of it. {len(study["archive_reposted_later"])} archived files carry a timestamp more than six hours later because the file was posted again ({sum(1 for d in study["archive_reposted_later"] if d.startswith("2024"))} of them on 2024-10-22). Each of those reports has an observed API time.
- All {checks["check_archive_values"]["equal"]} archived weekly reports print the same Leveraged Funds long and short counts as the API. The saved notices page never names market 133741. Its only notice that mentions bitcoin is dated {" and ".join(checks["check_release_calendar"]["notices_mentioning_bitcoin"])} and concerns another exchange's contract.
- Label cutoffs: the last training label (report of {last_label["train"]["week"]}) was released {last_label["train"]["label_release_utc"][:16].replace("T", " ")} UTC, before the first validation decision of 2024-01-03 12:00 UTC. The last validation label (report of {last_label["validation"]["week"]}) was released {last_label["validation"]["label_release_utc"][:16].replace("T", " ")} UTC, before the first test decision of 2025-01-08 12:00 UTC.

## 5. Prices

The hour grid runs from the {grid["first_close"][:16].replace("T", " ")} UTC close to the {grid["last_close"][:16].replace("T", " ")} UTC close: {grid["hours"]:,} hours. Coinbase returned {grid["closes_present"]["BTC-USD"]:,} closes for BTC-USD and {grid["closes_present"]["ETH-USD"]:,} for ETH-USD. The missing closes and the week each one excludes:

{table(["Close (UTC)", "Missing for", "Excluded week"], rows5)}

Binance has a candle with trades for {seen_on_binance} of these {len(px["coinbase_gaps_seen_on_binance"])} product-hours, so the market was open and the gaps are missing Coinbase candles. Binance itself lacks {px["binance_missing_hours_in_range"]["BTCUSDT"]} hours in the same range.

Binance is used for checks only. Hourly log returns of the two venues correlate {px["alignment"]["BTC-USD"]["0"]} for bitcoin and {px["alignment"]["ETH-USD"]["0"]} for ether at lag 0, and between {min(px["alignment"][p][k] for p in px["alignment"] for k in ("-1", "1"))} and {max(px["alignment"][p][k] for p in px["alignment"] for k in ("-1", "1"))} at a one-hour shift, which confirms the close-time labels. Levels differ as below (Coinbase over Binance, percent). The larger gaps come from the venue and the USDT quote. Nothing is excluded on this basis.

{table(["Year", "BTC median", "BTC 99th pct of abs.", "BTC largest abs.", "ETH median", "ETH 99th pct of abs.", "ETH largest abs."], ratio_rows)}

## 6. Checks

{table(["Check", "What it establishes", "Result"], [[f"`{n}`", CHECKS[n], "passed" if checks[n]["passed"] else "FAILED"] for n in CHECKS])}

The check code is in `group_dro_project/studies/cs487_hedge/checks/` and imports nothing from `src/`. Results are in [checks/](checks/). `check_weeks` compared {checks["check_weeks"]["fields_compared"]:,} fields with no difference.

## 7. Files

- [derived/weeks.csv](derived/weeks.csv): one row per week with the label, the five inputs, the window means, the close counts and the eligibility. It holds 2025 values and is not to be inspected before the model freeze.
- [derived/coverage_weeks.csv](derived/coverage_weeks.csv): dates, release times, ages, close counts and eligibility for all 313 weeks. No values.
- [derived/release_calendar.csv](derived/release_calendar.csv): planned, observed and archived times for all {len(calendar)} reports.
- [derived/closes_hourly.csv](derived/closes_hourly.csv), [derived/price_gaps.csv](derived/price_gaps.csv): hourly closes labeled by close time, and the missing hours.
- [MANIFEST.json](MANIFEST.json): SHA-256 of every file of this run and of the code and protocol that produced it. [RUN_LOG.jsonl](RUN_LOG.jsonl): each step with its UTC time.
"""
    C.write_new_text(data / "COVERAGE01.md", text)

    C.append_jsonl(data / "RUN_LOG.jsonl", {"run_id": a.run_id, "utc": C.utc_now(), "step": "run", "state": "completed",
                                           "eligible_weeks": {r[0]: r[4] for r in rows1}})
    code_root = Path(__file__).resolve().parents[1]
    manifest = {
        "run_id": a.run_id, "written_utc": C.utc_now(),
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform()},
        "code": {str(p.relative_to(code_root)).replace("\\", "/"): C.sha256_file(p)
                 for p in sorted(code_root.rglob("*")) if p.is_file() and p.suffix in (".py", ".js")},
        "protocol": {p.name: C.sha256_file(p) for p in sorted((C.STUDY / "protocol01").glob("*.md"))},
        "handoff_SHA256SUMS": C.sha256_file(C.HANDOFF / "SHA256SUMS.txt"),
        "files": {str(p.relative_to(data)).replace("\\", "/"): {"bytes": p.stat().st_size, "sha256": C.sha256_file(p)}
                  for p in sorted(data.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"},
    }
    C.write_new_text(data / "MANIFEST.json", json.dumps(manifest, indent=1) + "\n")
    print(f"coverage written; {len(manifest['files'])} files in the manifest; eligible weeks {eligible_total}")
    print("generated", dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))


if __name__ == "__main__":
    main()
