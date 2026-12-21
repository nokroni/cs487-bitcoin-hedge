"""Build the release calendar: when each CFTC report became public.

Planned release = the official schedule for the year, replaced by a dated CFTC
notice where one exists, at 15:30 America/New_York.
Observed release = the creation time of the report's row in the CFTC API, for
rows created one at a time (rows from a bulk load carry no release time).
The calendar uses the observed time where it exists and the planned time
otherwise. The archived weekly file's Last-Modified header is a third,
corroborating source.

Usage:
    python -I -B release_calendar.py --data-dir <data dir> --out <derived dir>
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import io
import json
import re
import sys
import zoneinfo
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script folder
import common as C  # noqa: E402

ET = zoneinfo.ZoneInfo("America/New_York")
UTC = dt.timezone.utc
TOLERANCE = dt.timedelta(hours=6)  # same-day agreement between two sources
MONTHS = {m: i for i, m in enumerate(
    "January February March April May June July August September October November December".split(), 1)}
MONTH_RE = "(?:" + "|".join(MONTHS) + ")"
DATE_RE = MONTH_RE + r" \d{1,2}, \d{4}"

# My reading of the notices, entered by hand. The parser must reproduce it from the snapshot.
EXPECTED_ION = {  # originally scheduled publication date -> date the report was issued
    "2023-02-03": "2023-02-24", "2023-02-10": "2023-03-03", "2023-02-17": "2023-03-08",
    "2023-02-24": "2023-03-10", "2023-03-03": "2023-03-14", "2023-03-10": "2023-03-16",
    "2023-03-17": "2023-03-21",
}
EXPECTED_OTHER = {  # originally scheduled publication date -> announced release date
    "2025-01-10": "2025-01-13",  # National Day of Mourning
    "2021-06-18": "2021-06-21",  # first Juneteenth holiday
}
EXPECTED_BY_REPORT = {"2020-12-21": "2020-12-28"}  # report date -> release date
EXPECTED_SHUTDOWN = {  # report date -> new publish date, table of the December 9, 2025 notice
    "2025-09-30": "2025-11-19", "2025-10-07": "2025-11-21", "2025-10-14": "2025-11-25",
    "2025-10-21": "2025-12-02", "2025-10-28": "2025-12-05", "2025-11-04": "2025-12-09",
    "2025-11-10": "2025-12-10", "2025-11-18": "2025-12-12", "2025-11-25": "2025-12-15",
    "2025-12-02": "2025-12-17", "2025-12-09": "2025-12-19", "2025-12-16": "2025-12-23",
    "2025-12-23": "2025-12-29",
}


def page_text(path: Path) -> str:
    t = C.read_snapshot_text(path)
    t = re.sub(r"(?is)<(script|style).*?</\1>", " ", t)
    t = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</tr>|</h\d>|</div>|</td>|</th>", "\n", t)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    t = t.replace("’", "'").replace("–", "-")
    t = re.sub(r"[ \t\xa0]+", " ", t)
    return re.sub(r"\n\s*\n+", "\n", t)


def long_date(text: str) -> dt.date:
    m = re.fullmatch(r"(" + MONTH_RE + r") (\d{1,2}), (\d{4})", text.strip())
    return dt.date(int(m.group(3)), MONTHS[m.group(1)], int(m.group(2)))


def parse_schedule(text: str) -> dict[int, list[dt.date]]:
    """Release dates listed on one capture of the release-schedule page, by year."""
    found = re.search(r"The Commitments of Traders(?: \(COT\))? reports are released", text)
    assert found, "schedule text not found"
    region = text[found.start():]
    region = region[region.find("one or two days"):]
    stop = [i for i in (region.find("Delayed release"), region.find("RELATED LINKS")) if i >= 0]
    region = region[: min(stop)] if stop else region
    out: dict[int, list[dt.date]] = {}
    year = month = None
    for tok in region.split():
        if re.fullmatch(r"20\d\d", tok):
            year, month = int(tok), None
        elif tok in MONTHS:
            month = MONTHS[tok]
        else:
            m = re.fullmatch(r"(\d{1,2})\*{0,3}", tok)
            if m and year and month:
                out.setdefault(year, []).append(dt.date(year, month, int(m.group(1))))
    return out


def load_schedules(pages: Path):
    """For each release year, the dates from the latest capture that lists the full year."""
    captures = {}
    for f in sorted(pages.glob("schedule_*.html")):
        captures[f.name.split("_")[1].split(".")[0]] = parse_schedule(page_text(f))
    chosen, notes = {}, []
    years = sorted({y for c in captures.values() for y in c})
    for y in years:
        full = [ts for ts, c in sorted(captures.items()) if len(c.get(y, [])) >= 45]
        if not full:
            continue
        chosen[y] = (full[-1], sorted(set(captures[full[-1]][y])))
        for ts, c in sorted(captures.items()):
            if y in c and ts != full[-1]:
                other = set(c[y])
                ref = set(chosen[y][1])
                if len(other) >= 45 and other != ref:
                    notes.append({"year": y, "capture": ts, "only_in_this_capture": sorted(map(str, other - ref)),
                                  "only_in_chosen": sorted(map(str, ref - other))})
                elif len(other) < 45 and not other <= ref:
                    notes.append({"year": y, "capture": ts, "partial_dates_not_in_chosen": sorted(map(str, other - ref))})
    return captures, chosen, notes


def parse_notices(text: str):
    """Release changes announced on the special-announcements page."""
    start = text.rfind("COT Historical Special Announcements")
    body = text[start:]
    chunks = re.split(r"(?=" + DATE_RE + r":)", body)
    ion, other, by_report, tables = {}, {}, {}, {}
    for chunk in chunks:
        head = re.match(r"(" + DATE_RE + r"):", chunk)
        if not head:
            continue
        notice_date = long_date(head.group(1))
        flat = " ".join(chunk.split())
        m = re.search(r"Today, staff is issuing the Commitments of Traders report that was originally scheduled to be "
                      r"published on (" + DATE_RE + r")", flat)
        if m:
            ion[str(long_date(m.group(1)))] = str(notice_date)
        m = re.search(r"This week's Commitments of Traders Report will be released on \w+, (" + DATE_RE + r")", flat)
        if m:
            other["2025-01-10" if notice_date == dt.date(2025, 1, 7) else "unmapped:" + str(notice_date)] = str(long_date(m.group(1)))
        m = re.search(r"due to be published on Friday (" + MONTH_RE + r" \d{1,2}, \d{4}) will instead be published on "
                      r"Monday (" + DATE_RE + r")", flat)
        if m:
            other[str(long_date(m.group(1)))] = str(long_date(m.group(2)))
        m = re.search(r"we published data dated Monday (" + DATE_RE + r") on Monday (" + DATE_RE + r")", flat)
        if m:
            by_report[str(long_date(m.group(1)))] = str(long_date(m.group(2)))
        rows = re.findall(r"(\d\d)/(\d\d)/(\d{4})\s+(\d\d)/(\d\d)/(\d{4})\s+(\d\d)/(\d\d)/(\d{4})", flat)
        if rows:
            tables[str(notice_date)] = {f"{r[2]}-{r[0]}-{r[1]}": f"{r[8]}-{r[6]}-{r[7]}" for r in rows}
    return ion, other, by_report, tables


def at_release_time(day: dt.date) -> dt.datetime:
    return dt.datetime(day.year, day.month, day.day, 15, 30, tzinfo=ET).astimezone(UTC)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    raw = args.data_dir / "raw"

    reports = [dt.date.fromisoformat(r["report_date_as_yyyy_mm_dd"][:10])
               for r in json.loads((raw / "cftc" / "tff_futures_only_133741.json").read_bytes())]
    times = {r["report_date_as_yyyy_mm_dd"][:10]: r for r in
             json.loads((raw / "cftc_row_times" / "tff_133741_row_times.json").read_bytes())}
    assert set(times) == {str(d) for d in reports}, "row times and positions list different reports"
    created_day = Counter(r[":created_at"][:10] for r in times.values())
    bulk_days = {day for day, n in created_day.items() if n >= 5}
    audit = {r["report_date"]: r for r in csv.DictReader(
        io.StringIO((raw / "cftc_archive_audit" / "archive_audit.csv").read_text(encoding="utf-8")))}

    captures, chosen, capture_notes = load_schedules(raw / "cftc_pages")
    scheduled = {d for _ts, dates in chosen.values() for d in dates}
    notices_text = page_text(next((raw / "cftc_pages").glob("notices_*.html")))
    ion, other, by_report, tables = parse_notices(notices_text)
    assert ion == EXPECTED_ION, f"ION notices parsed as {ion}"
    assert other == EXPECTED_OTHER, f"other notices parsed as {other}"
    assert by_report == EXPECTED_BY_REPORT, f"report-dated notices parsed as {by_report}"
    assert tables["2025-12-09"] == EXPECTED_SHUTDOWN, f"December 9 table parsed as {tables['2025-12-09']}"
    pr_text = page_text(next((raw / "cftc_pages").glob("pr9147_*.html")))
    pr_rows = re.findall(r"(\d\d)/(\d\d)/(\d{4})\s+(\d\d)/(\d\d)/(\d{4})\s+(\d\d)/(\d\d)/(\d{4})", " ".join(pr_text.split()))
    assert {f"{r[2]}-{r[0]}-{r[1]}": f"{r[8]}-{r[6]}-{r[7]}" for r in pr_rows} == EXPECTED_SHUTDOWN, "press release table differs"
    assert "released at 3:30 p.m. Eastern time" in " ".join(page_text(sorted((raw / "cftc_pages").glob("schedule_*.html"))[-1]).split())
    by_original = {**ion, **other}  # originally scheduled date -> announced date
    notice_by_report = {**by_report, **tables["2025-12-09"]}

    rows, used_scheduled = [], Counter()
    for d in reports:
        nominal = d + dt.timedelta(days=(4 - d.weekday()) % 7)
        cands = [nominal + dt.timedelta(days=i) for i in range(5) if nominal + dt.timedelta(days=i) in scheduled]
        assert len(cands) <= 1, f"report {d}: two scheduled dates {cands}"
        sched = cands[0] if cands else None
        if sched:
            used_scheduled[sched] += 1
        planned_day, basis, ref = (sched, "schedule", "") if sched else (nominal, "rule", "")
        if sched and str(sched) in by_original:
            planned_day, basis, ref = dt.date.fromisoformat(by_original[str(sched)]), "notice", "replaces scheduled " + str(sched)
        if str(d) in notice_by_report:
            planned_day, basis, ref = dt.date.fromisoformat(notice_by_report[str(d)]), "notice", "notice names this report"
        planned = at_release_time(planned_day)

        row_time = times[str(d)]
        created = C.parse_utc(row_time[":created_at"][:19] + "Z")
        api = created if row_time[":created_at"][:10] not in bulk_days else None
        a = audit.get(str(d))
        archive = dt.datetime.strptime(a["last_modified_utc"], "%Y%m%dT%H%M%S").replace(tzinfo=UTC) if a else None

        release, release_basis = (api, "api_created") if api else (planned, basis)
        if api is None:
            planned_vs_api = "no_api_time"
        elif abs(api - planned) <= TOLERANCE:
            planned_vs_api = "agree"
        else:
            planned_vs_api = "api_later" if api > planned else "api_earlier"
        if archive is None:
            archive_class = "not_audited"
        elif abs(archive - release) <= TOLERANCE:
            archive_class = "corroborates"
        else:
            archive_class = "reposted_later" if archive > release else "earlier"
        verified = release_basis == "api_created" or archive_class == "corroborates"
        rows.append({
            "report_date": str(d), "report_weekday": d.strftime("%a"), "nominal_friday": str(nominal),
            "scheduled_date": str(sched) if sched else "", "planned_date": str(planned_day), "planned_basis": basis,
            "planned_note": ref, "planned_release_utc": C.fmt_utc(planned),
            "api_created_utc": C.fmt_utc(api) if api else "", "planned_vs_api": planned_vs_api,
            "archive_modified_utc": C.fmt_utc(archive) if archive else "", "archive_class": archive_class,
            "release_utc": C.fmt_utc(release), "release_basis": release_basis, "release_verified": int(verified),
        })

    first_sched = min(dt.date.fromisoformat(r["scheduled_date"]) for r in rows if r["scheduled_date"])
    last_sched = max(dt.date.fromisoformat(r["scheduled_date"]) for r in rows if r["scheduled_date"])
    unused = sorted(str(d) for d in scheduled if first_sched <= d <= last_sched and used_scheduled[d] == 0)
    assert all(n == 1 for n in used_scheduled.values()), "a scheduled date serves two reports"
    releases = [r["release_utc"] for r in rows]
    assert releases == sorted(releases), "reports were not released in report-date order"

    args.out.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    C.write_new_text(args.out / "release_calendar.csv", buf.getvalue())
    study = [r for r in rows if r["report_date"] >= "2019-11-05"]
    summary = {
        "reports": len(rows),
        "schedule_capture_used_by_year": {str(y): ts for y, (ts, _d) in sorted(chosen.items())},
        "schedule_dates_by_year": {str(y): len(d) for y, (_ts, d) in sorted(chosen.items())},
        "schedule_capture_differences": capture_notes,
        "scheduled_dates_not_matched_to_a_report": unused,
        "notices": {"ion_2023": ion, "other": other, "by_report": by_report,
                    "shutdown_table_2025_12_09": tables["2025-12-09"], "shutdown_table_2025_11_18": tables.get("2025-11-18")},
        "api_bulk_load_days": sorted(bulk_days),
        "study_reports_from_2019_11_05": {
            "count": len(study),
            "planned_basis": dict(Counter(r["planned_basis"] for r in study)),
            "release_basis": dict(Counter(r["release_basis"] for r in study)),
            "planned_vs_api": dict(Counter(r["planned_vs_api"] for r in study)),
            "archive_class": dict(Counter(r["archive_class"] for r in study)),
            "not_verified": [r["report_date"] for r in study if not r["release_verified"]],
            "planned_and_api_disagree": [
                {k: r[k] for k in ("report_date", "planned_release_utc", "planned_basis", "api_created_utc", "archive_modified_utc")}
                for r in study if r["planned_vs_api"] in ("api_later", "api_earlier")],
            "archive_reposted_later": [r["report_date"] for r in study if r["archive_class"] == "reposted_later"],
            "archive_earlier": [r["report_date"] for r in study if r["archive_class"] == "earlier"],
        },
    }
    C.write_new_text(args.out / "release_calendar_summary.json", json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
