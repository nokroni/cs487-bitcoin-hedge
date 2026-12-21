"""Independent audit of the release calendar. Standard library only; imports nothing from src.

1. Each release time equals the API row creation time where one exists, or
   15:30 Eastern on the planned date otherwise.
2. Every report the study uses has an observed timestamp (API row creation or
   archived file Last-Modified) on its release day, and none earlier.
3. Every notice-based date is backed by a literal passage of the saved CFTC page.
4. The public report at each of the 313 decisions, recomputed from observed
   timestamps alone, equals the weekly table.

Usage:
    python -I -B check_release_calendar.py --data-dir <data dir> --derived <derived dir> --out <result.json>
"""
import argparse
import csv
import datetime as dt
import gzip
import html
import json
import re
import sys
import zoneinfo
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
UTC, ET = dt.timezone.utc, zoneinfo.ZoneInfo("America/New_York")
SIX_HOURS = dt.timedelta(hours=6)
STUDY_START = "2019-11-05"

# report date -> (release date the notice gives, passage that must appear on the saved page)
NOTICES = {
    "2023-01-31": ("2023-02-24", "originally scheduled to be published on February 3, 2023"),
    "2023-02-07": ("2023-03-03", "originally scheduled to be published on February 10, 2023"),
    "2023-02-14": ("2023-03-08", "originally scheduled to be published on February 17, 2023"),
    "2023-02-21": ("2023-03-10", "originally scheduled to be published on February 24, 2023"),
    "2023-02-28": ("2023-03-14", "originally scheduled to be published on March 03, 2023"),
    "2023-03-07": ("2023-03-16", "originally scheduled to be published on March 10, 2023"),
    "2023-03-14": ("2023-03-21", "originally scheduled to be published on March 17, 2023"),
    "2025-01-07": ("2025-01-13", "Commitments of Traders Report will be released on Monday, January 13, 2025"),
    "2021-06-15": ("2021-06-21", "will instead be published on Monday June 21, 2021"),
    "2020-12-21": ("2020-12-28", "we published data dated Monday December 21, 2020 on Monday December 28, 2020"),
    "2025-09-30": ("2025-11-19", "09/30/2025 10/03/2025 11/19/2025"),
    "2025-10-07": ("2025-11-21", "10/07/2025 10/10/2025 11/21/2025"),
    "2025-10-14": ("2025-11-25", "10/14/2025 10/17/2025 11/25/2025"),
    "2025-10-21": ("2025-12-02", "10/21/2025 10/24/2025 12/02/2025"),
    "2025-10-28": ("2025-12-05", "10/28/2025 10/31/2025 12/05/2025"),
    "2025-11-04": ("2025-12-09", "11/04/2025 11/07/2025 12/09/2025"),
    "2025-11-10": ("2025-12-10", "11/10/2025 11/14/2025 12/10/2025"),
    "2025-11-18": ("2025-12-12", "11/18/2025 11/21/2025 12/12/2025"),
    "2025-11-25": ("2025-12-15", "11/25/2025 12/01/2025 12/15/2025"),
    "2025-12-02": ("2025-12-17", "12/02/2025 12/05/2025 12/17/2025"),
    "2025-12-09": ("2025-12-19", "12/09/2025 12/12/2025 12/19/2025"),
    "2025-12-16": ("2025-12-23", "12/16/2025 12/19/2025 12/23/2025"),
    "2025-12-23": ("2025-12-29", "12/23/2025 12/29/2025 12/29/2025"),
}


def stamp(text):
    return dt.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def flat_page(path):
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", "replace")
    text = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"(?is)<(script|style).*?</\1>", " ", text)))
    return " ".join(text.replace("’", "'").replace("\xa0", " ").split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--derived", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    raw = a.data_dir / "raw"
    problems = []

    calendar = list(csv.DictReader(open(a.derived / "release_calendar.csv", encoding="utf-8", newline="")))
    times = json.loads((raw / "cftc_row_times" / "tff_133741_row_times.json").read_text(encoding="utf-8"))
    per_day = Counter(r[":created_at"][:10] for r in times)
    api = {r["report_date_as_yyyy_mm_dd"][:10]: stamp(r[":created_at"][:19] + "Z") for r in times if per_day[r[":created_at"][:10]] < 5}
    archive = {r["report_date"]: dt.datetime.strptime(r["last_modified_utc"], "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
               for r in csv.DictReader(open(raw / "cftc_archive_audit" / "archive_audit.csv", encoding="utf-8", newline=""))}
    study = [c for c in calendar if c["report_date"] >= STUDY_START]
    if set(archive) != {c["report_date"] for c in study}:
        problems.append("archive audit does not cover exactly the study's reports")

    # 1. release time follows the stated rule
    for c in calendar:
        d = dt.date.fromisoformat(c["report_date"])
        friday = d + dt.timedelta(days=(4 - d.weekday()) % 7)
        planned_day = dt.date.fromisoformat(c["planned_date"])
        planned = dt.datetime(planned_day.year, planned_day.month, planned_day.day, 15, 30, tzinfo=ET).astimezone(UTC)
        expected = api.get(c["report_date"], planned)
        if stamp(c["release_utc"]) != expected or (c["release_basis"] == "api_created") != (c["report_date"] in api):
            problems.append(f"{c['report_date']}: release time does not follow the rule")
        if planned_day < friday or stamp(c["planned_release_utc"]) != planned:
            problems.append(f"{c['report_date']}: planned release is inconsistent")

    # 2. observed timestamps
    confirmed, later_posts, plan_differs = Counter(), [], []
    for c in study:
        key, release = c["report_date"], stamp(c["release_utc"])
        seen = {name: t for name, t in (("api", api.get(key)), ("archive", archive.get(key))) if t is not None}
        if any(t < release - SIX_HOURS for t in seen.values()):
            problems.append(f"{key}: a timestamp precedes the release time")
        near = sorted(name for name, t in seen.items() if abs(t - release) <= SIX_HOURS)
        if not near:
            problems.append(f"{key}: no observed timestamp on the release day")
        confirmed["+".join(near) or "none"] += 1
        if "archive" in seen and seen["archive"] > release + SIX_HOURS:
            later_posts.append(key)
        if abs(stamp(c["planned_release_utc"]) - release) > SIX_HOURS:
            plan_differs.append({"report_date": key, "planned": c["planned_release_utc"], "observed": c["release_utc"]})

    # 3. notices
    page = flat_page(next((raw / "cftc_pages").glob("notices_*.html")))
    by_date = {c["report_date"]: c for c in calendar}
    for key, (day, passage) in NOTICES.items():
        if passage not in page:
            problems.append(f"{key}: passage not found on the saved notices page")
        if by_date[key]["planned_date"] != day or by_date[key]["planned_basis"] != "notice":
            problems.append(f"{key}: planned date differs from the notice")
    notice_rows = sorted(c["report_date"] for c in study if c["planned_basis"] == "notice")
    if notice_rows != sorted(NOTICES):
        problems.append("the calendar's notice-based reports differ from the list checked here")

    # no notice may concern the study's market; list the dated notices that mention bitcoin at all
    months = "January|February|March|April|May|June|July|August|September|October|November|December"
    chunks = re.split(r"(?=(?:" + months + r") \d{1,2}, \d{4}:)", page)
    bitcoin_notices = sorted({re.match(r"(?:" + months + r") \d{1,2}, \d{4}", ch).group(0)
                              for ch in chunks if re.match(r"(?:" + months + r") \d{1,2}, \d{4}:", ch) and "bitcoin" in ch.lower()})
    if page.count("133741"):
        problems.append("a notice names market 133741")
    if any(int(n[-4:]) >= 2018 for n in bitcoin_notices):
        problems.append("a notice from 2018 or later mentions bitcoin")

    # 4. the public report at every decision, from observed timestamps alone
    observed = sorted((api.get(k) or archive[k], k) for k in archive
                      if k in api or abs(archive[k] - stamp(by_date[k]["release_utc"])) <= SIX_HOURS)
    weeks = list(csv.DictReader(open(a.derived / "weeks.csv", encoding="utf-8", newline="")))
    agree = 0
    for w in weeks:
        decision = stamp(w["decision_utc"])
        public = [k for t, k in observed if t < decision]
        if public and max(public) == w["public_report_date"]:
            agree += 1
        else:
            problems.append(f"{w['week']}: public report differs from the observed-timestamp reconstruction")

    result = {
        "check": "check_release_calendar", "reports": len(calendar), "study_reports": len(study),
        "release_day_confirmed_by": dict(confirmed), "archive_file_reposted_later": len(later_posts),
        "plan_and_observed_release_differ": plan_differs, "notice_passages_found": len(NOTICES),
        "notices_naming_market_133741": page.count("133741"), "notices_mentioning_bitcoin": bitcoin_notices,
        "decisions_agreeing_with_observed_reconstruction": f"{agree} of {len(weeks)}",
        "problems": problems, "passed": not problems,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
