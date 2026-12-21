"""Are the API counts the first-published ones? Dates and digests only. Standard library only.

The API serves current values, so a later revision of a count would leak into
earlier decisions. A report's count is taken as first-published when either
(a) its archived weekly file is stamped within six hours of the release and
    prints the same counts as the API (the file is unchanged since release), or
(b) its API row was created at release, one row at a time, and has never been
    updated (`:updated_at` equals `:created_at`).
Every report the study can use must satisfy (a) or (b). No position is read.

Usage:
    python -I -B check_first_print.py --data-dir <data dir> --out <result.json>
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
STUDY_START = "2019-11-05"
SIX_HOURS = dt.timedelta(hours=6)


def stamp(text):
    return dt.datetime.strptime(text[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=dt.timezone.utc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    raw, derived = a.data_dir / "raw", a.data_dir / "derived"
    calendar = {r["report_date"]: r for r in csv.DictReader(open(derived / "release_calendar.csv", encoding="utf-8", newline=""))}
    times = {r["report_date_as_yyyy_mm_dd"][:10]: r for r in json.loads((raw / "cftc_row_times" / "tff_133741_row_times.json").read_text(encoding="utf-8"))}
    per_day = Counter(r[":created_at"][:10] for r in times.values())
    audit = {r["report_date"]: r for r in csv.DictReader(open(raw / "cftc_archive_audit" / "archive_audit.csv", encoding="utf-8", newline=""))}
    api = {r["report_date_as_yyyy_mm_dd"][:10]: f'{int(r["lev_money_positions_long"])}|{int(r["lev_money_positions_short"])}'
           for r in json.loads((raw / "cftc" / "tff_futures_only_133741.json").read_text(encoding="utf-8"))}
    study = sorted(d for d in calendar if d >= STUDY_START)
    by_evidence, updated_later, unsupported = Counter(), [], []
    for d in study:
        release = stamp(calendar[d]["release_utc"])
        row, file = times[d], audit.get(d)
        unchanged_file = (file is not None and file["http_status"] == "200" and file["asof_matches"] == "1"
                          and abs(dt.datetime.strptime(file["last_modified_utc"], "%Y%m%dT%H%M%S").replace(tzinfo=dt.timezone.utc) - release) <= SIX_HOURS
                          and hashlib.sha256(api[d].encode()).hexdigest()[:8] == file["lev_long_short_digest8"])
        individually_created = per_day[row[":created_at"][:10]] < 5
        never_updated = individually_created and row[":updated_at"] == row[":created_at"] and abs(stamp(row[":created_at"]) - release) <= SIX_HOURS
        if row[":updated_at"] != row[":created_at"]:
            updated_later.append({"report_date": d, "created": row[":created_at"][:19], "updated": row[":updated_at"][:19],
                                  "archived_file_unchanged_and_equal": bool(unchanged_file)})
        by_evidence[("file" if unchanged_file else "") + ("+" if unchanged_file and never_updated else "") + ("row" if never_updated else "") or "none"] += 1
        if not (unchanged_file or never_updated):
            unsupported.append(d)
    result = {"check": "check_first_print", "study_reports": len(study),
              "first_print_supported_by": dict(by_evidence), "rows_updated_after_creation": updated_later,
              "reports_without_first_print_evidence": unsupported, "problems": [f"no first-print evidence: {d}" for d in unsupported],
              "passed": not unsupported}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    sys.exit(0 if not unsupported else 1)


if __name__ == "__main__":
    main()
