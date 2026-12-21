"""Compare API positions with the archived weekly CFTC reports. Standard library only.

The archive audit stores, for each weekly report file on cftc.gov, an 8-character
SHA-256 digest of "long|short" for Leveraged Funds in market 133741, taken from
the file's Positions row, and whether the file's "as of" date equals the report
date. This check recomputes the digest from the API snapshot. A mismatch means
the API value differs from the archived report. No position value is printed.

Usage:
    python -I -B check_archive_values.py --data-dir <data dir> --out <result.json>
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    raw = a.data_dir / "raw"
    api = {r["report_date_as_yyyy_mm_dd"][:10]: f'{int(r["lev_money_positions_long"])}|{int(r["lev_money_positions_short"])}'
           for r in json.loads((raw / "cftc" / "tff_futures_only_133741.json").read_text(encoding="utf-8"))}
    audit = list(csv.DictReader(open(raw / "cftc_archive_audit" / "archive_audit.csv", encoding="utf-8", newline="")))
    problems, equal = [], 0
    expected = sorted(d for d in api if d >= "2019-11-05")
    if [r["report_date"] for r in audit] != expected:
        problems.append("audit rows are not exactly the API reports from 2019-11-05 on")
    for r in audit:
        if r["http_status"] != "200" or r["asof_matches"] != "1":
            problems.append(f"{r['report_date']}: file missing or dated differently")
        elif hashlib.sha256(api[r["report_date"]].encode()).hexdigest()[:8] != r["lev_long_short_digest8"]:
            problems.append(f"{r['report_date']}: API value differs from the archived report")
        else:
            equal += 1
    # the digest function agrees with the browser's on the handoff's public example (2,397 long, 7,625 short)
    june = next(r for r in audit if r["report_date"] == "2023-06-06")
    if hashlib.sha256(b"2397|7625").hexdigest()[:8] != june["lev_long_short_digest8"]:
        problems.append("digest of the known June 6, 2023 values does not match the audit")
    result = {"check": "check_archive_values", "reports_compared": len(audit), "equal": equal,
              "by_split_of_report_year": {y: sum(1 for r in audit if r["report_date"][:4] == y) for y in sorted({r["report_date"][:4] for r in audit})},
              "problems": problems, "passed": not problems}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
