"""Build, check and document the derived tables of a data run whose raw snapshots are in place.

Each step runs through run_logged.py, so the run log records its start, end and
exit code. Step output goes to <data dir>/logs/. Nothing is overwritten: the
derived, checks and logs folders must not exist yet.

Usage:
    python -I -B run_data_pipeline.py --data-dir <data dir> --run-id <id>
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
CHECKS = SRC.parent / "checks"
sys.path.insert(0, str(SRC))  # python -I drops the script folder
import common as C  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    d, derived, results, logs = a.data_dir, a.data_dir / "derived", a.data_dir / "checks", a.data_dir / "logs"
    for folder in (derived, results, logs):
        assert not folder.exists(), f"{folder} exists: this run was already built"
    logs.mkdir()
    steps = [
        ("build_release_calendar", [SRC / "release_calendar.py", "--data-dir", d, "--out", derived]),
        ("build_weeks", [SRC / "build_weeks.py", "--data-dir", d, "--out", derived]),
        ("check_weeks", [CHECKS / "check_weeks.py", "--data-dir", d, "--derived", derived, "--handoff", C.HANDOFF,
                         "--out", results / "check_weeks.json"]),
        ("check_release_calendar", [CHECKS / "check_release_calendar.py", "--data-dir", d, "--derived", derived,
                                    "--out", results / "check_release_calendar.json"]),
        ("check_archive_values", [CHECKS / "check_archive_values.py", "--data-dir", d, "--out", results / "check_archive_values.json"]),
        ("check_prices", [CHECKS / "check_prices.py", "--data-dir", d, "--derived", derived, "--out", results / "check_prices.json"]),
        ("finalize", [SRC / "finalize_data.py", "--data-dir", d, "--run-id", a.run_id]),
    ]
    py = [sys.executable, "-I", "-B"]
    for step, command in steps:
        wrapped = py + [str(SRC / "run_logged.py"), "--data-dir", str(d), "--run-id", a.run_id, "--step", step, "--"] + py + [str(c) for c in command]
        with open(logs / f"{step}.txt", "xb") as out:
            code = subprocess.run(wrapped, stdout=out, stderr=subprocess.STDOUT).returncode
        print(f"{step}: {'ok' if code == 0 else 'FAILED, exit ' + str(code)}")
        if code != 0:
            sys.exit(code)


if __name__ == "__main__":
    main()
