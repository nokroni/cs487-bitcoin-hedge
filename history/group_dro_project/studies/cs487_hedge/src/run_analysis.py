"""Start and run one analysis run under a freeze.

Kinds: traindiag (training diagnostic), tune (fit and selection), qual
(backtest of the validation year: the qualification), test (the single
held-out backtest). The run folder must not exist. The run ID must carry
today's UTC date. The freeze and the data manifest are verified first. Each
step is recorded in the run log through run_logged.py, with its output in logs/.

`--rehearsal-data <synthetic twin>` runs the same steps on synthetic data and
verifies nothing: it produces no evidence.

A real run needs the passed first-print audit of the data (protocol Q1). A test
run also needs the user's confirmation and is refused if an earlier test run
exists that did not fail (protocol Q3, Q5).

Usage:
    python -I -B run_analysis.py --kind traindiag|tune --run-id cs487_<kind>_YYYYMMDD_NN --dir <run dir>
                                 --freeze <FREEZE.json> --first-print <check_first_print.json>
    python -I -B run_analysis.py --kind qual|test ... --selected <SELECTED01.json> --model-freeze <MODEL_FREEZE01.json>
                                 [--user-confirmation "<the user's words>"] [--replaces-failed-run <run id>]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
CHECKS = SRC.parent / "checks"
sys.path.insert(0, str(SRC))  # python -I drops the script folder
import common as C  # noqa: E402

DATA = C.STUDY / "data01"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["traindiag", "tune", "qual", "test"])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--freeze", type=Path)
    ap.add_argument("--selected", type=Path)
    ap.add_argument("--model-freeze", type=Path)
    ap.add_argument("--first-print", type=Path, help="result of check_first_print.py; a real run needs it to have passed (protocol Q1)")
    ap.add_argument("--user-confirmation", help="the user's words releasing the held-out test run")
    ap.add_argument("--replaces-failed-run", help="for a test run only: the ID of an earlier test run that failed (protocol Q5)")
    ap.add_argument("--rehearsal-data", type=Path, help="a SYNTHETIC twin folder: rehearse the code, verify nothing, produce no evidence")
    a = ap.parse_args()
    rehearsal = a.rehearsal_data is not None
    data = a.rehearsal_data if rehearsal else DATA
    if rehearsal:
        assert (data / "SYNTHETIC.txt").is_file() and a.run_id.startswith("rehearsal_"), "a rehearsal needs a synthetic twin and a rehearsal_ ID"
    else:
        m = re.fullmatch(rf"cs487_{a.kind}_(\d{{8}})_\d{{2}}", a.run_id)
        assert m, "run ID must look like cs487_<kind>_YYYYMMDD_NN"
        assert m.group(1) == dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d"), "the run ID must carry today's UTC date"
        assert a.freeze is not None and a.freeze.is_file(), "a real run needs a freeze file"
        assert a.first_print is not None and json.loads(a.first_print.read_text(encoding="utf-8"))["passed"] is True, \
            "a real run needs a passed first-print audit (protocol Q1)"
        if a.kind == "test":
            assert a.user_confirmation, "the held-out test run needs the user's confirmation (protocol Q3)"
            earlier = {}  # every earlier test run in the study folder, by ID, with its final state
            for log in C.STUDY.glob("*/RUN_LOG.jsonl"):
                lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
                if lines and lines[0].get("kind") == "test" and not lines[0].get("rehearsal_on_synthetic_data"):
                    earlier[lines[0]["run_id"]] = [x["state"] for x in lines if x.get("step") == "run"][-1:]
            assert all(state == ["failed"] for state in earlier.values()) and (not earlier or a.replaces_failed_run in earlier), \
                "the test run happens once; a repeat needs --replaces-failed-run with the ID of a failed test run (protocol Q3, Q5)"
    if a.kind in ("qual", "test"):
        assert a.selected and a.selected.is_file() and a.model_freeze and a.model_freeze.is_file(), "a backtest needs the selection and the model freeze"
    a.dir.mkdir(parents=True, exist_ok=False)  # a run folder is never reused
    (a.dir / "logs").mkdir()
    C.append_jsonl(a.dir / "RUN_LOG.jsonl", {
        "run_id": a.run_id, "utc": C.utc_now(), "step": "start", "state": "running", "kind": a.kind,
        "rehearsal_on_synthetic_data": rehearsal, "freeze": str(a.freeze) if a.freeze else None,
        "freeze_sha256": C.sha256_file(a.freeze) if a.freeze else None,
        "model_freeze_sha256": C.sha256_file(a.model_freeze) if a.model_freeze else None,
        "first_print_sha256": C.sha256_file(a.first_print) if a.first_print else None,
        "user_confirmation": a.user_confirmation, "replaces_failed_run": a.replaces_failed_run})
    py = [sys.executable, "-I", "-B"]
    split = {"qual": "validation", "test": "test"}.get(a.kind)
    analysis = {
        "traindiag": [("train_diagnostic", [SRC / "train_diagnostic.py", "--data-dir", data, "--out", a.dir, "--run-id", a.run_id]),
                      ("check_train_diagnostic", [CHECKS / "check_train_diagnostic.py", "--data-dir", data, "--run-dir", a.dir])],
        "tune": [("tune", [SRC / "tune.py", "--data-dir", data, "--out", a.dir, "--run-id", a.run_id]),
                 ("check_tune", [CHECKS / "check_tune.py", "--data-dir", data, "--run-dir", a.dir])],
    }.get(a.kind) or [
        ("backtest", [SRC / "backtest.py", "--data-dir", data, "--selected", a.selected, "--model-freeze", a.model_freeze,
                      "--split", split, "--out", a.dir, "--run-id", a.run_id]),
        ("check_backtest", [CHECKS / "check_backtest.py", "--data-dir", data, "--run-dir", a.dir, "--selected", a.selected])]
    if rehearsal:
        steps = analysis
    else:
        steps = [("verify_freeze", [SRC / "freeze.py", "verify", "--freeze", a.freeze]),
                 ("verify_data", [CHECKS / "verify_manifest.py", "--data-dir", data])] + analysis + [
                ("manifest", [SRC / "write_manifest.py", "--dir", a.dir, "--run-id", a.run_id, "--freeze", a.freeze])]
    for step, command in steps:
        wrapped = py + [str(SRC / "run_logged.py"), "--data-dir", str(a.dir), "--run-id", a.run_id, "--step", step, "--"] + py + [str(c) for c in command]
        with open(a.dir / "logs" / f"{step}.txt", "xb") as out:
            code = subprocess.run(wrapped, stdout=out, stderr=subprocess.STDOUT).returncode
        print(f"{step}: {'ok' if code == 0 else 'FAILED, exit ' + str(code)}")
        if code != 0:
            C.append_jsonl(a.dir / "RUN_LOG.jsonl", {"run_id": a.run_id, "utc": C.utc_now(), "step": "run", "state": "failed", "failed_step": step})
            sys.exit(code)
    C.append_jsonl(a.dir / "RUN_LOG.jsonl", {"run_id": a.run_id, "utc": C.utc_now(), "step": "run", "state": "completed"})
    print(json.dumps({"run_id": a.run_id, "state": "completed"}))


if __name__ == "__main__":
    main()
