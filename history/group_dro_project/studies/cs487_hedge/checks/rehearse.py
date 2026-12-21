"""Rehearse the whole analysis on SYNTHETIC twins and record what passed.

Builds several twins (real calendar, random positions and prices), runs the
training diagnostic, the tuning, a model freeze, the qualification and the test
on each with `run_analysis.py --rehearsal-data`, and then alters single numbers
in a copy of one finished run to confirm that the audit notices. The record
says which code branches were reached. Nothing here is evidence about the study,
and no real outcome is produced or shown.

Usage:
    python -I -B rehearse.py --data-dir <real data dir> --protocol-dir <protocol dir> --work <new temp folder> --out <record.json>
"""
import argparse
import csv
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
PY = [sys.executable, "-I", "-B"]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
CASES = [  # name, seed, position scale, position noise, the branch it is meant to reach
    ("base", 2, 1.0, 0.0, "orders of mixed size"),
    ("all_tie", 3, 0.01, 0.0, "every order zero, so every week ties and no interval is reported"),
    ("at_cap", 4, 12.0, 0.0, "orders at the 0.100 cap"),
    ("noisy_counts", 5, 1.0, 4000.0, "an averaging window above 1"),
]


def run(args):
    return subprocess.run(PY + [str(x) for x in args], capture_output=True, text=True).returncode


def mutate(run_dir, work, name, change):
    """Copy a finished run, change one number, and report whether the audit fails."""
    target = work / f"mutation_{name}"
    shutil.copytree(run_dir, target)
    shutil.rmtree(target / "checks")
    change(target)
    return run([HERE / "check_backtest.py", "--data-dir", work / "twin_base", "--run-dir", target, "--selected", work / "base_tune" / "SELECTED01.json"]) != 0


def edit_json(path, fn):
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")


def bump_order(target):
    rows = list(csv.DictReader(open(target / "weekly.csv", encoding="utf-8", newline="")))
    rows[3]["order_ridge"] = repr(float(rows[3]["order_ridge"]) + 0.004)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    (target / "weekly.csv").write_text(buf.getvalue(), encoding="utf-8", newline="\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--protocol-dir", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=False)
    record = {"note": "SYNTHETIC rehearsal. Random positions and prices on the real calendar. Not evidence about the study.", "cases": {}}
    ok = True
    for name, seed, scale, noise, purpose in CASES:
        twin = a.work / f"twin_{name}"
        steps = {"make_twin": run([HERE / "make_synthetic_twin.py", "--data-dir", a.data_dir, "--out", twin, "--seed", seed,
                                   "--position-scale", scale, "--position-noise", noise]) == 0}
        for kind in ("traindiag", "tune"):
            steps[kind] = run([SRC / "run_analysis.py", "--kind", kind, "--run-id", f"rehearsal_{name}_{kind}", "--dir", a.work / f"{name}_{kind}",
                               "--rehearsal-data", twin]) == 0
        freeze, model_freeze, selected = a.work / f"{name}_FREEZE.json", a.work / f"{name}_MODEL_FREEZE.json", a.work / f"{name}_tune" / "SELECTED01.json"
        steps["freeze"] = run([SRC / "freeze.py", "write", "--name", "FREEZE_REHEARSAL", "--protocol-dir", a.protocol_dir,
                               "--data-manifest", a.data_dir / "MANIFEST.json", "--out", freeze]) == 0
        steps["model_freeze"] = run([SRC / "freeze.py", "model", "--name", "MODEL_FREEZE_REHEARSAL", "--freeze", freeze, "--selected", selected,
                                     "--out", model_freeze]) == 0
        for kind in ("qual", "test"):
            steps[kind] = run([SRC / "run_analysis.py", "--kind", kind, "--run-id", f"rehearsal_{name}_{kind}", "--dir", a.work / f"{name}_{kind}",
                               "--rehearsal-data", twin, "--selected", selected, "--model-freeze", model_freeze]) == 0
        case = {"purpose": purpose, "seed": seed, "position_scale": scale, "position_noise": noise, "steps_passed": steps}
        if all(steps.values()):
            res = json.loads((a.work / f"{name}_test" / "RESULTS.json").read_text(encoding="utf-8"))
            sel = json.loads(selected.read_text(encoding="utf-8"))
            audit = json.loads((a.work / f"{name}_test" / "checks" / "check_backtest.json").read_text(encoding="utf-8"))
            case["branches_reached"] = {
                "every_week_ties": res["decision_risk_average_minus_ridge"]["all_zero"],
                "orders_at_cap": sum(res["orders"]["at_cap"].values()) > 0,
                "window_above_1": sel["primary"]["window"] > 1,
                "cutoff_reading_differs": sel["cutoff_reading_alt"]["differs"],
                "input_dropped": bool(sel["primary"]["record"]["dropped"]),
                "interval_contains_zero": res["decision_risk_average_minus_ridge"]["contains_zero"],
                "orders_differing_within_rounding": len(audit["orders_differing_within_rounding"]),
            }
        ok = ok and all(steps.values())
        record["cases"][name] = case

    # the test split must stay locked without a model-freeze record, and with one that pins another file
    lock = subprocess.run(PY + ["-c", (
        "import sys, json; sys.path.insert(0, sys.argv[1]); import model as M\n"
        "out = []\n"
        "for freeze in (sys.argv[3], sys.argv[4]):\n"
        "    try:\n"
        "        M.load_weeks(sys.argv[2], ['test'], model_freeze=freeze); out.append(False)\n"
        "    except AssertionError:\n"
        "        out.append(True)\n"
        "print(json.dumps(out))"), str(SRC), str(a.work / "twin_base" / "derived" / "weeks.csv"), str(a.work / "base_FREEZE.json"),
        str(a.work / "no_such_file.json")], capture_output=True, text=True)
    record["test_split_refused_without_a_model_freeze"] = json.loads(lock.stdout or "[false]")

    # mutation tests: one changed number in a copy of the base test run must fail the audit
    base = a.work / "base_test"
    mutations = {
        "interval_end_of_d": lambda t: edit_json(t / "RESULTS.json", lambda r: r["decision_risk_average_minus_ridge"].__setitem__("lower", r["decision_risk_average_minus_ridge"]["lower"] - 0.01)),
        "interval_with_blocks_of_8": lambda t: edit_json(t / "RESULTS.json", lambda r: r["decision_risk_average_minus_ridge"]["other_blocks"]["block_8"].__setitem__("upper", r["decision_risk_average_minus_ridge"]["other_blocks"]["block_8"]["upper"] + 0.01)),
        "mean_of_resampled_means": lambda t: edit_json(t / "RESULTS.json", lambda r: r["decision_risk_average_minus_ridge"].__setitem__("bootstrap_mean", r["decision_risk_average_minus_ridge"]["bootstrap_mean"] + 0.01)),
        "mean_absolute_error": lambda t: edit_json(t / "RESULTS.json", lambda r: r["prediction"]["ridge"].__setitem__("mae", r["prediction"]["ridge"]["mae"] + 1.0)),
        "squared_error_interval": lambda t: edit_json(t / "RESULTS.json", lambda r: r["prediction_differences"]["mse_last_minus_ridge"].__setitem__("upper", r["prediction_differences"]["mse_last_minus_ridge"]["upper"] + 5.0)),
        "stale_split_mean": lambda t: edit_json(t / "RESULTS.json", lambda r: r["stale_report_split"]["older"].__setitem__("mean_risk_average_minus_ridge", r["stale_report_split"]["older"]["mean_risk_average_minus_ridge"] + 0.01)),
        "refit_sensitivity": lambda t: edit_json(t / "RESULTS.json", lambda r: r["sensitivities"]["refit"]["risk_average_minus_ridge"].__setitem__("mean", r["sensitivities"]["refit"]["risk_average_minus_ridge"]["mean"] + 0.01)),
        "labelled_weeks_rmse": lambda t: edit_json(t / "RESULTS.json", lambda r: r["sensitivities"]["prediction_on_all_labelled_weeks"]["ridge"].__setitem__("rmse", r["sensitivities"]["prediction_on_all_labelled_weeks"]["ridge"]["rmse"] + 1.0)),
        "no_trade_interval": lambda t: edit_json(t / "RESULTS.json", lambda r: r["risk_minus_no_trade"]["ridge"].__setitem__("lower", r["risk_minus_no_trade"]["ridge"]["lower"] - 0.01)),
        "amount_traded": lambda t: edit_json(t / "RESULTS.json", lambda r: r["amount_traded"]["ridge"].__setitem__("mean_usd", r["amount_traded"]["ridge"]["mean_usd"] + 1.0)),
        "order_count": lambda t: edit_json(t / "RESULTS.json", lambda r: r["orders"].__setitem__("ridge_and_average_differ", r["orders"]["ridge_and_average_differ"] + 1)),
        "one_order_in_the_weekly_table": bump_order,
    }
    record["audit_detects_a_changed"] = {name: mutate(base, a.work, name, change) for name, change in mutations.items()} if base.is_dir() else {}
    ok = ok and all(record["audit_detects_a_changed"].values()) and bool(record["audit_detects_a_changed"]) and all(record["test_split_refused_without_a_model_freeze"])
    record["passed"] = ok
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
