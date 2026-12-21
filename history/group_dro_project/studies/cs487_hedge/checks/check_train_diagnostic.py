"""Independent recomputation of the training diagnostic in exact arithmetic. Standard library only.

For every eligible training week: whether unhedged C is the riskiest account,
the order chosen with the reported holding, and the threshold, all from the raw
Coinbase pages. Also confirms that each grid order lies within one grid step of
the continuous optimum. Reads training rows only.

Usage:
    python -I -B check_train_diagnostic.py --data-dir <data dir> --run-dir <run dir>
"""
import argparse
import csv
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exact_rule as X  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--run-dir", required=True, type=Path)
    a = ap.parse_args()
    closes = X.load_closes(a.data_dir / "raw")
    with open(a.data_dir / "derived" / "weeks.csv", encoding="utf-8", newline="") as f:
        train = [r for r in csv.DictReader(f) if r["split"] == "train" and r["eligible"] == "1"]
    reported = json.loads((a.run_dir / "TRAIN_DIAGNOSTIC01.json").read_text(encoding="utf-8"))
    by_week = {w["week"]: w for w in reported["weeks"]}
    problems, rounding_ties, riskiest, nonzero, by_position = [], [], 0, 0, 0
    if sorted(by_week) != [r["week"] for r in train]:
        problems.append("the run does not cover exactly the eligible training weeks")
    for r in train:
        mom = X.moments(X.history(closes, X.epoch(r["decision_utc"])))
        c = X.SCALE * int(r["label_net"])
        s_b, s_e, _s_eb = mom
        is_riskiest = c * c * s_b > s_e
        order, tie = X.choose_order(c, mom)
        optimum = X.continuous_optimum(c, mom)
        riskiest, nonzero, by_position = riskiest + is_riskiest, nonzero + (order != 0), by_position + tie
        w = by_week.get(r["week"])
        if w is None:
            continue
        # H10: a difference is a rounding tie when the exact scores agree within 1e-9 relative; anything else fails
        if w["c_is_riskiest"] != is_riskiest and abs(c * c * s_b - s_e) > Fraction(1, 10 ** 9) * s_e:
            problems.append(f"{r['week']}: riskiest flag differs")
        run_order = Fraction(round(w["order_with_reported_holding"] * 1000), 1000)
        if run_order != order:
            s_run, s_exact = X.risk(run_order, c, mom), X.risk(order, c, mom)
            if abs(s_run - s_exact) > Fraction(1, 10 ** 9) * max(abs(s_run), abs(s_exact)):
                problems.append(f"{r['week']}: order differs")
            else:
                rounding_ties.append(r["week"])
        if not math.isclose(w["threshold_contracts"], math.sqrt(s_e / s_b) / float(X.SCALE), rel_tol=1e-9):
            problems.append(f"{r['week']}: threshold differs")
        if abs(order - optimum) > Fraction(1, 1000) or (not is_riskiest and order != 0):
            problems.append(f"{r['week']}: grid order is not within one step of the continuous optimum")
    if not rounding_ties and (riskiest, nonzero) != (reported["weeks_c_riskiest"], reported["weeks_nonzero_order_with_reported_holding"]):
        problems.append("counts differ")
    result = {"check": "check_train_diagnostic", "training_weeks": len(train), "weeks_c_riskiest": riskiest,
              "weeks_nonzero_order": nonzero, "weeks_decided_by_grid_position": by_position,
              "orders_differing_within_rounding": rounding_ties,
              "problems": problems, "passed": not problems}
    out = a.run_dir / "checks" / "check_train_diagnostic.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
