"""Training-only diagnostic (protocol S2): how often was unhedged C the riskiest account?

For each eligible training week, C holds its reported position and the seven
days before the decision supply the hourly changes. A week counts when C's
score exceeds the A and B score, which is when the order rule leaves zero.
Reads training rows only.

Usage:
    python -I -B train_diagnostic.py --data-dir <data dir> --out <run dir> --run-id <id>
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script folder
import common as C  # noqa: E402
import hedge as H  # noqa: E402
import model as M  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    train = M.load_weeks(a.data_dir / "derived" / "weeks.csv", ["train"])
    closes = H.Closes(a.data_dir / "derived" / "closes_hourly.csv")
    rows = []
    for r in train:
        (b, e), _next = closes.changes(r["decision_utc"])
        c = H.holding(float(r["label_net"]))
        threshold = float(np.sqrt(np.mean(e ** 2) / np.mean(b ** 2)) * 1_000_000 / 5)  # contracts above which C is riskiest
        order, by_position = H.choose_order(c, b, e)
        rows.append({"week": r["week"], "reported_net": int(r["label_net"]), "threshold_contracts": threshold,
                     "c_is_riskiest": H.c_is_riskiest(c, b, e), "order_with_reported_holding": order,
                     "decided_by_grid_position": by_position})
    # P10: the rule leaves zero whenever C is not the riskiest account. The converse need not hold on a grid.
    assert all(r["c_is_riskiest"] or r["order_with_reported_holding"] == 0.0 for r in rows), "a non-zero order without C riskiest"
    nonzero = sum(r["order_with_reported_holding"] != 0.0 for r in rows)
    by_year = Counter(r["week"][:4] for r in rows)
    hits = Counter(r["week"][:4] for r in rows if r["c_is_riskiest"])
    ratio = [abs(r["reported_net"]) / r["threshold_contracts"] for r in rows]
    result = {
        "run_id": a.run_id, "written_utc": C.utc_now(), "training_weeks": len(rows),
        "weeks_c_riskiest": sum(r["c_is_riskiest"] for r in rows),
        "weeks_nonzero_order_with_reported_holding": nonzero,
        "by_year": {y: {"weeks": by_year[y], "c_riskiest": hits[y]} for y in sorted(by_year)},
        "abs_position_over_threshold": {"min": min(ratio), "median": float(np.median(ratio)), "max": max(ratio)},
        "threshold_contracts": {"min": min(r["threshold_contracts"] for r in rows),
                                "median": float(np.median([r["threshold_contracts"] for r in rows])),
                                "max": max(r["threshold_contracts"] for r in rows)},
        "weeks_decided_by_grid_position": sum(r["decided_by_grid_position"] for r in rows),
        "weeks": rows,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    C.write_new_text(a.out / "TRAIN_DIAGNOSTIC01.json", json.dumps(result, indent=1) + "\n")
    lines = "\n".join(f"| {y} | {v['weeks']} | {v['c_riskiest']} |" for y, v in result["by_year"].items())
    t, p = result["threshold_contracts"], result["abs_position_over_threshold"]
    text = f"""# Training diagnostic `{a.run_id}`

Unhedged C, at its reported Tuesday holding, was riskier than A and B over the seven days before the decision in **{result["weeks_c_riskiest"]} of {len(rows)}** eligible training weeks. In the other weeks the order rule leaves zero even with the reported position known. With the reported position the rule orders a non-zero amount in {nonzero} weeks. Only training rows were read.

| Year | Eligible weeks | Weeks with C riskiest |
|---|---|---|
{lines}

The threshold is the net position, in contracts, above which C is the riskiest account: the square root of mean(E^2)/mean(B^2) on the history window, divided by the exposure scale. Across training weeks it ranges from {t["min"]:,.0f} to {t["max"]:,.0f} contracts, median {t["median"]:,.0f}. The reported position, in absolute value, is between {p["min"]:.2f} and {p["max"]:.2f} times the threshold, median {p["median"]:.2f}.

This count sets expectations about tied weeks. It does not change the exposure scale, the order grid or the tie rule (protocol S2). Per-week values are in [TRAIN_DIAGNOSTIC01.json](TRAIN_DIAGNOSTIC01.json).
"""
    C.write_new_text(a.out / "TRAIN_DIAGNOSTIC01.md", text)
    print(f"C riskiest in {result['weeks_c_riskiest']} of {len(rows)} training weeks")


if __name__ == "__main__":
    main()
