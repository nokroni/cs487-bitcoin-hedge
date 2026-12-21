"""Tuning run: fit ridge on training weeks, select the penalty and the window on validation weeks.

Protocol section 4, and every fitted object the secondary analyses need (S6,
S8, S9, S16), so that the model freeze pins all of them before a test row is
read. From the weekly table it reads training and validation rows only. From
the raw positions file it keeps only reports dated no later than the newest
public report of those weeks; later reports are discarded as the file is read.

Usage:
    python -I -B tune.py --data-dir <data dir> --out <run dir> --run-id <id>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script folder
import common as C  # noqa: E402
import model as M  # noqa: E402

FIRST_DECISION_OF_2025 = "2025-01-01T12:00:00Z"  # S16: the calendar reading of the validation-label cutoff


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def rmse(v: float) -> str:
    return f"{np.sqrt(v):,.1f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    weeks = a.data_dir / "derived" / "weeks.csv"
    train, val = M.load_weeks(weeks, ["train"]), M.load_weeks(weeks, ["validation"])

    ridge = M.fit_and_select(train, val, M.INPUTS)
    window = M.select_window(train, val)

    val_alt = [r for r in val if r["label_release_utc"] < FIRST_DECISION_OF_2025]  # S16
    ridge_alt, window_alt = M.fit_and_select(train, val_alt, M.INPUTS), M.select_window(train, val_alt)

    refit = M.fit_record(train + val, M.INPUTS, ridge["penalty"])  # S6
    position_only = M.fit_and_select(train, val, M.POSITION_INPUTS)  # S8
    newest_public = max(r["public_report_date"] for r in train + val)  # no later report is kept
    dates, net = M.load_positions(a.data_dir / "raw" / "cftc" / "tff_futures_only_133741.json", through=newest_public)  # S9
    train_d, val_d = M.delay_rows(train, dates, net), M.delay_rows(val, dates, net)
    ridge_d, window_d = M.fit_and_select(train_d, val_d, M.INPUTS), M.select_window(train_d, val_d)

    selected = {
        "run_id": a.run_id, "written_utc": C.utc_now(),
        "n_train": len(train), "n_validation": len(val),
        "train_weeks": [train[0]["week"], train[-1]["week"]], "validation_weeks": [val[0]["week"], val[-1]["week"]],
        "primary": {"penalty": ridge["penalty"], "window": window["window"], "record": ridge["record"],
                    "penalty_selected_by_tie_rule": ridge["selected_by_tie_rule"], "window_selected_by_tie_rule": window["selected_by_tie_rule"],
                    "ridge_by_penalty": ridge["by_penalty"], "window_by_k": window["by_k"]},
        "cutoff_reading_alt": {"dropped_validation_weeks": [r["week"] for r in val if r not in val_alt], "n_validation": len(val_alt),
                               "penalty": ridge_alt["penalty"], "window": window_alt["window"], "record": ridge_alt["record"],
                               "differs": (ridge_alt["penalty"], window_alt["window"]) != (ridge["penalty"], window["window"]),
                               "ridge_by_penalty": ridge_alt["by_penalty"], "window_by_k": window_alt["by_k"]},
        "refit": {"record": refit},
        "position_inputs_only": {"penalty": position_only["penalty"], "record": position_only["record"],
                                 "selected_by_tie_rule": position_only["selected_by_tie_rule"], "ridge_by_penalty": position_only["by_penalty"]},
        "one_more_delay": {"penalty": ridge_d["penalty"], "window": window_d["window"], "record": ridge_d["record"],
                           "penalty_selected_by_tie_rule": ridge_d["selected_by_tie_rule"], "window_selected_by_tie_rule": window_d["selected_by_tie_rule"],
                           "ridge_by_penalty": ridge_d["by_penalty"], "window_by_k": window_d["by_k"]},
    }
    a.out.mkdir(parents=True, exist_ok=True)
    C.write_new_text(a.out / "SELECTED01.json", json.dumps(selected, indent=1) + "\n")

    rec, p_star, k_star = ridge["record"], ridge["penalty"], window["window"]
    x_tr, x_va = M.arrays(train)[0], M.arrays(val)[0]
    alt = selected["cutoff_reading_alt"]
    text = f"""# Tuning run `{a.run_id}`

Ridge was fitted on the {len(train)} eligible training weeks ({train[0]["week"]} to {train[-1]["week"]}). The penalty and the averaging window were selected on the {len(val)} eligible validation weeks ({val[0]["week"]} to {val[-1]["week"]}) by mean squared error (protocol M5). No test week was read, and no report dated after {newest_public} was kept. Errors are root mean squared errors in contracts.

## Ridge penalty

{table(["Penalty", "Training RMSE", "Validation RMSE", "Selected"], [[p, rmse(ridge["by_penalty"][str(p)]["train_mse"]), rmse(ridge["by_penalty"][str(p)]["validation_mse"]), "yes" if p == p_star else ""] for p in M.PENALTIES])}

## Averaging window

{table(["Reports averaged", "Training RMSE", "Validation RMSE", "Selected"], [[k, rmse(window["by_k"][str(k)]["train_mse"]), rmse(window["by_k"][str(k)]["validation_mse"]), "yes" if k == k_star else ""] for k in M.WINDOWS])}

A window of 1 is the last-count baseline.

## Selected model

Penalty {p_star}, window {k_star}. Decided by the tie rule: penalty {"yes" if ridge["selected_by_tie_rule"] else "no"}, window {"yes" if window["selected_by_tie_rule"] else "no"}. Inputs dropped as constant in training: {", ".join(rec["dropped"]) or "none"}.

The prediction is the last public count plus the intercept plus the weights times the standardized inputs. Weights are in contracts per training standard deviation.

{table(["Input", "Training mean", "Training standard deviation", "Weight (contracts)"], [[n, f"{rec['scaler_mean'][n]:.6g}", f"{rec['scaler_std'][n]:.6g}", f"{rec['weights'][n]:,.1f}"] for n in rec["inputs"]])}

Intercept: {rec["intercept"]:,.1f} contracts.

## Input ranges in training and validation

{table(["Input", "Training min", "Training max", "Validation min", "Validation max"], [[n, f"{x_tr[:, i].min():.6g}", f"{x_tr[:, i].max():.6g}", f"{x_va[:, i].min():.6g}", f"{x_va[:, i].max():.6g}"] for i, n in enumerate(M.INPUTS)])}

## Objects fitted for the secondary analyses

{table(["Item", "What was fitted or selected", "Result"], [
    ["S16 cutoff reading", f"selection on the {alt['n_validation']} validation weeks whose label was public before {FIRST_DECISION_OF_2025[:10]} 12:00 UTC (drops {', '.join(alt['dropped_validation_weeks']) or 'none'})", f"penalty {alt['penalty']}, window {alt['window']}: {'differs from' if alt['differs'] else 'same as'} the primary selection"],
    ["S6 refit", f"ridge on the {refit['fit_weeks']} training and validation weeks with penalty {p_star}", "fitted"],
    ["S8 position inputs only", "ridge on the three position inputs, penalty selected on validation", f"penalty {position_only['penalty']}, validation RMSE {rmse(position_only['by_penalty'][str(position_only['penalty'])]['validation_mse'])}"],
    ["S9 one more report of delay", "inputs rebuilt without the newest public report; penalty and window selected again", f"penalty {ridge_d['penalty']}, window {window_d['window']}; validation RMSE ridge {rmse(ridge_d['by_penalty'][str(ridge_d['penalty'])]['validation_mse'])}, window {rmse(window_d['by_k'][str(window_d['window'])]['validation_mse'])}"],
])}

All values are in [SELECTED01.json](SELECTED01.json).
"""
    C.write_new_text(a.out / "TUNE01.md", text)
    print(f"penalty {p_star}, window {k_star}; validation RMSE ridge {rmse(ridge['by_penalty'][str(p_star)]['validation_mse'])}, "
          f"window {rmse(window['by_k'][str(k_star)]['validation_mse'])}, last count {rmse(window['by_k']['1']['validation_mse'])}")


if __name__ == "__main__":
    main()
