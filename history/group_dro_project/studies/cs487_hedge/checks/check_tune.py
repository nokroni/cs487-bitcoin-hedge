"""Independent recomputation of the tuning run with scikit-learn. Imports nothing from src.

For the primary model and for each object fitted for the secondary analyses
(S6 refit, S8 position inputs only, S9 one more report of delay, S16 cutoff
reading): refits ridge for each penalty with `Ridge(alpha = n * penalty)`,
recomputes the validation errors and the window errors, repeats the selection
and compares everything with SELECTED01.json. Reads training and validation
weeks only, and keeps no report dated after their newest public report.

Usage:
    python -I -B check_tune.py --data-dir <data dir> --run-dir <run dir>
"""
import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
INPUTS = ["x_last_count", "x_change", "x_age_days", "x_ret7d", "x_vol_hourly"]
PENALTIES, WINDOWS = [0.001, 0.01, 0.1, 1.0], [1, 2, 4, 8]
problems = []


def cols(rows, names):
    return np.array([[float(r[n]) for n in names] for r in rows])


def same(a, b, tol=1e-8):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=tol, atol=tol)


def sk_fit(rows, inputs, penalty):
    x, y = cols(rows, inputs), cols(rows, ["label_net"])[:, 0]
    mean, std = x.mean(axis=0), x.std(axis=0)
    keep = std > 0
    z = (x[:, keep] - mean[keep]) / std[keep]
    fit = Ridge(alpha=len(rows) * penalty, fit_intercept=True, solver="cholesky").fit(z, y - cols(rows, ["x_last_count"])[:, 0])
    kept = [n for n, k in zip(inputs, keep) if k]
    return fit, kept, mean[keep], std[keep], z


def sk_predict(fit, kept, mean, std, rows):
    return cols(rows, ["x_last_count"])[:, 0] + fit.predict((cols(rows, kept) - mean) / std)


def check_record(tag, record, rows, inputs, penalty):
    fit, kept, mean, std, z = sk_fit(rows, inputs, penalty)
    ok = (record["inputs"] == kept and record["penalty"] == penalty and record["fit_weeks"] == len(rows)
          and same(fit.coef_, [record["weights"][n] for n in kept]) and same(fit.intercept_, record["intercept"])
          and same(mean, [record["scaler_mean"][n] for n in kept], 1e-12) and same(std, [record["scaler_std"][n] for n in kept], 1e-12)
          and same(z.min(axis=0), [record["z_min"][n] for n in kept]) and same(z.max(axis=0), [record["z_max"][n] for n in kept]))
    if not ok:
        problems.append(f"{tag}: fitted record differs from scikit-learn")


def check_selection(tag, group, train, val, inputs, with_window=True):
    y_va = cols(val, ["label_net"])[:, 0]
    val_mse = {}
    for p in PENALTIES:
        fit, kept, mean, std, _z = sk_fit(train, inputs, p)
        val_mse[p] = float(np.mean((sk_predict(fit, kept, mean, std, val) - y_va) ** 2))
        ref = group["ridge_by_penalty"][str(p)]
        if not (same(fit.coef_, [ref["weights"][n] for n in kept]) and same(fit.intercept_, ref["intercept"])
                and np.isclose(val_mse[p], ref["validation_mse"], rtol=1e-9)):
            problems.append(f"{tag}: penalty {p} differs from scikit-learn")
    best = min(PENALTIES, key=lambda p: (val_mse[p], -p))  # an exact tie goes to the larger penalty
    if best != group["penalty"]:
        problems.append(f"{tag}: selected penalty differs")
    check_record(tag, group["record"], train, inputs, group["penalty"])
    out = {"penalty": best, "validation_rmse_ridge": {str(p): round(val_mse[p] ** 0.5, 3) for p in PENALTIES}}
    if with_window:
        win = {}
        for k in WINDOWS:
            est = cols(val, ["x_last_count" if k == 1 else f"avg_last{k}"])[:, 0]
            win[k] = float(np.mean((est - y_va) ** 2))
            if not np.isclose(win[k], group["window_by_k"][str(k)]["validation_mse"], rtol=1e-9):
                problems.append(f"{tag}: window {k} validation error differs")
        best_k = min(WINDOWS, key=lambda k: (win[k], k))  # an exact tie goes to the smaller window
        if best_k != group["window"]:
            problems.append(f"{tag}: selected window differs")
        out.update(window=best_k, validation_rmse_window={str(k): round(win[k] ** 0.5, 3) for k in WINDOWS})
    return out


def one_more_delay(rows, dates, net):
    """The same weeks when the newest public report is withheld (protocol S9), rebuilt from the raw reports."""
    out = []
    for r in rows:
        i = dates.index(r["public_report_date"]) - 1
        public = dates[: i + 1]
        day = dt.date.fromisoformat(r["decision_utc"][:10])
        new = dict(r, x_last_count=net[public[-1]], x_change=net[public[-1]] - net[public[-2]],
                   x_age_days=(day - dt.date.fromisoformat(public[-1])).days)
        for k in (2, 4, 8):
            new[f"avg_last{k}"] = sum(net[d] for d in public[-k:]) / k
        out.append(new)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--run-dir", required=True, type=Path)
    a = ap.parse_args()
    with open(a.data_dir / "derived" / "weeks.csv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in ("train", "validation") and r["eligible"] == "1"]
    train, val = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "validation"]
    sel = json.loads((a.run_dir / "SELECTED01.json").read_text(encoding="utf-8"))
    if (len(train), len(val)) != (sel["n_train"], sel["n_validation"]):
        problems.append("week counts differ")

    summary = {"primary": check_selection("primary", sel["primary"], train, val, INPUTS)}

    # the fitted point must minimize the proposal's objective: no random step may lower it
    rec, p = sel["primary"]["record"], sel["primary"]["penalty"]
    x, y = cols(train, rec["inputs"]), cols(train, ["label_net"])[:, 0]
    z = (x - [rec["scaler_mean"][n] for n in rec["inputs"]]) / [rec["scaler_std"][n] for n in rec["inputs"]]
    last, w0 = cols(train, ["x_last_count"])[:, 0], np.array([rec["weights"][n] for n in rec["inputs"]])

    def objective(b, w):
        return np.mean((last + b + z @ w - y) ** 2) + p * np.sum(w ** 2)

    rng = np.random.default_rng(1)
    if any(objective(rec["intercept"] + rng.normal(), w0 + rng.normal(size=len(w0))) < objective(rec["intercept"], w0) for _ in range(200)):
        problems.append("primary: the fitted point does not minimize the objective")

    alt = sel["cutoff_reading_alt"]
    val_alt = [r for r in val if r["label_release_utc"] < "2025-01-01T12:00:00Z"]
    if [r["week"] for r in val if r not in val_alt] != alt["dropped_validation_weeks"] or len(val_alt) != alt["n_validation"]:
        problems.append("cutoff reading: dropped weeks differ")
    summary["cutoff_reading_alt"] = check_selection("cutoff reading", alt, train, val_alt, INPUTS)
    differs = (summary["cutoff_reading_alt"]["penalty"], summary["cutoff_reading_alt"]["window"]) != (summary["primary"]["penalty"], summary["primary"]["window"])
    if differs != alt["differs"]:
        problems.append("cutoff reading: the differs flag is wrong")

    check_record("refit", sel["refit"]["record"], train + val, INPUTS, sel["primary"]["penalty"])
    summary["position_inputs_only"] = check_selection("position inputs only", sel["position_inputs_only"], train, val, INPUTS[:3], with_window=False)

    net, newest_public = {}, max(r["public_report_date"] for r in rows)
    for r in json.loads((a.data_dir / "raw" / "cftc" / "tff_futures_only_133741.json").read_text(encoding="utf-8")):
        if r["report_date_as_yyyy_mm_dd"][:10] <= newest_public:  # later reports are discarded as the file is read
            net[r["report_date_as_yyyy_mm_dd"][:10]] = int(r["lev_money_positions_long"]) - int(r["lev_money_positions_short"])
    dates = sorted(net)
    summary["one_more_delay"] = check_selection("one more delay", sel["one_more_delay"], one_more_delay(train, dates, net),
                                                one_more_delay(val, dates, net), INPUTS)

    result = {"check": "check_tune", "n_train": len(train), "n_validation": len(val), "recomputed": summary,
              "problems": problems, "passed": not problems}
    out = a.run_dir / "checks" / "check_tune.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
