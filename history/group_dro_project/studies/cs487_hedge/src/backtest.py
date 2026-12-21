"""Backtest of one split: estimates, orders, realized risks and every comparison of protocol sections 5 to 7.

Applies the objects pinned by the model freeze. Fits nothing. The validation
split is the qualification run; the test split is the single held-out run.

Usage:
    python -I -B backtest.py --data-dir <data dir> --selected <SELECTED01.json> --model-freeze <MODEL_FREEZE01.json>
                             --split validation|test --out <run dir> --run-id <id>
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script folder
import bootstrap as B  # noqa: E402
import common as C  # noqa: E402
import hedge as H  # noqa: E402
import model as M  # noqa: E402

METHODS = ("ridge", "average", "last")
NAMES = {"ridge": "Ridge", "average": "Tuned average", "last": "Last count", "zero": "No trade", "reported": "Reported position known",
         "ridge_refit": "Ridge refitted through 2024", "ridge_clipped": "Ridge, inputs clipped to the training range",
         "ridge_position_only": "Ridge, position inputs only", "ridge_delayed": "Ridge, one more report of delay",
         "average_delayed": "Tuned average, one more report of delay", "last_delayed": "Last count, one more report of delay",
         "ridge_altcutoff": "Ridge, calendar cutoff reading", "average_altcutoff": "Tuned average, calendar cutoff reading"}
DEV01_WEEK = "2025-12-30"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def interval_text(s: dict, digits: int = 4) -> str:
    return "every week ties" if s["all_zero"] else f"[{s['lower']:,.{digits}f}, {s['upper']:,.{digits}f}]"


def reading(s: dict, favors_if_positive: str, favors_if_negative: str) -> str:
    """H9 and R7: the sentence that an interval licenses."""
    if s["all_zero"]:
        return "Equal observed values in every eligible week. No interval is reported."
    if s["contains_zero"]:
        return "Inconclusive: the block-resampling interval contains zero. This is not evidence of equality."
    side = favors_if_positive if s["mean"] > 0 else favors_if_negative
    return (f"The block-resampling interval excludes zero, on the side of {side}. It describes these weeks of one retrospective year, "
            "for hypothetical accounts before trading costs, and carries no coverage guarantee.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--selected", required=True, type=Path)
    ap.add_argument("--model-freeze", required=True, type=Path)
    ap.add_argument("--split", required=True, choices=["validation", "test"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()

    freeze = M.check_model_freeze(a.model_freeze)
    assert C.sha256_file(a.selected) in freeze["selected"].values(), "this selection file is not the one the model freeze pins"
    sel = json.loads(a.selected.read_text(encoding="utf-8"))
    weeks_csv = a.data_dir / "derived" / "weeks.csv"
    every = M.load_weeks(weeks_csv, [a.split], a.model_freeze, eligible_only=False)  # all calendar weeks of the split
    rows = [r for r in every if r["eligible"] == "1"]
    calendar = [r["week"] for r in every]
    n_weeks, n = len(calendar), len(rows)
    position = np.array([calendar.index(r["week"]) for r in rows])
    closes = H.Closes(a.data_dir / "derived" / "closes_hourly.csv")
    dates, net = M.load_positions(a.data_dir / "raw" / "cftc" / "tff_futures_only_133741.json",
                                  through=max(r["public_report_date"] for r in rows))
    rows_delayed = M.delay_rows(rows, dates, net)
    label = M.labels(rows)
    prim, alt, delay = sel["primary"], sel["cutoff_reading_alt"], sel["one_more_delay"]

    est = {
        "ridge": M.apply(prim["record"], rows), "average": M.window_estimate(rows, prim["window"]), "last": M.window_estimate(rows, 1),
        "ridge_refit": M.apply(sel["refit"]["record"], rows), "ridge_clipped": M.apply(prim["record"], rows, clip=True),
        "ridge_position_only": M.apply(sel["position_inputs_only"]["record"], rows),
        "ridge_delayed": M.apply(delay["record"], rows_delayed), "average_delayed": M.window_estimate(rows_delayed, delay["window"]),
        "last_delayed": M.window_estimate(rows_delayed, 1),
    }
    if alt["differs"]:
        est["ridge_altcutoff"], est["average_altcutoff"] = M.apply(alt["record"], rows), M.window_estimate(rows, alt["window"])

    # orders and realized risks, week by week
    dec = {name: {"order": np.zeros(n), "realized": np.zeros(n), "riskiest": np.zeros(n, bool), "by_position": np.zeros(n, bool)}
           for name in list(est) + ["zero", "reported"]}
    btc_close = np.zeros(n)
    for i, r in enumerate(rows):
        (bh, eh), (bn, en) = closes.changes(r["decision_utc"])
        c_reported = H.holding(label[i])
        btc_close[i] = closes.btc_close(r["decision_utc"])
        dec["zero"]["realized"][i] = H.risk(0.0, c_reported, bn, en)[0]
        for name in list(est) + ["reported"]:
            c_used = c_reported if name == "reported" else H.holding(est[name][i])
            order, by_position = H.choose_order(c_used, bh, eh)
            dec[name]["order"][i], dec[name]["by_position"][i] = order, by_position
            dec[name]["realized"][i] = H.risk(order, c_reported, bn, en)[0]
            dec[name]["riskiest"][i] = H.c_is_riskiest(c_used, bh, eh)
    realized = {name: d["realized"] for name, d in dec.items()}
    order = {name: d["order"] for name, d in dec.items()}

    def placed(values, drop_week=None):
        out = np.full(n_weeks, np.nan)
        out[position] = values
        if drop_week in calendar:
            out[calendar.index(drop_week)] = np.nan
        return out

    def summary(values, sensitivity=False, drop_week=None):
        s = B.summarize(placed(values, drop_week))
        if sensitivity:  # S17
            s["other_blocks"] = {"block_8": B.summarize(placed(values, drop_week), 8), "block_13": B.summarize(placed(values, drop_week), 13),
                                 "circular_4": B.summarize(placed(values, drop_week), 4, circular=True)}
        return s

    def errors(name, keep=None):
        e = est[name] - label
        e = e if keep is None else e[keep]
        return {"n": int(len(e)), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e)))}

    sq = {name: (est[name] - label) ** 2 for name in est}

    def versus(ridge_name, average_name, last_name=None, drop_week=None):
        """The two comparisons for one ridge variant against its tuned average (and its last count)."""
        keep = np.array([r["week"] != drop_week for r in rows])
        out = {"prediction": {k: errors(v, keep) for k, v in (("ridge", ridge_name), ("average", average_name), ("last", last_name)) if v},
               "mse_average_minus_ridge": summary(sq[average_name] - sq[ridge_name], drop_week=drop_week),
               "risk_average_minus_ridge": summary(realized[average_name] - realized[ridge_name], drop_week=drop_week)}
        if last_name:
            out["mse_last_minus_ridge"] = summary(sq[last_name] - sq[ridge_name], drop_week=drop_week)
        return out

    # the two primary comparisons
    d = realized["average"] - realized["ridge"]
    decision = summary(d, sensitivity=True)
    total_abs = float(np.abs(d).sum())
    leave_one_out = [(d.sum() - x) / (n - 1) for x in d]
    decision.update(
        largest_week_share_of_absolute_sum=float(np.abs(d).max() / total_abs) if total_abs > 0 else None,
        largest_week=rows[int(np.abs(d).argmax())]["week"] if total_abs > 0 else None,
        leave_one_week_out_mean_range=[float(min(leave_one_out)), float(max(leave_one_out))],
        mean_as_percent_of_tuned_average_risk=float(100 * d.mean() / realized["average"].mean()),
    )
    prediction = {name: errors(name) for name in est}
    prediction_diff = {"mse_average_minus_ridge": summary(sq["average"] - sq["ridge"], sensitivity=True),
                       "mse_last_minus_ridge": summary(sq["last"] - sq["ridge"], sensitivity=True)}

    # secondary analyses
    levels = {name: {"mean_realized": float(v.mean()), "sqrt_mean_realized": float(np.sqrt(v.mean()))} for name, v in realized.items()}
    both_zero = int(((order["ridge"] == 0) & (order["average"] == 0)).sum())
    same_nonzero = int(((order["ridge"] == order["average"]) & (order["ridge"] != 0)).sum())
    orders = {
        "ridge_and_average_both_zero": both_zero, "ridge_and_average_same_nonzero": same_nonzero,
        "ridge_and_average_differ": int((order["ridge"] != order["average"]).sum()),
        "nonzero": {m: int((order[m] != 0).sum()) for m in METHODS + ("reported",)},
        "at_cap": {m: int((np.abs(order[m]) >= H.CAP - 1e-12).sum()) for m in METHODS + ("reported",)},
        "decided_by_grid_position": {m: int(dec[m]["by_position"].sum()) for m in METHODS + ("reported",)},
        "c_riskiest_unhedged": {m: int(dec[m]["riskiest"].sum()) for m in METHODS + ("reported",)},
    }
    no_trade = {m: summary(realized[m] - realized["zero"]) for m in METHODS}
    perfect = {m: summary(realized[m] - realized["reported"]) for m in METHODS}

    record = prim["record"]
    z = M.standardized(record, rows)
    outside = {name: int(((z[:, j] < record["z_min"][name]) | (z[:, j] > record["z_max"][name])).sum()) for j, name in enumerate(record["inputs"])}
    ranges = {}
    for split_name, part in (("train", M.load_weeks(weeks_csv, ["train"])), ("validation", M.load_weeks(weeks_csv, ["validation"])), (a.split, rows)):
        x = M.arrays(part)[0]
        ranges[split_name] = {name: [float(x[:, j].min()), float(x[:, j].max())] for j, name in enumerate(M.INPUTS)}

    age = np.array([int(r["x_age_days"]) for r in rows])
    age_term = (z[:, record["inputs"].index("x_age_days")] * record["weights"]["x_age_days"]) if "x_age_days" in record["inputs"] else np.zeros(n)
    stale = {}
    for group, keep in (("age_8_days", age == 8), ("older", age > 8)):
        if keep.any():
            stale[group] = {
                "n": int(keep.sum()), "prediction": {m: errors(m, keep) for m in METHODS},
                "mean_risk_average_minus_ridge": float(d[keep].mean()),
                "positive": int((d[keep] > 0).sum()), "negative": int((d[keep] < 0).sum()), "zero": int((d[keep] == 0).sum()),
                "age_term_contracts": {"min": float(age_term[keep].min()), "median": float(np.median(age_term[keep])), "max": float(age_term[keep].max())},
            }

    labelled = [r for r in every if r["label_net"] != "" and r["x_ret7d"] != ""]  # S15
    y_lab = M.labels(labelled)
    labelled_pred = {"n": len(labelled)}
    for m, e in (("ridge", M.apply(record, labelled)), ("average", M.window_estimate(labelled, prim["window"])), ("last", M.window_estimate(labelled, 1))):
        labelled_pred[m] = {"rmse": float(np.sqrt(np.mean((e - y_lab) ** 2))), "mae": float(np.mean(np.abs(e - y_lab)))}

    sensitivities = {
        "refit": versus("ridge_refit", "average", "last"), "clipped_inputs": versus("ridge_clipped", "average", "last"),
        "position_inputs_only": versus("ridge_position_only", "average", "last"),
        "one_more_delay": versus("ridge_delayed", "average_delayed", "last_delayed"),
        "prediction_on_all_labelled_weeks": labelled_pred,
        "cutoff_reading": {"selection_differs": alt["differs"], **(versus("ridge_altcutoff", "average_altcutoff", "last") if alt["differs"] else {})},
    }
    if DEV01_WEEK in [r["week"] for r in rows]:
        sensitivities["without_week_" + DEV01_WEEK] = versus("ridge", "average", "last", drop_week=DEV01_WEEK)
    traded = {m: {"mean_usd": float(np.mean(np.abs(order[m]) * btc_close)), "max_usd": float(np.max(np.abs(order[m]) * btc_close)),
                  "nonzero_orders": int((order[m] != 0).sum())} for m in METHODS}

    # S11: the worked week
    differ = np.flatnonzero(order["ridge"] != order["average"])
    w = int(differ[0]) if len(differ) else int(np.abs(est["ridge"] - est["average"]).argmax())
    (bh, eh), (bn, en) = closes.changes(rows[w]["decision_utc"])
    c_w = H.holding(label[w])
    worked = {
        "week": rows[w]["week"], "decision_utc": rows[w]["decision_utc"],
        "chosen_because": "first eligible week in which ridge and the tuned average choose different orders" if len(differ)
        else "no week with different orders; largest gap between the two estimates",
        "public_report_date": rows[w]["public_report_date"], "inputs": {name: float(rows[w][name]) for name in M.INPUTS},
        "label_net": float(label[w]), "reported_holding_btc": c_w,
        "estimates": {m: float(est[m][w]) for m in METHODS}, "orders": {m: float(order[m][w]) for m in METHODS + ("reported",)},
        "history": {"mean_B2": float(np.mean(bh ** 2)), "mean_E2": float(np.mean(eh ** 2)), "mean_EB": float(np.mean(eh * bh)),
                    "threshold_contracts": float(np.sqrt(np.mean(eh ** 2) / np.mean(bh ** 2)) * 1_000_000 / 5)},
        "next_24_hours": {"btc_change": bn.tolist(), "eth_change": en.tolist()},
        "account_scores_next_24_hours": {m: [float(s[0]) for s in H.account_scores(order[m][w] if m != "zero" else 0.0, c_w, bn, en)]
                                         for m in METHODS + ("zero",)},
    }

    results = {
        "run_id": a.run_id, "written_utc": C.utc_now(), "split": a.split, "calendar_weeks": n_weeks, "eligible_weeks": n,
        "weeks": [rows[0]["week"], rows[-1]["week"]], "penalty": prim["penalty"], "window": prim["window"],
        "prediction": prediction, "prediction_differences": prediction_diff, "decision_risk_average_minus_ridge": decision,
        "risk_levels": levels, "orders": orders, "risk_minus_no_trade": no_trade, "risk_minus_reported_position_order": perfect,
        "input_ranges": ranges, "weeks_outside_training_range_by_input": outside, "stale_report_split": stale,
        "sensitivities": sensitivities, "amount_traded": traded, "worked_week": worked["week"],
    }
    a.out.mkdir(parents=True, exist_ok=True)
    C.write_new_text(a.out / "RESULTS.json", json.dumps(results, indent=1) + "\n")
    C.write_new_text(a.out / "worked_week.json", json.dumps(worked, indent=1) + "\n")
    buf = io.StringIO()
    fields = ["week", "decision_utc", "public_report_date", "x_age_days", "label_net", "btc_close", "realized_zero"]
    fields += [f"{k}_{name}" for name in list(est) + ["reported"] for k in ("est", "order", "realized", "riskiest") if not (name == "reported" and k == "est")]
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for i, r in enumerate(rows):
        line = {"week": r["week"], "decision_utc": r["decision_utc"], "public_report_date": r["public_report_date"], "x_age_days": r["x_age_days"],
                "label_net": r["label_net"], "btc_close": repr(float(btc_close[i])), "realized_zero": repr(float(realized["zero"][i]))}
        for name in list(est) + ["reported"]:
            if name != "reported":
                line[f"est_{name}"] = repr(float(est[name][i]))
            line[f"order_{name}"] = repr(float(order[name][i]))
            line[f"realized_{name}"] = repr(float(realized[name][i]))
            line[f"riskiest_{name}"] = int(dec[name]["riskiest"][i])
        writer.writerow(line)
    C.write_new_text(a.out / "weekly.csv", buf.getvalue())

    # the results record: factual, complete, generated from the numbers above
    pd_a, pd_l = prediction_diff["mse_average_minus_ridge"], prediction_diff["mse_last_minus_ridge"]
    best = min(METHODS, key=lambda m: prediction[m]["rmse"])
    title = "Qualification on the validation year" if a.split == "validation" else "Held-out test"
    caveat = ("The penalty and the window were selected on these weeks, so these are in-sample numbers. They exercise the frozen code and decide nothing."
              if a.split == "validation" else "These weeks were read once, after the model freeze.")

    def sens_row(label_text, v):
        p, r = v["prediction"], v["risk_average_minus_ridge"]
        return [label_text, r["n"], f"{p['ridge']['rmse']:,.1f}", f"{p['average']['rmse']:,.1f}", f"{r['mean']:,.4f}", interval_text(r),
                f"{r['positive']}/{r['negative']}/{r['zero']}"]

    sens_rows = [sens_row("Primary", {"prediction": {"ridge": prediction["ridge"], "average": prediction["average"]}, "risk_average_minus_ridge": decision}),
                 sens_row("S6 ridge refitted on training and validation weeks", sensitivities["refit"]),
                 sens_row("S14 ridge with inputs clipped to the training range", sensitivities["clipped_inputs"]),
                 sens_row("S8 ridge on position inputs only", sensitivities["position_inputs_only"]),
                 sens_row("S9 one more report of delay (all methods)", sensitivities["one_more_delay"])]
    if "without_week_" + DEV01_WEEK in sensitivities:
        sens_rows.append(sens_row(f"S7 without the week of {DEV01_WEEK}", sensitivities["without_week_" + DEV01_WEEK]))
    if alt["differs"]:
        sens_rows.append(sens_row("S16 selection under the calendar cutoff reading", sensitivities["cutoff_reading"]))
    blocks = decision["other_blocks"]
    text = f"""# {title}: run `{a.run_id}`

{caveat} Split: {a.split}, {n_weeks} calendar weeks, {n} eligible ({rows[0]["week"]} to {rows[-1]["week"]}). Ridge penalty {prim["penalty"]}, averaging window {prim["window"]}. Risk is the largest of the three accounts' mean squared hourly dollar changes over the 24 hours after the decision, in dollars squared.

## 1. Prediction (first primary comparison)

{table(["Method", "RMSE (contracts)", "Mean absolute error (contracts)"], [[NAMES[m], f"{prediction[m]['rmse']:,.1f}", f"{prediction[m]['mae']:,.1f}"] for m in METHODS])}

Lowest RMSE on these weeks: {NAMES[best].lower()}. By the proposal's rule, the lower RMSE means the better predictions on these weeks.{" The selected window is 1, so the tuned average is the last count." if prim["window"] == 1 else ""}

Added intervals for the paired squared-error differences (positive means ridge has the smaller error):

{table(["Difference in mean squared error", "Mean (contracts squared)", "Interval", "Weeks +/-/0"], [
    ["Tuned average minus ridge", f"{pd_a['mean']:,.0f}", interval_text(pd_a, 0), f"{pd_a['positive']}/{pd_a['negative']}/{pd_a['zero']}"],
    ["Last count minus ridge", f"{pd_l['mean']:,.0f}", interval_text(pd_l, 0), f"{pd_l['positive']}/{pd_l['negative']}/{pd_l['zero']}"]])}

Tuned average against ridge: {reading(pd_a, "ridge", "the tuned average")} Last count against ridge: {reading(pd_l, "ridge", "the last count")}

## 2. Decision (second primary comparison)

Weekly difference d: realized risk of the tuned average's order minus that of ridge's order. Positive favors ridge.

{table(["Quantity", "Value"], [
    ["Eligible weeks", decision["n"]],
    ["Weeks with d > 0, d < 0, d = 0", f"{decision['positive']}, {decision['negative']}, {decision['zero']}"],
    ["Mean d (dollars squared)", f"{decision['mean']:,.4f}"],
    ["Mean d as a share of the tuned average's mean risk", f"{decision['mean_as_percent_of_tuned_average_risk']:.3f}%"],
    ["Block-resampling interval, blocks of 4 weeks", interval_text(decision)],
    ["Mean of the resampled means", "n/a" if decision["all_zero"] else f"{decision['bootstrap_mean']:,.4f}"],
    ["Share of draws in which every week ties", "n/a" if decision["all_zero"] else f"{100 * decision['share_of_draws_all_zero']:.1f}%"],
    ["Blocks that contain a non-tied week", "n/a" if decision["all_zero"] else f"{decision['blocks_with_a_nonzero_week']} of {decision['blocks']}"],
    ["Interval with blocks of 8 weeks", interval_text(blocks["block_8"])],
    ["Interval with blocks of 13 weeks", interval_text(blocks["block_13"])],
    ["Interval with circular blocks of 4 weeks", interval_text(blocks["circular_4"])],
    ["Largest single week's share of the sum of absolute d", "n/a" if decision["largest_week"] is None else f"{100 * decision['largest_week_share_of_absolute_sum']:.1f}% (week of {decision['largest_week']})"],
    ["Range of mean d when one week is left out", f"{decision['leave_one_week_out_mean_range'][0]:,.4f} to {decision['leave_one_week_out_mean_range'][1]:,.4f}"]])}

{reading(decision, "ridge", "the tuned average")}

## 3. Risk levels and orders

{table(["Order chosen from", "Mean realized risk (dollars squared)", "Its square root (dollars per hour)", "Non-zero orders", "Orders at the 0.100 cap", "Weeks its estimate makes C the riskiest account"],
       [[NAMES[m], f"{levels[m]['mean_realized']:,.4f}", f"{levels[m]['sqrt_mean_realized']:,.4f}",
         orders["nonzero"].get(m, 0) if m != "zero" else 0, orders["at_cap"].get(m, 0) if m != "zero" else 0,
         orders["c_riskiest_unhedged"].get(m, "") if m != "zero" else ""] for m in METHODS + ("zero", "reported")])}

Ridge and the tuned average both order zero in {both_zero} weeks, order the same non-zero amount in {same_nonzero}, and differ in {orders["ridge_and_average_differ"]}. Orders decided by grid position: {sum(orders["decided_by_grid_position"].values())}.

{table(["Method", "Mean risk minus no trade", "Interval", "Mean risk minus the order with the reported position known", "Interval "],
       [[NAMES[m], f"{no_trade[m]['mean']:,.4f}", interval_text(no_trade[m]), f"{perfect[m]['mean']:,.4f}", interval_text(perfect[m])] for m in METHODS])}

Amount traded (absolute order times the BTC-USD close at the decision): {"; ".join(f"{NAMES[m].lower()} mean ${traded[m]['mean_usd']:,.2f}, largest ${traded[m]['max_usd']:,.2f}" for m in METHODS)}.

## 4. Weeks with a stale public report

{table(["Weeks", "n", "RMSE ridge", "RMSE tuned average", "RMSE last count", "Mean d", "Weeks +/-/0", "Age term of ridge, contracts (min, median, max)"],
       [[g.replace("_", " "), v["n"], f"{v['prediction']['ridge']['rmse']:,.1f}", f"{v['prediction']['average']['rmse']:,.1f}", f"{v['prediction']['last']['rmse']:,.1f}",
         f"{v['mean_risk_average_minus_ridge']:,.4f}", f"{v['positive']}/{v['negative']}/{v['zero']}",
         f"{v['age_term_contracts']['min']:,.1f}, {v['age_term_contracts']['median']:,.1f}, {v['age_term_contracts']['max']:,.1f}"] for g, v in stale.items()])}

Weeks with a standardized input outside the range seen in training: {", ".join(f"{k} {v}" for k, v in outside.items())}.

## 5. Sensitivities

{table(["Analysis", "n", "RMSE ridge variant", "RMSE its tuned average", "Mean d", "Interval", "Weeks +/-/0"], sens_rows)}

Prediction on all {labelled_pred["n"]} labelled weeks whose inputs exist (S15): RMSE ridge {labelled_pred["ridge"]["rmse"]:,.1f}, tuned average {labelled_pred["average"]["rmse"]:,.1f}, last count {labelled_pred["last"]["rmse"]:,.1f}. Cutoff reading (S16): the selection {"differs" if alt["differs"] else "is the same"} when the validation week of 2024-12-31 is dropped.

The intervals in sections 1, 3 and 5 are unadjusted for the number of comparisons. They describe variability and support no claim of a gain.

## 6. Files

[RESULTS.json](RESULTS.json) holds every number above and the input ranges by split. [weekly.csv](weekly.csv) holds each week's estimates, orders and realized risks. [worked_week.json](worked_week.json) traces the week of {worked["week"]} ({worked["chosen_because"]}).
"""
    C.write_new_text(a.out / "RESULTS01.md", text)
    print(f"{a.split}: {n} eligible weeks written")  # no outcome is printed to the console


if __name__ == "__main__":
    main()
