"""Independent audit of a backtest run (protocol H10). Standard library, plus numpy for the random draws only.

Recomputes, without importing src:
- every estimate (the three methods and each variant) from the weekly table,
  the raw reports and the pinned selection file;
- every order and every realized risk in exact rational arithmetic on the
  published decimal prices (exact_rule.py);
- the prediction errors, every mean difference with its block-resampling
  interval in all four block designs, the interval diagnostics, the order
  counts, the stale-report split, the sensitivities and the worked week,
  with its own loops and percentile code.

An order that differs from the run's is a rounding tie when the exact scores of
the two orders agree within 1e-9 relative; it is listed. Anything else fails.
Prints counts only, never an outcome.

Usage:
    python -I -B check_backtest.py --data-dir <data dir> --run-dir <run dir> --selected <SELECTED01.json>
"""
import argparse
import csv
import datetime as dt
import json
import math
import statistics
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exact_rule as X  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
REL = 1e-9
INPUTS = ["x_last_count", "x_change", "x_age_days", "x_ret7d", "x_vol_hourly"]
METHODS = ("ridge", "average", "last")
DESIGNS = {"main": (4, False), "block_8": (8, False), "block_13": (13, False), "circular_4": (4, True)}
problems = []


def close(a, b):
    return math.isclose(a, b, rel_tol=REL, abs_tol=1e-9)


def expect(ok, message):
    if not ok:
        problems.append(message)


def percentile(sorted_values, q):
    h = (len(sorted_values) - 1) * q
    lo = int(math.floor(h))
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (h - lo) * (sorted_values[hi] - sorted_values[lo])


def apply_record(rec, row, clip=False):
    total = float(row["x_last_count"]) + rec["intercept"]
    for n in rec["inputs"]:
        z = (float(row[n]) - rec["scaler_mean"][n]) / rec["scaler_std"][n]
        if clip:
            z = min(max(z, rec["z_min"][n]), rec["z_max"][n])
        total += rec["weights"][n] * z
    return total


def window_value(row, k):
    return float(row["x_last_count" if k == 1 else f"avg_last{k}"])


def one_more_delay(row, dates, net):
    i = dates.index(row["public_report_date"]) - 1
    public = dates[: i + 1]
    day = dt.date.fromisoformat(row["decision_utc"][:10])
    new = dict(row, x_last_count=net[public[-1]], x_change=net[public[-1]] - net[public[-2]],
               x_age_days=(day - dt.date.fromisoformat(public[-1])).days)
    for k in (2, 4, 8):
        new[f"avg_last{k}"] = sum(net[d] for d in public[-k:]) / k
    return new


class Resampler:
    """The block draws of protocol H7 and S17, with plain loops."""

    def __init__(self, calendar):
        self.calendar, self.n = calendar, len(calendar)
        self.starts = {}
        for name, (block, circular) in DESIGNS.items():
            high = self.n if circular else self.n - block + 1
            self.starts[name] = np.random.default_rng(20261130).integers(0, high, size=(10_000, -(-self.n // block))).tolist()

    def audit(self, tag, by_week, ref, designs=("main",), drop_week=None):
        placed = [None if week == drop_week else by_week.get(week) for week in self.calendar]
        values = [v for v in placed if v is not None]
        counts = (sum(v > 0 for v in values), sum(v < 0 for v in values), sum(v == 0 for v in values))
        expect(ref["n"] == len(values) and close(math.fsum(values) / len(values), ref["mean"])
               and counts == (ref["positive"], ref["negative"], ref["zero"]), f"{tag}: n, mean or sign counts differ")
        if not any(values):
            expect(ref["all_zero"], f"{tag}: every week ties but an interval is reported")
            return
        for name in designs:
            block, circular = DESIGNS[name]
            target = ref if name == "main" else ref["other_blocks"][name]
            means, all_zero = [], 0
            for draw in self.starts[name]:
                picked = [v for s in draw for j in range(block) if (v := placed[(s + j) % self.n]) is not None]
                means.append(math.fsum(picked) / len(picked))
                all_zero += not any(picked)
            ordered = sorted(means)
            lower, upper = percentile(ordered, 0.025), percentile(ordered, 0.975)
            positions = range(self.n if circular else self.n - block + 1)
            touched = sum(any(placed[(s + j) % self.n] not in (None, 0.0) for j in range(block)) for s in positions)
            expect(close(lower, target["lower"]) and close(upper, target["upper"]), f"{tag}, {name}: interval differs")
            expect(target["contains_zero"] == (lower <= 0.0 <= upper), f"{tag}, {name}: contains-zero flag is not the closed-interval rule")
            expect(close(math.fsum(means) / len(means), target["bootstrap_mean"]) and close(all_zero / len(means), target["share_of_draws_all_zero"])
                   and (len(positions), touched) == (target["blocks"], target["blocks_with_a_nonzero_week"]), f"{tag}, {name}: interval diagnostics differ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--selected", required=True, type=Path)
    a = ap.parse_args()
    results = json.loads((a.run_dir / "RESULTS.json").read_text(encoding="utf-8"))
    sel = json.loads(a.selected.read_text(encoding="utf-8"))
    prim, alt, delay = sel["primary"], sel["cutoff_reading_alt"], sel["one_more_delay"]
    weekly = list(csv.DictReader(open(a.run_dir / "weekly.csv", encoding="utf-8", newline="")))
    with open(a.data_dir / "derived" / "weeks.csv", encoding="utf-8", newline="") as f:
        table = [r for r in csv.DictReader(f) if r["split"] in ("train", "validation", results["split"])]
    split_rows = [r for r in table if r["split"] == results["split"]]
    eligible = {r["week"]: r for r in split_rows if r["eligible"] == "1"}
    calendar = [r["week"] for r in split_rows]
    newest_public = max(r["public_report_date"] for r in eligible.values())
    net = {}
    for r in json.loads((a.data_dir / "raw" / "cftc" / "tff_futures_only_133741.json").read_text(encoding="utf-8")):
        if r["report_date_as_yyyy_mm_dd"][:10] <= newest_public:
            net[r["report_date_as_yyyy_mm_dd"][:10]] = int(r["lev_money_positions_long"]) - int(r["lev_money_positions_short"])
    dates = sorted(net)
    closes = X.load_closes(a.data_dir / "raw")
    resampler = Resampler(calendar)
    rounding_ties, audited = [], 0
    expect([w["week"] for w in weekly] == sorted(eligible) and len(weekly) == results["eligible_weeks"]
           and len(calendar) == results["calendar_weeks"], "the run does not cover exactly the eligible weeks of its split")
    series = [c[len("order_"):] for c in weekly[0] if c.startswith("order_")]
    est_series = [s for s in series if s != "reported"]
    expect(("ridge_altcutoff" in series) == alt["differs"], "the cutoff-reading variant is present or absent against the selection file")

    est, order, realized, riskiest = ({s: {} for s in series + ["zero"]} for _ in range(4))
    label, age, btc = {}, {}, {}
    for w in weekly:
        week, r = w["week"], eligible.get(w["week"])
        if r is None:
            continue
        delayed = one_more_delay(r, dates, net)
        expected = {
            "ridge": apply_record(prim["record"], r), "average": window_value(r, prim["window"]), "last": window_value(r, 1),
            "ridge_refit": apply_record(sel["refit"]["record"], r), "ridge_clipped": apply_record(prim["record"], r, clip=True),
            "ridge_position_only": apply_record(sel["position_inputs_only"]["record"], r),
            "ridge_delayed": apply_record(delay["record"], delayed), "average_delayed": window_value(delayed, delay["window"]),
            "last_delayed": window_value(delayed, 1),
        }
        if alt["differs"]:
            expected.update(ridge_altcutoff=apply_record(alt["record"], r), average_altcutoff=window_value(r, alt["window"]))
        expect(sorted(expected) == sorted(est_series), "the run's series differ from the protocol's")
        for name, value in expected.items():
            expect(close(float(w[f"est_{name}"]), value), f"{week}: estimate of {name} differs")
            est[name][week] = value
        expect(w["label_net"] == r["label_net"] and w["x_age_days"] == r["x_age_days"], f"{week}: label or age differs")
        label[week], age[week], btc[week] = float(r["label_net"]), int(r["x_age_days"]), float(w["btc_close"])
        decision = X.epoch(r["decision_utc"])
        expect(close(btc[week], float(closes["BTC-USD"][decision])), f"{week}: BTC close differs")
        hist, nxt = X.moments(X.history(closes, decision)), X.moments(X.scoring(closes, decision))
        c_reported = X.SCALE * int(r["label_net"])
        realized["zero"][week] = float(X.risk(Fraction(0), c_reported, nxt))
        expect(close(float(w["realized_zero"]), realized["zero"][week]), f"{week}: realized risk of the zero order differs")
        for name in series:
            c_used = c_reported if name == "reported" else X.SCALE * Fraction(float(w[f"est_{name}"]))
            exact_order, _by_position = X.choose_order(c_used, hist)
            run_order = Fraction(round(float(w[f"order_{name}"]) * 1000), 1000)
            audited += 1
            if run_order != exact_order:
                s_run, s_exact = X.risk(run_order, c_used, hist), X.risk(exact_order, c_used, hist)
                if abs(s_run - s_exact) <= Fraction(REL) * max(abs(s_run), abs(s_exact)):
                    rounding_ties.append(f"{week}:{name}")
                else:
                    problems.append(f"{week}: order of {name} differs from the exact rule")
            order[name][week] = float(run_order)
            realized[name][week] = float(X.risk(run_order, c_reported, nxt))
            expect(close(float(w[f"realized_{name}"]), realized[name][week]), f"{week}: realized risk of {name} differs")
            flag = c_used * c_used * hist[0] > hist[1]
            riskiest[name][week] = bool(int(w[f"riskiest_{name}"]))
            if riskiest[name][week] != flag and abs(c_used * c_used * hist[0] - hist[1]) > Fraction(REL) * hist[1]:
                problems.append(f"{week}: riskiest flag of {name} differs")
    weeks = [w["week"] for w in weekly]

    def errors(name, keep=None):
        e = [est[name][wk] - label[wk] for wk in weeks if keep is None or keep(wk)]
        return {"n": len(e), "rmse": math.sqrt(math.fsum(x * x for x in e) / len(e)), "mae": math.fsum(abs(x) for x in e) / len(e)}

    def same_errors(tag, mine, ref):
        expect(mine["n"] == ref["n"] and close(mine["rmse"], ref["rmse"]) and close(mine["mae"], ref["mae"]), f"{tag}: prediction errors differ")

    def diff(a_values, b_values):
        return {wk: a_values[wk] - b_values[wk] for wk in weeks}

    sq = {name: {wk: (est[name][wk] - label[wk]) ** 2 for wk in weeks} for name in est_series}

    # the two primary comparisons, with all block designs
    for name in est_series:
        same_errors(name, errors(name), results["prediction"][name])
    every = tuple(DESIGNS)
    resampler.audit("squared error, average minus ridge", diff(sq["average"], sq["ridge"]), results["prediction_differences"]["mse_average_minus_ridge"], every)
    resampler.audit("squared error, last minus ridge", diff(sq["last"], sq["ridge"]), results["prediction_differences"]["mse_last_minus_ridge"], every)
    d = diff(realized["average"], realized["ridge"])
    ref = results["decision_risk_average_minus_ridge"]
    resampler.audit("risk, average minus ridge", d, ref, every)
    values = [d[wk] for wk in weeks]
    total_abs = math.fsum(abs(v) for v in values)
    loo = [(math.fsum(values) - v) / (len(values) - 1) for v in values]
    mean_average_risk = math.fsum(realized["average"].values()) / len(weeks)
    expect(close(min(loo), ref["leave_one_week_out_mean_range"][0]) and close(max(loo), ref["leave_one_week_out_mean_range"][1])
           and close(100 * (math.fsum(values) / len(values)) / mean_average_risk, ref["mean_as_percent_of_tuned_average_risk"]),
           "leave-one-out range or relative mean differs")
    if total_abs > 0:
        expect(close(max(abs(v) for v in values) / total_abs, ref["largest_week_share_of_absolute_sum"])
               and abs(d[ref["largest_week"]]) == max(abs(v) for v in values), "largest-week share differs")

    # levels, orders, no trade, reported-position reference, amount traded
    for name, level in results["risk_levels"].items():
        m = math.fsum(realized[name].values()) / len(weeks)
        expect(close(m, level["mean_realized"]) and close(math.sqrt(m), level["sqrt_mean_realized"]), f"risk level of {name} differs")
    o = results["orders"]
    expect(o["ridge_and_average_both_zero"] == sum(order["ridge"][wk] == 0 == order["average"][wk] for wk in weeks)
           and o["ridge_and_average_same_nonzero"] == sum(order["ridge"][wk] == order["average"][wk] != 0 for wk in weeks)
           and o["ridge_and_average_differ"] == sum(order["ridge"][wk] != order["average"][wk] for wk in weeks), "order agreement counts differ")
    for m in METHODS + ("reported",):
        expect(o["nonzero"][m] == sum(order[m][wk] != 0 for wk in weeks) and o["at_cap"][m] == sum(abs(order[m][wk]) == 0.1 for wk in weeks)
               and o["c_riskiest_unhedged"][m] == sum(riskiest[m][wk] for wk in weeks), f"order counts of {m} differ")
    for m in METHODS:
        resampler.audit(f"{m} minus no trade", diff(realized[m], realized["zero"]), results["risk_minus_no_trade"][m])
        resampler.audit(f"{m} minus reported-position order", diff(realized[m], realized["reported"]), results["risk_minus_reported_position_order"][m])
        usd = [abs(order[m][wk]) * btc[wk] for wk in weeks]
        t = results["amount_traded"][m]
        expect(close(math.fsum(usd) / len(usd), t["mean_usd"]) and close(max(usd), t["max_usd"])
               and t["nonzero_orders"] == sum(order[m][wk] != 0 for wk in weeks), f"amount traded by {m} differs")

    # stale-report split and input ranges
    rec = prim["record"]
    for group, keep in (("age_8_days", lambda wk: age[wk] == 8), ("older", lambda wk: age[wk] > 8)):
        members = [wk for wk in weeks if keep(wk)]
        ref_group = results["stale_report_split"].get(group)
        expect((ref_group is not None) == bool(members), f"stale split, {group}: presence differs")
        if not members:
            continue
        dv = [d[wk] for wk in members]
        term = sorted(rec["weights"]["x_age_days"] * (age[wk] - rec["scaler_mean"]["x_age_days"]) / rec["scaler_std"]["x_age_days"] for wk in members) \
            if "x_age_days" in rec["inputs"] else [0.0] * len(members)
        expect(ref_group["n"] == len(members) and close(math.fsum(dv) / len(dv), ref_group["mean_risk_average_minus_ridge"])
               and (sum(v > 0 for v in dv), sum(v < 0 for v in dv), sum(v == 0 for v in dv)) == (ref_group["positive"], ref_group["negative"], ref_group["zero"])
               and close(term[0], ref_group["age_term_contracts"]["min"]) and close(term[-1], ref_group["age_term_contracts"]["max"])
               and close(statistics.median(term), ref_group["age_term_contracts"]["median"]), f"stale split, {group}: differs")
        for m in METHODS:
            same_errors(f"stale split, {group}, {m}", errors(m, keep), ref_group["prediction"][m])
    for split_name in ("train", "validation", results["split"]):
        part = [r for r in table if r["split"] == split_name and r["eligible"] == "1"]
        for n in INPUTS:
            column = [float(r[n]) for r in part]
            expect(close(min(column), results["input_ranges"][split_name][n][0]) and close(max(column), results["input_ranges"][split_name][n][1]),
                   f"input range of {n} in {split_name} differs")
    for n in rec["inputs"]:
        z = [(float(eligible[wk][n]) - rec["scaler_mean"][n]) / rec["scaler_std"][n] for wk in weeks]
        expect(results["weeks_outside_training_range_by_input"][n] == sum(v < rec["z_min"][n] or v > rec["z_max"][n] for v in z),
               f"weeks outside the training range differ for {n}")

    # sensitivities
    sens = results["sensitivities"]

    def versus(tag, ref_v, ridge_name, average_name, last_name, drop_week=None):
        keep = (lambda wk: wk != drop_week) if drop_week else None
        for key, name in (("ridge", ridge_name), ("average", average_name), ("last", last_name)):
            same_errors(f"{tag}, {key}", errors(name, keep), ref_v["prediction"][key])
        resampler.audit(f"{tag}, squared error average minus ridge", diff(sq[average_name], sq[ridge_name]), ref_v["mse_average_minus_ridge"], drop_week=drop_week)
        resampler.audit(f"{tag}, squared error last minus ridge", diff(sq[last_name], sq[ridge_name]), ref_v["mse_last_minus_ridge"], drop_week=drop_week)
        resampler.audit(f"{tag}, risk average minus ridge", diff(realized[average_name], realized[ridge_name]), ref_v["risk_average_minus_ridge"], drop_week=drop_week)

    versus("refit", sens["refit"], "ridge_refit", "average", "last")
    versus("clipped inputs", sens["clipped_inputs"], "ridge_clipped", "average", "last")
    versus("position inputs only", sens["position_inputs_only"], "ridge_position_only", "average", "last")
    versus("one more delay", sens["one_more_delay"], "ridge_delayed", "average_delayed", "last_delayed")
    expect(sens["cutoff_reading"]["selection_differs"] == alt["differs"], "cutoff reading: the differs flag is wrong")
    if alt["differs"]:
        versus("cutoff reading", sens["cutoff_reading"], "ridge_altcutoff", "average_altcutoff", "last")
    dev01 = "2025-12-30"
    expect((("without_week_" + dev01) in sens) == (dev01 in weeks), "the DEV-01 sensitivity is present or absent wrongly")
    if dev01 in weeks:
        versus("without the DEV-01 week", sens["without_week_" + dev01], "ridge", "average", "last", drop_week=dev01)
    labelled = [r for r in split_rows if r["label_net"] != "" and r["x_ret7d"] != ""]
    ref_l = sens["prediction_on_all_labelled_weeks"]
    expect(ref_l["n"] == len(labelled), "labelled weeks: count differs")
    for m, f in (("ridge", lambda r: apply_record(rec, r)), ("average", lambda r: window_value(r, prim["window"])), ("last", lambda r: window_value(r, 1))):
        e = [f(r) - float(r["label_net"]) for r in labelled]
        expect(close(math.sqrt(math.fsum(x * x for x in e) / len(e)), ref_l[m]["rmse"]) and close(math.fsum(abs(x) for x in e) / len(e), ref_l[m]["mae"]),
               f"labelled weeks: errors of {m} differ")

    # worked week (S11)
    differing = [wk for wk in weeks if order["ridge"][wk] != order["average"][wk]]
    worked = differing[0] if differing else max(weeks, key=lambda wk: (abs(est["ridge"][wk] - est["average"][wk]), -weeks.index(wk)))
    expect(results["worked_week"] == worked, "the worked week is not the one the rule selects")

    result = {"check": "check_backtest", "split": results["split"], "weeks": len(weekly), "orders_audited": audited,
              "series_audited": series, "block_designs_audited": list(DESIGNS),
              "orders_differing_within_rounding": rounding_ties, "problems": problems, "passed": not problems}
    out = a.run_dir / "checks" / "check_backtest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
