"""Run from the archived Wednesday records and hourly Coinbase prices (see README.md)."""
import argparse
import csv
from datetime import datetime
from decimal import Decimal
from fractions import Fraction as F
from hashlib import sha256
import json
from math import ceil, floor
from pathlib import Path
import subprocess
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
POLICIES = ("last", "frozen", "weekly", "joint")
COMPARISONS = (("weekly", "joint"), ("frozen", "weekly"), ("last", "joint"),
               ("frozen", "joint"), ("last", "frozen"), ("last", "weekly"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def stamp(time):
    return int(datetime.fromisoformat(time).timestamp())


def digest_dates(rows):
    return sha256("\n".join(r["decision_utc"] for r in rows).encode()).hexdigest()


def original_and_followup(study, followup):
    original = csv_rows(study / "data01/derived/weeks.csv")
    later = []
    for r in csv_rows(followup / "weekly.csv"):
        row = dict(r, split="followup", label_net=r["tuesday_count"], label_release_utc=r["tuesday_release"],
                   label_report_date=r["tuesday"], public_report_date=r["public_report"],
                   public_release_utc=r["public_release"], prev_public_report_date=r["previous_report"])
        later.append(row)
    return original, later


def price_sources(study, followup):
    base = csv_rows(study / "data01/derived/closes_hourly.csv")
    original = tuple({stamp(r["close_utc"]): F(r[k]) for r in base if r[k]} for k in ("btc_usd", "eth_usd"))
    extended = []
    for product in ("BTC-USD", "ETH-USD"):
        prices = {}
        for meta in sorted((followup / "raw/coinbase" / product).glob("*.source.json")):
            page = meta.with_name(meta.name.removesuffix(".source.json"))
            for opening, _, _, _, close, _ in json.loads(page.read_bytes(), parse_float=Decimal):
                assert opening + 3600 not in prices
                prices[opening + 3600] = F(close)
        extended.append(prices)
    return original, tuple(extended)


def price_window(prices, decision):
    t = stamp(decision)
    return tuple([coin[t + h * 3600] for h in range(-168, 25)] for coin in prices)


def changes(prices):
    return [b - a for a, b in zip(prices[:-1], prices[1:])]


def moments(b, e):
    assert len(b) == len(e) > 0
    return tuple(sum(v) / len(b) for v in ([x*x for x in b], [y*y for y in e], [x*y for x,y in zip(b,e)]))


def exposure(forecast):
    return F(str(forecast)) / 200000


def scores(ticks, c, stats):
    B, E, K = stats
    q = F(ticks, 1000)
    return E + 2*K*q + B*q*q, E - 2*K*q + B*q*q, B*(q+c)**2


def worst(ticks, candidates, stats):
    return max(value for c in candidates for value in scores(ticks, c, stats))


def order(candidates, stats):
    """The envelope decreases left of all vertices and increases right of all vertices."""
    B, _, K = stats
    if not B:
        return 0
    vertices = [K/B, -K/B, *(-c for c in candidates)]
    low, high = floor(1000*min(vertices)), ceil(1000*max(vertices))
    while low < high:
        mid = (low + high) // 2
        if worst(mid+1, candidates, stats) < worst(mid, candidates, stats):
            low = mid+1
        else:
            high = mid
    if worst(low+1, candidates, stats) == worst(low, candidates, stats):
        return min((low, low+1), key=abs)
    return low


def forecast_and_trade(r, earlier, frozen, penalty, model, pre):
    # Whitelist the fields at issue time. The score and current target are added by the caller after all orders.
    public = {k:r[k] for k in model.INPUTS}
    record = model.fit_record(earlier, model.INPUTS, penalty)
    forecasts = {"last": float(public["x_last_count"]), "frozen": float(model.apply(frozen, [public])[0]),
                 "weekly": float(model.apply(record, [public])[0])}
    scenarios = {p:[exposure(y)] for p,y in forecasts.items()}
    scenarios["joint"] = [exposure(forecasts[p]) for p in ("last", "weekly")]
    orders = {p:order(scenarios[p], pre) for p in POLICIES}
    return forecasts, scenarios, orders, record


def evaluate(study, followup, penalty, model):
    original, later = original_and_followup(study, followup)
    full = sorted((r for r in original + later if r["eligible"] == "1"), key=lambda r:stamp(r["decision_utc"]))
    by_year = {2025:[r for r in original if r["split"] == "test"], 2026:later}
    price_pair = dict(zip(by_year, price_sources(study, followup)))
    frozen = json.loads((study / "tune01/SELECTED01.json").read_bytes())["primary"]["record"]
    weekly, fits, example = [], [], None
    for year, calendar in by_year.items():
        for r in calendar:
            if r["eligible"] != "1":
                continue
            dt = r["decision_utc"]
            t = stamp(dt)
            assert stamp(r["public_release_utc"]) <= t < stamp(r["label_release_utc"])
            earlier = [v for v in full if stamp(v["decision_utc"]) < t and stamp(v["label_release_utc"]) <= t]
            prices_b, prices_e = price_window(price_pair[year], dt)
            db, de = changes(prices_b), changes(prices_e)
            pre = moments(db[:168], de[:168])
            forecasts, scenarios, orders, record = forecast_and_trade(r, earlier, frozen, penalty, model, pre)
            actual = int(r["label_net"])
            post = moments(db[168:], de[168:])
            fit = {"decision_utc":dt, "training_first_decision":earlier[0]["decision_utc"],
                   "training_last_decision":earlier[-1]["decision_utc"],
                   "latest_used_release_utc":max((v["label_release_utc"] for v in earlier),key=stamp),
                   "training_decisions_sha256":digest_dates(earlier), "record":record}
            fits.append(fit)
            row = {"year":year, "decision_utc":dt, "latest_public_snapshot":r["public_report_date"],
                   "latest_public_release":r["public_release_utc"], "target_snapshot":r["label_report_date"],
                   "target_release":r["label_release_utc"], "training_n":len(earlier), "actual_count":actual,
                   **{k:float(r[k]) for k in model.INPUTS}, **{k:float(v) for k,v in zip(("B","E","K"),pre)}}
            for p,y in forecasts.items():
                row[p+"_forecast"] = y
                row[p+"_error"] = y - actual
            for p,ticks in orders.items():
                risk = scores(ticks, exposure(actual), post)
                row.update({p+"_ticks":ticks, p+"_order_btc":ticks/1000,
                            p+"_planning_risk":float(worst(ticks,scenarios[p],pre)), p+"_risk":float(max(risk)),
                            p+"_worst_accounts":"".join(g for g,v in zip("ABC",risk) if v == max(risk))})
                row.update({p+"_risk_"+g:float(v) for g,v in zip("ABC",risk)})
            row["actual_between_forecasts"] = min(forecasts["last"], forecasts["weekly"]) <= actual <= max(forecasts["last"], forecasts["weekly"])
            weekly.append(row)
            if dt.startswith("2025-01-08"):
                options = []
                for k in range(min(orders.values())-1,max(orders.values())+2):
                    groups = {p:[float(v) for v in scores(k, exposure(forecasts[p]), pre)] for p in ("last","weekly")}
                    options.append({"ticks":k, "scores":groups, "worst":float(worst(k,scenarios["joint"],pre)),
                                    "next_worst":float(max(scores(k,exposure(actual),post)))})
                example = {"week": row, "options":options, "fit":fit}
    return weekly, fits, by_year, example


def summarize(weekly, by_year, boot):
    result = {}
    for year, calendar in by_year.items():
        rows = [r for r in weekly if r["year"] == year]
        outcomes = {r["decision_utc"]:r for r in rows}
        metrics = {}
        for p in POLICIES:
            risk = np.array([r[p+"_risk"] for r in rows])
            metrics[p] = {"mean_worst_risk":float(risk.mean())}
            if p != "joint":
                err = np.array([r[p+"_error"] for r in rows])
                metrics[p].update(rmse=float(np.sqrt(np.mean(err**2))), mae=float(np.mean(abs(err))))
        paired = {}
        for old,new in COMPARISONS:
            differences = [outcomes[r["decision_utc"]][old+"_risk"] - outcomes[r["decision_utc"]][new+"_risk"]
                           if r["decision_utc"] in outcomes else np.nan for r in calendar]
            reports = {key:boot.summarize(differences, length, circ) for key,length,circ in
                       (("four",4,False),("four_circular",4,True),("eight",8,False),("thirteen",13,False))}
            changed = sum(r[old+"_ticks"] != r[new+"_ticks"] for r in rows)
            paired[old+"_to_"+new] = {"orders_changed":changed, **reports}
        member = {"both":0,"last_only":0,"weekly_only":0,"neither":0}
        for r in rows:
            last,weekly_match = r["joint_ticks"] == r["last_ticks"], r["joint_ticks"] == r["weekly_ticks"]
            member["both" if last and weekly_match else "last_only" if last else "weekly_only" if weekly_match else "neither"] += 1
        same_sign = [r for r in rows if r["last_forecast"] * r["weekly_forecast"] >= 0]
        extreme_orders = [r[max(("last","weekly"),key=lambda p:abs(r[p+"_forecast"]))+"_ticks"] for r in same_sign]
        result[str(year)] = {"eligible":len(rows),"calendar_weeks":len(calendar),"first":rows[0]["decision_utc"],
                             "last":rows[-1]["decision_utc"],"training_n_range":[rows[0]["training_n"],rows[-1]["training_n"]],
                             "excluded_dates":[r["decision_utc"] for r in calendar if r["eligible"]!="1"],
                             "forecast_coverage":sum(r["actual_between_forecasts"] for r in rows),
                             "both_forecasts_short":sum(max(r["last_forecast"],r["weekly_forecast"]) < 0 for r in rows),
                             "same_sign_matches_larger_exposure":sum(k == r["joint_ticks"] for k,r in zip(extreme_orders,same_sign)),
                             "actual_below_both":sum(r["actual_count"]<min(r["last_forecast"],r["weekly_forecast"]) for r in rows),
                             "actual_above_both":sum(r["actual_count"]>max(r["last_forecast"],r["weekly_forecast"]) for r in rows),
                             "joint_order_matches":member,"metrics":metrics,"paired":paired}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=HERE.parent)
    parser.add_argument("--followup", type=Path, default=HERE/"inputs/followup")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    study, followup = args.study.resolve(), args.followup.resolve()
    design = HERE.parent / "protocol05"
    subprocess.run([sys.executable, "-B", str(design/"lock.py"), "--study", str(study), "--followup", str(followup), "--check"],check=True)
    config = json.loads((design/"LOCK.json").read_bytes())
    sys.path.insert(0,str(followup / "frozen"))
    import model
    import bootstrap
    weekly, fits, calendar, january = evaluate(study,followup,config["penalty"],model)
    result = summarize(weekly,calendar,bootstrap)
    assert [result[y]["eligible"] for y in ("2025","2026")] == [50,47]
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "weekly.csv").open("w",encoding="utf-8",newline="") as h:
        writer = csv.DictWriter(h,fieldnames=list(weekly[0]))
        writer.writeheader()
        writer.writerows(weekly)
    for name, data in (("results",result),("fits",fits),("jan8",january)):
        dump(args.out / (name + ".json"), data)
    for y,v in result.items():
        print(y, v["metrics"], v["joint_order_matches"], v["forecast_coverage"])
        for key in ("weekly_to_joint","frozen_to_weekly","last_to_joint","frozen_to_joint"):
            d = v["paired"][key]["four"]
            print(key, [round(d[k],4) for k in ("mean","lower","upper","positive","zero","negative")])


if __name__ == "__main__":
    main()
