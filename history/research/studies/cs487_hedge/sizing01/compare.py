"""Compare two ETH holding rules on the same archived 252 walk-forward forecasts."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
from fractions import Fraction as F
import json
from math import isclose
from pathlib import Path
import runpy
from statistics import mean, median
import sys

import numpy as np


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    study = args.study.resolve()
    wf = runpy.run_path(str(study / "walkforward01/study.py"))
    audit = runpy.run_path(str(study / "walkforward01/verify.py"))
    sys.path.insert(0, str(study / "horizon01"))
    hz = runpy.run_path(str(study / "horizon01/score.py"))
    boot = runpy.run_path(str(study / "walkforward01/inputs/followup/frozen/bootstrap.py"))
    books, _, _ = hz["prices"](study)
    runpy.run_path(str(HERE / "forecasts/check.py"))["march_prices"](books, False)
    d = datetime(2020, 1, 1, 12, tzinfo=timezone.utc)
    history = []
    while d.year < 2022:
        t = int(d.timestamp())
        history.append(books["2025"]["ETH-USD"][t] / books["2025"]["BTC-USD"][t])
        d += timedelta(days=7)
    reference = median(history)
    archive = wf["csv_rows"](HERE / "forecasts/weekly.csv")
    assert len(archive) == 252 and len(history) == 105
    result = []
    for r in archive:
        d = datetime.fromisoformat(r["decision_utc"])
        t = int(d.timestamp())
        book = books["2026" if d.year == 2026 else "2025"]
        spot = book["ETH-USD"][t] / book["BTC-USD"][t]
        n = min(168, (wf["stamp"](r["target_release_utc"])-t)//3600)
        assert int(r["release_window_hours"]) == n
        paths = [[book[product][t+h*3600] for h in range(-168,n+1)] for product in ("BTC-USD","ETH-USD")]
        db, de = map(wf["changes"], paths)
        pre, post = wf["moments"](db[:168],de[:168]), wf["moments"](db[168:],de[168:])
        last, weekly, actual = [wf["exposure"](r[key]) for key in ("last_forecast","weekly_forecast","actual_count")]
        for name, units in (("one_eth",F(1)), ("fixed_btc_value",reference/spot)):
            p = (pre[0], pre[1]*units**2, pre[2]*units)
            s = (post[0], post[1]*units**2, post[2]*units)
            out = dict(sizing=name, decision_utc=r["decision_utc"], eth_per_account=float(units),
                       spot_btc_per_eth=float(spot), last_forecast=r["last_forecast"], weekly_forecast=r["weekly_forecast"],
                       actual_count=r["actual_count"], release_hours=n)
            for method, scenarios in (("weekly",[weekly]), ("joint",[last,weekly])):
                tick = wf["order"](scenarios,p)
                check = audit["enumerate_orders"](np.array(db[:168],dtype=float),float(units)*np.array(de[:168],dtype=float),
                                                  [float(c*200000) for c in scenarios])
                assert tick == check
                scores = wf["scores"](tick,actual,s)
                risk = float(max(scores))
                b, e = np.array(db[168:],dtype=float), float(units)*np.array(de[168:],dtype=float)
                direct = [(x*x).mean() for x in (e+tick*b/1000,-e+tick*b/1000,(float(actual)+tick/1000)*b)]
                np.testing.assert_allclose(direct, [float(x) for x in scores], rtol=2e-12, atol=1e-9)
                out[method+"_order_btc"] = f"{tick/1000:.3f}"
                out[method+"_risk"] = risk
                out[method+"_worst"] = "".join(g for g,v in zip("ABC",scores) if v==max(scores))
                if name == "one_eth":
                    assert F(tick,1000) == F(r[method+"_order_btc"])
                    assert isclose(risk,float(r[method+"_release_risk"]),abs_tol=1e-9,rel_tol=1e-12)
            out["joint_minus_weekly"] = out["joint_risk"]-out["weekly_risk"]
            result.append(out)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/"weekly.csv").open("w",encoding="utf-8",newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    summary = {"calibration_wednesdays":len(history), "btc_per_account_median":float(reference),
               "forecast_penalty":1, "first":archive[0]["decision_utc"],"last":archive[-1]["decision_utc"],"policies":{}}
    for name in ("one_eth","fixed_btc_value"):
        rows = [r for r in result if r["sizing"]==name]
        stats = {}
        for period in ("all","2022","2023","2024","2025","2026"):
            cohort = [r for r in rows if period=="all" or r["decision_utc"].startswith(period)]
            diff = {datetime.fromisoformat(r["decision_utc"]):r["joint_minus_weekly"] for r in cohort}
            lo, hi = min(diff),max(diff)
            calendar = np.array([diff.get(lo+timedelta(weeks=i),np.nan) for i in range(1+(hi-lo).days//7)])
            interval = boot["summarize"](calendar)
            stats[period] = dict(weeks=len(cohort),trades=sum(r["joint_order_btc"]!="0.000" for r in cohort),
                                 changes=sum(r["joint_order_btc"]!=r["weekly_order_btc"] for r in cohort),
                                 lower=interval["negative"],equal=interval["zero"],higher=interval["positive"],
                                 weekly_mean=mean(r["weekly_risk"] for r in cohort),joint_mean=mean(r["joint_risk"] for r in cohort),
                                 delta=interval["mean"],interval95=[interval["lower"],interval["upper"]])
        summary["policies"][name] = stats
    (args.out/"results.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    for name, by_period in summary["policies"].items():
        print(name,by_period["all"])


if __name__ == "__main__":
    main()
