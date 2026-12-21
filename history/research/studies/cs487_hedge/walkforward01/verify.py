"""Independent reconstruction of source dates, standardized fits, trades and realized losses."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
XCOLS = ("x_last_count", "x_change", "x_age_days", "x_ret7d", "x_vol_hourly")


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as file:
        return list(csv.DictReader(file))


def date(text):
    return datetime.fromisoformat(text)


def near(a,b,atol=2e-8):
    np.testing.assert_allclose(a,b,atol=atol,rtol=2e-12)


def source_data(study, follow):
    prior = read_csv(study/"data01/derived/weeks.csv")
    later = [dict(r,label_net=r["tuesday_count"], label_release_utc=r["tuesday_release"],
                  public_report_date=r["public_report"],prev_public_report_date=r["previous_report"],
                  public_release_utc=r["public_release"],label_report_date=r["tuesday"],split="followup")
             for r in read_csv(follow/"weekly.csv")]
    release = {z["report_date"]:date(z["release_utc"]) for z in read_csv(study/"data01/derived/release_calendar.csv")}
    original = json.loads((study/"data01/raw/cftc/tff_futures_only_133741.json").read_bytes())
    entries = json.loads((follow/"raw/cftc/positions.json").read_bytes())
    assert all(z[":created_at"] == z[":updated_at"] for z in entries)
    def counts(items):
        return {z["report_date_as_yyyy_mm_dd"][:10]:int(z["lev_money_positions_long"])-int(z["lev_money_positions_short"]) for z in items}
    catalogs = ((release,counts(original)),({v["report_date_as_yyyy_mm_dd"][:10]:date(v[":created_at"]) for v in entries},counts(entries)))
    prices = {}
    prices["original"] = {date(z["close_utc"]):[float(z[field]) if z[field] else np.nan for field in ("btc_usd","eth_usd")]
                          for z in read_csv(study/"data01/derived/closes_hourly.csv")}
    prices["later"] = {}
    for i,coin in enumerate(("BTC-USD","ETH-USD")):
        for path in (follow/"raw/coinbase"/coin).glob("*.json"):
            if path.name.endswith(".source.json"):
                continue
            for r in json.loads(path.read_bytes()):
                at = date("1970-01-01T00:00:00+00:00") + timedelta(seconds=r[0]+3600)
                prices["later"].setdefault(at,[np.nan,np.nan])[i] = float(r[4])
    usable = []
    for records,(releases,positions),source in zip((prior,later),catalogs,("original","later")):
        for r in records:
            if r["eligible"] != "1":
                continue
            t = date(r["decision_utc"])
            public = sorted(d for d in positions if d in releases and releases[d] <= t)
            d1,d2 = public[-1],public[-2]
            target = (t-timedelta(days=1)).date().isoformat()
            assert t.weekday() == 2 and t.hour == 12 and r["public_report_date"] == d1 and r["prev_public_report_date"] == d2
            assert r["label_report_date"] == target and date(r["label_release_utc"]) == releases[target] > t
            assert date(r["public_release_utc"]) == releases[d1] <= t and int(r["label_net"]) == positions[target]
            closes = np.array([prices[source][t+timedelta(hours=h)] for h in range(-168,1)])
            btc = closes[:,0]
            true_features = [positions[d1], positions[d1]-positions[d2], (t.date()-date(d1).date()).days,
                             btc[-1]/btc[0]-1, np.std(np.diff(btc)/btc[:-1],ddof=1)]
            near(true_features,[float(r[k]) for k in XCOLS],1e-12)
            usable.append(r)
    decisions = {date(r["decision_utc"]):r for r in usable if r["split"] in ("test","followup")}
    return usable,decisions,prices


def refit(rows, x, penalty):
    mat = np.array([[float(r[k]) for k in XCOLS] for r in rows])
    dx = np.array([float(r["label_net"])-float(r["x_last_count"]) for r in rows])
    mean,std = mat.mean(0),mat.std(0)
    keep = std > 0
    z = (mat[:,keep]-mean[keep])/std[keep]
    design = np.column_stack([np.ones(len(mat)),z])
    reg = np.column_stack([np.zeros(keep.sum()),np.eye(keep.sum())])*np.sqrt(len(mat)*penalty)
    weights = np.linalg.lstsq(np.vstack([design,reg]),np.r_[dx,np.zeros(keep.sum())],rcond=None)[0]
    prediction = x[0]+weights[0]+((x[keep]-mean[keep])/std[keep])@weights[1:]
    return prediction, weights, mean, std, keep


def enumerate_orders(db,de,counts):
    # A separate implementation. Enumerate every grid point between all component
    # vertices, plus two extra ticks on both sides, and score the 168 raw hourly paths.
    variance = db@db
    if not variance:
        return 0
    vertices = [db@de/variance,-db@de/variance,*(-c/200000 for c in counts)]
    ticks = np.arange(np.floor(1000*min(vertices))-2,np.ceil(1000*max(vertices))+3,dtype=int)
    q = ticks[:,None]/1000
    risks = [((de+q*db)**2).mean(1),((-de+q*db)**2).mean(1)]
    risks.extend(((((q+c/200000)*db)**2).mean(1)) for c in counts)
    curve = np.maximum.reduce(risks)
    best = ticks[np.isclose(curve,curve.min(),rtol=1e-14,atol=1e-13)]
    return int(min(best,key=abs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,default=HERE.parent)
    parser.add_argument("--followup",type=Path,default=HERE/"inputs/followup")
    parser.add_argument("--out",type=Path,default=HERE)
    a=parser.parse_args()
    lock=json.loads((HERE.parent/"protocol05/LOCK.json").read_bytes())
    usable,decisions,prices=source_data(a.study,a.followup)
    weekly=read_csv(a.out/"weekly.csv")
    fits={date(r["decision_utc"]):r for r in json.loads((a.out/"fits.json").read_bytes())}
    historical={(date(r["decision"]),r["forecast"]):r for r in read_csv(a.study/"uncapped01/weekly.csv")
                if r["phase"] in ("test","four_way") and r["rule"] == "worst" and r["forecast"] in ("last","ridge")}
    assert len(weekly)==len(decisions)==len(fits)==97 and len(historical)==194
    assert {date(r["decision_utc"]) for r in weekly}==set(decisions)==set(fits)
    result=json.loads((a.out/"results.json").read_bytes())
    for r in weekly:
        t=date(r["decision_utc"])
        src=decisions[t]
        earlier=sorted((row for row in usable if date(row["decision_utc"]) < t and date(row["label_release_utc"]) <= t),
                       key=lambda row:date(row["decision_utc"]))
        evidence=fits[t]
        record=evidence["record"]
        assert len(earlier)==int(r["training_n"])==record["fit_weeks"]
        assert sha256("\n".join(z["decision_utc"] for z in earlier).encode()).hexdigest()==evidence["training_decisions_sha256"]
        assert date(evidence["latest_used_release_utc"])==max(date(z["label_release_utc"]) for z in earlier)<=t
        x=np.array([float(src[k]) for k in XCOLS])
        pred,w,mu,sd,keep=refit(earlier,x,lock["penalty"])
        names=[c for c,k in zip(XCOLS,keep) if k]
        near([record["scaler_mean"][c] for c in names],mu[keep])
        near([record["scaler_std"][c] for c in names],sd[keep])
        near([record["intercept"],*(record["weights"][c] for c in names)],w)
        near(float(r["weekly_forecast"]),pred)
        counts={k:float(r[k+"_forecast"]) for k in ("last","frozen","weekly")}
        near(counts["last"],x[0])
        label=int(src["label_net"])
        series=prices["original" if src["split"]=="test" else "later"]
        candle=np.array([series[t+timedelta(hours=h)] for h in range(-168,25)])
        b,e=np.diff(candle,axis=0).T
        near([float(r[k]) for k in ("B","E","K")],[b[:168]@b[:168]/168,e[:168]@e[:168]/168,b[:168]@e[:168]/168])
        for p in ("last","frozen","weekly","joint"):
            scenarios=[counts["last"],counts["weekly"]] if p=="joint" else [counts[p]]
            ticks=enumerate_orders(b[:168],e[:168],scenarios)
            assert ticks==int(r[p+"_ticks"]), (t,p)
            q=ticks/1000
            bp,ep=b[:168],e[:168]
            planning=max(np.mean((ep+q*bp)**2),np.mean((-ep+q*bp)**2),*(np.mean(((q+y/200000)*bp)**2) for y in scenarios))
            near(planning,float(r[p+"_planning_risk"]))
            bn,en=b[168:],e[168:]
            realized=np.mean(np.array([en+q*bn,-en+q*bn,(label/200000+q)*bn])**2,axis=1)
            near(realized,[float(r[p+"_risk_"+c]) for c in "ABC"])
            near(max(realized),float(r[p+"_risk"]))
            if p in ("last","frozen"):
                old=historical[t,"last" if p=="last" else "ridge"]
                near([q,max(realized),counts[p],label],[float(old[k]) for k in ("order_btc","next_worst","estimated_count","reported_count")])
    for y,ref in (("2025",(1050.59,907.07,1019.90,907.75)),("2026",(934.10,277.52,1027.24,277.78))):
        rows=[r for r in weekly if r["year"]==y]
        calendar=[date(rows[0]["decision_utc"])+i*timedelta(weeks=1) for i in range(result[y]["calendar_weeks"])]
        by_date={date(r["decision_utc"]):r for r in rows}
        extrema=["last" if abs(float(r["last_forecast"]))>=abs(float(r["weekly_forecast"])) else "weekly" for r in rows]
        assert all(max(float(r["last_forecast"]),float(r["weekly_forecast"]))<0 for r in rows)
        assert all(r[p+"_ticks"]==r["joint_ticks"] for r,p in zip(rows,extrema))
        for p in ("last","frozen","weekly","joint"):
            m=result[y]["metrics"][p]
            near(m["mean_worst_risk"],np.mean([float(r[p+"_risk"]) for r in rows]))
            if p!="joint":
                err=np.array([float(r[p+"_forecast"])-int(r["actual_count"]) for r in rows])
                near([m["rmse"],m["mae"]],[np.sqrt(np.mean(err**2)),np.mean(abs(err))])
        for key,pair in result[y]["paired"].items():
            old,new=key.split("_to_")
            delta=np.array([float(r[old+"_risk"])-float(r[new+"_risk"]) for r in rows])
            counts=Counter(np.sign(delta))
            near([delta.mean(),counts[1],counts[0],counts[-1]],[pair["four"][k] for k in ("mean","positive","zero","negative")])
            assert pair["orders_changed"] == sum(r[old+"_ticks"] != r[new+"_ticks"] for r in rows)
            full=np.array([float(by_date[t][old+"_risk"])-float(by_date[t][new+"_risk"]) if t in by_date else np.nan for t in calendar])
            for name,length,circular in (("four",4,False),("four_circular",4,True),("eight",8,False),("thirteen",13,False)):
                # Resample block sums and numbers of eligible weeks, independently of archived bootstrap.py.
                n=len(full)
                blocks=[full[(i+np.arange(length))%n] for i in range(n if circular else n-length+1)]
                starts=np.random.default_rng(20261130).integers(len(blocks),size=(10000,int(np.ceil(n/length))))
                total=np.nansum(blocks,axis=1)[starts].sum(1)
                size=np.isfinite(blocks).sum(1)[starts].sum(1)
                near(np.quantile(total/size,[.025,.975]),[pair[name]["lower"],pair[name]["upper"]])
        wr,fr=result[y]["metrics"]["weekly"],result[y]["metrics"]["frozen"]
        assert tuple(round(v,2) for v in (wr["rmse"],wr["mean_worst_risk"],fr["rmse"],fr["mean_worst_risk"]))==ref
    # Extreme, opposite-signed, flat-price and exact-tie cases cover branches absent from the history.
    from study import order
    f=Fraction
    flat=(f(0),f(7),f(0))
    unit=(f(1),f(0),f(0))
    assert order([f(11)],flat)==0
    cases=[([f(-1)],500),([f(1)],-500),([f(-1,2),f(1,2)],0),([f(-3,1000)],1),([f(3,1000)],-1)]
    for candidates,expected in cases:
        assert order(candidates,unit)==expected
    audit={"status":"passed", "source_feature_and_release_records":len(usable), "as_of_weekly_fits":len(weekly),
           "grid_orders_and_account_score_vectors":4*len(weekly),"archived_single_forecast_replays":len(historical),
           "paired_intervals_checked":2*6*4,"same_sign_identity_matches":97,
           "synthetic_cases":len(cases)+1,"periods_checked":list(result),
           "verified_files_sha256":{n:sha256((a.out/n).read_bytes()).hexdigest()
                                    for n in ("weekly.csv","results.json","fits.json","jan8.json")}}
    (a.out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
