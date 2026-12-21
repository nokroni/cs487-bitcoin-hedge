"""Rescore fixed archived orders. No network, forecasting, refitting, order selection or sample selection."""
import argparse
import csv
from collections import Counter
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlparse

import numpy as np
import sources


HERE=Path(__file__).resolve().parent
HOUR=timedelta(hours=1)
POLICIES=("last","frozen","weekly","joint")
HORIZONS=("primary","h24")
CONTRASTS=(("joint","weekly"),("weekly","frozen"),("joint","last"),("joint","frozen"),("frozen","last"),("weekly","last"))


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as h:
        return list(csv.DictReader(h))


def utc(date):
    return date.astimezone(timezone.utc).isoformat().replace("+00:00","Z")


def stamp(date):
    return int(date.timestamp())


def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def read_candles(path,product,sidecar=None):
    meta=sources.read_json(sidecar or path.with_name(path.name+".source.json"))
    url=urlparse(meta["request_url"]); query=parse_qs(url.query)
    assert url.scheme=="https" and url.netloc=="api.exchange.coinbase.com" and url.path==f"/products/{product}/candles"
    assert query["granularity"]==["3600"]
    lo,hi=(stamp(datetime.fromisoformat(query[k][0])) for k in ("start","end"))
    result={}
    for opening,low,high,first,close,volume in json.loads(path.read_bytes(),parse_float=Decimal):
        assert opening%3600==0 and 0<low<=close<=high and low<=first<=high and volume>=0
        key=opening+3600
        if lo<=opening<=hi:
            assert key not in result
            result[key]=Fraction(close)
    return result


def prices(study):
    original=read_csv(study/"data01/derived/closes_hourly.csv")
    books={"2025":{},"2026":{}}
    for product,col in (("BTC-USD","btc_usd"),("ETH-USD","eth_usd")):
        books["2025"][product]={stamp(datetime.fromisoformat(r["close_utc"])):Fraction(r[col]) for r in original if r[col]}
        newer={}
        folder=study/"walkforward01/inputs/followup/raw/coinbase"/product
        for meta in sorted(folder.glob("*.source.json")):
            page=read_candles(meta.with_name(meta.name.removesuffix(".source.json")),product)
            assert not newer.keys() & page.keys()
            newer.update(page)
        books["2026"][product]=newer
    extra_keys={y:{coin:set() for coin in books[y]} for y in books}
    overlap={}
    for meta in sorted((HERE/"inputs/coinbase").glob("*.source.json")):
        info=sources.read_json(meta)
        product=info["product"]
        path=meta.with_name(meta.name.removesuffix(".source.json")+".json")
        page=read_candles(path,product,meta)
        first,last=(stamp(datetime.fromisoformat(info[k])) for k in ("requested_first_close_utc","requested_last_close_utc"))
        assert set(page)==set(range(first,last+1,3600))
        counts={}
        for y in books:
            original=books[y][product]
            shared=page.keys() & original.keys()
            assert all(page[h]==original[h] for h in shared),(path,y)
            counts[y]=len(shared)
        year="2026" if path.name.startswith("nov30") else "2025"
        missing=page.keys()-books[year][product].keys()
        assert counts[year]>0,"No archived adjoining close"
        extra_keys[year][product].update(missing)
        books[year][product].update({h:page[h] for h in missing})
        overlap[path.name]={"assigned_decision_year":int(year),"product":product,"compared_overlaps":counts,
                            "added_closes_to_assigned_archive":len(missing),"first_close_utc":info["requested_first_close_utc"],
                            "last_close_utc":info["requested_last_close_utc"]}
    return books,extra_keys,overlap


def account_scores(b,e,ticks,target):
    # All inputs are exact fractions of the recorded dollar closes and order ticks.
    n=len(b)
    B=sum(v*v for v in b)/n
    E=sum(v*v for v in e)/n
    K=sum(x*y for x,y in zip(b,e))/n
    q=Fraction(ticks,1000)
    c=Fraction(target,200000)
    return (E+2*K*q+B*q*q,E-2*K*q+B*q*q,B*(c+q)**2)


def evaluate(study):
    rows=read_csv(study/"walkforward01/weekly.csv")
    assert Counter(r["year"] for r in rows)=={"2025":50,"2026":47}
    books,extra,overlap=prices(study)
    out=[]
    for r in rows:
        y=r["year"]; d=datetime.fromisoformat(r["decision_utc"]); release=datetime.fromisoformat(r["target_release"])
        assert d.weekday()==2 and d.hour==12 and d.minute==d.second==0 and release>d
        next_wed=d+168*HOUR
        end=min(release,next_wed)
        n=(end-d)//HOUR
        assert 24<=n<=168
        ticks=[stamp(d+i*HOUR) for i in range(n+1)]
        paths=[[books[y][coin][k] for k in ticks] for coin in ("BTC-USD","ETH-USD")]
        b,e=([v2-v1 for v1,v2 in zip(path,path[1:])] for path in paths)
        dst={k:r[k] for k in ("year","decision_utc","target_snapshot","target_release","actual_count",
                               "last_forecast","frozen_forecast","weekly_forecast")}
        dst.update(next_scheduled_utc=utc(next_wed),endpoint_utc=utc(end),last_scored_close_utc=utc(d+n*HOUR),
                   endpoint_reason="release" if release<=next_wed else "next_scheduled_wednesday",primary_hours=n,
                   omitted_partial_seconds=(end-(d+n*HOUR)).total_seconds(),
                   supplemental_btc_closes=sum(h in extra[y]["BTC-USD"] for h in ticks),
                   supplemental_eth_closes=sum(h in extra[y]["ETH-USD"] for h in ticks))
        for p in POLICIES:
            tick=int(r[p+"_ticks"])
            assert Fraction(r[p+"_order_btc"])==Fraction(tick,1000)
            dst[p+"_order_btc"]=r[p+"_order_btc"]
            dst[p+"_ticks"]=tick
            for h,length in (("primary",n),("h24",24)):
                vals=account_scores(b[:length],e[:length],tick,int(r["actual_count"]))
                pre=p+"_"+h+"_"
                dst.update({pre+g:float(v) for g,v in zip("ABC",vals)})
                dst[pre+"risk"]=float(max(vals))
                dst[pre+"worst_accounts"]="".join(g for g,v in zip("ABC",vals) if v==max(vals))
                if h=="h24":
                    assert abs(dst[pre+"risk"]-float(r[p+"_risk"]))<1e-8
        out.append(dst)
    return out,overlap


def summarize(study,rows):
    sys.path.insert(0,str(study/"walkforward01/inputs/followup/frozen"))
    import bootstrap
    calendars={"2025":[v for v in read_csv(study/"data01/derived/weeks.csv") if v["split"]=="test"],
               "2026":read_csv(study/"walkforward01/inputs/followup/weekly.csv")}
    result={}
    for y,calendar in calendars.items():
        weeks=[r for r in rows if r["year"]==y]
        by_date={datetime.fromisoformat(r["decision_utc"]):r for r in weeks}
        dates=[datetime.fromisoformat(r["decision_utc"]) for r in calendar]
        assert set(by_date)=={datetime.fromisoformat(r["decision_utc"]) for r in calendar if r["eligible"]=="1"}
        hrs=[r["primary_hours"] for r in weeks]
        same_order=sum(r["joint_ticks"]==r["weekly_ticks"] for r in weeks)
        stats={"eligible_weeks":len(weeks),"calendar_weeks":len(dates),"earliest":weeks[0]["decision_utc"],"latest":weeks[-1]["decision_utc"],
               "min_hours":min(hrs),"median_hours":float(np.median(hrs)),"max_hours":max(hrs),"total_hours":sum(hrs),
               "hours_histogram":dict(sorted(Counter(hrs).items())),"release_limited":sum(r["endpoint_reason"]=="release" for r in weeks),
               "capped_decisions":[r["decision_utc"] for r in weeks if r["endpoint_reason"]=="next_scheduled_wednesday"],
               "orders_identical_joint_weekly":same_order,"forecast":{}}
        for p in ("last","frozen","weekly"):
            err=np.array([float(r[p+"_forecast"])-int(r["actual_count"]) for r in weeks])
            stats["forecast"][p]={"rmse":float(np.sqrt(np.mean(err**2))),"mae":float(np.mean(np.abs(err)))}
        for h in HORIZONS:
            mean={p:float(np.mean([r[p+"_"+h+"_risk"] for r in weeks])) for p in POLICIES}
            contrasts={}
            for new,old in CONTRASTS:
                values=np.array([by_date[t][new+"_"+h+"_risk"]-by_date[t][old+"_"+h+"_risk"] if t in by_date else np.nan for t in dates])
                changes=sum(r[new+"_ticks"]!=r[old+"_ticks"] for r in weeks)
                bounds={}
                for name,length,circ in (("block4",4,False),("circular4",4,True),("block8",8,False),("block13",13,False)):
                    boot=bootstrap.summarize(values,length,circ)
                    bounds[name]=[boot["lower"],boot["upper"]]
                valid=values[np.isfinite(values)]
                contrasts[new+"_minus_"+old]={"mean_difference":float(np.mean(valid)),"intervals":bounds,
                    "lower":int(np.sum(valid<0)),"equal":int(np.sum(valid==0)),"higher":int(np.sum(valid>0)),"orders_changed":changes}
            stats[h]={"means":mean,"ranking_ascending":sorted(mean,key=mean.get),"contrasts":contrasts}
        result[y]=stats
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,default=HERE.parent)
    p.add_argument("--out",type=Path,default=HERE)
    a=p.parse_args()
    study=a.study.resolve()
    sources.check(study)
    weeks,overlap=evaluate(study)
    summary=summarize(study,weeks)
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/"weekly.csv").open("w",encoding="utf-8",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(weeks[0]));w.writeheader();w.writerows(weeks)
    write_json(a.out/"results.json",summary)
    write_json(a.out/"price_coverage.json",overlap)
    for y,r in summary.items():
        print(y,r["primary"]["means"],r["primary"]["contrasts"]["joint_minus_weekly"],flush=True)
