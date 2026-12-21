"""Independent replay from archived prices and releases using direct hourly P&L vectors."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np


ROOT=Path(__file__).resolve().parent
HOUR=timedelta(hours=1)
POLICIES=("last","frozen","weekly","joint")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csvread(path):
    with path.open(encoding="utf-8-sig",newline="") as fp:
        return list(csv.DictReader(fp))


def val(path):
    return json.loads(path.read_bytes())


def check_equal(a,b):
    np.testing.assert_allclose(a,b,rtol=3e-12,atol=1e-8)


def direct_data(study):
    fol=study/"walkforward01/inputs/followup"
    recs=csvread(study/"data01/derived/closes_hourly.csv")
    original={datetime.fromisoformat(r["close_utc"]):[float(r[k]) if r[k] else None for k in ("btc_usd","eth_usd")] for r in recs}
    newer={}
    for i,asset in enumerate(("BTC-USD","ETH-USD")):
        for p in sorted((fol/"raw/coinbase"/asset).glob("*.json")):
            if p.name.endswith(".source.json"):
                continue
            assert digest(p)==val(p.with_name(p.name+".source.json"))["sha256"]
            for v in val(p):
                end=datetime.fromtimestamp(v[0],timezone.utc)+HOUR
                slot=newer.setdefault(end,[None,None])
                assert slot[i] is None
                slot[i]=float(v[4])
    appended={"2025":(set(),set()),"2026":(set(),set())}
    overlaps_checked=0
    for f in sorted((ROOT/"inputs/coinbase").glob("*.source.json")):
        meta=val(f);p=f.with_name(f.name.replace(".source.json",".json"))
        assert digest(p)==meta["sha256"] and meta["status"]==200
        url=urlparse(meta["request_url"])
        assert url.netloc=="api.exchange.coinbase.com" and meta["request_url"]==meta["response_url"]
        ix=("BTC-USD","ETH-USD").index(meta["product"])
        assert url.path=="/products/"+meta["product"]+"/candles" and parse_qs(url.query)["granularity"]==["3600"]
        year="2026" if meta["requested_first_close_utc"].startswith("2026-11") else "2025"
        for candle in val(p):
            t=datetime.fromtimestamp(candle[0],timezone.utc)+HOUR
            if not datetime.fromisoformat(meta["requested_first_close_utc"])<=t<=datetime.fromisoformat(meta["requested_last_close_utc"]):
                continue
            close=float(candle[4])
            for prices in (original,newer):
                if t in prices and prices[t][ix] is not None:
                    assert close==prices[t][ix]
                    overlaps_checked+=1
            book=original if year=="2025" else newer
            slots=book.setdefault(t,[None,None])
            if slots[ix] is None:
                slots[ix]=close
                appended[year][ix].add(t)
    orig_pos=val(study/"data01/raw/cftc/tff_futures_only_133741.json")
    new_pos=val(fol/"raw/cftc/positions.json")
    positions=lambda arr:{v["report_date_as_yyyy_mm_dd"][:10]:int(v["lev_money_positions_long"])-int(v["lev_money_positions_short"]) for v in arr}
    first_release={r["report_date"]:datetime.fromisoformat(r["release_utc"]) for r in csvread(study/"data01/derived/release_calendar.csv")}
    new_release={r["report_date_as_yyyy_mm_dd"][:10]:datetime.fromisoformat(r[":created_at"]) for r in new_pos}
    assert all(r[":created_at"]==r[":updated_at"] for r in new_pos)
    return {"2025":(original,positions(orig_pos),first_release),"2026":(newer,positions(new_pos),new_release)},appended,overlaps_checked


def bootstrap(values,length,circular):
    n=len(values)
    blocks=[values[(start+np.arange(length))%n] for start in range(n if circular else n-length+1)]
    picks=np.random.default_rng(20261130).integers(len(blocks),size=(10000,int(np.ceil(n/length))))
    denom=np.isfinite(blocks).sum(1)[picks].sum(1)
    assert np.all(denom)
    return np.quantile(np.nansum(blocks,axis=1)[picks].sum(1)/denom,[.025,.975])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,default=ROOT.parent)
    parser.add_argument("--out",type=Path,default=ROOT)
    a=parser.parse_args()
    study=a.study
    inputs=val(ROOT/"SOURCE_MANIFEST.json")
    for folder,key in ((study,"study_relative_sha256"),(ROOT,"supplement_relative_sha256")):
        for path,h in inputs[key].items():
            assert digest(folder/path)==h
    assert digest(ROOT.parent/"protocol06/PROTOCOL06.md")==inputs["design_sha256"]
    archive=csvread(study/"walkforward01/weekly.csv")
    calculated=csvread(a.out/"weekly.csv")
    results=val(a.out/"results.json")
    old_summary=val(study/"walkforward01/results.json")
    refs,extra,overlaps=direct_data(study)
    assert len(calculated)==len(archive)==97
    covered=set()
    for old,row in zip(archive,calculated):
        y=row["year"]
        for k in ("year","decision_utc","target_snapshot","target_release","actual_count",*(p+"_forecast" for p in POLICIES[:3])):
            assert old[k]==row[k]
        market,positions,published=refs[y]
        t=datetime.fromisoformat(row["decision_utc"])
        assert t not in covered and t.weekday()==2 and t.hour==12
        covered.add(t)
        target=(t-timedelta(days=1)).date().isoformat()
        release=published[target]
        assert release==datetime.fromisoformat(old["target_release"])>t and int(old["actual_count"])==positions[target]
        schedule=t+timedelta(weeks=1)
        bound=release if release<=schedule else schedule
        times=[t]
        while times[-1]+HOUR<=bound:
            times.append(times[-1]+HOUR)
        assert times[-1]<=bound<times[-1]+HOUR and int(row["primary_hours"])==len(times)-1
        assert datetime.fromisoformat(row["next_scheduled_utc"])==schedule and datetime.fromisoformat(row["endpoint_utc"])==bound
        assert row["endpoint_reason"]==("release" if bound==release else "next_scheduled_wednesday")
        assert datetime.fromisoformat(row["last_scored_close_utc"])==times[-1]
        check_equal(float(row["omitted_partial_seconds"]),(bound-times[-1]).total_seconds())
        for i,coin in enumerate(("btc","eth")):
            assert int(row["supplemental_"+coin+"_closes"])==len(set(times)&extra[y][i])
        path=np.array([market[d] for d in times],dtype=float)
        assert np.isfinite(path).all() and np.all(path>0)
        b,e=np.diff(path,axis=0).T
        for p in POLICIES:
            assert old[p+"_order_btc"]==row[p+"_order_btc"] and old[p+"_ticks"]==row[p+"_ticks"]
            q=float(old[p+"_order_btc"])
            pnl=np.array([e+q*b,-e+q*b,(q+positions[target]/200000)*b])
            for h,v in (("primary",pnl),("h24",pnl[:,:24])):
                group=np.mean(v*v,axis=1)
                check_equal(group,[float(row[p+"_"+h+"_"+g]) for g in "ABC"])
                check_equal(max(group),float(row[p+"_"+h+"_risk"]))
                worst="".join(g for g,r in zip("ABC",group) if np.isclose(r,max(group),rtol=2e-14,atol=1e-12))
                assert worst==row[p+"_"+h+"_worst_accounts"]
                if h=="h24":
                    check_equal(group,[float(old[p+"_risk_"+g]) for g in "ABC"])
                    check_equal(max(group),float(old[p+"_risk"]))
                    assert worst==old[p+"_worst_accounts"]
    for y,n in (("2025",50),("2026",47)):
        rows=[r for r in calculated if r["year"]==y]; stats=results[y]
        assert n==len(rows)==stats["eligible_weeks"]
        hist=Counter(int(r["primary_hours"]) for r in rows)
        assert {str(k):v for k,v in hist.items()}==stats["hours_histogram"]
        caps=[r for r in rows if r["endpoint_reason"]=="next_scheduled_wednesday"]
        assert len(caps)==(10 if y=="2025" else 0)
        assert {r["decision_utc"] for r in caps}==set(stats["capped_decisions"])
        timeline=[datetime.fromisoformat(rows[0]["decision_utc"])+i*timedelta(weeks=1) for i in range(52 if y=="2025" else 47)]
        by_date={datetime.fromisoformat(r["decision_utc"]):r for r in rows}
        assert {d for d in timeline if d not in by_date}=={datetime.fromisoformat(t) for t in old_summary[y]["excluded_dates"]}
        for h in ("primary","h24"):
            means={p:np.mean([float(r[p+"_"+h+"_risk"]) for r in rows]) for p in POLICIES}
            assert sorted(means,key=means.get)==stats[h]["ranking_ascending"]
            for p in POLICIES:
                check_equal(means[p],stats[h]["means"][p])
                if h=="h24":
                    check_equal(means[p],old_summary[y]["metrics"][p]["mean_worst_risk"])
            for name,d in stats[h]["contrasts"].items():
                new,old=name.split("_minus_")
                diffs=np.array([float(by_date[t][new+"_"+h+"_risk"])-float(by_date[t][old+"_"+h+"_risk"]) if t in by_date else np.nan for t in timeline])
                check_equal(np.nanmean(diffs),d["mean_difference"])
                assert [sum(diffs<0),sum(diffs==0),sum(diffs>0)]==[d["lower"],d["equal"],d["higher"]]
                assert d["orders_changed"]==sum(r[new+"_ticks"]!=r[old+"_ticks"] for r in rows)
                for kind,length,circ in (("block4",4,False),("circular4",4,True),("block8",8,False),("block13",13,False)):
                    check_equal(bootstrap(diffs,length,circ),d["intervals"][kind])
                if h=="h24":
                    orig=old_summary[y]["paired"][old+"_to_"+new]["four"]
                    check_equal(d["intervals"]["block4"],[-orig["upper"],-orig["lower"]])
            for p in POLICIES[:3]:
                check_equal([stats["forecast"][p][m] for m in ("rmse","mae")],[old_summary[y]["metrics"][p][m] for m in ("rmse","mae")])
    # Boundary cases protect the endpoint interpretation, including exact-hour releases.
    t=datetime.fromisoformat("2025-10-22T12:00:00Z")
    exact=lambda release:(min(t+timedelta(weeks=1),release)-t)//HOUR
    assert [exact(t+3*HOUR),exact(t+3*HOUR+timedelta(microseconds=1)),exact(t+3*HOUR-timedelta(microseconds=1)),
            exact(t+169*HOUR)]==[3,3,2,168]
    proof={"status":"passed","fixed_decisions":97,"fixed_orders":388,"primary_account_scores":1164,
           "original_24h_maxima_reproduced":388,"original_24h_account_scores_reproduced":1164,
           "eligibility_release_and_target_checks":97,"bootstrap_intervals_recomputed":96,
           "supplement_responses_archived":5,"matching_overlap_comparisons_across_archive_files":overlaps,
           "primary_ends_on_excluded_scheduled_wednesday":["2025-10-29","2025-11-12"],
           "sources_sha256":digest(ROOT/"SOURCE_MANIFEST.json"),
           "outputs_sha256":{name:digest(a.out/name) for name in ("weekly.csv","results.json","price_coverage.json")}}
    assert {r["next_scheduled_utc"][:10] for r in calculated if r["endpoint_reason"]=="next_scheduled_wednesday" and
            datetime.fromisoformat(r["next_scheduled_utc"]) not in covered}==set(proof["primary_ends_on_excluded_scheduled_wednesday"])
    (a.out/"audit.json").write_text(json.dumps(proof,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(proof,indent=2))


if __name__=="__main__":
    main()
