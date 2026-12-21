"""Export the two study panels to a portable research snapshot. Rebuild using --study PATH."""
import argparse, csv, hashlib, json, runpy, sys, re, statistics, shutil, gzip
from pathlib import Path
from datetime import datetime, date, time, timezone, timedelta
from zoneinfo import ZoneInfo
from urllib.request import urlopen,Request
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'inputs'
UTC=timezone.utc
NY=ZoneInfo('America/New_York')
D=timedelta(days=1)
def iso(t): return t.astimezone(UTC).isoformat().replace('+00:00','Z')
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name):
    p=OUT/(name+'.json')
    assert digest(p)==json.loads((OUT/(name+'.source.json')).read_bytes())['sha256']
    return json.loads(p.read_bytes())

def vintage():
    # Single re-timestamped release. Match the first printed positions to the API.
    url="https://www.cftc.gov/files/dea/cotarchives/2022/futures/financial_lf100422.htm"
    p=OUT/'oct04.txt'
    info=OUT/'oct04.source.json'
    if not p.exists():
        with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=20) as resp:
            raw=resp.read()
            z=raw.index(b'CFTC Code #13874A')
            p.write_bytes(raw[z:raw.index(b'Changes from',z)])
            meta=dict(request=url,response=resp.url,last_modified=resp.headers.get('Last-Modified'),
                      retrieved=iso(datetime.now(UTC)),full_sha256=hashlib.sha256(raw).hexdigest(),
                      excerpt_sha256=digest(p))
            info.write_text(json.dumps(meta,indent=2)+'\n')
    assert digest(p)==json.loads(info.read_bytes())['excerpt_sha256']
    return list(map(int,p.read_text().split("Positions")[1].replace(',','').split()))[6:8]

def crypto(study):
    wf=runpy.run_path(str(study/'walkforward01/study.py'))
    audit=runpy.run_path(str(study/'walkforward01/verify.py'))
    sys.path.insert(0,str(study/'horizon01'))
    hz=runpy.run_path(str(study/'horizon01/score.py'))
    hz['sources'].check(study)
    books=hz['prices'](study)[0]
    runpy.run_path(str(study/'sizing01/forecasts/check.py'))['march_prices'](books,False)
    a,b=wf['original_and_followup'](study,study/'walkforward01/inputs/followup')
    ref=[int(datetime(2020,1,1,12,tzinfo=UTC).timestamp())+7*86400*i for i in range(105)]
    history=[books['2025']['ETH-USD'][t]/books['2025']['BTC-USD'][t] for t in ref]
    reference=statistics.median(history)
    data=[];excluded={}
    for r in sorted(a+b,key=lambda row: row['decision_utc']):
        d=r['decision_utc']
        if r['eligible']!='1':
            excluded[d[:10]]=r.get('exclusion_reason') or r.get('all_flags') or 'archive_ineligible'
            continue
        t=wf['stamp'](d)
        u=wf['stamp'](r['label_release_utc'])
        assert wf['stamp'](r['public_release_utc'])<=t<u
        z=dict(t=d,release=r['label_release_utc'],public=r['public_release_utc'],actual=int(r['label_net']),
               x=[float(r[k]) for k in audit['XCOLS']])
        if d>='2022':
            h=min((u-t)//3600,168)
            assert 24<=h<=168
            bk=books['2026' if r['split']=='followup' else '2025']
            ratio=bk['ETH-USD'][t]/bk['BTC-USD'][t]
            def changes(symbol):
                p=[bk[symbol][t+i*3600] for i in range(-168,h+1)]
                return [float(v-w) for v,w in zip(p[1:],p)]
            z.update(b=changes('BTC-USD'),e=changes('ETH-USD'),n=h,alt=24,pre=168,scale=1/200000,
                     ratio=float(ratio),units=float(reference/ratio))
        data.append(z)
    assert sum(z['t']>='2022' for z in data)==252
    return dict(rows=data,excluded=excluded,reference=float(reference),history=list(map(float,history)))

def equity(study):
    cal={r['report_date']:r for r in rows(study/'data01/derived/release_calendar.csv')}
    futures=read('emini'); prints=vintage()
    amended=[f for f in futures if f[':created_at']!=f[':updated_at']]
    assert len(amended)==1 and amended[0]['report_date_as_yyyy_mm_dd'][:10]=='2022-10-04'
    assert prints==[int(amended[0]['lev_money_positions_'+k]) for k in ('long','short')]
    reports={}
    for r in futures:
        k=r['report_date_as_yyyy_mm_dd'][:10]
        if r[':created_at'][:10]=='2022-09-13':
            rel=cal[k]['release_utc']
            if k>='2020': assert cal[k]['release_verified']=='1',cal[k]
        else: rel=r[':created_at']
        assert r['futonly_or_combined']=='FutOnly'
        reports[date.fromisoformat(k)]=(datetime.fromisoformat(rel),int(r['lev_money_positions_long'])-int(r['lev_money_positions_short']))
    assert len(reports)==len(futures)
    def prices(symbol):
        x=read(symbol)['chart']['result'][0]
        return {datetime.fromtimestamp(t,UTC).date():round(y,2) for t,y in zip(x['timestamp'],x['indicators']['quote'][0]['close']) if y is not None}
    spy,qqq,spx=[prices(v) for v in ('SPY','QQQ','SPX')]
    common=sorted(set(spy)&set(qqq)&set(spx))
    assert all(set(common)==set(u) for u in (spy,qqq,spx))
    def close(d):
        # Early closes that can affect a Wednesday decision or release boundary.
        early={date.fromisoformat(s) for s in ('2020-11-27','2020-12-24','2021-11-26','2022-11-25','2023-07-03',
            '2023-11-24','2024-07-03','2024-11-29','2024-12-24','2025-07-03','2025-11-28','2025-12-24','2026-11-27')}
        return datetime.combine(d,time(13 if d in early else 16),NY).astimezone(UTC)
    data=[]; excluded={}
    for i in range(365):
        d=date(2020,1,1)+7*i*D
        if d>date(2026,11,25): break
        t=datetime.combine(d,time(16),NY).astimezone(UTC)
        if d not in common:
            excluded[str(d)]='closed'; continue
        if d-D not in reports:
            excluded[str(d)]='no Tuesday target'; continue
        u,y=reports[d-D]
        assert u>t and max(common)>=d+7*D
        nxt=datetime.combine(d+7*D,time(16),NY).astimezone(UTC)
        j=common.index(d)
        path=common[j-7:j+1]
        full=[k for k in common[j+1:j+8] if close(k)<=nxt]
        n=sum(close(k)<=u for k in full)
        if not n:
            excluded[str(d)]='no complete subsequent close';continue
        past=sorted(k for k,(when,_) in reports.items() if when<=t)
        now,prev=past[-1],past[-2]
        rel,last=reports[now]
        p=np.array([spy[k] for k in path])
        z=dict(t=iso(t),release=iso(u),public=iso(rel),actual=y,
               x=[last,last-reports[prev][1],(d-now).days,p[-1]/p[0]-1,float(np.std(p[1:]/p[:-1]-1,ddof=1))])
        if d.year>=2022:
            z.update(scale=50*spx[d]/spy[d]/1e6,pre=7,n=n,alt=len(full),SPY=spy[d],SPX=spx[d],
                     sessions=list(map(str,path+full)))
            for k,book in [('b',spy),('e',qqq)]:
                vals=[book[v] for v in path+full]
                z[k]=[round(b-a,2) for a,b in zip(vals,vals[1:])]
        data.append(z)
    return dict(rows=data,excluded=excluded,first_print=prints)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=Path,default=ROOT.parent)
    study=p.parse_args().study.resolve()
    assert digest(ROOT/'design.md')=='11e2164624958c24f7dca52838aa7c6c6b73ace670c8d072a46f613c019b2802'
    output={'equity':equity(study),'crypto':crypto(study)}
    for k,v in output.items():
        print(k,len(v['rows']),len([r for r in v['rows'] if r['t']>='2022']),v['excluded'])
    (OUT/'panels.json.gz').write_bytes(gzip.compress(json.dumps(output,sort_keys=True,separators=(',',':')).encode(),mtime=0))
    files=['sizing01/forecasts/weekly.csv','sizing01/weekly.csv','data01/derived/release_calendar.csv',
           'data01/derived/weeks.csv','data01/derived/closes_hourly.csv','sizing01/forecasts/check.py',
           'horizon01/score.py','walkforward01/study.py','walkforward01/verify.py']
    (OUT/'study_hashes.json').write_text(json.dumps({v:digest(study/v) for v in files},indent=2)+'\n')
    for name,target in zip(files,['bench_forecasts.csv','bench_sizing.csv','tff_calendar.csv']):
        shutil.copyfile(study/name,OUT/target)
