"""Independent audit of all signed orders, realized risks, refits, intervals, archive and key paired intervals."""
from datetime import date,datetime,timedelta
from pathlib import Path
from itertools import combinations
import numpy as np
import argparse,csv,gzip,json,math,hashlib,collections
ROOT=Path(__file__).resolve().parent
IN=ROOT/'inputs'
def records(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def close(x,y,atol=1e-7):
    assert math.isclose(float(x),float(y),rel_tol=2e-12,abs_tol=atol),(x,y)
def t(k):return datetime.fromisoformat(k)
def predict(data,r,pen):
    X=np.array([a['x'] for a in data])
    res=np.array([a['actual'] for a in data])-X[:,0]
    s=X.std(0);s[s==0]=1
    Z=(X-X.mean(0))/s
    beta=np.linalg.solve(Z.T@Z/len(data)+np.eye(5)*pen,Z.T@(res-res.mean())/len(data))
    return r['x'][0]+res.mean()+((np.array(r['x'])-X.mean(0))/s)@beta

def vertex(k):
    if not k:return np.ones((1,7))/7
    vs=[]
    for i in range(7):
        for donors in combinations(set(range(7))-{i},max(1,int(k))):
            w=np.full(7,1.)
            w[i]+=k
            for j in donors:w[j]-=min(k,1)
            vs.append(w/7)
    return np.array(vs)

def enumerated(loss,k):
    # Enumerate all maximal transfers, without ranking the blocks.
    w=RULES[k]
    return np.max(loss@w.T,axis=1)
RULES={k:vertex(k) for k in (0,.5,1,2,3,6)}

def realized(q,b,e,c):
    aa=e+q*b
    bb=-e+q*b
    cc=b*(q+c)
    return max(aa@aa,bb@bb,cc@cc)/len(b)
def audit(out):
    summary=collections.Counter()
    hashes=json.loads((IN/'study_hashes.json').read_bytes())
    for file,key in [('bench_forecasts.csv','sizing01/forecasts/weekly.csv'),('bench_sizing.csv','sizing01/weekly.csv'),('tff_calendar.csv','data01/derived/release_calendar.csv')]:
        assert hashlib.sha256((IN/file).read_bytes()).hexdigest()==hashes[key]
    src=json.loads(gzip.decompress((IN/'panels.json.gz').read_bytes()))
    bench={z['decision_utc'][:10]:z for z in records(IN/'bench_forecasts.csv')}
    sizing={(z['sizing'],z['decision_utc'][:10]):z for z in records(IN/'bench_sizing.csv')}
    fc={(r['asset'],r['date']):r for r in records(out/'forecasts.csv')}
    allorders=records(out/'weekly.csv')
    archive={(z['design'],z['date'],z['rho'],z['method']):z for z in allorders}
    assert len(archive)==len(allorders)
    margins=[]
    for asset,data in src.items():
        a=data['rows']
        train=[r for r in a if r['t']<'2021' and r['release']<'2021']
        vali=[r for r in a if '2021'<=r['t']<'2022' and r['release']<'2022']
        grid=[.001,.01,.1,1]
        err={k:[(predict(train,r,k)-r['actual'])**2 for r in vali] for k in grid}
        known=[]
        for r in a:
            if r['t']<'2021':continue
            d=r['t'][:10];issue=t(r['t'])
            assert t(r['public'])<=issue<t(r['release'])
            l=int(r['x'][0])
            f=fc[asset,d]
            valid=[i for i,v in enumerate(vali) if t(v['release'])<=issue]
            lam=min(grid,key=lambda k:(sum(err[k][i] for i in valid),-k))
            assert float(f['penalty'])==lam
            past=[v for v in a if t(v['release'])<=issue]
            assert len(past)==int(f['train_n']) and l==float(f['last'])
            w=predict(past,r,lam)
            close(w,f['weekly'])
            summary['forecasts_including_warmup']+=1
            samples=[s for when,s in known if when<=issue][-52:]
            lo,hi=sorted((l,w))
            known.append((t(r['release']),max(lo-r['actual'],r['actual']-hi,0)))
            if d<'2022':continue
            assert len(samples)==int(f['n_scores'])==52
            pad=np.partition(samples,47)[47]
            close(pad,f['pad'])
            close(lo-pad,f['low']);close(hi+pad,f['high'])
            assert int(f['expanded_hit'])==int(lo-pad<=r['actual']<=hi+pad)
            summary['calibrated_windows']+=1
            if asset=='crypto':
                close(bench[d]['weekly_forecast'],w)
                assert l==int(bench[d]['last_forecast']) and r['actual']==int(bench[d]['actual_count'])
                assert r['n']==min(168,int((t(r['release'])-issue).total_seconds()/3600))==int(bench[d]['release_window_hours'])
                summary['crypto_forecasts_matching_archive']+=1
                ds=[('one_eth',1,.001),('fixed_btc_value',np.median(data['history'])/r['ratio'],.001)]
            else:
                ds=[('equity',100,1.)]
                close(r['scale'],r['SPX']*50/r['SPY']/1e6,1e-14)
            for name,h,step in ds:
                if asset=='crypto': close(h,sizing[name,d]['eth_per_account'])
                p=r['pre'];b=np.array(r['b']);e=np.array(r['e'])*h
                bb,ee,be=[v.reshape(7,-1).mean(1) for v in (b[:p]**2,e[:p]**2,b[:p]*e[:p])]
                last,weekly=l*r['scale'],w*r['scale']
                low,high=(lo-pad)*r['scale'],(hi+pad)*r['scale']
                U=math.ceil(max(abs(low),abs(high))/step)+3
                # Both signs. Outside this range C and the worse of A/B strictly increase in magnitude.
                qs=np.arange(-U,U+1)*step
                a1=ee+qs[:,None]**2*bb+2*qs[:,None]*be
                a2=ee+qs[:,None]**2*bb-2*qs[:,None]*be
                for rho,moved in zip(('0','1/14','1/7','2/7','3/7','6/7'),(0,.5,1,2,3,6)):
                    ab=np.maximum(enumerated(a1,moved),enumerated(a2,moved))
                    exposure=enumerated(bb[None,:],moved)[0]
                    for method,pair in [('last',[last]),('weekly',[weekly]),('joint',[last,weekly]),('expanded',[low,high])]:
                        trial=archive[name,d,rho,method]
                        curve=np.maximum.reduce([ab]+[(qs+v)**2*exposure for v in pair])
                        best=curve.min()
                        winners=np.flatnonzero(np.isclose(curve,best,atol=1e-9,rtol=2e-13))
                        q=qs[min(winners,key=lambda ix:abs(qs[ix]))]
                        assert abs(q-float(trial['order']))<1e-10,(name,d,rho,method,q,trial['order'])
                        close(best,trial['plan'])
                        margins.append((np.partition(curve,1)[1]-best)/max(1,best))
                        summary['signed_grid_orders']+=1
                        summary['signed_ticks_scored']+=len(qs)
                        for window,n in [('risk',r['n']),('sensitivity',r['alt'])]:
                            z=realized(q,b[p:p+n],e[p:p+n],r['scale']*r['actual'])
                            close(z,trial[window]);summary['future_scores']+=1
                        if rho=='0' and asset=='crypto' and method in ('weekly','joint'):
                            close(trial['order'],sizing[name,d][method+'_order_btc'],1e-12)
                            close(trial['risk'],sizing[name,d][method+'_risk'])
                            summary['archive_sizing_orders_and_scores']+=1
                        if rho=='0' and name=='one_eth' and method!='expanded':
                            close(q,bench[d][method+'_order_btc'],1e-12)
                            close(trial['risk'],bench[d][method+'_release_risk'])
                            close(trial['sensitivity'],bench[d][method+'_24h_risk'])
                            summary['archive_first_day_and_release_pairs']+=1
    assert summary['signed_grid_orders']==len(archive)
    for z in records(out/'paired.csv'):
        if z['period']!='all' or z['contrast']!='reference' or z['method'] not in ('joint','expanded') or z['rho'] not in ('0','1/7'):continue
        dates=sorted({k[1] for k in archive if k[0]==z['design']})
        y=np.full(256,np.nan)
        for d in dates:
            key=(z['design'],d)
            v=float(archive[key+(z['rho'],z['method'])][z['window']])-float(archive[key+('0','joint')][z['window']])
            y[(date.fromisoformat(d)-date(2022,1,5)).days//7]=v
        ix=np.random.default_rng(20261130).integers(0,253,size=(10_000,64))
        means=np.nanmean(y[ix[:,:,None]+np.arange(4)],axis=(1,2))
        close(np.nanmean(y),z['difference'])
        for v,k in zip(np.percentile(means,[2.5,97.5]),('ci_low','ci_high')):close(v,z[k])
        summary['focal_block_intervals']+=1
    assert summary['focal_block_intervals']==18
    summary['minimum_relative_optimum_gap']=float(min(margins))
    print(dict(summary))
    (out/'audit.json').write_text(json.dumps(dict(summary),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'results')
    audit(p.parse_args().out)
