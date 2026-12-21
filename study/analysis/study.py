"""Offline replay. Only dependency is numpy. Inputs pinned by prepare.py."""
from pathlib import Path
from datetime import datetime,date,timedelta
import json,csv,gzip,math,hashlib,argparse,collections
import numpy as np
ROOT=Path(__file__).resolve().parent
IN=ROOT/'inputs'
OUT=ROOT/'results'
RHO=('0','1/14','1/7','2/7','3/7','6/7')
DAYS=(0,.5,1,2,3,6)
POL=('last','weekly','joint','expanded')
GRID=(.001,.01,.1,1.)
DESIGNS=('one_eth','fixed_btc_value','equity')

def dump(file,rows):
    with (OUT/file).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def load(file):
    with (IN/file).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def panels():return json.loads(gzip.decompress((IN/'panels.json.gz').read_bytes()))
def ridge(train,r,lam):
    X=np.array([z['x'] for z in train],float)
    dx=np.array([z['actual'] for z in train])-X[:,0]
    mu,s=X.mean(0),X.std(0)
    v=s>0
    W=(X[:,v]-mu[v])/s[v]
    D=np.column_stack((np.ones(len(X)),W))
    L=math.sqrt(len(X)*lam)*np.eye(D.shape[1])[1:]
    theta=np.linalg.lstsq(np.vstack((D,L)),np.r_[dx,np.zeros(L.shape[0])],rcond=None)[0]
    return r['x'][0]+theta[0]+((np.array(r['x'])[v]-mu[v])/s[v])@theta[1:]

def forecasts(data,asset):
    def before(r):return datetime.fromisoformat(r['release'])
    def issue(r):return datetime.fromisoformat(r['t'])
    train=[r for r in data if r['t']<'2021' and r['release']<'2021']
    valid=[r for r in data if '2021'<=r['t']<'2022' and r['release']<'2022']
    losses={l:[(ridge(train,r,l)-r['actual'])**2 for r in valid] for l in GRID}
    past_scores=[];fore=[];pred=[]
    for r in data:
        if r['t']<'2021':continue
        t=issue(r)
        assert before(r)>t>=datetime.fromisoformat(r['public'])
        public=[j for j,u in enumerate(valid) if before(u)<=t]
        lam=min(GRID,key=lambda l:(sum(losses[l][j] for j in public),-l))
        history=[z for z in data if issue(z)<t and before(z)<=t]
        last=int(r['x'][0]);weekly=float(ridge(history,r,lam))
        y=r['actual'];lo,hi=sorted([last,weekly])
        score=max(0,lo-y,y-hi)
        available=[z for z in past_scores if z[0]<=t][-52:]
        n=len(available)
        rank=math.ceil(9*(n+1)/10)
        pad=sorted(z[1] for z in available)[rank-1] if rank<=n else None
        low=lo-pad if pad!=None else None
        high=hi+pad if pad!=None else None
        f=dict(asset=asset,date=r['t'][:10],issue=r['t'],target_release=r['release'],latest_release=r['public'],
               train_n=len(history),validation_n=len(public),penalty=lam,last=last,weekly=weekly,
               actual=y,miss=score,n_scores=n,rank=rank,pad=pad,low=low,high=high,
               pair_hit=int(lo<=y<=hi),expanded_hit=int(low<=y<=high) if pad!=None else None,
               change=r['x'][1],age_days=r['x'][2],trailing_return=r['x'][3],volatility=r['x'][4],
               scale=r.get('scale'),evaluation_n=r.get('n'),sensitivity_n=r.get('alt'))
        fore.append(f)
        if r['t']>='2022':
            assert len(public)==len(valid) and n>=20
            pred.append((r,f))
        past_scores.append((before(r),score))
    stats=dict(tuning_n=len(train),validation_n=len(valid),
               tuning_rmse={l:math.sqrt(np.mean(v)) for l,v in losses.items()},penalty=lam)
    return pred,fore,stats

def weights():
    # Rows are sorted blocks from lowest to highest loss.
    W=np.ones((7,len(DAYS)))
    for j,z in enumerate(DAYS):
        k=int(z)
        W[:k,j]=0
        W[k,j]-=z-k
        W[-1,j]+=z
    assert np.allclose(W.sum(0),7) and np.allclose(.5*np.abs(W-1).sum(0),DAYS)
    return W/7
W=weights()
def stress(x):return np.sort(x,axis=-1)@W
def opts(f):
    l,w=f['last'],f['weekly']
    return {'last':(l,l),'weekly':(w,w),'joint':(min(l,w),max(l,w)),'expanded':(f['low'],f['high'])}
def setup(d,r):
    return {'one_eth':(1,.001),'fixed_btc_value':(r.get('units'),.001),'equity':(100,1)}[d]
def score(db,de,qs,c):
    a=np.mean((de+qs[:,None]*db)**2,axis=1)
    b=np.mean((-de+qs[:,None]*db)**2,axis=1)
    z=(qs+c)**2*np.mean(db**2)
    return np.maximum.reduce((a,b,z)),np.where(z>np.maximum(a,b),'C',np.where(a==b,'AB',np.where(a>b,'A','B')))

def solve(d,r,f):
    h,step=setup(d,r)
    scale=r['scale']
    b=np.array(r['b']);e=np.array(r['e'])*h
    p=r['pre']
    B=b[:p].reshape(7,-1);E=e[:p].reshape(7,-1)
    bound=max(abs(f['low']),abs(f['high']))*scale
    x=np.arange(math.ceil(bound/step)+3)*step
    V=stress((B**2).mean(1))
    assert V.min()>0
    H=np.maximum(*[stress(((x[:,None,None]*B+sgn*E)**2).mean(2)) for sgn in (1,-1)])
    assert np.all(np.diff(H,axis=0)>0)
    thresholds=x[:-1,None]+np.sqrt(H[1:]/V)
    assert np.all(np.diff(thresholds,axis=0)>0)
    trials=[]
    for method,(lo,hi) in opts(f).items():
        m=(lo+hi)*scale/2;rad=(hi-lo)*scale/2;a=abs(m)
        for j,rho in enumerate(RHO):
            cap=int(np.searchsorted(x[:-1]+step/2,a,side='left'))
            edge=int(np.searchsorted(thresholds[:,j],a+rad,side='left'))
            k=min(cap,edge)
            assert k<len(x)-2
            q=round(float(-np.sign(m)*x[k]),5)
            cscore=V[j]*(abs(a-x[k])+rad)**2
            trials.append(dict(design=d,date=f['date'],method=method,rho=rho,order=q,
              units=h,low=lo,high=hi,midpoint=m,halfwidth=rad,midpoint_ticks=cap,endpoint_ticks=edge,
              last_cutoff=thresholds[k-1,j]/scale if k else '',next_cutoff=thresholds[k,j]/scale,
              B_rho=V[j],H_chosen=H[k,j],C_chosen=cscore,plan=max(H[k,j],cscore)))
    qs=np.array([v['order'] for v in trials])
    for key,length in [('risk',r['n']),('sensitivity',r['alt'])]:
        scores,who=score(b[p:p+length],e[p:p+length],qs,r['actual']*scale)
        for z,v,g in zip(trials,scores,who):
            z[key]=float(v);z[key+'_worst']=g
    return trials

def bootstrap(date_list,year):
    start=date(2022 if year=='all' else int(year),1,1)
    start+=timedelta(days=(2-start.weekday())%7)
    end=min(date(2026,11,25),date(2026 if year=='all' else int(year),12,31))
    weeks=(end-start).days//7+1
    ix=[(date.fromisoformat(x)-start).days//7 for x in date_list]
    assert max(ix)<weeks and min(ix)>=0
    draw=np.random.default_rng(20261130).integers(0,weeks-3,size=(10000,math.ceil(weeks/4)))
    A=np.zeros((10000,weeks),np.int16)
    for offset in range(4):np.add.at(A,(np.arange(10000)[:,None],draw+offset),1)
    T=A[:,ix].astype(float)
    assert np.all(T.sum(1))
    return T/T.sum(1,keepdims=True)

def summarize(archive):
    rows=[];contrasts=[]
    for period in ('all','2022','2023','2024','2025','2026'):
        cache={}
        for design in DESIGNS:
            panel=[z for z in archive if z['design']==design and (period=='all' or z['date'].startswith(period))]
            groups=collections.defaultdict(list)
            for z in panel:groups[z['method'],z['rho']].append(z)
            dates=tuple(z['date'] for z in groups['joint','0'])
            if dates not in cache:cache[dates]=bootstrap(dates,period)
            boot=cache[dates]
            assert all(tuple(z['date'] for z in g)==dates for g in groups.values())
            Q={k:np.array([z['order'] for z in g]) for k,g in groups.items()}
            for window in ('risk','sensitivity'):
                Y={k:np.array([z[window] for z in g]) for k,g in groups.items()}
                tmp=[];diffs=[]
                for (method,rho),y in Y.items():
                    k=method,rho
                    label=dict(design=design,period=period,window=window,method=method,rho=rho,n=len(y))
                    rows.append(dict(**label,mean=y.mean(),nonzero=int(np.count_nonzero(Q[k])),
                                     mean_abs_order=abs(Q[k]).mean()))
                    comparisons={'reference':('joint','0')}
                    if rho!='0': comparisons['market']=(method,'0')
                    if method=='expanded': comparisons['widen']=('joint',rho)
                    if method=='joint':
                        comparisons['add_last']=('weekly',rho)
                        comparisons['add_ridge']=('last',rho)
                    for reason,b in comparisons.items():
                        if b==k:continue
                        delta=y-Y[b]
                        tmp.append(dict(**label,contrast=reason,vs_method=b[0],vs_rho=b[1],mean=y.mean(),
                             difference=delta.mean(),percent=100*delta.mean()/Y[b].mean(),
                             changed=int((Q[k]!=Q[b]).sum()),lower=int((delta<0).sum()),ties=int((delta==0).sum()),
                             higher=int((delta>0).sum())))
                        diffs.append(delta)
                vals=np.percentile(boot@np.column_stack(diffs),[2.5,97.5],axis=0)
                for i,item in enumerate(tmp):
                    nonzero=np.any(diffs[i])
                    contrasts.append(dict(**item,ci_low=vals[0,i] if nonzero else '',ci_high=vals[1,i] if nonzero else ''))
    return rows,contrasts

def calibration(fore):
    results=[]
    for a in ('crypto','equity'):
        for period in ('all','2022','2023','2024','2025','2026'):
            g=[v for v in fore if v['asset']==a and v['date']>='2022' and (period=='all' or v['date'].startswith(period))]
            x=lambda k: np.array([r[k] for r in g])
            results.append(dict(asset=a,period=period,n=len(g),min_n=min(x('n_scores')),max_n=max(x('n_scores')),
                last_rmse=np.mean((x('actual')-x('last'))**2)**.5,weekly_rmse=np.mean((x('actual')-x('weekly'))**2)**.5,
                pair_hits=sum(x('pair_hit')),expanded_hits=sum(x('expanded_hit')),median_padding=np.median(x('pad')),
                pair_mean_width=np.mean(abs(x('weekly')-x('last'))),expanded_mean_width=np.mean(x('high')-x('low')),
                pair_crosses=int(((x('weekly')*x('last'))<=0).sum()),expanded_crosses=int(((x('low')*x('high'))<=0).sum())))
    return results

def main():
    global OUT
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    OUT=p.parse_args().out
    OUT.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256((ROOT/'design.md').read_bytes()).hexdigest()=='11e2164624958c24f7dca52838aa7c6c6b73ace670c8d072a46f613c019b2802'
    src=panels();fore=[];archive=[];stats={}
    for a,ds in [('crypto',DESIGNS[:2]),('equity',DESIGNS[2:])]:
        pairs,log,info=forecasts(src[a]['rows'],a)
        fore.extend(log)
        stats[a]={**info,'n':len(pairs),'windows':dict(collections.Counter(r['n'] for r,f in pairs)),
                  'exclusions':src[a]['excluded']}
        for d in ds:
            for r,f in pairs:archive.extend(solve(d,r,f))
    dump('weekly.csv',archive);dump('forecasts.csv',fore)
    cal=calibration(fore);dump('coverage.csv',cal)
    means,contrasts=summarize(archive)
    dump('means.csv',means);dump('paired.csv',contrasts)
    stats['orders']=len(archive);stats['fixed_reference']=src['crypto']['reference']
    (OUT/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)
    for z in cal:
        if z['period']=='all':print(z)
    for v in contrasts:
        if v['period']=='all' and v['window']=='risk' and v['contrast']=='reference' and v['method'] in ('joint','expanded') and v['rho'] in ('0','1/7'):print(v)
if __name__=='__main__':main()
