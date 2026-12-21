"""Independent release, calibration, exact signed-search and paired-interval checks."""
from pathlib import Path
from datetime import date, datetime
import argparse, json, csv, gzip, hashlib, math, importlib.util
import numpy as np

def read(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def same(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1e-7,rel_tol=1e-11),(a,b)
def check(root,out):
    freeze=json.loads((root/'baseline_freeze.json').read_bytes())
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==freeze['sha256']['check_calibrated_last.py']
    for file,h in freeze['sha256'].items():assert hashlib.sha256((root/file).read_bytes()).hexdigest()==h,file
    spec=importlib.util.spec_from_file_location('enumeration',root/'analysis/verify.py')
    enum=importlib.util.module_from_spec(spec);spec.loader.exec_module(enum)
    raw=json.loads(gzip.decompress((root/'data/panels.json.gz').read_bytes()))['crypto']['rows']
    allobs=[r for r in raw if r['t']>='2021']
    op={x['date']:x for x in read(root/'data/forecasts.csv') if x['asset']=='crypto'}
    fc={z['date']:z for z in read(out/'forecasts.csv')}
    weeks={(z['date'],z['design'],z['rho']):z for z in read(out/'weekly.csv')}
    hist=read(out/'history.csv')
    assert len(weeks)==3024 and len(hist)==13104 and len(fc)==252
    dates=sorted(fc)
    assert [r['t'][:10] for r in allobs if r['t']>='2022']==dates
    total=0; signed=0; bstats=[]; Lhits=[]; Phits=[]
    for j,r in enumerate([r for r in allobs if r['t']>='2022']):
        d=dates[j]; t=datetime.fromisoformat(r['t'])
        assert datetime.fromisoformat(r['public'])<=t<datetime.fromisoformat(r['release'])
        assert r['n']==min(168,int((datetime.fromisoformat(r['release'])-t).total_seconds()//3600))
        prev=sorted([z for z in allobs if datetime.fromisoformat(z['release'])<=t], key=lambda z: z['t'])[-52:]
        assert len(prev)==52 and [z['t'][:10] for z in prev]==[z['prior_issue'][:10] for z in hist[52*j:52*j+52]]
        err=[abs(z['x'][0]-z['actual']) for z in prev]
        dist=[]
        for z in prev:
            a,b=sorted([z['x'][0],float(op[z['t'][:10]]['weekly'])])
            dist.append(abs(z['actual']-np.clip(z['actual'],a,b)))
        for h,i,m in zip(hist[52*j:52*j+52],err,dist):
            same(h['L_error'],i);same(h['P_miss'],m)
        u=float(np.partition(err,47)[47]);v=float(np.partition(dist,47)[47])
        same(fc[d]['L_pad'],u);same(fc[d]['P_pad'],v)
        L=r['x'][0]; W=float(op[d]['weekly']);Y=r['actual']
        intervals={'L':(L-u,L+u),'P':(min(L,W)-v,max(L,W)+v),'D':(L-v,L+v)}
        for k,(lo,hi) in intervals.items():
            same(lo,fc[d][k+'_low']);same(hi,fc[d][k+'_high']);same(hi-lo,fc[d][k+'_width'])
            assert int(lo<=Y<=hi)==int(fc[d][k+'_hit'])
        Lhits.append(int(abs(Y-L)<=u))
        Phits.append(int(intervals['P'][0]<=Y<=intervals['P'][1]))
        same(max(map(abs,intervals['P']))-max(map(abs,intervals['L'])),fc[d]['net_far_change'])
        # At |q| beyond both endpoint magnitudes, H and both C losses increase outwards.
        high_tick=math.ceil(max(max(map(abs,b)) for b in intervals.values())/200)+2
        grid=np.arange(-high_tick,high_tick+1)/1000
        B=np.array(r['b'][:168]).reshape(7,24)
        for design,h in [('one_eth',1),('fixed_btc_value',r['units'])]:
            E=np.array(r['e'][:168]).reshape(7,24)*h
            a,b=[((sgn*E+grid[:,None,None]*B)**2).mean(axis=2) for sgn in (1,-1)]
            for rho,mass in zip(['0','1/14','1/7','2/7','3/7','6/7'],[0,.5,1,2,3,6]):
                row=weeks[d,design,rho]
                H=np.maximum(enum.enumerated(a,mass),enum.enumerated(b,mass))
                for k,(lo,hi) in intervals.items():
                    s=H.copy()
                    for c in [lo,hi]:
                        C=((grid[:,None,None]+c/200000)*B)**2
                        s=np.maximum(s,enum.enumerated(C.mean(axis=2),mass))
                    tie=np.flatnonzero(s==np.min(s))
                    i=tie[np.argmin(np.abs(grid[tie]))]
                    q=grid[i];assert abs(q)<grid[-1]
                    same(row[k+'_q'],q);same(row[k+'_plan'],s[i])
                    signed+=1
                    for name,n in [('risk',r['n']),('sensitivity',24)]:
                        after=np.array(r['b'][168:168+n]);eth=h*np.array(r['e'][168:168+n])
                        scores=[a@a/n for a in [eth+q*after,-eth+q*after,(q+Y/200000)*after]]
                        same(max(scores),row[k+'_'+name]);total+=1
                        if name=='risk':
                            for g,z in zip('ABC',scores):same(z,row[k+'_'+g])
    assert signed==252*2*6*3 and total==signed*2
    # Materialize calendar dates and sampled indices, independently of the count-weight implementation.
    draws=np.random.default_rng(20261130).integers(0,253,size=(10000,64))
    slots=draws[:,:,None]+np.arange(4)
    def block(y):
        v=np.full(256,np.nan)
        for day,value in zip(dates,y):v[(date.fromisoformat(day)-date(2022,1,5)).days//7]=value
        return np.percentile(np.nanmean(v[slots],axis=(1,2)),[2.5,97.5])
    paired=read(out/'paired.csv')
    assert len(paired)==432
    for r in paired:
        obs=[weeks[d,r['design'],r['rho']] for d in dates if r['period']=='all' or d.startswith(r['period'])]
        i,j=r['from_rule'],r['to_rule'];window=r['window']
        a,b=[np.array([float(z[k+'_'+window]) for z in obs]) for k in (i,j)]
        same(r['n'],len(a));same(r['old_mean'],a.mean());same(r['new_mean'],b.mean())
        same(r['lower'],(a>b).sum());same(r['ties'],(a==b).sum());same(r['higher'],(a<b).sum())
        same(r['changed'],sum(float(z[i+'_q'])!=float(z[j+'_q']) for z in obs))
        same(r['difference'],np.mean(b-a))
        if r['period']=='all' and i=='L' and j=='P':
            lx,hx=block(b-a);same(r['ci_low'],lx);same(r['ci_high'],hx)
            bstats.append((r['design'],r['rho'],r['window']))
    cov=read(out/'coverage.csv')[0]; assert cov['period']=='all'
    same(sum(Lhits),cov['L_hit']);same(sum(Phits),cov['P_hit'])
    for name,vals in [('hit',np.subtract(Phits,Lhits)),('width',[float(z['P_width'])-float(z['L_width']) for z in fc.values()])]:
        lx,hx=block(vals);same(cov[name+'_ci_low'],lx);same(cov[name+'_ci_high'],hx)
    summary=dict(weeks=252,calibration_rows=len(hist),signed_optima=signed,realized_scores=total,
                 paired_rows=len(paired),pooled_risk_intervals=len(bstats),coverage_and_width_intervals=2)
    print(summary)
    with (out/'audit.json').open('x') as f:json.dump(summary,f,indent=2)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();check(a.root.resolve(),a.out.resolve())
