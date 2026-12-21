"""Retrospective equal-account control for v21. Supply source folder and results dir."""
from pathlib import Path
from datetime import date
import csv, json, gzip, hashlib, sys, math
import numpy as np
if not __debug__:
    raise SystemExit('Assertions required.')
src=Path(sys.argv[1])
dest=Path(sys.argv[2])
sha=lambda p:hashlib.sha256((src/p).read_bytes()).hexdigest()
assert sha('data/panels.json.gz')==json.loads((src/'baseline_freeze.json').read_bytes())['sha256']['data/panels.json.gz']
def read(s):
    assert sha('baseline/'+s)==json.loads((src/'run_receipt.json').read_bytes())['results'][s]
    with (src/'baseline'/s).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def save(fn,rows):
    with (dest/fn).open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def check(x,y):assert math.isclose(x,float(y),rel_tol=1e-11,abs_tol=2e-7),(x,y)
radii=('0','1/7')
tape={z['t'][:10]:z for z in json.loads(gzip.decompress((src/'data/panels.json.gz').read_bytes()))['crypto']['rows'] if z['t']>='2022'}
forecast={z['date']:z for z in read('forecasts.csv')}
logged={(z['date'],z['rho']):z for z in read('weekly.csv') if z['design']=='one_eth' and z['rho'] in radii}
refs={(z['rho'],z['window']):z for z in read('paired.csv') if z['design']=='one_eth' and z['period']=='all' and z['from_rule']=='L' and z['to_rule']=='P'}
days=sorted(tape)
assert len(days)==len(forecast)==252 and len(logged)==504
obs=[]
def best(scores,xs):
    ties=np.flatnonzero(np.isclose(scores,min(scores),rtol=1e-13,atol=1e-10))
    return ties[np.argmin(np.abs(xs[ties]))]
def score(r,q,n):
    b,e=[np.asarray(r[m][168:168+n]) for m in ('b','e')]
    vals=np.array([e+q*b,-e+q*b,(q+r['actual']*r['scale'])*b])
    risks=np.mean(vals*vals,axis=1)
    return dict(A=risks[0],B=risks[1],C=risks[2],worst=max(risks),average=np.mean(risks))
for day in days:
    z=forecast[day]
    r=tape[day]
    assert r['pre']==168 and r['scale']==.000005
    lo,hi=[r['scale']*float(z[k]) for k in ['P_low','P_high']]
    m=(lo+hi)/2
    F=max(abs(lo),abs(hi))
    # Continuous optimum followed by comparison of both grid neighbours.
    t=-np.sign(m)*min(abs(m),F/3)*1000
    adjacent=np.unique(np.array([math.floor(t),math.ceil(t)])/1000)
    phi=lambda x:2*x*x+np.maximum((x+lo)**2,(x+hi)**2)
    closed=adjacent[best(phi(adjacent)*1e6,adjacent)]
    # Direct search. Beyond F all individual C endpoint magnitudes and the
    # opposing-account envelope are increasing on each ray.
    extent=math.ceil(F*1000)+2
    grid=np.arange(-extent,extent+1)/1000
    b,e=[np.array(r[k][:168]).reshape(1,7,24) for k in ('b','e')]
    assert np.all((b**2).mean(2)>0)
    changes=grid[:,None,None]*b
    A=np.mean((e+changes)**2,axis=2)
    B=np.mean((-e+changes)**2,axis=2)
    lower=np.mean((changes+lo*b)**2,axis=2)
    upper=np.mean((changes+hi*b)**2,axis=2)
    for rad in radii:
        archive=logged[day,rad]
        def stress(d):
            return d.mean(1)+((d.max(1)-d.min(1))/7 if rad=='1/7' else 0.)
        # The average is taken before the common market weights are stressed.
        mean_obj=np.maximum(stress((A+B+lower)/3),stress((A+B+upper)/3))
        max_obj=np.maximum.reduce([stress(leg) for leg in [A,B,lower,upper]])
        i,j=best(mean_obj,grid),best(max_obj,grid)
        assert grid[i]==closed and abs(i-extent)<extent and abs(j-extent)<extent
        check(grid[j],archive['P_q'])
        check(max_obj[j],archive['P_plan'])
        check(mean_obj[i],stress((2*np.mean(e*e,2)+phi(closed)*np.mean(b*b,2))/3)[0])
        for window,n in [('risk',r['n']),('sensitivity',24)]:
            item=dict(date=day,rho=rad,window=window,hours=n)
            for k,idx in [('mean',i),('max',j)]:
                q=grid[idx]
                vals=score(r,q,n)
                item.update({k+'_'+a:v for a,v in dict(q=q,plan_worst=max_obj[idx],
                            plan_average=mean_obj[idx],**vals).items()})
            check(item['max_worst'],archive['P_'+window])
            item['last_worst']=float(archive['L_'+window])
            obs.append(item)
assert len(obs)==1008
# Block means by summing each four-Wednesday block and its eligible count.
ix=np.array([(date.fromisoformat(t)-date(2022,1,5)).days//7 for t in days])
assert ix[-1]==255 and len(set(ix))==252
draw=np.random.default_rng(20261130).integers(0,253,(10000,64))
def block_sum(v):
    cal=np.zeros(256)
    cal[ix]=v
    sums=np.convolve(cal,np.ones(4),'valid')
    return sums[draw].sum(axis=1)
den=block_sum(np.ones(len(ix)))
def interval(v):
    return np.percentile(block_sum(v)/den,[2.5,97.5])
summary=[]
for rad in radii:
    for win in ['risk','sensitivity']:
        part=[t for t in obs if t['rho']==rad and t['window']==win]
        assert [t['date'] for t in part]==days
        vec=lambda k:np.array([t[k] for t in part])
        ref=refs[rad,win]
        for val,key in zip(interval(vec('max_worst')-vec('last_worst')),['ci_low','ci_high']):
            check(val,ref[key])
        new=vec('max_q')
        old=vec('mean_q')
        for metric in ['worst','average','A','B','C']:
            l=vec('mean_'+metric)
            h=vec('max_'+metric)
            d=h-l
            lo,hi=interval(d)
            less=int((d< -1e-8).sum())
            more=int((d>1e-8).sum())
            item=dict(rho=rad,window=win,metric=metric,n=len(d),mean_order_score=l.mean(),
                worst_order_score=h.mean(),difference=d.mean(),ci_low=lo,ci_high=hi,
                lower=less,ties=len(d)-less-more,higher=more,changed=int((new!=old).sum()),
                mean_zero=int((old==0).sum()),worst_zero=int((new==0).sum()),
                mean_turnover=np.mean(abs(old)),worst_turnover=np.mean(abs(new)))
            summary.append(item)
            if win=='risk' or metric in ['worst','average']:
                print(rad,win,metric,' '.join(f'{x:.3f}' for x in [l.mean(),h.mean(),d.mean(),lo,hi]),less,len(d)-less-more,more,item['changed'],item['mean_zero'],item['worst_zero'])
save('account_weeks.csv',obs)
save('account_summary.csv',summary)
