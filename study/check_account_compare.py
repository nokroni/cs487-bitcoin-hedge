"""Independently verify the direct course comparison from the hourly tape.
Uses all vertices for stress 1/7, convex first differences to find both
orders on the uncapped integer grid and realized second moments to score.
"""
import csv, gzip, json, math, sys, hashlib
from collections import Counter
from datetime import date
from pathlib import Path
import numpy as np

if not __debug__:
    raise SystemExit("Use assertions.")
src=Path(sys.argv[1])
dest=Path(sys.argv[2])
def rows(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def equal(x,y):
    assert math.isclose(x,float(y),rel_tol=1e-10,abs_tol=1e-7),(x,y)
def record(t,k,x):
    equal(x,t[k])
F={t['date']:t for t in rows(src/'baseline/forecasts.csv')}
T={t['t'][:10]:t for t in json.loads(gzip.decompress((src/'data/panels.json.gz').read_bytes()))['crypto']['rows'] if t['t'][:4]>='2022'}
U={(x['date'],x['window'],x['rho']):x for x in rows(dest/'account_weeks.csv')}
logged={(x['date'],x['rho']):x for x in rows(src/'baseline/weekly.csv') if x['design']=='one_eth' and x['rho'] in ('0','1/7')}
dts=sorted(T)
assert len(U)==1008 and len(logged)==504 and len(dts)==252
W={'0':np.ones((1,7))/7,'1/7':np.stack([(np.ones(7)+u-v)/7 for u in np.eye(7) for v in np.eye(7) if not np.array_equal(u,v)])}
# All our piecewise-quadratic objectives are convex, so a grid minimizer
# occurs when successive improvements stop. Check both signs. Start at zero.
def descend(cost):
    c=cost(0)
    def decreasing(before,after):
        return after<before and not math.isclose(before,after,abs_tol=1e-10,rel_tol=1e-13)
    give=[(s,cost(s/1000)) for s in [-1,1] if decreasing(c,cost(s/1000))]
    if not give:return 0.
    assert len(give)==1
    step,cur=give[0]
    tick=step
    while decreasing(cur,nxt:=cost((tick+step)/1000)):
        cur=nxt
        tick+=step
    return tick/1000

def moments(b,e):
    return np.stack([b*b,e*e,b*e],axis=0).mean(axis=-1)
def realize(s,q,c):
    b,e,k=s
    a=e+2*k*q+b*q*q
    d=e-2*k*q+b*q*q
    u=b*(c+q)**2
    return dict(A=a,B=d,C=u,worst=max(a,d,u),average=(a+d+u)/3)

jan=[]
nobs=0
neq=0
for dt in dts:
    t=T[dt]
    lo,hi=[float(F[dt][name])/200000 for name in ['P_low','P_high']]
    c=t['actual']/200000
    b=np.asarray(t['b'],float)
    e=np.asarray(t['e'],float)
    pre=moments(b[:168].reshape(7,24),e[:168].reshape(7,24))
    for rad,weights in W.items():
        B,E,K=pre@weights.T
        assert min(B)>0
        def average(q):
            return np.max(2*E+B*(2*q*q+max(abs(q+lo),abs(q+hi))**2))/3
        def worst(q):
            return max(np.max(E+q*q*B+2*abs(q*K)),max(B)*max(abs(q+lo),abs(q+hi))**2)
        u,v=descend(average),descend(worst)
        if dt=='2025-01-08' and rad=='1/7':
            assert hi<0 and u==.037 and v==.032
            for q in (.031,.032,.033,.036,.037,.038):
                c_far=max(abs(q+lo),abs(q+hi))
                ra=float(max(E+B*q**2+2*q*K))
                rb=float(max(E+B*q**2-2*q*K))
                rc=float(max(B)*c_far**2)
                threshold=200000*(q-.001+math.sqrt(max(ra,rb)/max(B)))
                equal(max(ra,rb,rc),worst(q))
                jan.append(dict(q=q,A=ra,B=rb,C=rc,plan_worst=float(worst(q)),
                    plan_average=float(average(q)),tick_threshold_shorts=threshold))
            assert jan[1]['tick_threshold_shorts'] < -200000*lo <= jan[2]['tick_threshold_shorts']
            assert jan[1]['C']>jan[1]['A'] and jan[2]['A']>jan[1]['C']
            assert jan[1]['plan_worst']<min(z['plan_worst'] for z in jan if z['q']!=v)
            assert jan[4]['plan_average']<min(z['plan_average'] for z in jan if z['q']!=u)
        nobs+=2
        assert average(u)<=average(v)+1e-8 and worst(v)<=worst(u)+1e-8
        if rad=='0':saved=u
        else:
            assert u==saved
            neq+=1
        for win,n in [('risk',t['n']),('sensitivity',24)]:
            realized=moments(b[168:168+n],e[168:168+n])
            y=U[dt,win,rad]
            base=logged[dt,rad]
            equal(v,base['P_q'])
            equal(realize(realized,v,c)['worst'],base['P_'+win])
            equal(float(y['last_worst']),base['L_'+win])
            record(y,'hours',n)
            for kind,q in [('mean',u),('max',v)]:
                record(y,kind+'_q',q)
                record(y,kind+'_plan_average',average(q))
                record(y,kind+'_plan_worst',worst(q))
                for key,score in realize(realized,q,c).items():
                    record(y,kind+'_'+key,score)

# Independent calendar weights instead of block sums. Pairing and the
# availability mask are preserved for all 10,000 resamples.
pos=np.array([(date.fromisoformat(t)-date(2022,1,5)).days//7 for t in dts])
rng=np.random.default_rng(20261130)
draws=rng.integers(0,253,(10000,64))
freq=np.zeros((len(draws),256))
for j in range(4):np.add.at(freq,(np.arange(len(draws))[:,None],draws+j),1)
count=freq[:,pos]
prob=count/count.sum(axis=1)[:,None]
def checker(row,left,right):
    d=right-left
    record(row,'difference',d.mean())
    record(row,'lower',(d< -1e-8).sum())
    record(row,'higher',(d>1e-8).sum())
    record(row,'ties',(abs(d)<=1e-8).sum())
    lo,hi=np.percentile(prob@d,[2.5,97.5])
    record(row,'ci_low',lo)
    record(row,'ci_high',hi)
checks=Counter()
for x in rows(dest/'account_summary.csv'):
    side=lambda p:np.array([float(U[t,x['window'],x['rho']][p+'_'+x['metric']]) for t in dts])
    a1,a2=side('mean'),side('max')
    record(x,'mean_order_score',a1.mean())
    record(x,'worst_order_score',a2.mean())
    checker(x,a1,a2)
    qbar=np.asarray([float(U[t,x['window'],x['rho']]['mean_q']) for t in dts])
    qmax=np.asarray([float(U[t,x['window'],x['rho']]['max_q']) for t in dts])
    record(x,'changed',(qbar!=qmax).sum())
    record(x,'mean_zero',(qbar==0).sum())
    record(x,'worst_zero',(qmax==0).sum())
    record(x,'mean_turnover',np.abs(qbar).mean())
    record(x,'worst_turnover',np.abs(qmax).mean())
    checks['account_comparisons']+=1
assert checks['account_comparisons']==20 and nobs==1008 and neq==252
out=dict(orders_checked=nobs,dates_equal_account_order_invariant=neq,windows=2,
         market_weights_at_primary=len(W['1/7']),verification=dict(checks))
subsets=[]
for name in ['all','max_trades','max_zero','both_trade','2022','2023','2024','2025','2026']:
    a=[U[t,'risk','1/7'] for t in dts]
    if name.isdigit():a=[v for v in a if v['date'].startswith(name)]
    if name=='max_trades':a=[v for v in a if float(v['max_q'])!=0]
    if name=='max_zero':a=[v for v in a if float(v['max_q'])==0]
    if name=='both_trade':a=[v for v in a if float(v['max_q'])!=0 and float(v['mean_q'])!=0]
    for metric in ['worst','average']:
        s1,s2=[np.array([float(v[f'{k}_{metric}']) for v in a]) for k in ['mean','max']]
        d=s2-s1
        subsets.append(dict(subset=name,metric=metric,n=len(a),average_rule=float(s1.mean()),worst_rule=float(s2.mean()),
            delta=float(d.mean()),lower=int((d< -1e-8).sum()),ties=int((abs(d)<=1e-8).sum()),higher=int((d>1e-8).sum())))
out['descriptive_subgroups']=subsets
assert len(jan)==6
out['january_8_planning']=jan
out['weekly_client_scores_checked']=3*nobs*2
out['source_inputs']={f:hashlib.sha256((src/f).read_bytes()).hexdigest() for f in
    ['data/panels.json.gz','baseline/forecasts.csv','baseline/weekly.csv','baseline/paired.csv']}
out['replay_results']={f:hashlib.sha256((dest/f).read_bytes()).hexdigest() for f in
    ['account_summary.csv','account_weeks.csv']}
print('Verified orders',nobs,'scores',3*nobs*2,'paired intervals',checks['account_comparisons'])
with (dest/'account_verification.json').open('x',encoding='utf8') as f:
    json.dump(out,f,indent=2)
    f.write('\n')
