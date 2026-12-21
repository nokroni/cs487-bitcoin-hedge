"""Generate report exhibits and confirm matched comparisons. No new forecasts or optimization."""
from pathlib import Path
import csv,collections,math,json,gzip,statistics
root=Path(__file__).resolve().parent
g=root/'generated'
g.mkdir(exist_ok=True)
def rows(file):
    with (root/file).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def tex(name,data):
    lines=[' & '.join(str(x) for x in row)+r' \\' for row in data]
    (g/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
def signed(x,n=2):
    return '$'+format(float(x),'+'+f'.{n}f')+'$'
def plain(x,n=2):return format(float(x),','+f'.{n}f')
def ci(row):return '$['+plain(row['ci_low'])+r',\ '+plain(row['ci_high'])+']$'
def num(x):return float(x)
def q(x):return float(x)
F={r['date']:r for r in rows('baseline/forecasts.csv')}
weekly=rows('baseline/weekly.csv')
A={r['date']:r for r in weekly if r['design']=='one_eth' and r['rho']=='1/7'}
coverage={r['period']:r for r in rows('baseline/coverage.csv')}
P={(r['period'],r['design'],r['rho'],r['window'],r['from_rule'],r['to_rule']):r
    for r in rows('baseline/paired.csv')}
def get(y='all',design='one_eth',rho='1/7',window='risk',left='L',right='P'):
    return P[y,design,rho,window,left,right]
def change(r):return float(r['P_risk'])-float(r['L_risk'])
def switch(r):return q(r['P_q'])!=q(r['L_q'])
def addhit(f):return int(f['P_hit'])-int(f['L_hit'])
assert len(F)==len(A)==252
primary=get()
c=coverage['all']
assert [int(c[x]) for x in ['L_hit','P_hit','hit_higher','hit_lower','far_grew','far_shrank']]==[223,226,4,1,79,158]
assert all(float(f['P_pad'])<=float(f['L_pad']) for f in F.values())
assert [int(primary[x]) for x in ['changed','lower','ties','higher','larger_abs','smaller_abs']]==[28,14,224,14,13,15]
for z in [get(),get(window='sensitivity'),get(design='fixed_btc_value')]:
    assert int(z['changed'])==int(z['lower'])+int(z['higher'])
ct=collections.Counter()
for d,z in A.items():
    flag=(int(F[d]['L_hit']),int(F[d]['P_hit']))
    ct[flag,switch(z)]+=1
    if switch(z):
        assert float(F[d]['P_high'])<0 and float(F[d]['L_high'])<0
        assert (float(F[d]['net_far_change'])>0)==(q(z['P_q'])>q(z['L_q']))
assert [ct[k,True] for k in [(1,1),(0,0),(0,1),(1,0)]]==[27,1,0,0]
# Check the new comparison of thresholds from raw changes. One day's mass moves at 1/7.
panel={r['t'][:10]:r for r in json.loads(gzip.decompress((root/'data/panels.json.gz').read_bytes()))['crypto']['rows']}
def adverse(day):
    return (sum(day)-min(day)+max(day))/7
def curve(v):
    return adverse([statistics.fmean(v[i:i+24]) for i in range(0,168,24)])
checked=0;crossings=0
for date,f in F.items():
    if max(float(f['L_high']),float(f['P_high']))>=0:continue
    checked+=1
    r=panel[date];b=r['b'][:168];e=r['e'][:168]
    B=curve([x*x for x in b])
    def cutoff(k):
        y=(k+1)/1000
        H=max(curve([(y*bi+s*ei)**2 for bi,ei in zip(b,e)]) for s in [-1,1])
        return 200000*(k/1000+math.sqrt(H/B))
    lo,hi=sorted([-float(f[k+'_low']) for k in ('L','P')])
    # The floor implies T_x >= (2x+delta)/gamma, so this grid covers every possible switch.
    cuts=[cutoff(i) for i in range(math.ceil(hi/400)+2)]
    assert all(x<y for x,y in zip(cuts,cuts[1:]))
    count=sum(lo<=z<hi for z in cuts)
    assert count==round(abs(q(A[date]['L_q'])-q(A[date]['P_q']))*1000)
    for k in ('L','P'):
        assert sum(z<-float(f[k+'_low']) for z in cuts)==round(q(A[date][k+'_q'])*1000)
    crossings+=int(count>0)
assert crossings==28
assert sum(float(z['P_C'])<float(z['L_C']) and float(z['P_q'])>float(z['L_q']) for z in A.values())==13
assert sum(change(z)>0 and float(z['P_q'])>float(z['L_q']) for z in A.values())==11
assert sum(change(z)<0 and float(z['P_q'])<float(z['L_q']) for z in A.values())==12
assert not any(addhit(F[r['date']]) and switch(r) for r in weekly if r['design']=='one_eth')
mixed=sum(1 for r in weekly if r['design']=='fixed_btc_value' and r['rho']=='1/7' and addhit(F[r['date']]) and switch(r))
assert mixed==1
changes=[(d,change(z)) for d,z in A.items()]
dmax,vmax=max(changes,key=lambda x:abs(x[1]))
assert dmax=='2024-11-13'
loo=(sum(x[1] for x in changes)-vmax)/251
assert round(loo,2)==0.20
def row(label,k):
    dates=[d for d,x in F.items() if (int(x['L_hit']),int(x['P_hit']))==k]
    signs=[change(A[d]) for d in dates]
    return [label,len(dates),ct[k,False],ct[k,True],sum(x<0 for x in signs),sum(x>0 for x in signs)]
tex('matched_overlap',[row('Both cover',(1,1)),row('Neither covers',(0,0)),row('Only the pair covers',(0,1)),
                       row('Only the last count covers',(1,0)),['All weeks',252,224,28,14,14]])
annual=[]
for y in ['2022','2023','2024','2025','2026','all']:
    z=get(y);h=coverage[y]
    annual.append(['Overall' if y=='all' else y,z['n'],h['L_hit'],h['P_hit'],plain(z['old_mean']),plain(z['new_mean']),
                   signed(z['difference'],3) if int(z['changed']) else '0',z['lower'],z['higher']])
tex('matched_years',annual)
sweep=[]
for rho in ('0','1/14','1/7','2/7','3/7','6/7'):
    z=get(rho=rho)
    sweep.append(['$'+rho+'$',plain(z['old_mean']),plain(z['new_mean']),signed(z['difference']),ci(z),z['changed'],z['lower'],z['higher']])
tex('matched_grid',sweep)
point={r['date']:r for r in rows('data/weekly.csv') if r['design']=='one_eth' and r['rho']=='1/7' and r['method']=='expanded'}
examples=[]
for key,label in [('2025-04-02','Apr 2, 2025'),('2024-11-13','Nov 13, 2024'),('2025-10-08','Oct 8, 2025'),('2026-01-21','Jan 21, 2026')]:
    f=F[key];z=A[key]
    cut=point[key]['last_cutoff' if q(z['P_q'])>=q(z['L_q']) else 'next_cutoff']
    A1,A2=-num(f['L_low']),-num(f['P_low'])
    if switch(z):assert min(A1,A2)<=num(cut)<max(A1,A2)
    examples.append([label,plain(A1),plain(A2),plain(cut),plain(z['L_q'],3),plain(z['P_q'],3),
                     signed(change(z)) if switch(z) else '0.00'])
tex('matched_examples',examples)
steps=[]
for label,z in [('Reduce padding only',get(right='D')),('Then add ridge',get(left='D')),('Combined change',primary)]:
    steps.append([label,z['changed'],z['lower'],z['higher'],signed(z['difference'],3),ci(z)])
tex('matched_steps',steps)
cancelled=sum(q(r['L_q'])==q(r['P_q'])!=q(r['D_q']) for r in A.values())
assert cancelled==8
assert sum(q(z['L_q'])!=q(z['D_q'])!=q(z['P_q']) for z in A.values())==9
january=[]
for key in ['2025-01-08','2025-01-15']:
    assert not switch(A[key]) and F[key]['L_hit']==F[key]['P_hit']=='1'
    january.append(dict(day=key,last_pad=F[key]['L_pad'],trade=A[key]['P_q']))
controls=rows('generated/one_end.csv')
extra=[r['day'] for r in controls if r['rho']=='1/7' and r['both_hit']=='1' and r['adverse_hit']=='0']
assert len(extra)==102
cross=[d for d in extra if num(F[d]['P_low'])*num(F[d]['P_high'])<0]
assert cross==['2023-03-01','2026-11-25'] and all(q(A[s]['P_q'])==0 for s in cross)
facts=dict(retrospective=True,both_short_threshold_checks=checked,tick_crossings=crossings,
           coverage_changed_dates=[d for d,f in F.items() if addhit(f)],
           trade_changed_dates=[d for d,z in A.items() if switch(z)],
           intersection_count=0,active_change_same_sign=28,intermediate_changes_cancelled=cancelled,
           fixed_btc_intersection_count=mixed,largest_absolute_risk_difference_date=dmax,
           largest_difference=vmax,mean_omitting_that_date=loo,january=january,
           additional_near_coverage_same_sign=100,additional_near_coverage_crossing=cross)
(g/'matched_checks.json').write_text(json.dumps(facts,indent=2)+'\n',encoding='utf8',newline='\n')
print('Verified 252 weeks, four coverage transitions, all matched exhibits and examples.')
