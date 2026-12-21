"""Verify the archived panel, itemize A/B/C and generate the paper's tables. Only Python standard library."""
import csv, json, gzip, hashlib, math, statistics
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent
folder=root/'data'
out=root/'generated'
out.mkdir(exist_ok=True)
manifest=json.loads((folder/'snapshot.json').read_bytes())['sha256']
for p in folder.iterdir():
    if p.name!='snapshot.json':
        assert hashlib.sha256(p.read_bytes()).hexdigest()==next(v for k,v in manifest.items() if Path(k).name==p.name)
def read(name):
    with (folder/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def table(file,rows):
    (out/(file+'.tex')).write_text('\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)+'\n',encoding='utf8')
def csvout(file,rows):
    with (out/(file+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def check(x,y):assert math.isclose(float(x),float(y),rel_tol=1e-11,abs_tol=1e-8),(x,y)
def num(x):return f'{float(x):,.2f}'
def pm(x):return '$'+f'{float(x):+.2f}'+'$'
def avg(z):return statistics.fmean(z)
rhos=('0','1/14','1/7','2/7','3/7','6/7')
methods=('last','weekly','joint','expanded')
labels=['Last published','Weekly ridge','Forecast pair','Calibrated interval']
results=read('weekly')
M={(z['design'],z['period'],z['window'],z['method'],z['rho']):z for z in read('means')}
W={(z['date'],z['method'],z['rho']):z for z in results if z['design']=='one_eth'}
data={z['t'][:10]:z for z in json.loads(gzip.decompress((folder/'panels.json.gz').read_bytes()))['crypto']['rows'] if z['t']>='2022'}
assert len(data)==252
fore={r['date']:r for r in read('forecasts') if r['asset']=='crypto'}
C={z['period']:z for z in read('coverage') if z['asset']=='crypto'}
def mean(design,m,r,period='all',window='risk'):return float(M[design,period,window,m,r]['mean'])
def grid(design,scale):
    return [[l]+[f'{mean(design,m,r)/scale:,.2f}' for r in rhos] for l,m in zip(labels,methods)]
rows=[];bounds=[];same=Counter();agreed=Counter();endpoint_rows=[]
controls=[];bridge=[];summary=Counter()
for day,z in data.items():
    h=z['pre']
    b,e=z['b'],z['e']
    assert h==168 and len(e)==len(b)==h+z['n']
    Y=z['actual']
    blocks=[list(zip(b[j:j+24],e[j:j+24])) for j in range(0,168,24)]
    db,de=b[h:],e[h:]
    def moments(pairs):
        return [avg(u**2 for u,v in pairs),avg(v**2 for u,v in pairs),avg(u*v for u,v in pairs)]
    profile=list(map(moments,blocks))
    def stress(loss,r):
        s=sorted(loss);k=rhos.index(r);a=[0,.5,1,2,3,6][k]
        n=int(a)
        return (sum(s)+sum(s[-1]-v for v in s[:n])+(a-n)*(s[-1]-s[n]))/7
    def risk(q):
        return [avg((v+q*u)**2 for u,v in zip(db,de)),avg((-v+q*u)**2 for u,v in zip(db,de)),avg(((q+Y/200000)*u)**2 for u in db)]
    def covered(row):return float(row['low'])<=Y<=float(row['high'])
    def plan(q,lo,hi,r):
        scores=[stress([E+q*q*B+2*sig*q*K for B,E,K in profile],r) for sig in (1,-1)]
        V=stress([B for B,E,K in profile],r)
        return max(*scores,V*max((q+lo)**2,(q+hi)**2))
    for rho in rhos:
        for tag in ('joint','expanded'):
            rec=W[day,tag,rho]
            q=float(rec['order'])
            lo,hi=[float(rec[k])/200000 for k in ('low','high')]
            check(rec['plan'],plan(q,lo,hi,rho))
            check(rec['risk'],max(risk(q)))
            # For a single far endpoint the objective is convex in q. Check both neighbors and the tie rule.
            F=max([lo,hi],key=abs)
            center=plan(q,F,F,rho)
            for adjacent in [q-.001,q+.001]:
                assert plan(adjacent,F,F,rho)>center
            agreed[tag]+=1
            if lo*hi>=0:same[tag]+=1
            endpoint_rows.append(dict(date=day,method=tag,rho=rho,exposure_low=lo,exposure_high=hi,
                c_far=F,sign_crossing=int(lo*hi<0),order=q,nearest_midpoint_ticks=rec['midpoint_ticks'],
                far_order_given_neighbor_check=q,plan_full=rec['plan'],plan_far_at_optimum=center))
        row=W[day,'expanded',rho]
        # Additional diagnostic. Expand just the end farther from zero, leaving
        # the other end of the forecast pair untouched. All inputs predate Y.
        orig=W[day,'joint',rho]
        l,u=float(orig['low']),float(orig['high'])
        L,U=float(row['low']),float(row['high'])
        assert abs(l)!=abs(u) and (abs(l)>abs(u))==(abs(L)>abs(U))
        a1,a2=(L,u) if abs(l)>abs(u) else (l,U)
        assert L<=a1<=l<=u<=a2<=U
        q1=float(row['order'])
        score=lambda qty:plan(qty,a1/200000,a2/200000,rho)
        assert min(score(q1-.001),score(q1+.001))>score(q1)
        check(score(q1),row['plan'])
        controls.append(dict(day=day,rho=rho,low=a1,high=a2,label=Y,pair_hit=int(covered(orig)),
                      adverse_hit=int(a1<=Y<=a2),both_hit=int(covered(row)),order_btc=q1,
                      plan_one_end=score(q1),plan_both=row['plan'],realized_risk=row['risk']))
        bounds.append(dict(day=day,rho=rho,covered=int(covered(row)),plan=row['plan'],realized=row['risk'],
                           excess=int(float(row['risk'])>float(row['plan']))))
    a,big=[W[day,k,'1/7'] for k in ['joint','expanded']]
    q,u=[float(k['order']) for k in (a,big)]
    lo,hi=[float(big[k])/200000 for k in ('low','high')]
    old,new=risk(q),risk(u)
    prior=plan(q,lo,hi,'1/7');after=plan(u,lo,hi,'1/7')
    oldmax,newmax=max(old),max(new)
    B,E,K=moments(list(zip(db,de)))
    cutoff=''
    if q!=u:
        assert q*u>=0 and abs(q)<abs(u) and after<prior and new[2]<old[2]
        cutoff=200000*(abs(q)+math.sqrt(max(new[:2])/B))
        # Retrospective decomposition. Hold the two orders fixed and replace only the count.
        old_y=plan(q,Y/200000,Y/200000,'1/7')
        new_y=plan(u,Y/200000,Y/200000,'1/7')
        bp=float(big['B_rho'])
        hy=float(big['H_chosen'])
        bound=200000*(abs(q)+math.sqrt(hy/bp))
        directional=-math.copysign(1,u)*Y
        assert (directional>bound)==(new_y<old_y) and old_y!=new_y and oldmax!=newmax
        bridge.append(dict(day=day,pair_q=q,wider_q=u,opposing_contracts=directional,old_planning_Y=old_y,
             new_planning_Y=new_y,change_planning_Y=new_y-old_y,planning_threshold=bound,
             realized_threshold=cutoff,realized_change=newmax-oldmax))
        summary[new_y<old_y,newmax<oldmax]+=1
        assert (-math.copysign(1,u)*Y>cutoff)==(newmax<oldmax)
    rows.append(dict(day=day,count=Y,hours=z['n'],pair_q=q,calibrated_q=u,changed=int(q!=u),covered=int(covered(big)),
            pair_on_wide=prior,wide_on_wide=after,pair_A=old[0],pair_B=old[1],pair_C=old[2],cal_A=new[0],cal_B=new[1],
            cal_C=new[2],old_worst=a['risk_worst'],new_worst=big['risk_worst'],before=oldmax,after=newmax,
            difference=newmax-oldmax,cutoff=cutoff,zero_trade=max(risk(0)),future_B=B,future_E=E,future_K=K))
csvout('endpoint_tests',endpoint_rows)
assert same==Counter(joint=1488,expanded=1476)
assert all(z['order']==0 for z in endpoint_rows if z['sign_crossing'])
assert len({z['date'] for z in endpoint_rows if z['sign_crossing']})==6
def commas(x):return f'{x:,}'
table('equivalence',[[label,commas(same[key]),commas(agreed[key]-same[key]),commas(agreed[key]),0]
    for label,key in [('Forecast pair','joint'),('Calibrated interval','expanded')]]+
    [['Both ranges',commas(sum(same.values())),commas(sum(agreed.values())-sum(same.values())),commas(sum(agreed.values())),0]])
csvout('client_scores',rows);csvout('stress_check',bounds)
csvout('one_end',controls);csvout('published_count',bridge)
# Decompose the first extension at fixed stress. The one-ended and full orders
# were matched above by checking optimality on both sides of the shared tick.
first={z['day']:z for z in controls if z['rho']=='1/7'}
assert len(first)==len(rows)==252
outcomes=Counter()
for v in rows:
    z=first[v['day']]
    assert z['pair_hit']<=z['adverse_hit']<=z['both_hit']
    check(z['order_btc'],v['calibrated_q'])
    check(z['realized_risk'],v['after'])
    gain=z['adverse_hit']-z['pair_hit']
    assert (v['difference']!=0)==bool(v['changed'])
    outcome='same' if not v['changed'] else ('lower' if v['difference']<0 else 'higher')
    outcomes[gain,outcome]+=1
def report_row(label,values):
    same,lower,higher=values
    return [label,same+lower+higher,same,lower+higher,lower,higher]
by_coverage=[[outcomes[gain,sign] for sign in ('same','lower','higher')] for gain in (1,0)]
table('coverage_value',[report_row('Newly covered',by_coverage[0]),
                        report_row('Coverage unchanged',by_coverage[1]),
                        report_row('All weeks',list(map(sum,zip(*by_coverage))))])
for r in rhos:
    assert [sum(z[k] for z in controls if z['rho']==r) for k in ('pair_hit','adverse_hit','both_hit')]==[10,124,226]
assert summary==Counter({(False,False):81,(False,True):26,(True,True):15,(True,False):7})
table('bridge',[[v['day'].replace('2025-01-','Jan ').replace('Jan 08','Jan 8'),num(v['old_planning_Y']),
    num(v['new_planning_Y']),pm(v['change_planning_Y']),num(v['planning_threshold']),num(v['realized_threshold']),
    f"{v['opposing_contracts']:,.0f}"] for v in bridge if v['day'] in ['2025-01-08','2025-01-15']])
print('Hit counts at all radii, in order, 10 124 226. Diagnostic signs',summary)
chg=[v for v in rows if v['changed']]
assert len(chg)==129
win=lambda v:v['difference']<0
p=Counter((v['old_worst'],v['new_worst'],win(v)) for v in chg)
assert all(v['new_worst']=='A' for v in chg if not win(v))
assert sum(v['covered'] for v in chg)==115
assert sum(v['covered'] for v in chg if win(v))==37
assert sum(win(v) for v in chg)==41
stat={k:avg(v[k] for v in rows) for k in ('zero_trade','before','after','pair_C','cal_C','pair_on_wide','wide_on_wide','difference')}
for key,method in [('before','joint'),('after','expanded')]:check(stat[key],mean('one_eth',method,'1/7'))
excess=[sum(v['covered']*v['excess'] for v in bounds if v['rho']==r) for r in rhos]
assert excess==[128,105,91,71,56,45]
stat.update(covered_exceedances=excess,far_endpoint_matches=agreed,same_sign=same,changed_by_worst_group={str(k):v for k,v in p.items()})
stat.update(adverse_end_coverage=124,full_coverage=226,identical_orders_one_end=len(controls),
    actual_count_planning_vs_realized={str(k):v for k,v in summary.items()})
(out/'diagnostics.json').write_text(json.dumps(stat,indent=2)+'\n')
print(stat)
table('grid',grid('one_eth',1)+[[r'Covered weeks over planning score']+excess])
table('equity',grid('equity',1000))
table('fixed',grid('fixed_btc_value',1)[2:])
examples=[]
for d,lab in [('2025-01-08','Jan 8'),('2025-01-15','Jan 15')]:
    v=next(r for r in rows if r['day']==d)
    for k,rule,order,plan_key,risk_key in [('pair','Pair','pair_q','pair_on_wide','before'),('cal','Calibrated','calibrated_q','wide_on_wide','after')]:
        scores=[v[k+'_'+c] for c in 'ABC']
        examples.append([lab,rule,'$+'+f"{v[order]:.3f}"+'$',num(v[plan_key])]+[(r'\textbf{'+num(x)+'}') if x==max(scores) else num(x) for x in scores]+[num(v[risk_key])])
table('examples',examples)
paired=read('paired')
def get(period,method,rho,contrast,d='one_eth',h='risk'):
    return next(z for z in paired if z['design']==d and z['period']==period and z['window']==h and z['method']==method and z['rho']==rho and z['contrast']==contrast)
def ci(z):
    if not z['ci_low']:return 'All ties'
    return '$['+num(z['ci_low'])+',\\ '+num(z['ci_high'])+']$'
contrasts=[]
for label,method,rho,ref in [('Market shift with pair','joint','1/7','market'),('Widen with equal weights','expanded','0','widen'),('Widen at $1/7$','expanded','1/7','widen'),('Both changes vs. pair at zero','expanded','1/7','reference')]:
    z=get('all',method,rho,ref)
    contrasts.append([label,pm(z['difference']),ci(z),z['lower'],z['ties'],z['higher']])
table('contrasts',contrasts)
annual=[]
for period in ['2022','2023','2024','2025','2026','all']:
    c=C[period];z=get(period,'expanded','1/7','widen')
    annual.append(['Overall' if period=='all' else period,c['n'],c['pair_hits'],c['expanded_hits'],num(mean('one_eth','joint','1/7',period)),num(z['mean']),pm(z['difference']) if z['changed']!='0' else '0.00',z['lower'],z['higher']])
table('annual',annual)
extra=[]
for d,h,label in [('one_eth','sensitivity','First 24 hours'),('fixed_btc_value','risk','Fixed BTC value'),('equity','risk','Equities to release'),('equity','sensitivity','Equities to Wednesday')]:
    z=get('all','expanded','1/7','widen',d,h)
    scale=1000 if d=='equity' else 1
    extra.append([label,z['n']]+[num(mean(d,m,r,'all',h)/scale) for m,r in [('joint','0'),('joint','1/7'),('expanded','1/7')]]+[pm(float(z['difference'])/scale),'$['+num(float(z['ci_low'])/scale)+',\\ '+num(float(z['ci_high'])/scale)+']$'])
table('sensitivity',extra)
