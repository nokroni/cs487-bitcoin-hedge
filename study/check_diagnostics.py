"""Independent verification of the diagnostic tables using signed grids and unexpanded hourly paths."""
from pathlib import Path
import gzip,json,math,csv,itertools
from collections import Counter
import numpy as np
p=Path(__file__).resolve().parent
def read(path):
    with (p/path).open(encoding='utf8') as f:return list(csv.DictReader(f))
def check(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-7),(a,b)
def directions(mass):
    if not mass:return np.ones((1,7))/7
    events=[]
    for j in range(7):
        for donors in itertools.combinations([k for k in range(7) if k!=j],math.ceil(mass)):
            w=np.full(7,1.)
            w[j]+=mass
            for k in donors:w[k]-=min(mass,1)
            events.append(w/7)
    return np.array(events)
mat={k:directions(v) for k,v in zip(('0','1/14','1/7','2/7','3/7','6/7'),(0,.5,1,2,3,6))}
raw=json.loads(gzip.decompress((p/'data/panels.json.gz').read_bytes()))
F={z['date']:z for z in read('data/forecasts.csv') if z['asset']=='crypto'}
org={(v['date'],v['method'],v['rho']):v for v in read('data/weekly.csv') if v['design']=='one_eth'}
one={(v['day'],v['rho']):v for v in read('generated/one_end.csv')}
cases={v['day']:v for v in read('generated/published_count.csv')}
all_scores={v['day']:v for v in read('generated/client_scores.csv')}
n=0;counter=Counter();hits=Counter();status=Counter();classification=Counter()
coverage_outcomes=Counter()
for r in raw['crypto']['rows']:
    d=r['t'][:10]
    if d<'2022':continue
    f=F[d];lo,hi=sorted([float(f['last']),float(f['weekly'])]);off=float(f['pad']);Y=r['actual']
    # Move just one endpoint chosen by the pair midpoint.
    L,U=lo-off,hi+off
    a,b=(L,hi) if lo+hi<0 else (lo,U)
    hits['pair']+=int(lo<=Y<=hi);hits['adverse']+=int(a<=Y<=b);hits['wider']+=int(L<=Y<=U)
    pre=np.asarray(list(zip(r['b'][:168],r['e'][:168]))).reshape(7,24,2)
    D,E=pre[:,:,0],pre[:,:,1]
    db=np.array(r['b'][168:]);de=np.array(r['e'][168:])
    def scores(q):
        return np.array([np.mean((de+q*db)**2),np.mean((q*db-de)**2),np.mean(((q+Y/200000)*db)**2)])
    limit=int(math.ceil(max(abs(L),abs(U))/200))+2
    grid=np.arange(-limit,limit+1)/1000
    A=np.mean((E+grid[:,None,None]*D)**2,axis=-1)
    B=np.mean((grid[:,None,None]*D-E)**2,axis=-1)
    C=np.mean(D**2,axis=1)
    for rho,W in mat.items():
        V=max(W@C)
        H=np.maximum(np.max(A@W.T,axis=1),np.max(B@W.T,axis=1))
        def optimum(l,u):
            g=np.maximum.reduce([H,V*(grid+l/200000)**2,V*(grid+u/200000)**2])
            j=np.argmin(g)
            assert (g==g[j]).sum()==1
            return grid[j],g[j]
        for tag,l,h in [('joint',lo,hi),('expanded',L,U)]:
            v=org[d,tag,rho];x,loss=optimum(l,h)
            check(x,v['order']);check(loss,v['plan'])
            far=max([l,h],key=abs)
            xfar,farplan=optimum(far,far)
            check(xfar,x)
            midpoint=abs(l+h)/400000
            M=max(0,math.ceil(midpoint*1000-0.5))/1000
            check(abs(x),min(abs(xfar),M))
            if l*h>=0:
                # Pointwise equality at every enumerated signed tick, not just at the optimum.
                both=np.maximum.reduce([H,V*(grid+l/200000)**2,V*(grid+h/200000)**2])
                simple=np.maximum(H,V*(grid+far/200000)**2)
                np.testing.assert_allclose(both,simple,rtol=1e-12,atol=1e-8)
                classification['same_side']+=1
            else:
                assert x==0 and xfar==0
                classification['crossing_zero_no_trade']+=1
            counter['far_only_checks']+=1
            if tag=='expanded':
                if L<=Y<=U and max(scores(x))>loss:status[rho]+=1
                t,plan=optimum(a,b)
                check(t,x);check(plan,one[d,rho]['plan_one_end']);check(plan,loss)
                counter['one_end_checks']+=1
    q,u=[float(org[d,k,'1/7']['order']) for k in ('joint','expanded')]
    # Independently score the one-ended order and group weeks by new coverage.
    t=float(one[d,'1/7']['order_btc'])
    check(t,u)
    gain=int(a<=Y<=b)-int(lo<=Y<=hi)
    assert gain in (0,1)
    delta=max(scores(t))-max(scores(q))
    assert (t==q)==(delta==0)
    coverage_outcomes[gain,'same' if delta==0 else ('lower' if delta<0 else 'higher')]+=1
    for qty,name in [(q,'pair'),(u,'cal')]:
        for key,number in zip('ABC',scores(qty)):check(all_scores[d][name+'_'+key],number)
    if q==u:continue
    counter['changes']+=1
    assert scores(u)[2]<scores(q)[2]
    assert (max(scores(q))>max(scores(u)))==(float(all_scores[d]['difference'])<0)
    def truecount(qty):
        curves=[np.mean(v**2,axis=1) for v in (E+qty*D,-E+qty*D,(qty+Y/200000)*D)]
        return np.max(mat['1/7']@np.array(curves).T)
    check(truecount(q),cases[d]['old_planning_Y']);check(truecount(u),cases[d]['new_planning_Y'])
    counter['direction_reversals']+=int((truecount(q)>truecount(u))!=(max(scores(q))>max(scores(u))))
assert hits==Counter(pair=10,adverse=124,wider=226)
assert coverage_outcomes==Counter({(1,'same'):62,(1,'lower'):22,(1,'higher'):30,
                                  (0,'same'):61,(0,'lower'):19,(0,'higher'):58})
ct=(p/'generated/coverage_value.tex').read_text().splitlines()
assert [[int(s) for s in row.rstrip(' \\').split('&')[1:]] for row in ct]==[
    [114,62,52,22,30],[138,61,77,19,58],[252,123,129,41,88]]
assert counter==Counter(one_end_checks=1512,far_only_checks=3024,changes=129,direction_reversals=33)
assert [status[k] for k in mat]==[128,105,91,71,56,45]
assert classification==Counter(same_side=2964,crossing_zero_no_trade=60)
for tag,expected in [('joint',56),('expanded',70)]:
    assert sum(float(org[d,tag,'0']['order'])!=float(org[d,tag,'1/7']['order']) for d in all_scores)==expected
# Synthetic exact arithmetic fixtures. Half-tick endpoints permit both midpoint and order ties.
# x is in whole ticks, endpoints l/2 and u/2. Account H is multiplied by four.
def toy(l,u,A,D):
    def val(q):return max(A+4*q*q+D*abs(q),(2*q+l)**2,(2*q+u)**2)
    return min(range(-20,21),key=lambda q:(val(q),abs(q)))
assert toy(-10,6,4,0)==1 and toy(-10,-10,4,0)==2
# Whole-tick example from Proposition 2. Verify the two minimizers as a set.
def minimizers(hi):
    costs={q:max(1+q*q,(q-5)**2,(q+hi)**2) for q in range(-20,21)}
    score=min(costs.values())
    return score,[q for q,z in costs.items() if z==score]
assert minimizers(-5)==(9,[2]) and minimizers(2)==(16,[1,2]) and minimizers(3)==(16,[1])
assert toy(-10,4,4,0)==1
# Fixed-order iff test, including asymmetric risk curves and a failing floor.
# Ticks -8,...,8 contain 0 and -q for every q here. No symmetry is assumed.
floor_tests=0
for q in range(-8,9):
    for B in [0,1,3]:
        for H in [0,B*q*q,max(0,B*q*q-1),B*q*q+1,(q+3)**2]:
            ok=True
            for left in range(-8,9):
                for right in range(left,9):
                    if left*right<0:continue
                    far=max((left,right),key=abs)
                    full=max(H,max(B*(q+c)**2 for c in range(left,right+1)))
                    simple=max(H,B*(q+far)**2)
                    ok=ok and full==simple
                    floor_tests+=1
            assert ok==(H>=B*q*q)
            assert (max(H,B*q*q)==H)==ok  # interval between -q and 0
# The floor holds for unequal opposing amounts. The midpoint rule need not hold.
def asymmetric(q):return max((q+3)**2,(q-1)**2,(q+1)**2)
assert asymmetric(0)==9 and asymmetric(-1)==4
assert min(range(-20,21),key=lambda q:(asymmetric(q),abs(q)))==-1
for u,v in [(1,2),(3,1),(2,2)]:
    for q,b,e in itertools.product(range(-4,5),repeat=3):
        A,B=(u*e+q*b)**2,(-v*e+q*b)**2
        assert v*A+u*B==(u+v)*((q*b)**2+u*v*e**2)
        assert max(A,B)>=(q*b)**2
tests=0
for l in range(-20,21):
    for u in range(l,21):
        for A,D in [(0,0),(4,0),(4,4),(16,16),(40,8)]:
            f=max([l,u],key=abs)
            xf=abs(toy(f,f,A,D))
            midpoint_tick=(abs(l+u)+1)//4
            obs=toy(l,u,A,D)
            expected=(-1 if l+u>0 else 1)*min(xf,midpoint_tick)
            assert obs==expected,(l,u,A,D,obs,expected)
            tests+=1
receipt=dict(checks=counter,count_coverage=hits,planning_exceedances=status,
        first_extension_by_coverage={str(k):n for k,n in sorted(coverage_outcomes.items())},
        floor_comparisons=floor_tests,unequal_and_equal_hedge_checks=3*9**3,
        tie_case={'minimum':16,'minimizers':[1,2],'selected':1},
        asymmetric_case={'midpoint':0,'zero_score':9,'selected':-1,'minimum':4},
        observed_endpoint_classification=classification,synthetic_tick_checks=tests)
print(receipt)
(p/'generated/checks.json').write_text(json.dumps(receipt,indent=2)+'\n')
