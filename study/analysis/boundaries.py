"""Analytic market-radius breakpoints and the realized-risk threshold. No radius search or fitting."""
from pathlib import Path
from collections import Counter
import csv,json,gzip,argparse,math
import numpy as np
ROOT=Path(__file__).resolve().parent

def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def knots(blocks):
    z=np.sort(blocks,axis=-1)
    y=np.repeat(z.sum(-1,keepdims=True),7,axis=-1)
    y[...,1:]+=np.cumsum(z[...,-1:]-z[...,:6],axis=-1)
    return y/7

def radii(name,r,method,z,h,step,group):
    m=float(z['midpoint']);a=abs(m);rad=float(z['halfwidth'])
    p=r['pre'];b=np.array(r['b'][:p]).reshape(7,-1);e=h*np.array(r['e'][:p]).reshape(7,-1)
    V=knots((b*b).mean(1))
    x=np.arange(int(z['midpoint_ticks']))*step
    # Strict midpoint test has already restricted the candidate ticks.
    A,B=[knots(((e+sgn*(x+step)[:,None,None]*b)**2).mean(2)) for sgn in (1,-1)]
    C=(a+rad-x[:,None])**2*V
    D=np.stack([C-A,C-B],axis=2)
    # Require both signed account margins > 0. Each is linear between two knots.
    L=D[:,:6,:];R=D[:,1:,:];slope=R-L
    crossing=np.divide(-L,slope,out=np.zeros_like(slope),where=slope!=0)
    lo=np.maximum(0,np.where(slope>0,crossing,-np.inf).max(2))
    hi=np.minimum(1,np.where(slope<0,crossing,np.inf).min(2))
    permitted=(hi>lo)&~np.any((slope==0)&(L<=0),axis=2)
    # No exact knot ties on this data. If present, store separately before extending this procedure.
    assert not np.any(np.min(D,axis=2)==0)
    hits=[]
    for side,arr in [('enter',lo),('exit',hi)]:
        for i,j in zip(*np.where(permitted & (arr>0) & (arr<1))):
            u=arr[i,j]
            y=L[i,j,:]*(1-u)+R[i,j,:]*u
            assert abs(min(y))<1e-6
            event=dict(design=name,date=r['t'][:10],method=method,rho=(j+u)/7,move=side,
                        lower_abs_q=round(float(x[i]),5),higher_abs_q=round(float(x[i]+step),5),
                        tie_abs_q=round(float(x[i]),5),binding_sign_at_positive_q='A' if y[0]<y[1] else 'B',
                        segment_start=j/7,segment_end=(j+1)/7,
                        margin_at_left=L[i,j,np.argmin(y)],margin_at_right=R[i,j,np.argmin(y)])
            hits.append(event)
    hits.sort(key=lambda v:v['rho'])
    initial=abs(float(z['order']))
    value=initial
    for event in hits:
        prev=event['lower_abs_q'] if event['move']=='enter' else event['higher_abs_q']
        assert abs(value-prev)<1e-8
        value+=step if event['move']=='enter' else -step
    for rho,w in group.items():
        rr=0 if rho=='0' else float(rho.split('/')[0])/float(rho.split('/')[1])
        expected=initial+sum(step if ev['move']=='enter' else -step for ev in hits if ev['rho']<rr)
        assert abs(expected-abs(float(w['order'])))<1e-8
    return hits

def main(out):
    data=json.loads(gzip.decompress((ROOT/'inputs/panels.json.gz').read_bytes()))
    rows=read(out/'weekly.csv')
    lookup={(z['design'],z['date'],z['method'],z['rho']):z for z in rows}
    forecasts={(z['asset'],z['date']):z for z in read(out/'forecasts.csv')}
    events=[];outcomes=[];counts={}
    for name,asset,step in [('one_eth','crypto',.001),('fixed_btc_value','crypto',.001),('equity','equity',1)]:
        for r in data[asset]['rows']:
            day=r['t'][:10]
            if day<'2022':continue
            f=forecasts[asset,day]
            h=float(lookup[name,day,'joint','0']['units'])
            for method in ('joint','expanded'):
                group={rho:lookup[name,day,method,rho] for rho in ('0','1/14','1/7','2/7','3/7','6/7')}
                hits=radii(name,r,method,group['0'],h,step,group)
                events.extend(hits)
                c=counts.setdefault(name+'_'+method,Counter())
                c['weeks']+=1;c['weeks_with_switch']+=int(bool(hits))
                c['reversals']+=int(len({ev['move'] for ev in hits})>1)
                c['breakpoints']+=len(hits)
            for rho in ('0','1/14','1/7','2/7','3/7','6/7'):
                old,new=[lookup[name,day,method,rho] for method in ('joint','expanded')]
                q0,q1=float(old['order']),float(new['order'])
                if q0==q1:continue
                x,y=abs(q0),abs(q1)
                assert q0*q1>=0 and x<y
                sign=-np.sign(q1)
                p=r['pre'];n=r['n'];b=np.array(r['b'][p:p+n]);e=np.array(r['e'][p:p+n])*h
                H=max(np.mean((e+y*b)**2),np.mean((e-y*b)**2))
                U=np.mean(b**2)
                cutoff=(x+math.sqrt(H/U))/r['scale'] if U>0 else None
                signed=sign*r['actual']
                delta=float(new['risk'])-float(old['risk'])
                if U==0:assert delta==0
                else:assert (signed>cutoff)==(delta<0) and (signed<cutoff)==(delta>0)
                outcomes.append(dict(design=name,date=day,rho=rho,old_order=q0,new_order=q1,actual=r['actual'],
                       directional_count=signed,realized_cutoff=cutoff,above=signed-cutoff if U>0 else None,covered=f['expanded_hit'],
                       lower=int(delta<0),risk_difference=delta,old_worst=old['risk_worst'],new_worst=new['risk_worst']))
    save(out/'breakpoints.csv',events)
    save(out/'widening.csv',outcomes)
    for name in ('one_eth','fixed_btc_value','equity'):
        for rho in ('0','1/7'):
            subset=[z for z in outcomes if z['design']==name and z['rho']==rho]
            counts[name+'_widening_'+rho]=dict(changed=len(subset),lower=sum(z['lower'] for z in subset),
                covered=sum(int(z['covered']) for z in subset),covered_lower=sum(z['lower'] for z in subset if z['covered']=='1'),
                ties=sum(z['risk_difference']==0 for z in subset),
                higher_worst_eth_or_qqq=sum(z['new_worst']!='C' for z in subset if z['risk_difference']>0))
    counts['midpoint_strictly_binding']=sum(int(z['midpoint_ticks'])<int(z['endpoint_ticks']) for z in rows)
    counts['widening_checks']=len(outcomes)
    (out/'boundaries.json').write_text(json.dumps(counts,indent=2)+'\n')
    print(json.dumps(counts))
    for z in events+outcomes:
        if z['design']=='one_eth' and z['date']=='2025-01-08' and (z.get('method')=='joint' or z['rho']=='1/7'):print(z)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--out',type=Path,default=ROOT/'results')
    main(a.parse_args().out)
