"""Matched last-count calibration. Reuse the archived desk solver without refitting or changing the tape."""
from pathlib import Path
from datetime import datetime as dt
import importlib.util
import argparse, csv, json, gzip, hashlib, math
import numpy as np

def read(p):
    with p.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def table(p,rows):
    with p.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def close(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1e-8,rel_tol=1e-12),(a,b)

def fit(fc):
    """Only a prior released count can enter a score. Keep issue order even during release delays."""
    out=[]; prior=[]; windows=[]
    for f in fc:
        t=dt.fromisoformat(f['issue'])
        assert dt.fromisoformat(f['latest_release'])<=t<dt.fromisoformat(f['target_release'])
        if prior: assert prior[-1][0]<t
        day=f['date']; L=int(f['last']); W=float(f['weekly'])
        if day>='2022':
            known=[r for r in prior if r[1]<=t][-52:]
            assert len(known)==52==int(f['n_scores']) and int(f['rank'])==48
            dl=sorted(r[2] for r in known)[47]
            dp=sorted(r[3] for r in known)[47]
            close(dp,f['pad'])
            assert 0<=dp<=dl and all(r[0]<t for r in known)
            bounds={'L':(L-dl,L+dl),'D':(L-dp,L+dp),'P':(min(L,W)-dp,max(L,W)+dp)}
            close(bounds['P'][0],f['low']);close(bounds['P'][1],f['high'])
            for j,(s,u,err,miss) in enumerate(known,1):
                windows.append(dict(date=day,rank_by_date=j,prior_issue=s.isoformat(),
                                    public=u.isoformat(),L_error=err,P_miss=miss))
            out.append((f,dl,dp,bounds))
        y=int(f['actual'])
        prior.append((t,dt.fromisoformat(f['target_release']),abs(y-L),max(min(L,W)-y,y-max(L,W),0)))
    assert len(out)==252 and len(windows)==252*52
    return out,windows

def comparison(rows,boot,left,right,window):
    old=np.array([r[left+'_'+window] for r in rows])
    new=np.array([r[right+'_'+window] for r in rows])
    q0=np.array([r[left+'_q'] for r in rows])
    q1=np.array([r[right+'_q'] for r in rows])
    delta=new-old
    assert np.all(delta[q0==q1]==0)
    result=dict(from_rule=left,to_rule=right,window=window,n=len(old),old_mean=old.mean(),
                new_mean=new.mean(),difference=delta.mean(),changed=int((q0!=q1).sum()),
                lower=int((delta<0).sum()),ties=int((delta==0).sum()),higher=int((delta>0).sum()),
                larger_abs=int((abs(q1)>abs(q0)).sum()),smaller_abs=int((abs(q1)<abs(q0)).sum()))
    if window=='risk':
        for c in ('A','B','C'):
            dc=np.array([r[right+'_'+c]-r[left+'_'+c] for r in rows])
            result[c+'_lower']=int((dc<0).sum()); result[c+'_higher']=int((dc>0).sum())
            result[c+'_change']=dc.mean()
    else:
        for c in ('A','B','C'):
            for suffix in ('lower','higher','change'): result[c+'_'+suffix]=''
    return result,delta

def main(root,out):
    frozen=json.loads((root/'baseline_freeze.json').read_bytes())
    for key,sha in frozen['sha256'].items():
        assert hashlib.sha256((root/key).read_bytes()).hexdigest()==sha,key
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==frozen['sha256']['calibrated_last.py']
    spec=importlib.util.spec_from_file_location('archived_desk',root/'analysis/study.py')
    desk=importlib.util.module_from_spec(spec); spec.loader.exec_module(desk)
    fc=[f for f in read(root/'data/forecasts.csv') if f['asset']=='crypto']
    panel={r['t'][:10]:r for r in json.loads(gzip.decompress((root/'data/panels.json.gz').read_bytes()))['crypto']['rows'] if r['t']>='2022'}
    archived={(r['design'],r['date'],r['rho']):r for r in read(root/'data/weekly.csv') if r['method']=='expanded'}
    jobs,windows=fit(fc)
    assert list(panel)==[f['date'] for f,_,_,_ in jobs]
    out.mkdir(parents=True,exist_ok=False)
    forecast=[];orders=[]
    for f,dl,dp,bounds in jobs:
        date=f['date']; r=panel[date]
        assert r['t']==f['issue'] and r['release']==f['target_release'] and r['actual']==int(f['actual'])
        L,W=int(f['last']),float(f['weekly'])
        rec=dict(date=date,issue=f['issue'],public=f['target_release'],last=L,weekly=W,actual=r['actual'],
                 L_pad=dl,P_pad=dp,pad_drop=dl-dp,extra_magnitude=max(0,abs(W)-abs(L)),
                 net_far_change=max(0,abs(W)-abs(L))-(dl-dp))
        for k,(lo,hi) in bounds.items():
            rec.update({k+'_low':lo,k+'_high':hi,k+'_width':hi-lo,k+'_hit':int(lo<=r['actual']<=hi)})
        forecast.append(rec)
        for design in ('one_eth','fixed_btc_value'):
            trials={}
            for k,(lo,hi) in bounds.items():
                # Archived solver enumerates thresholds. Supply no ridge point to the L or D solver.
                inputs=dict(date=date,last=L,weekly=W if k=='P' else L,low=lo,high=hi)
                for a in desk.solve(design,r,inputs):
                    if a['method']=='expanded': trials[k,a['rho']]=a
            b=np.array(r['b'][168:]);e=np.array(r['e'][168:])*desk.setup(design,r)[0]
            assert len(b)==r['n']==len(e)
            for rho in desk.RHO:
                row=dict(date=date,design=design,rho=rho,hours=len(b))
                for k in ('L','D','P'):
                    v=trials[k,rho]; q=v['order']
                    if k=='P':
                        old=archived[design,date,rho]
                        for name in ('order','plan','risk','sensitivity','low','high'):close(v[name],old[name])
                    row[k+'_q']=q
                    for name in ('plan','risk','risk_worst','sensitivity'):row[k+'_'+name]=v[name]
                    for client,change in zip('ABC',(e+q*b,-e+q*b,(q+r['actual']*r['scale'])*b)):
                        row[k+'_'+client]=float(np.mean(change**2))
                    close(max(row[k+'_'+c] for c in 'ABC'),v['risk'])
                orders.append(row)
    summary=[];cov=[]
    for period in ('all','2022','2023','2024','2025','2026'):
        fs=[r for r in forecast if period=='all' or r['date'].startswith(period)]
        dates=[x['date'] for x in fs]; boot=desk.bootstrap(dates,period)
        v=dict(period=period,n=len(fs))
        for key in ('hit','width','pad'):
            left,right=[np.array([r[k+'_'+key] for r in fs]) for k in ('L','P')]
            delta=right-left
            for k,a in [('L',left),('P',right)]:
                v[k+'_'+key]=int(a.sum()) if key=='hit' else a.mean()
            v[key+'_diff']=delta.mean()
            v[key+'_ci_low'],v[key+'_ci_high']=np.percentile(boot@delta,[2.5,97.5])
            v[key+'_lower']=int((delta<0).sum());v[key+'_higher']=int((delta>0).sum())
        v['far_grew']=sum(r['net_far_change']>0 for r in fs)
        v['far_shrank']=sum(r['net_far_change']<0 for r in fs)
        v['mean_extra_magnitude']=np.mean([r['extra_magnitude'] for r in fs])
        cov.append(v)
        diffs=[];temp=[]
        for design in ('one_eth','fixed_btc_value'):
            for rho in desk.RHO:
                group=[r for r in orders if r['design']==design and r['rho']==rho and (period=='all' or r['date'].startswith(period))]
                assert [r['date'] for r in group]==dates
                for window in ('risk','sensitivity'):
                    for left,right in [('L','P'),('L','D'),('D','P')]:
                        st,delta=comparison(group,boot,left,right,window)
                        temp.append(dict(design=design,rho=rho,period=period,**st))
                        diffs.append(delta)
        ci=np.percentile(boot@np.column_stack(diffs),[2.5,97.5],axis=0)
        for j,row in enumerate(temp):
            row.update(ci_low=ci[0,j],ci_high=ci[1,j]);summary.append(row)
    for file,rs in [('history',windows),('forecasts',forecast),('weekly',orders),('coverage',cov),('paired',summary)]:
        table(out/(file+'.csv'),rs)
    print(cov[0])
    print(next(k for k in summary if k['design']=='one_eth' and k['rho']=='1/7' and k['window']=='risk'))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    main(args.root.resolve(),args.out.resolve())
