import numpy as np,json,csv
from pathlib import Path
def save(name,data):
    if data:
        with open(name+'.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
def avg(a):return round(float(np.mean(a)),4) if a else ''
def pct(a,p=50):return round(float(np.percentile(a,p)),4) if a else ''
def metrics(a):
    ok=[x for x in a if x['passed']]
    gaps=[abs(x['first'][0]-x['first'][1]) for x in a if None not in x['first']]
    times=[t for x in a for t in x['ms']]
    return dict(N=len(a),wins=len(ok),over=sum(x['reason']=='penetration limit' for x in a),floor_hits=sum('floor' in x.get('collision',[]) for x in a),hold_fail=sum(x['reason']=='hold criteria' for x in a),place_fail=sum(x['reason']=='placement criteria' for x in a),both_touched=len(gaps),gap_ms=pct(gaps),reached_close=sum(x['close0']!=None for x in a),shift5=sum(x['close0']!=None and x['close0']>=5 for x in a),shift_mm=pct([x['close0'] for x in a if x['close0']!=None]),wrist_pre=sum(any(t[3] and any(t[4:7]) for t in x['trace']) for x in a),posture_pre=sum(any(t[3] and any(t[7:9]) for t in x['trace']) for x in a),adjusted=sum(any(t[3] and any(abs(z)>.001 for z in t[4:9]) for t in x['trace']) for x in a),decision_ms=pct(times),p95_ms=pct(times,95),slip_ok_mm=avg([x['max_relative_slip_mm'] for x in ok]),place_ok_mm=avg([x['placement_error_mm'] for x in ok]),sim_ok_s=avg([x['sim'] for x in ok]))
import itertools
seeds=[2701,2702,2703]
modes=['fixed']+[a+'_'+b for b in ('single','memory','multi','both') for a in ('mlp','jepa')]
def read(name):return list(map(json.loads,open(name+'.jsonl')))
def curved(r):return r['shape'].startswith(('cap','ellipsoid','oval'))
def contrast(m,n,a):
    delta=[int(x['passed'])-int(y['passed']) for x,y in a]
    shapes=sorted(set(x['shape'] for x,y in a))
    diff=np.array([np.mean([z for z,(x,y) in zip(delta,a) if x['shape']==sh]) for sh in shapes])
    ci=np.percentile(np.random.default_rng(4502).choice(diff,(20000,len(diff))).mean(1),[2.5,97.5])*100
    p=np.mean(abs(np.array(list(itertools.product([-1,1],repeat=len(diff))))@diff)>=abs(diff.sum())-1e-9)
    return dict(first=m,second=n,N=len(a),gained=delta.count(1),lost=delta.count(-1),delta_pp=round(np.mean(delta)*100,2),low=round(ci[0],2),high=round(ci[1],2),p_unadjusted=p)
def summarize():
    res=[];pairs=[];effects=[]
    for s in ['new','old','repeat','stable']:
        total=486 if s=='stable' else 972 if s=='repeat' else 1944
        path=Path('closed_'+s+'.jsonl')
        if not path.exists() or len(path.read_text().splitlines())<total:continue
        rows=read('closed_'+s)
        d={(r['mode'],r['ix'],r['train_seed']):r for r in rows}
        assert len(d)==len(rows)==total
        for r in rows:
            ref=d['fixed',r['ix'],r['train_seed']]
            assert all(r[k]==ref[k] for k in ['shape','j','mass','mu'])
            if r['passed']:assert r['max_overlap_mm']<=.5 and r['max_relative_slip_mm']<=6 and r['placement_error_mm']<=33
            if r['mode']!='fixed':
                assert len(r['trace'])==len(r['forecasts'])
                assert all(len(x)==(4 if r['mode'].split('_')[1] in ('multi','both') else 1) for x in r['forecasts'])
        for shape in ['all','curved']+sorted({r['shape'] for r in rows}):
            a=[r for r in rows if shape in ('all',r['shape']) or (shape=='curved' and curved(r))]
            for seed in (['all']+seeds if shape in ('all','curved') else ['all']):
                for m in modes:
                    subset=[r for r in a if r['mode']==m and seed in ('all',r['train_seed'])]
                    r=dict(split=s,shape=shape,seed=seed,mode=m,**metrics(subset))
                    if seed=='all' and shape in ('all','curved'):print(s,shape,m,r['wins'],r['over'],r['floor_hits'])
                    res.append(r)
            if shape not in ('all','curved'):continue
            comparisons=[('jepa_'+k,'mlp_'+k) for k in ['single','memory','multi','both']]
            for method in ('mlp','jepa'):
                for x,y in [('both','single'),('memory','single'),('multi','single'),('both','multi'),('both','memory')]:
                    comparisons.append((method+'_'+x,method+'_'+y))
                comparisons.append((method+'_both','fixed'))
                def rate(v):return 100*np.mean([x['passed'] for x in a if x['mode']==method+'_'+v])
                base,h,u,b=map(rate,['single','memory','multi','both'])
                effects.append(dict(split=s,shape=shape,model=method,history_pp=(h-base+b-u)/2,horizon_pp=(u-base+b-h)/2,interaction_pp=b-h-u+base))
            for m,n in comparisons:
                z=[(x,d[n,x['ix'],x['train_seed']]) for x in a if x['mode']==m]
                pairs.append(dict(split=s,shape=shape,**contrast(m,n,z)))
    save('results',res);save('paired',pairs);save('effects',effects)
if __name__=='__main__':summarize()
