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
    return dict(N=len(a),wins=len(ok),over=sum(x['reason']=='penetration limit' for x in a),floor_hits=sum('floor' in x.get('collision',[]) for x in a),hold_fail=sum(x['reason']=='hold criteria' for x in a),place_fail=sum(x['reason']=='placement criteria' for x in a),both_touched=len(gaps),gap_ms=pct(gaps),peak_xy_close_med_mm=pct([max(x['displacement']) for x in a if 'displacement' in x]),adjusted=sum(any(abs(t[5]-1)>.001 or abs(t[6]-1)>.001 for t in x['trace']) for x in a),decision_ms=pct(times),p95_ms=pct(times,95),slip_ok_mm=avg([x['max_relative_slip_mm'] for x in ok]),place_ok_mm=avg([x['placement_error_mm'] for x in ok]),sim_ok_s=avg([x['sim'] for x in ok]))
seeds=[2701,2702,2703];modes=['fixed','force','mlp','jepa']
res=[];forecast=[];pairs=[]
for s in ['new','old']:
    path=Path('closed_'+s+'.jsonl')
    if not path.exists() or len(path.read_text().splitlines())<864:continue
    rows=list(map(json.loads,open(path)))
    d={(r['mode'],r['ix'],r['train_seed']):r for r in rows}
    assert len(d)==len(rows)==864
    for r in rows:
        ref=d['fixed',r['ix'],r['train_seed']]
        assert all(r[k]==ref[k] for k in ['shape','j','mass','mu'])
        if r['passed']:assert r['max_overlap_mm']<=.5 and r['max_relative_slip_mm']<=6 and r['placement_error_mm']<=33
    for shape in ['all','curved']+sorted({r['shape'] for r in rows}):
        def valid(x):return shape in ('all',x['shape']) or (shape=='curved' and x['shape'].startswith(('cap','ellipsoid','oval')))
        for seed in (['all']+seeds if shape in ('all','curved') else ['all']):
            a=[r for r in rows if valid(r) and seed in ('all',r['train_seed'])]
            for m in modes:
                r=dict(split=s,shape=shape,seed=seed,mode=m,**metrics([x for x in a if x['mode']==m]))
                if seed=='all' and shape in ('all','curved'):print(*r.values())
                res.append(r)
            for n in ('still','velocity','mlp','jepa'):
                b=[(err,dy) for x in a if 'audit' in x for err,dy in zip(x['audit'][n],x['moved'])]
                mv=[err for err,dy in b if dy>.5]
                forecast.append(dict(split=s,shape=shape,seed=seed,mode=n,windows=len(b),mean_error_mm=avg([err for err,dy in b]),moving_windows=len(mv),moving_error_mm=avg(mv)))
        if shape not in ('all','curved'):continue
        for m,n in [('jepa','mlp'),('jepa','force'),('jepa','fixed'),('mlp','fixed'),('force','fixed')]:
            a=[(x,d[n,i,t]) for (mode,i,t),x in d.items() if mode==m and valid(x)]
            delta=[int(x['passed'])-int(y['passed']) for x,y in a]
            shapes=sorted(set(x['shape'] for x,y in a))
            mean=[np.mean([z for z,(x,y) in zip(delta,a) if x['shape']==sh]) for sh in shapes]
            ci=np.percentile(np.random.default_rng(4502).choice(mean,(20000,len(mean))).mean(1),[2.5,97.5])*100
            pairs.append(dict(split=s,shape=shape,first=m,second=n,gained=delta.count(1),lost=delta.count(-1),delta_pp=round(np.mean(delta)*100,2),low=round(ci[0],2),high=round(ci[1],2)))
save('results',res);save('prediction',forecast);save('paired',pairs)
