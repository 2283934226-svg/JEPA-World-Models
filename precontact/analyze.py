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
seeds=[2701,2702,2703];modes=['fixed','mlp','jepa','mlp_full','jepa_full']
res=[];forecast=[];pairs=[]
for s in ['new','old']:
    path=Path('closed_'+s+'.jsonl')
    if not path.exists() or len(path.read_text().splitlines())<1080:continue
    rows=list(map(json.loads,open(path)))
    d={(r['mode'],r['ix'],r['train_seed']):r for r in rows}
    assert len(d)==len(rows)==1080
    prior=list(map(json.loads,open('../motion_jepa/closed_'+s+'.jsonl')))
    for r in prior:
        if r['mode'] in ['mlp','jepa']:
            d[r['mode']+'_late',r['ix'],r['train_seed']]=r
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
                b=[(err,dy) for x in a if 'audit' in x for err,dy,pre in zip(x['audit'][n],x['moved'],x['pre']) if pre]
                mv=[err for err,dy in b if dy>.5]
                forecast.append(dict(split=s,shape=shape,seed=seed,mode=n,windows=len(b),mean_error_mm=avg([err for err,dy in b]),moving_windows=len(mv),moving_error_mm=avg(mv)))
        if shape not in ('all','curved'):continue
        for m,n in [('jepa','mlp'),('jepa_full','mlp_full'),('jepa','fixed'),('mlp','fixed'),('jepa_full','jepa'),('mlp_full','mlp'),('jepa_full','jepa_late'),('mlp_full','mlp_late')]:
            a=[(x,d[n,i,t]) for (mode,i,t),x in d.items() if mode==m and valid(x)]
            delta=[int(x['passed'])-int(y['passed']) for x,y in a]
            shapes=sorted(set(x['shape'] for x,y in a))
            mean=[np.mean([z for z,(x,y) in zip(delta,a) if x['shape']==sh]) for sh in shapes]
            ci=np.percentile(np.random.default_rng(4502).choice(mean,(20000,len(mean))).mean(1),[2.5,97.5])*100
            pairs.append(dict(split=s,shape=shape,first=m,second=n,gained=delta.count(1),lost=delta.count(-1),delta_pp=round(np.mean(delta)*100,2),low=round(ci[0],2),high=round(ci[1],2)))
save('results',res);save('prediction',forecast);save('paired',pairs)
