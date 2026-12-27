import numpy as np,json,csv
from pathlib import Path
def save(name,data):
    if data:
        with open(name+'.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
def avg(a):return round(float(np.mean(a)),4) if len(a) else ''
def pct(a,p=50):return round(float(np.percentile(a,p)),4) if len(a) else ''
def metrics(a):
    ok=[x for x in a if x['passed']]
    gaps=[abs(x['first'][0]-x['first'][1]) for x in a if None not in x['first']]
    times=[t for x in a for t in x['ms']]
    return dict(N=len(a),wins=len(ok),over=sum(x['reason']=='penetration limit' for x in a),floor_hits=sum('floor' in x.get('collision',[]) for x in a),hold_fail=sum(x['reason']=='hold criteria' for x in a),place_fail=sum(x['reason']=='placement criteria' for x in a),both_touched=len(gaps),gap_ms=pct(gaps),reached_close=sum(x['close0']!=None for x in a),shift5=sum(x['close0']!=None and x['close0']>=5 for x in a),shift_mm=pct([x['close0'] for x in a if x['close0']!=None]),wrist_pre=sum(any(t[3] and any(t[4:7]) for t in x['trace']) for x in a),posture_pre=sum(any(t[3] and any(t[7:9]) for t in x['trace']) for x in a),adjusted=sum(any(t[3] and any(abs(z)>.001 for z in t[4:9]) for t in x['trace']) for x in a),decision_ms=pct(times),p95_ms=pct(times,95),slip_ok_mm=avg([x['max_relative_slip_mm'] for x in ok]),place_ok_mm=avg([x['placement_error_mm'] for x in ok]),sim_ok_s=avg([x['sim'] for x in ok]))
modes=['fixed','mlp_memory','jepa_memory']
a=list(map(json.loads,open('closed_new.jsonl')))
assert len(a)==len(set((r['ix'],r['train_seed'],r['mode']) for r in a))==1008
assert all(r['max_overlap_mm']<=.5 and r['max_relative_slip_mm']<=6 and r['placement_error_mm']<33 and r['airborne_ms']>=350 for r in a if r['passed'])
shapes=sorted(set(r['shape'] for r in a))
summary=[];pairs=[]
for pose in [0,1]:
 for shape in ['all']+shapes:
  for seed in [0,2701,2702,2703]:
   b=[r for r in a if r['pose']==pose and (shape=='all' or r['shape']==shape) and (not seed or seed==r['train_seed'])]
   for m in modes:
    if seed and m=='fixed':continue
    results=[r for r in b if r['mode']==m]
    summary.append(dict(pose=pose,shape=shape,seed=seed,mode=m,**metrics(results)))
   d={(r['ix'],r['train_seed'],r['mode']):int(r['passed']) for r in b}
   diff=np.array([[d[i,s,'jepa_memory']-d[i,s,'mlp_memory'] for s in ([seed] if seed else [2701,2702,2703])] for i in sorted(set(r['ix'] for r in b))])
   boot=np.random.default_rng(20261227).choice(diff.mean(1),(10000,len(diff))).mean(1)*100
   pairs.append(dict(pose=pose,shape=shape,seed=seed,n=diff.size,jepa_only=int((diff>0).sum()),mlp_only=int((diff<0).sum()),delta_pp=round(diff.mean()*100,2),lo=pct(boot,2.5),hi=pct(boot,97.5)))
save('paired',pairs);save('results',summary)
for x in summary:
 if not x['seed'] or x['shape']=='all' and x['pose']:print(*list(x.values())[:7])
print(pairs[20])
