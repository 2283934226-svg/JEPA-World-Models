from decision import *
import collections,csv,hashlib
def save(name,q):
 with open(name+'.csv','w') as f:
    w=csv.DictWriter(f,q[0]);w.writeheader();w.writerows(q)
def key(x):return x['i'],x['k'],x['j'],x['name']
def read(n):return list(map(json.loads,open(n+'.jsonl')))
def avg(q):return round(float(np.mean(q)),5) if len(q) else ''
baseline={key(x):x for x in read('ref')}
r=read('test');z=read('fixed160')
assert len(z)==432 and len(r)==1296
g=collections.defaultdict(dict)
for x in r+z:g[key(x)][x['mode']]=x
assert len(g)==432
gates=load_gates()
recon=[];decisions=[]
for k,rows in g.items():
 now=rows['now'];fixed=rows['fixed80'];trained=rows['learned']
 assert all(now[s]==baseline[k][s] for s in ['peak','reason','slip','error'])
 assert all(v['steps'][0]==now['steps'][0] for v in rows.values())
 assert all(v['stable'] for v in rows.values() if v['ok'])
 assert all(v['steps'][:2]==fixed['steps'][:2] for v in rows.values() if v['delay']>=80)
 choose=gates[k[-1]]
 def policy(steps):
    a,_=choose(steps[:1],False)
    if a and len(steps)>1:a,_=choose(steps[:2],False)
    return a
 a=policy(fixed['steps'])
 rows['time_only']=rows[['now','fixed80','fixed160'][a]]
 rows['same_delay']=rows[['now','fixed80','fixed160'][min(trained['action'],2)]]
 decisions.append(dict(i=k[0],k=k[1],j=k[2],model=k[-1],action=trained['action'],delay=trained['delay'],gate_score=trained['score'][0][0][0],would_hold=now['stable'],actual_hold=trained['stable'],success=trained['ok'],timing_only=a,no_finger_ok=rows['same_delay']['ok']))
save('decisions',decisions)
summary=[];pairs=[];quality=[]
methods=['now','fixed80','fixed160','time_only','same_delay','learned']
for kind in ['MLP','JEPA','both']:
 for seed in [0,2701,2702,2703]:
    subset=[v for k,v in g.items() if (kind=='both' or kind in k[-1]) and (not seed or str(seed) in k[-1])]
    for mode in methods:
        q=[x[mode] for x in subset];ok=[x for x in q if x['ok']]
        summary.append(dict(model=kind,seed=seed,mode=mode,n=len(q),stable=sum(x['stable'] for x in q),wins=len(ok),collision=sum(x['risk'] for x in q),slip_gt6=sum(x['slip']>6 for x in q),wait_ms=avg([x['delay'] for x in q]),slip_ok=avg([x['slip'] for x in ok]),time_ok=avg([x['time'] for x in ok]),peak_with_wait=avg([max(x['peakN'],x['wait_peak']) for x in q]),**{'a'+str(a):sum(x['action']==a for x in q) for a in range(5)}))
    y=np.array([s['now']['stable'] for s in subset]);p=np.array([s['learned']['score'][0][0][0] for s in subset])
    d=p[y==1,None]-p[y==0]
    quality.append(dict(model=kind,seed=seed,n=len(y),auc=avg(((d>0)+.5*(d==0)).flatten()),brier=avg((p-y)**2),prediction=avg(p),observed=avg(y)))
    if seed:continue
    for ref in methods[:-1]+(['MLP'] if kind=='JEPA' else []):
        clusters=collections.defaultdict(list)
        for s in subset:
            x=s['learned'];i,k,j,name=key(x)
            y=s[ref] if ref!='MLP' else g[(i,k,j,name.replace('JEPA','MLP'))]['learned']
            clusters[i,k].append(x['ok']-y['ok'])
        dif=np.array(list(clusters.values()))
        lo,hi=np.percentile(np.random.default_rng(2901).choice(dif.mean(1),(10000,len(dif))).mean(1)*100,[2.5,97.5])
        pairs.append(dict(model=kind,ref=ref,gains=(dif>0).sum(),losses=(dif<0).sum(),diff_pp=avg(dif.flatten()*100),lo=round(lo,2),hi=round(hi,2)))
save('results',summary);save('paired',pairs);save('quality',quality)
