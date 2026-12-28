import numpy as np,csv,json,collections
def read(file,n):
 rows=list(map(json.loads,open(file+'.jsonl')))
 assert len(rows)==n
 return rows
def save(file,rows):
 with open(file+'.csv','w') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def mean(y):return round(float(np.mean(y)),5) if len(y) else ''
old=read('prior',864)
a=read('runs',1296);b=read('shared',216)
caps=[35,36,39,40]
g=collections.defaultdict(dict)
for r in old+a+b:
 k=(r['i'],r['k'],r['j'],r['subset'])
 method,_,seed=r['name'].rpartition('_')
 if not method:method=seed;seed='0'
 elif '_' not in method:method='static_'+method
 assert (method,int(seed)) not in g[k]
 g[k][method,int(seed)]=r
 if 'goals' in r:
    assert len(r['goals'])==len(r['ms'])
    assert all((q is not None)==(h+step<20 and (h==1 or not method.startswith('one'))) for step,goal in enumerate(r['goals']) for h,q in zip([1,4,8],goal))
 if r['ok']:assert r['peak']<=.5 and r['slip']<=6 and r['error']<33
assert len(g)==108
for k,q in g.items():
 assert len(q)==(23 if k[0] in caps else 20)
 assert len(set(tuple(x['first']) for x in q.values()))==1
seeds=[2701,2702,2703]
names=['base','frozen','static_MLP','static_JEPA','one_MLP','one_JEPA','multi_MLP','multi_JEPA']
summary=[];paired=[];reasons=[]
for label in ['main','capsules','caps_main','alternate','oval',35,36,39,40]:
 items={k:q for k,q in g.items() if label==k[-1] or label==k[0] or (label=='capsules' and k[0] in caps) or (label=='oval' and k[0] not in caps) or (label=='caps_main' and k[0] in caps and k[-1]=='main')}
 methods=names+(['shared_JEPA'] if label not in ('main','oval') else [])
 for m in methods:
    fixed=m in names[:2]
    for seed in ([0] if fixed else [0]+seeds):
        rows=[q[m,s] for q in items.values() for s in ([seed] if fixed or seed else seeds)]
        ok=[r for r in rows if r['ok']];ms=[t for r in rows for t in r['ms']]
        summary.append(dict(group=label,method=m,seed=seed,n=len(rows),wins=len(ok),over=sum(x['risk'] for x in rows),slip_gt6=sum(x['slip']>6 for x in rows),slip_ok=mean([x['slip'] for x in ok]),error_ok=mean([x['error'] for x in ok]),sim_s=mean([x['time'] for x in ok]),mean_ms=mean(ms),p95=round(np.percentile(ms,95),4) if ms else ''))
        if seed==0:
            for reason,count in collections.Counter(r['phase'] or r['reason'] for r in rows).items():reasons.append(dict(group=label,method=m,reason=reason,n=count))
 for m in ['multi_MLP','multi_JEPA','shared_JEPA']:
    if m not in methods:continue
    for ref in ['base','frozen','static_'+m.split('_')[1],'one_'+m.split('_')[1],'multi_MLP','multi_JEPA']:
        if ref==m:continue
        c=collections.defaultdict(list)
        for k,q in items.items():
            c[k[:2]].extend(q[m,s]['ok']-q[ref,0 if ref in names[:2] else s]['ok'] for s in seeds)
        z=np.array(list(c.values()))
        lo,hi=np.percentile(np.random.default_rng(428).choice(z.mean(1),(10000,len(z))).mean(1)*100,[2.5,97.5])
        paired.append(dict(group=label,method=m,ref=ref,wins=(z>0).sum(),losses=(z<0).sum(),diff=mean(z.flatten()*100),lo=round(lo,2),hi=round(hi,2)))
save('results',summary);save('paired',paired);save('outcomes',reasons)
