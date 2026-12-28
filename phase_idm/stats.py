import csv,json,collections,numpy as np
def save(name,rows):
 with open(name+'.csv','w') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def mean(x):return round(float(np.mean(x)),5) if len(x) else ''
def key(r):return r['i'],r['k'],r['j'],r['name']
data={m:list(map(json.loads,open(m+'.jsonl'))) for m in ('hybrid','early','late')}
base=data['hybrid']
old={key(x):x for x in map(json.loads,open('ref.jsonl'))}
assert all(all(x[k]==old[key(x)][k] for k in ['reason','peak','slip','error','peakN','over_ms']) for x in base)
for m,q in data.items():
 assert len(q)==len(set(map(key,q)))==432
 for r,b in zip(q,base):
    assert key(r)==key(b) and r['first']==b['first']
    if m=='late':
        assert all(r['profile'].get(k)==b['profile'].get(k) for k in ['Lift','Carry'])
    if r['ok']:assert r['slip']<=6 and r['peak']<=.5 and r['air_ms']>=350 and r['error']<33
summary=[];pairs=[];timing=[]
for m,rows in data.items():
 for phase in ['Lift','Carry','Lower','Touchdown','Release']:
    hits=[r for r in rows if r['peak_phase']==phase]
    timing.append(dict(mode=m,phase=phase,peak_here=len(hits),first240=sum(r['peak_k']<240 for r in hits),floor_hits_with_peak_here=sum('floor' in r['hit'] for r in hits),excess_ms=sum(r['profile'].get(phase,[0,0,0])[2] for r in rows)))
 for kind in ['both','MLP','JEPA']:
    for seed in [0,2701,2702,2703]:
        indexes=[i for i,r in enumerate(rows) if (kind=='both' or kind in r['name']) and (not seed or str(seed) in r['name'])]
        q=[rows[i] for i in indexes];ok=[r for r in q if r['ok']]
        def avg(k,items=q):return mean([r[k] for r in items])
        summary.append(dict(mode=m,method=kind,seed=seed,n=len(q),wins=len(ok),collisions=sum(r['risk'] for r in q),floor=sum('floor' in r['hit'] for r in q),slip_gt6=sum(r['slip']>6 for r in q),peak_N=avg('peakN'),over_ms=avg('over_ms'),excess_Ns=avg('excess_Ns'),air_ms=avg('air_ms'),brake_ms=avg('brake_ms'),slip_ok=avg('slip',ok),place_ok=avg('error',ok)))
        if seed:continue
        for ref in ['hybrid','MLP']:
            if (ref=='MLP' and kind!='JEPA') or ref==m:continue
            clusters=collections.defaultdict(list);common=[]
            for i in indexes:
                x=rows[i];y=base[i] if ref=='hybrid' else rows[i-1]
                assert key(x)[:3]==key(y)[:3] and x['name'][-4:]==y['name'][-4:]
                clusters[x['i'],x['k']].append(x['ok']-y['ok'])
                if x['ok'] and y['ok']:common.append((x,y))
            z=np.array(list(clusters.values()))
            lo,hi=np.percentile(np.random.default_rng(444).choice(z.mean(1),(10000,len(z))).mean(1)*100,[2.5,97.5])
            pairs.append(dict(mode=m,method=kind,ref=ref,won=int((z>0).sum()),lost=int((z<0).sum()),pp=mean(z.flatten()*100),lo=round(lo,2),hi=round(hi,2),paired_ok=len(common),**{k:mean([x[k]-y[k] for x,y in common]) for k in ['peakN','slip','over_ms']}))
save('results',summary);save('timing',timing);save('paired',pairs)
