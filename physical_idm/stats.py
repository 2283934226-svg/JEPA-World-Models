import csv,numpy as np,json,collections
def read(path):return list(map(json.loads,open(path+'.jsonl')))
def save(name,rows):
 with open(name+'.csv','w') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def key(r):return r['i'],r['k'],r['j'],r['name']
def avg(a):return round(float(np.mean(a)),5) if len(a) else ''
modes=['base','safe','damped','adaptive','hybrid']
runs={m:read(m) for m in modes};base=runs['base']
prev={key(r):r for r in read('baseline_check') if r['name'].startswith('multi')}
assert len(prev)==648
for r in base:
 assert all(r[k]==prev[key(r)][k] for k in ('reason','slip','peak','error','first'))
for m,data in runs.items():
 assert len(data)==len(set(map(key,data)))==648
 for r,z in zip(data,base):
    assert key(r)==key(z) and r['first']==z['first']
    if r['ok']:assert r['peak']<=.5 and r['slip']<=6 and r['error']<33 and r['air_ms']>=350
stats=[];pairs=[];coll=[]
for group in ['main','capsules','alternate','caps_main','oval','all']:
 for seed in [0,2701,2702,2703]:
    def select(r):
        cap=r['i'] in (35,36,39,40)
        return (not seed or r['name'].endswith(str(seed))) and (group=='all' or group==r['subset'] or group=='capsules' and cap or group=='caps_main' and cap and r['subset']=='main' or group=='oval' and not cap)
    selected={}
    for m,rows in runs.items():
        for method in ['MLP','JEPA','both']:
            q=[r for r in rows if select(r) and (method=='both' or method in r['name'])]
            selected[m,method]=q
            ok=[r for r in q if r['ok']]
            def mean(k,x=q):return avg([r[k] for r in x])
            stats.append(dict(group=group,mode=m,model=method,seed=seed,n=len(q),wins=len(ok),collisions=sum(r['risk'] for r in q),floor=sum('floor' in r['hit'] for r in q),gt6=sum(r['slip']>6 for r in q),air_ms=mean('air_ms'),peak_N=mean('peakN'),filtered_peak_N=mean('filteredN'),above_ms=mean('over_ms'),above_ratio=round(sum(r['over_ms'] for r in q)/sum(r['measured_ms'] for r in q),6),excess_Ns=mean('excess_Ns'),time_ms=mean('measured_ms'),adjusted_ms=mean('changed_ms'),slip_ok=mean('slip',ok),error_ok=mean('error',ok),time_ok=mean('time',ok)))
            if not seed and method=='both':
                for (phase,hit),n in collections.Counter((r['phase'],r['hit'] or 'unclassified') for r in q if r['risk']).items():
                    coll.append(dict(group=group,mode=m,phase=phase,hit=hit,n=n))
            if seed or group=='all':continue
            if m=='base' and method!='JEPA':continue
            for ref in ([('base',method)] if m!='base' else [])+([(m,'MLP')] if method=='JEPA' else []):
                p=selected[ref]
                assert all(key(a)[:3]==key(b)[:3] and a['name'][-4:]==b['name'][-4:] for a,b in zip(q,p))
                common=[(a,b) for a,b in zip(q,p) if a['ok'] and b['ok']]
                d=collections.defaultdict(list)
                for a,b in zip(q,p):d[a['i'],a['k']].append(a['ok']-b['ok'])
                z=np.array(list(d.values()))
                lo,hi=np.percentile(np.random.default_rng(1509).choice(z.mean(1),(10000,len(z))).mean(1)*100,[2.5,97.5])
                pairs.append(dict(group=group,mode=m,model=method,ref=ref[0]+'_'+ref[1],won=(z>0).sum(),lost=(z<0).sum(),pp=avg(z.flatten()*100),lo=round(lo,2),hi=round(hi,2),both_ok=len(common),slip_diff=avg([a['slip']-b['slip'] for a,b in common]),peak_diff=avg([a['peakN']-b['peakN'] for a,b in common]),ms_diff=avg([a['over_ms']-b['over_ms'] for a,b in common])))
save('results',stats);save('paired',pairs);save('collisions',coll)
