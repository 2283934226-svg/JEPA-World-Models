import json,numpy as np,csv,collections
a=list(map(json.loads,open('runs.jsonl')))
assert len(a)==756
old={(x['i'],x['k'],x['j']):x for x in map(json.loads,open('../pose_risk/test.jsonl'))}
groups=[a[i:i+7] for i in range(0,len(a),7)]
for g in groups:
 r=g[0];assert [x['name'] for x in g]==['base','MLP_2701','JEPA_2701','MLP_2702','JEPA_2702','MLP_2703','JEPA_2703']
 assert all(r[k]==old[r['i'],r['k'],r['j']][k] for k in ('peak','reason','slip'))
 assert all(all(x[k]==r[k] for k in ['i','k','j','first']) for x in g)
assert all(r['peak']<=.5 and r['slip']<=6 and r['error']<33 for r in a if r['ok'])
def save(file,rows):
 with open(file+'.csv','w') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def mean(x):return round(float(np.mean(x)),4) if len(x) else ''
summary=[];paired=[];forecast=[]
for title,gs in [('main',[g for g in groups if g[0]['subset']=='main']),('capsules',[g for g in groups if g[0]['i'] in [35,36,39,40]]),('caps_main',[g for g in groups if g[0]['subset']=='main' and g[0]['i'] in [35,36,39,40]]),('alternate',[g for g in groups if g[0]['subset']=='alternate']),('oval',[g for g in groups if g[0]['i'] not in [35,36,39,40]]),('all',groups)]+[(str(i),[g for g in groups if g[0]['i']==i]) for i in range(33,41)]:
 for name,ids in [('base',[0]),('MLP',[1,3,5]),('JEPA',[2,4,6])]+[(gs[0][h]['name'],[h]) for h in range(1,7)]:
    rows=[g[i] for g in gs for i in ids];ok=[x for x in rows if x['ok']]
    times=[t for x in rows for t in x['ms']]
    common=[g[i]['slip']-g[0]['slip'] for g in gs for i in ids if g[0]['ok'] and g[i]['ok']]
    summary.append(dict(group=title,method=name,n=len(rows),wins=len(ok),over=sum(x['risk'] for x in rows),slip_gt6=sum(x['slip']>6 for x in rows),adjusted=sum(any(any(v[6:]) for v in x['trace']) for x in rows),slip_ok=mean([x['slip'] for x in ok]),error_ok=mean([x['error'] for x in ok]),sim_s=mean([x['time'] for x in ok]),common=len(common),paired_slip_delta=mean(common),decision_ms=mean(times),p95=round(np.percentile(times,95),4) if times else ''))
 for name,ids in [('JEPA-MLP',[(2,1),(4,3),(6,5)]),('JEPA-base',[(2,0),(4,0),(6,0)]),('MLP-base',[(1,0),(3,0),(5,0)])]:
    clusters=collections.defaultdict(list)
    for g in gs:clusters[g[0]['i'],g[0]['k']].extend([g[i]['ok']-g[j]['ok'] for i,j in ids])
    if title=='all':continue
    z=np.array(list(clusters.values()))
    # aggregate all has unequal numbers of poses
    if title=='all':continue
    lo,hi=np.percentile(np.random.default_rng(428).choice(z.mean(1),(10000,len(z))).mean(1)*100,[2.5,97.5])
    paired.append(dict(group=title,contrast=name,wins=(z>0).sum(),losses=(z<0).sum(),diff=mean(z.flatten()*100),lo=round(lo,2),hi=round(hi,2)))
 f=np.array([q for g in gs for q in g[0]['forecast']])
 for phase,mask in [('lift',f[:,0]<640),('carry',f[:,0]>=640),('both',f[:,0]>=0)]:
    for cutoff in [0,1]:
        q=f[mask&(f[:,1]>=cutoff)]
        forecast.append(dict(group=title,phase=phase,min_mm=cutoff,n=len(q),zero=mean(q[:,1]),velocity=mean(q[:,2]),MLP=mean(q[:,3::2]),JEPA=mean(q[:,4::2])))
save('results',summary);save('paired',paired);save('prediction',forecast)
