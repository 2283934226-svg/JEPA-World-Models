import numpy as np,json,csv
base=list(map(json.loads,open('runs.jsonl')))
free=list(map(json.loads,open('freepartial.jsonl')))
assert len(base)==864 and len(free)==648
out=[];sat=[]
for i in range(108):
 b=base[8*i:8*i+8];c=free[6*i:6*i+6]
 assert all(all(a[k]==r[k] for k in ('i','k','j','first','name','subset')) for a,r in zip(b[1:7],c))
 out.extend([b[0],*c,b[7]])
with open('freeruns.jsonl','w') as f:
 for r in out:print(json.dumps(r),file=f)
with open('action_audit.csv','w') as f:
 w=csv.writer(f);w.writerow(['goal','method','group','n_updates','thumb95','fingers95','roll95','pitch95','avg_abs_thumb','avg_abs_fingers','avg_abs_roll','avg_abs_pitch'])
 for g,a in [('hold',base),('free',out)]:
    for m in ['MLP','JEPA']:
        for label in ['main','capsules','all']:
            q=[r for r in a if r['name'].startswith(m) and (label=='all' or label==r['subset'] or label=='capsules' and r['i'] in (35,36,39,40))]
            v=np.abs([v[6:] for r in q for v in r['trace'] if v[0]<1520])
            w.writerow([g,m,label,len(v),*(v/[.025,.035,.18,.15]>.95).mean(0),*v.mean(0)])
