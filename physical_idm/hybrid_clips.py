import json
a,b=[[json.loads(l) for l in open(m+'.jsonl') if l.endswith('\n')] for m in ['base','hybrid']]
picks=[]
for i,k,j,s in [(35,0,19,2701),(39,0,19,2703),(40,0,3,2702)]:
 for model in ['MLP','JEPA']:
    for mode,rows in [(0,a),(4,b)]:
        r=next(r for r in rows if (r['i'],r['k'],r['j'],r['name'])==(i,k,j,'multi_'+model+'_'+str(s)))
        picks.append(dict(safe=mode,**{key:r[key] for key in ['i','k','j','name','reason','peak','slip','peakN','over_ms','changed_ms']}))
json.dump(picks,open('hybrid_picks.json','w'))
