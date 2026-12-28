import json,os
modes=['base','safe','damped','adaptive']
data=[[json.loads(l) for l in open(m+'.jsonl') if l.endswith('\n')] for m in modes]
picks=[]
for i,k,j,s,methods in [(35,0,19,2701,['MLP','JEPA']),(36,0,3,2702,['JEPA'])]:
 for m in methods:
    name=f'multi_{m}_{s}'
    for active,rows in enumerate(data):
        r=next(r for r in rows if (r['i'],r['k'],r['j'],r['name'])==(i,k,j,name))
        picks.append(dict(safe=active,**{key:r[key] for key in ['i','k','j','name','reason','peak','slip','peakN','over_ms','changed_ms']}))
json.dump(picks,open('tmp.json','w'));os.replace('tmp.json','replay.json')
