import json
a=list(map(json.loads,open('runs.jsonl')))
v=[]
for i,k,j,s in [(35,0,19,2701),(36,0,3,2701),(36,0,19,2701)]:
 for name in ['base','MLP_'+str(s),'JEPA_'+str(s)]:
    r=next(r for r in a if (r['i'],r['k'],r['j'],r['name'])==(i,k,j,name))
    v.append({key:r[key] for key in ('i','k','j','name','reason','slip','peak')})
json.dump(v,open('replay.json','w'))
