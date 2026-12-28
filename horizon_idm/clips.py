import json
rows=[json.loads(l) for l in open('runs.jsonl') if l.endswith('\n')]
picks=[]
for i,k,j,s in [(35,0,19,2702),(39,0,19,2703),(40,2,3,2701)]:
 for method in (['one_MLP','one_JEPA','multi_MLP','multi_JEPA'] if i==39 else ['multi_MLP','multi_JEPA']):
    v=next(x for x in rows if (x['i'],x['k'],x['j'],x['name'])==(i,k,j,method+'_'+str(s)))
    picks.append({key:v[key] for key in ('i','k','j','name','slip','peak','reason')})
json.dump(picks,open('replay.json','w'))
