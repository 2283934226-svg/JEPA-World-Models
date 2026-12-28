import json
a=list(map(json.loads,open('runs.jsonl')))
b=list(map(json.loads,open('freepartial.jsonl')))
v=[]
for i,k,j,s in [(35,0,19,2701),(39,0,19,2703),(36,0,3,2702),(40,0,19,2703)]:
 for name in ['base','frozen','MLP_'+str(s),'JEPA_'+str(s),'free_MLP_'+str(s),'free_JEPA_'+str(s)]:
    r=next(r for r in (b if name.startswith('free_') else a) if (r['i'],r['k'],r['j'],r['name'])==(i,k,j,name.removeprefix('free_')))
    v.append(dict(i=i,k=k,j=j,name=name,reason=r['reason'],slip=r['slip'],peak=r['peak']))
json.dump(v,open('mixed.json','w'))
