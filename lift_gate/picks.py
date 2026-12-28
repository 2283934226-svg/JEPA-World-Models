import json,os
a=[json.loads(l) for l in open('test.jsonl') if l.endswith('\n')]
v=[]
for i,k,j,s in [(35,0,19,2702),(39,0,19,2703),(36,0,3,2701)]:
 for model in ['MLP','JEPA']:
    for m in ['now','learned']:
        r=next((x for x in a if (x['i'],x['k'],x['j'],x['name'],x['mode'])==(i,k,j,f'multi_{model}_{s}',m)),None)
        if r:v.append({key:r[key] for key in ['i','k','j','name','reason','action','peak','delay','mode']})
json.dump(v,open('tmp.json','w'));os.replace('tmp.json','replay.json')
json.dump([r for r in v if r['i']!=36],open('video.json','w'))
