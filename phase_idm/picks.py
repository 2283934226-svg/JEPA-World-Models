import json,os
p=[]
for i,k,j,seed in [(36,0,3,2702),(39,0,19,2701),(40,2,3,2703)]:
 for m in ('MLP','JEPA'):
    for a,n in enumerate(('hybrid','early','late'),4):
        if not os.path.exists(n+'.jsonl'):continue
        r=next((x for x in (json.loads(l) for l in open(n+'.jsonl') if l.endswith('\n')) if (x['i'],x['k'],x['j'],x['name'])==(i,k,j,f'multi_{m}_{seed}')),None)
        if r:p.append(dict(safe=a,**{key:r[key] for key in ['i','k','j','name','reason','peak','slip','peakN','over_ms','changed_ms','brake_ms']}))
json.dump(p,open('temp.json','w'));os.replace('temp.json','replay.json')
