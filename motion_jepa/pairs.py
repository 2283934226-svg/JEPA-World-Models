import json,sys
s=sys.argv[1]
rows=list(map(json.loads,open('closed_'+s+'.jsonl')))
d={(r['ix'],r['train_seed'],r['mode']):r for r in rows}
def diff(x,y):
    return sum(abs(a[5]-b[5])+abs(a[6]-b[6]) for a,b in zip(x['trace'],y['trace']))
p=[]
for sh in (['capsule44','ellipsoid56','capsule38','ellipsoid38',''] if s=='new' else ['oval','cap','']):
    a=[(x,d[i,t,'jepa']) for (i,t,m),x in d.items() if m=='mlp' and x['shape'].startswith(sh)]
    x,y=max(a,key=lambda pair:(pair[1]['passed'] and not pair[0]['passed'],pair[0]['passed']!=pair[1]['passed'],pair[1]['passed'],diff(*pair)))
    p.append([x['ix'],x['train_seed'],['mlp','jepa']])
    print(x['shape'],x['ix'],x['train_seed'],x['reason'],y['reason'])
json.dump(p,open(s+'_picks.json','w'))
