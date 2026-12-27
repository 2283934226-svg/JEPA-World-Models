import json,sys
s=sys.argv[1]
rows=list(map(json.loads,open('closed_'+s+'.jsonl')))
d={(r['ix'],r['train_seed'],r['mode']):r for r in rows}
p=[]
for sh,b in ([('capsule44',''),('ellipsoid56',''),('capsule38','_full'),('ellipsoid38','_full'),('','')] if s=='new' else [('oval',''),('cap','_full'),('','')]):
    a=[(x,d[i,t,'jepa'+b]) for (i,t,m),x in d.items() if m=='mlp'+b and x['shape'].startswith(sh)]
    x,y=max(a,key=lambda q:(q[0]['ix'] not in [z[0] for z in p],q[1]['passed'] and not q[0]['passed'],q[0]['passed']!=q[1]['passed'],q[1]['passed'],abs((q[0]['close0'] or 0)-(q[1]['close0'] or 0))))
    p.append([x['ix'],x['train_seed'],[x['mode'],y['mode']]])
    print(x['shape'],x['ix'],x['train_seed'],x['reason'],y['reason'])
json.dump(p,open(s+'_picks.json','w'))
