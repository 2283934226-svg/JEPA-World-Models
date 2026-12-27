from analysis import read
import json,sys
s=sys.argv[1]
rows=read('closed_'+s)
d={(r['ix'],r['train_seed'],r['mode']):r for r in rows}
pairs=[]
for sh,m,n in ([('capsule44','mlp_both','jepa_both'),('ellipsoid56','mlp_both','jepa_both'),('capsule38','jepa_single','jepa_both'),('ellipsoid38','jepa_multi','jepa_both'),('capsule44','jepa_single','jepa_both')] if s=='new' else [('cap','mlp_both','jepa_both'),('oval','mlp_both','jepa_both'),('cap','jepa_single','jepa_both')]):
    a=[(x,d[i,t,n]) for (i,t,v),x in d.items() if v==m and x['shape'].startswith(sh)]
    x,y=max(a,key=lambda q:(q[0]['ix'] not in [r[0] for r in pairs],q[1]['passed'] and not q[0]['passed'],q[0]['passed']!=q[1]['passed'],q[1]['passed'],abs((q[0]['close0'] or 0)-(q[1]['close0'] or 0))))
    pairs.append([x['ix'],x['train_seed'],[m,n]])
    print(x['shape'],x['ix'],x['train_seed'],m,x['reason'],n,y['reason'])
json.dump(pairs,open(s+'_picks.json','w'))
