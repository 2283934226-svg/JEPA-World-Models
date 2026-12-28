import csv,json,numpy as np
def read(g):return list(map(json.loads,open(g+'.jsonl')))
def save(name,rows):
 with open(name+'.csv','w') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
a=read('test');b=read('train');ref=read('reference')
keys=np.load('test.npz')['keys']
assert len(a)==864 and np.array_equal(keys,[[r['i'],r['k'],r['j']] for r in a])
truth={(r['i'],r['k'],r['j']):r for r in a}
def enrich(v):
 r=truth[v['i'],v['k'],v['j']]
 return {**v,**{k:r[k] for k in ('shape','ok','risk','phase','reason','peak','error','slip','time')}}
chosen=list(map(enrich,json.load(open('choices.json'))));save('decisions',chosen)
json.dump(list(map(enrich,json.load(open('replay.json')))),open('replay.json','w'))
summ=[]
def log(name,s,rows):
 for label,items in [('all',range(33,41)),('fresh',range(33,37)),('prior',range(37,41)),('oval',[33,34,37,38]),('cap',[35,36,39,40])]+[(str(i),[i]) for i in range(33,41)]:
    q=[r for r in rows if r['i'] in items]
    if q:summ.append(dict(method=name,seed=s,subset=label,n=len(q),success=sum(r['ok'] for r in q),over=sum(r['risk'] for r in q),actions=len(set(r.get('j',r.get('p')) for r in q))))
for m in ['MLP','JEPA']:
 for w in [0,.35]:
    for s in [0,2701,2702,2703]:
        log(m+('+risk' if w else ''),s,[r for r in chosen if r['method']==m and r['w']==w and (s==0 or r['seed']==s)])
log('calibrated',0,ref)
log('oracle',0,[max(a[i:i+12],key=lambda r:(r['ok'],-r['risk'])) for i in range(0,len(a),12)])
tx=np.load('train.npz')['x'];vx=np.load('test.npz')['x']
for m in ['global','nearest','family']:
 rows=[]
 for n in range(0,len(a),12):
    d=np.linalg.norm(tx[:96:12,:4]-vx[n,:4],axis=1)
    ids=[int(d.argmin())+33] if m=='nearest' else [33+i for i in range(8) if m=='global' or tx[i*12,4]==vx[n,4]]
    scores=[np.mean([r['ok']-.35*r['risk'] for r in b if r['i'] in ids and r['j']==z['j']]) for z in a[n:n+12]]
    rows.append(a[n+np.argmax(scores)])
 log(m,0,rows)
save('results',summ)
risk=[]
for name,p in np.load('scores.npz').items():
 for k,key in enumerate(['ok','risk']):
    y=np.array([r[key] for r in a]);v=p[:,k]
    d=v[y==1,None]-v[y==0]
    risk.append(dict(model=name,target=key,auc=np.mean((d>0)+.5*(d==0)),brier=np.mean((v-y)**2),constant=np.mean((np.mean([r[key] for r in b])-y)**2),actual=y.mean(),prediction=v.mean()))
save('quality',risk)
