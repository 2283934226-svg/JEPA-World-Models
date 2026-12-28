import numpy as np,json,csv
a=list(map(json.loads,open('test.jsonl')))
y=np.array([r['phase'] in ('Approach','Close') for r in a])
train=list(map(json.loads,open('train.jsonl')))
base=np.mean([r['phase'] in ('Approach','Close') for r in train])
with open('phase.csv','w') as f:
 w=csv.writer(f);w.writerow(['training','model','lambda','n','wins','early','over','auc_early','brier_early','constant_early'])
 for file in ['scores','early']:
    data=np.load(file+'.npz')
    for m in data.files:
        p=data[m];v=p[:,1];d=v[y,None]-v[~y]
        for weight in [0,.35]:
            ix=(p[:,0]-weight*v).reshape(-1,12).argmax(1)+12*np.arange(72)
            w.writerow([file,m,weight,len(ix),sum(a[i]['ok'] for i in ix),sum(y[ix]),sum(a[i]['risk'] for i in ix),np.mean((d>0)+.5*(d==0)),np.mean((v-y)**2),np.mean((base-y)**2)])
v=np.array([np.mean([z['phase'] in ('Approach','Close') for z in train if z['j']==r['j']]) for r in a])
d=v[y,None]-v[~y]
print('action only',np.mean((d>0)+.5*(d==0)),np.mean((v-y)**2))
rows=[]
for name,p in data.items():
 m,s=name.split('_')
 for idx in (p[:,0]-.35*p[:,1]).reshape(-1,12).argmax(1)+12*np.arange(72):
    r=a[idx];rows.append({**{k:r[k] for k in ['i','k','j','shape','reason','peak','phase','ok','risk']},'method':m,'seed':int(s),'pr':float(p[idx,1]),'ps':float(p[idx,0])})
json.dump(rows,open('early_choices.json','w'))
for m in ['JEPA','MLP']:
 for ids in [range(33,37),range(37,41),[33,34,37,38],[35,36,39,40]]:
    q=[r for r in rows if r['method']==m and r['i'] in ids]
    print(m,ids,sum(x['ok'] for x in q),sum(x['risk'] for x in q))
picks=[]
for n,i in enumerate([36,33,39,38,35,34,40,37]):
 for m in ['MLP','JEPA']:
    picks.append(next(x for x in rows if x['method']==m and x['i']==i and x['k']==n and x['seed']==2701+n%3))
json.dump(picks,open('early_replay.json','w'))
