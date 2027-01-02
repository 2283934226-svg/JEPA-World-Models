"""Paired cluster bootstrap. All methods and cells share a single group draw."""
from paired import *
d=np.load('paired.npz')
fields=list(d['fields'])
V=d['values'][:5].mean(1)
assert list(d['methods'])[:5]==models
common=['event_rank','probe_mae']
reg=['probe_order','probe_mae','native_order','native_mae','probe_difference_mae','probe_mean_mae','native_difference_mae','native_mean_mae']
jobs={}
def add(key,z,names):
    idx,inverse=np.unique(group[z],return_inverse=True)
    data=V[:,[fields.index(k) for k in names]][:,:,z].reshape(-1,z.sum())
    matrix=np.stack([np.bincount(inverse)]+[np.bincount(inverse,weights=a) for a in data],axis=1)
    jobs[key]=(idx,matrix,names)
add('discordant',dis,common+['both_correct','rank_not_both','both_positive','both_negative','probe_difference_mae','probe_mean_mae','probe_event_rank','native_mae','native_event_rank','native_difference_mae','native_mean_mae'])
add('all',full,['probe_mae','native_mae','accuracy'])
for k in ('dis_order','all_order','free_order','both_order'):add(k,zones[k],reg)
for k in list(zones)[6:]:add(k,zones[k],common)
for k,z in keep.items():add(k,z,common)
R=10000;rng=np.random.default_rng(43040)
results={k:[] for k in jobs}
for b in range(0,R,200):
    w=rng.multinomial(n,np.full(n,1/n),size=200).astype(float)
    for k,(idx,m,names) in jobs.items():
        t=w[:,idx]@m
        assert t[:,0].min()>0
        results[k].append((t[:,1:]/t[:,:1]).reshape(200,5,-1))
results={k:np.vstack(v) for k,v in results.items()}
results['equal']=np.mean([results[k] for k in keep],axis=0)
rows=[]
scores={(x['zone'],x['method'],x['seed']):x for x in read('scores')}
def contrast(x):
    return np.concatenate([x,x[:,1:2]-x[:,0:1],x[:,3:4]-x[:,2:3]],axis=1)
for k,dist in results.items():
    keys=common if k=='equal' else jobs[k][2]
    p=contrast(np.array([[[float(scores[k,m,str(s)][a]) for a in keys] for m in models] for s in seeds]))
    lo,hi=np.percentile(contrast(dist),[2.5,97.5],axis=0)
    for j,label in enumerate(models+['MLP_delta','GRU_delta']):
        for l,a in enumerate(keys):
            rows.append(dict(zone=k,metric=a,method=label,mean=p[:,j,l].mean(),lo=lo[j,l],hi=hi[j,l],**dict(zip(map(str,seeds),p[:,j,l]))))
write('effects',rows)
checks=[]
for r in rows:
    if r['zone']=='discordant' and r['metric'] in common and r['method'].endswith('_delta'):
        ok=r['lo']>0 and r['mean']>=(.01 if r['metric']=='event_rank' else .1) and min(r[str(s)] for s in seeds)>0
        checks.append(bool(ok));print(r,ok)
assert len(checks)==4
print('joint criterion:',all(checks))
publish('progress',dict(phase='stats',label='10,000 次配对重采样完成    /    正在复核',detail='可切换模型和测量，核对两侧触限分数与实际终点',pct=.98))
