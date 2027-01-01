from ranking import *
db=dict(np.load('world_metrics.npz'))
cols=list(db['cols'])
metrics=['pair','top1','L']
V=db['X'][..., [cols.index(k) for k in metrics]]
# All positive differences favour JEPA.
D=(V[[1,3]]-V[[0,2]])*np.array([1,1,-1])
data=D.transpose(2,1,0,3).reshape(N,3,6)
rows=[];areas=['all','active','near','far','boundary','CR11','CR01','CR00','boundary1','far1','boundary5','far5']+[f'margin{b}' for b in range(5)]
zones=[masks[z] for z in areas];nm=len(areas)
for l in (128,152,180):
    for b in range(5):
        sel=(lim==l)&(dbin==b)&(weights['CR']>0)
        sides=[sel&masks[s] for s in ['boundary','far']]
        counts=[np.unique(grp[s]).size for s in sides]
        include=min(counts)>=20
        rows.append(dict(limit=l,margin_bin=b,boundary_groups=counts[0],far_groups=counts[1],include=int(include)))
        if include:zones.extend(sides)
save('support',rows)
def extend(v):
    # v: bootstrap draws x regions x metrics
    same=v[:,nm:].reshape(len(v),-1,2,6).mean(1)
    v=np.concatenate([v[:,:nm],same],1)
    out=[v[:,areas.index('boundary'+k)]-v[:,areas.index('far'+k)] for k in ['','1','5']]
    return np.concatenate([v,np.stack(out+[same[:,0]-same[:,1]],1)],1)
names=areas+['balanced_boundary','balanced_far','interaction','interaction1','interaction5','balanced_interaction']
Z=np.stack(zones).astype(float)
point=Z*weights['CR']
per=extend(np.einsum('zn,nsd->szd',point/point.sum(1,keepdims=True),data))
# Recompute denominators for each CR stratum; skip zero columns for fast batched multiplication.
X=np.c_[np.ones(N),data.mean(1)]
parts=[]
for l in range(3):
    for c in [0,1,3]:
        select=(cell==c)&(lev==l)
        ids2=np.flatnonzero(select)
        idx=np.flatnonzero(Z[:,ids2].any(1))
        h=(Z[idx][:,ids2].T[:,:,None]*X[ids2,None,:]).reshape(len(ids2),-1)
        uniq,sub=np.unique(grp[ids2],return_inverse=True)
        mat=np.zeros((len(uniq),h.shape[1]))
        np.add.at(mat,sub,h)
        parts.append((idx,uniq,mat))
def apply(W):
    sums=np.zeros((len(W),len(zones),7))
    for idx,uniq,mat in parts:
        z=(W[:,uniq]@mat).reshape(len(W),len(idx),7)
        sums[:,idx]+=z/z[:,0:1,0:1]
    assert (sums[:,:,0]>0).all()
    return extend(sums[:,:,1:]/sums[:,:,:1])
np.testing.assert_allclose(apply(np.ones((1,n)))[0],per.mean(0),atol=1e-12)
rng=np.random.default_rng(42640);B=[]
for i in range(20):
    B.append(apply(rng.multinomial(n,np.full(n,1/n),size=500).astype(float)))
    if i%5==4:print('paired draws',500*(i+1),flush=True)
lo,hi=np.quantile(np.concatenate(B),[.025,.975],axis=0)
results=[]
for j,z in enumerate(names):
    for k in range(6):
        v=per[:,j,k]
        results.append(dict(zone=z,family=['MLP','GRU'][k//3],metric=metrics[k%3],gain=v.mean(),lo=lo[j,k],hi=hi[j,k],**dict(zip(map(str,seeds),v))))
save('effects',results)
