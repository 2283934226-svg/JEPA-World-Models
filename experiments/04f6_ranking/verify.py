"""Cross-check with sorting the full order, unweighted cell means and a separate bootstrap."""
import numpy as np, csv
from pathlib import Path
src=Path('../04f5_match')
db=dict(np.load('world_metrics.npz')); d=dict(np.load(src/'pool.npz'))
T=np.ptp(d['y'][:,1:],axis=-1)
f=d['f'][:,None,None,:]
ids=np.argsort(T,axis=-1)[...,::-1]
truth=np.take_along_axis(T,ids,axis=-1)
assert (truth[...,0]-truth[...,1]>=1e-8).all() and (truth[...,1]-truth[...,2]>=1e-8).all()
np.testing.assert_array_equal(db['first'],ids[...,0].ravel())
q=np.ptp(d['y'][:,0],axis=-1)
oracle=(q.max(-1,keepdims=True)-q)<1e-8
rev=~np.take_along_axis(oracle[:,None],ids[...,0:1],axis=-1)[...,0]
cell=d['active'][:,1:].any(-1)*2+rev
np.testing.assert_array_equal(cell.ravel(),db['cell'])
active=np.take_along_axis(d['active'][:,1:],ids[...,:2],axis=-1).any(-1)
m=np.take_along_axis(d['peak'][:,1:].max(-1),ids[...,:2],axis=-1).max(-1)
np.testing.assert_array_equal(active.ravel(),db['touch'])
np.testing.assert_allclose((d['limits'][1:,None]-m).ravel(),db['clearance'])
X=db['X'];cols=list(db['cols']);scores=list(csv.DictReader(open('scores.csv')))
for i,name in enumerate(db['models']):
    for j,s in enumerate(db['seeds']):
        pred=np.ptp(np.load(src/'pred'/f'{name}_{s}.npy'),axis=-1)
        ranked=np.take_along_axis(pred,ids[...,None,:],axis=-1)
        assert (ranked[...,0]!=ranked[...,1]).all()
        rank=np.lexsort((np.broadcast_to(f[...,None,:],pred.shape),-pred),axis=-1)
        assert (rank[...,0]==np.load(src/'decisions.npz')['choice'][i,j]).all()
        win=ranked[...,0]>ranked[...,1]
        chosen=np.argmax(ranked,axis=-1)
        L=truth[...,0,None]-np.take_along_axis(truth,chosen,axis=-1)
        tests=dict(pair=win,top1=chosen==0,L=L,pA=chosen==1,pB=(chosen>1)&~win,pC=(chosen>1)&win)
        for z in 'ABC':tests['L'+z]=L*tests['p'+z]
        for key,arr in tests.items():
            np.testing.assert_allclose(X[i,j,:,cols.index(key)],arr.mean(-1).ravel(),rtol=0,atol=1e-11)
        r=next(t for t in scores if t['method']=='CR' and t['zone']=='all' and t['model']==name and t['seed']==str(s))
        for key,arr in tests.items():
            val=np.mean([arr[:,l][cell[:,l]==b].mean() for l in range(3) for b in [0,1,3]])
            assert abs(val-float(r[key]))<1e-10
    print(name,'full-order checks OK',flush=True)
# Each of the 10 forecast values is placed first exactly once under cyclic shifts.
# All 10! uniform permutations give 1/2 and 1/10 in expectation. Simulate a seeded shuffle as a negative control.
rng=np.random.default_rng(42641)
perm=rng.random((3200,3,2,8,10)).argsort(axis=-1)
P=np.take_along_axis(perm,ids[...,None,:],axis=-1)
for flag,target in [(P[...,0]>P[...,1],.5),(P.argmax(-1)==0,.1)]:
    val=np.mean([flag[:,l][cell[:,l]==b].mean() for l in range(3) for b in [0,1,3]])
    print('shuffled rank control',val);assert abs(val-target)<.01
rng=np.random.default_rng(42640)
D=(X[3,:,:,0]-X[2,:,:,0]).mean(0).reshape(3200,3,2)
W=np.stack([cell[:,l]==b for l in range(3) for b in [0,1,3]])
M=np.stack([D[:,l]*(cell[:,l]==b) for l in range(3) for b in [0,1,3]])
B=[]
for _ in range(50):
    w=rng.multinomial(3200,np.ones(3200)/3200,size=200).astype(float)
    B.extend(((w@M.sum(2).T)/(w@W.sum(2).T)).mean(1))
r=next(r for r in csv.DictReader(open('effects.csv')) if (r['zone'],r['family'],r['metric'])==('all','GRU','pair'))
np.testing.assert_allclose(np.percentile(B,[2.5,97.5]),[float(r[k]) for k in ('lo','hi')],atol=1e-11,rtol=0)
print('Main interval verified independently. 2,304,000 decisions checked.')
