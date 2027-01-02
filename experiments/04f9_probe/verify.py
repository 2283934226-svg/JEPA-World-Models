"""Independent checks using raw time series, scalar forwards and non-vectorised sampling."""
from score import *
from probe import model,inputs,labels as fit_labels,stats,M,reg
from generate import group as simulate,levels
from physics import group as anchor
import torch as t
for q in [0,1,781,3199,3200,3210,3478,4799,6001,6399]:
    row,p=simulate(q,True)
    for k,x in zip(['params','f',None,'resp','y','active','peak','first','tail','velocity','origin'],row):
        if k:np.testing.assert_array_equal(db[k][q],x)
    _,old,_,_=anchor((42910,q))
    np.testing.assert_allclose(p[0],old[:,280:].reshape(2,2,10,160)[:,:,7:9],atol=1e-8,rtol=0)
    np.testing.assert_allclose(old[:,159],db['origin'][q],atol=1e-8,rtol=0)
    over=p[...,:-1]>np.array(levels)[:,None,None,None,None]
    start=np.where(over.any(-1),over.argmax(-1)+2,0)
    np.testing.assert_array_equal(start.transpose(0,1,3,2),row[7])
print('10 fresh replay and activation checks passed')
assert np.intersect1d(db['f'][:n,-1],db['f'][n:,-1]).size==0
assert hit.shape==(6*n,2) and fit_labels.shape==(M,3)
for s in seeds:
    wts=dict(np.load(f'probe_{s}.npz'))
    for name in ['MLP','GRU','MLP-JEPA','GRU-JEPA','MLP_random','GRU_random']:
        net=model(name.split('_')[0],s,name.endswith('random'))
        for q in [0,3199,3200,3210,4693,6399]:
            k=q%3;w=q%2;draw=(q+s)%8
            e=np.random.default_rng([42911,s,q]).normal(0,.25,(2,8,3,2))[w,draw]
            base=(np.sort(db['resp'][q,w]+e,axis=1).flatten()/20).astype('f')
            inp=np.r_[((base-stats[0])/stats[1]).astype('f').astype(float),1.5 if db['f'][q,-1]<=3 else -1.5,1]
            bound=db['limits'][k+1]
            z=t.tensor(np.r_[inp,(bound-142)/24,1][None],dtype=t.double)
            for j in (0,1):
                x=t.from_numpy(db['x'][q:q+1]);act=t.tensor([[1.5+.5*j]],dtype=t.double)
                y,h=net(x,act,z)
                if 'random' not in name:
                    ref=np.load(f'pred/{name}_{s}.npy',mmap_mode='r')[q,k,w,draw,j]
                    np.testing.assert_allclose(y.numpy()[0]*20,ref,rtol=0,atol=1e-8)
                if q>=n:
                    for key,f in [(name,h.numpy()[0]),('raw',np.r_[x.numpy().ravel(),1.5+.5*j,(bound-142)/24,inp])]:
                        weight=wts[key]
                        expected=weight[2:]@((np.r_[f,1]-weight[0])/weight[1])
                        actual=np.load(f'pred/out_{key}_{s}.npy',mmap_mode='r')[q-n,k,w,draw,j]
                        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-8)
                else:
                    ix0=np.ravel_multi_index((q,k,w,draw,j),(n,3,2,8,2))
                    np.testing.assert_allclose(fit_labels[ix0],np.r_[db['first'][q,k+1,w,j,0]>0,bound-db['origin'][q]-db['y'][q,k+1,w,j]])
print('training/evaluation alignment, independent scalar features and frozen outputs OK')
Y=db['first'][n:,1:4,...,0]>0
total=[]
for m in ['GRU-JEPA','raw']:
    arr=np.stack([np.load(f'pred/out_{m}_{s}.npy',mmap_mode='r')[...,0] for s in seeds])
    val=(arr>=0).mean((0,4))
    assert val.shape==Y.shape
    tp=(val*Y).sum((1,2,3));tn=((1-val)*~Y).sum((1,2,3))
    total.append(np.stack([tp,tn]))
    a=arr[:,:,:,0]-arr[:,:,:,1]
    # signed difference in scores at the same force, same measurement index
    diff=np.where(Y[:,:,0,None],a,-a)
    keep=Y[:,:,0]!=Y[:,:,1]
    acc=np.where(abs(diff)<=1e-10,.5,diff>0).mean((0,3))[keep].mean()
    r=next(row for row in table('summary') if row['method']==m and row['zone']=='all')
    np.testing.assert_allclose(acc,float(r['twin_rank']),atol=1e-10)
den=Y.sum((1,2,3));u,v=total[0]-total[1]
rng=np.random.default_rng(42940)
boot=[]
for _ in range(10000):
    w=rng.multinomial(n,np.full(n,1/n))
    boot.append(.5*((w@u)/(w@den)+(w@v)/(w@(12-den))))
r=next(a for a in table('effects') if a['source']=='GRU-JEPA' and a['reference']=='raw' and a['metric']=='BA')
np.testing.assert_allclose([.5*(u.sum()/den.sum()+v.sum()/(12*n-den.sum())),*np.percentile(boot,[2.5,97.5])],
                           [float(r[k]) for k in ['mean','lo','hi']],rtol=0,atol=1e-10)
print('Discordant twin rank and primary paired bootstrap passed')
