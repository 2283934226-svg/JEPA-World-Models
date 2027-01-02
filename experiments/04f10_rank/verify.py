"""Independent checks using raw time series, scalar forwards and non-vectorised sampling."""
from paired import *
from readout import model,stats
from generate import group as simulate,levels
from physics import group as anchor
import torch as t
for q in [0,1,781,3199,3200,3210,3478,4799,6001,6399]:
    row,p=simulate(q,True)
    for k,x in zip(['params','f',None,'resp','y','active','peak','first','tail','velocity','origin'],row):
        if k:np.testing.assert_array_equal(db[k][q],x)
    _,old,_,_=anchor((43010,q))
    np.testing.assert_allclose(p[0],old[:,280:].reshape(2,2,10,160)[:,:,7:9],atol=1e-8,rtol=0)
    np.testing.assert_allclose(old[:,159],db['origin'][q],atol=1e-8,rtol=0)
    over=p[...,:-1]>np.array(levels)[:,None,None,None,None]
    start=np.where(over.any(-1),over.argmax(-1)+2,0)
    np.testing.assert_array_equal(start.transpose(0,1,3,2),row[7])
print('10 fresh replay and activation checks passed')
assert np.unique(db['params'].reshape(-1,2),axis=0).shape[0]==4*n
assert hit.shape==(6*n,2)
for s in seeds:
    wts=dict(np.load(f'../04f9_probe/probe_{s}.npz'))
    for name in ['MLP','GRU','MLP-JEPA','GRU-JEPA','MLP_random','GRU_random']:
        net=model(name.split('_')[0],s,name.endswith('random'))
        for q in [0,3199,3200,3210,4693,6399]:
            k=q%3;w=q%2;draw=(q+s)%8
            e=np.random.default_rng([43011,s,q]).normal(0,.25,(2,8,3,2))[w,draw]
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
                for key,f in [(name,h.numpy()[0]),('raw',np.r_[x.numpy().ravel(),1.5+.5*j,(bound-142)/24,inp])]:
                    weight=wts[key]
                    expected=weight[2:]@((np.r_[f,1]-weight[0])/weight[1])
                    out=np.load(f'pred/out_{key}_{s}.npy',mmap_mode='r')[q,k,w,draw,j]
                    np.testing.assert_allclose(out,expected,rtol=0,atol=1e-8)
print('scalar features and frozen outputs OK')
Y=db['first'][:,1:4,...,0]>0
R=db['limits'][None,1:4,None,None]-db['origin'][:,None,None,None]-db['y'][:,1:4,...,0]
z=Y[:,:,0]!=Y[:,:,1]
den=z.sum((1,2));assert den.sum()==2254 and (den>0).sum()==1664
D={}
tables={(r['method'],r['seed']):r for r in read('scores') if r['zone']=='discordant'}
for m in models:
    tmp=[]
    for s in seeds:
        name='10NN_distance' if m=='10NN' else m
        a=np.load(f'pred/out_{name}_{s}.npy')
        margin=(a[:,:,0,:,:,0]-a[:,:,1,:,:,0])*np.where(Y[:,:,0,None],1,-1)
        ranks=np.where(abs(margin)<=1e-10,.5,margin>0).mean(2)
        err=abs(a[...,1]-R[:,:,:,None,:]).mean((2,3))
        expected=np.array([float(tables[m,str(s)][k]) for k in ('event_rank','probe_mae')])
        np.testing.assert_allclose([ranks[z].mean(),err[z].mean()],expected,atol=1e-11,rtol=0)
        tmp.append(np.stack([(ranks*z).sum((1,2)),(err*z).sum((1,2))],axis=1))
    D[m]=np.mean(tmp,axis=0)
print('all seed-level primary statistics independently verified')
num=np.column_stack([D[m+'-JEPA']-D[m] for m in ('MLP','GRU')])
rng=np.random.default_rng(43040)
boot=[]
for _ in range(10000):
    w=rng.multinomial(n,np.full(n,1/n))
    boot.append((w@num)/(w@den))
ref=np.vstack((num.sum(0)/den.sum(),np.percentile(boot,[2.5,97.5],axis=0)))
rows=[r for r in read('effects') if r['zone']=='discordant' and r['method'].endswith('_delta') and r['metric'] in ('event_rank','probe_mae')]
np.testing.assert_allclose(ref,[[float(r[k]) for r in rows] for k in ['mean','lo','hi']],rtol=0,atol=1e-10)
print('paired group confidence intervals verified')
