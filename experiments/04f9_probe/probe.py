"""Linear readouts. Frozen net input order is copied from 4F-4, checked against infer9."""
from infer9 import network,prev,t,sig,MODELS,SEEDS
import numpy as np,json,csv
from pathlib import Path
from multiprocessing import Pool
n=3200
M=n*3*2*8*2
reg=1e-4
shape=(2*n,3,2,8,2)
db=dict(np.load('pool.npz'))
pos=db['limits'][None,1:4,None,None]-db['origin'][:,None,None,None]
target=pos[...,None]-db['y'][:,1:4]
hit=(db['first'][:,1:4,...,0]>0)
expand=lambda v:np.broadcast_to(v,shape).reshape(-1)
# Only fit targets are created here. Never fit to held-out labels.
labels=np.stack([expand(a[:,:,:,None])[:M] for a in (hit,target[...,0],target[...,1])],axis=1)
cap=expand(pos[:,:,:,None])
actions=expand(np.array([1.5,2.]))
limits=expand(((db['limits'][1:4]-142)/24)[None,:,None,None,None])
audit={f"{v['model']}_{v['seed']}":v for v in json.loads((prev/'audit.json').read_text()) if v['arm']=='true'}
stats=np.load(prev/'stats.npy')
def inputs(s):
    e=np.stack([np.random.default_rng([42911,s,i]).normal(0,.25,(2,8,3,2)) for i in range(2*n)])
    z=np.zeros((2*n,2,8,8),np.float32)
    z[...,:6]=np.sort(db['resp'][:,:,None]+e,axis=-1).reshape(2*n,2,8,6)/20
    z[...,:6]=(z[...,:6]-stats[0])/stats[1]
    z[...,6]=np.where(db['f'][:,-1]<=3,1.5,-1.5)[:,None,None];z[...,7]=1
    return z
def model(m,s,random=False):
    t.manual_seed(s);net=network(m);entry=audit[f'{m}_{s}']
    assert sig(net)==entry['init']
    if not random:
        net.load_state_dict(t.load(prev/'weights'/f'{m}_{s}_true.pt',weights_only=True))
        assert sig(net)==entry['final']
    return net.eval().requires_grad_(False).double()
def hidden(m,s,z,random):
    net=model(m,s,random)
    with t.no_grad():
        ctx=net.encode(t.from_numpy(db['x'])).numpy()
        states=np.empty((2*M,32))
        for b in range(0,len(ctx),100):
            sl=slice(b*96,(b+100)*96)
            v=np.broadcast_to(z[b:b+100,None,:,:,None],(100,3,2,8,2,8)).reshape(-1,8)
            row=np.column_stack((ctx[b:b+100].repeat(96,axis=0),actions[sl],v,limits[sl],np.ones(len(v))))
            states[sl]=net.dyn(t.from_numpy(row)).numpy()
        if not random:
            ref=pred(m,s)
            np.testing.assert_allclose(net.head(t.from_numpy(states)).numpy()*20,ref,atol=1e-8,rtol=0)
    return states
def pred(m,s):
    return np.load(f'pred/{m}_{s}.npy',mmap_mode='r').reshape(2*M,2)
def features(s):
    z=inputs(s)
    yield 'force_limit',np.column_stack((actions,limits))
    h=np.column_stack((db['x'].reshape(2*n,16).repeat(96,axis=0),actions,limits))
    yield 'history',h
    yield 'raw',np.column_stack((h,np.broadcast_to(z[:,None,:,:,None],shape+(8,)).reshape(2*M,8)))
    del h
    for m in ('MLP','GRU'):
        yield m+'_random',hidden(m,s,z,True)
    for m in MODELS:
        states=hidden(m,s,z,False)
        yield m,states
        if m=='GRU-JEPA':yield 'permuted',states
        del states
    for m in [*MODELS,'10NN']:
        v=pred(m,s)
        yield m+'_head',v
        yield m+'_distance',cap[:,None]-v
def fit(a,targets):
    # Minimise balanced logistic loss with L2 penalty via damped Newton steps.
    count=len(a);y=targets[:,0]
    sw=np.where(y>0,.5/y.sum(),.5/(count-y.sum()))
    pen=np.full(a.shape[1],reg);pen[-1]=0
    beta=np.zeros(len(pen));lin=a@beta
    for it in range(60):
        p=1/(1+np.exp(-np.clip(lin,-700,700)))
        g=a.T@(sw*(p-y))+pen*beta
        if abs(g).max()<1e-8:break
        H=a.T@(a*(sw*p*(1-p))[:,None])+np.diag(pen)
        step=np.linalg.solve(H,g)
        # Backtrack using the same objective, without consulting evaluation scores.
        loss=lambda b,v: sw@np.logaddexp(0,(1-2*y)*v)+.5*pen@(b*b)
        base=loss(beta,lin);move=a@step;f=1.
        while loss(beta-f*step,lin-f*move)>base-1e-4*f*(g@step):
            f*=.5
            assert f>1e-10
        beta-=f*step;lin-=f*move
    assert abs(g).max()<1e-8
    ridge=np.linalg.solve(a.T@a/count+np.diag(pen),a.T@targets[:,1:]/count)
    return np.column_stack((beta,ridge)),it,abs(g).max()
def run(s):
    weights={};rows=[]
    for name,z in features(s):
        mu=z[:M].mean(0);std=z[:M].std(0);std[std<1e-10]=1
        x=np.ones((M,len(mu)+1));x[:,:-1]=(z[:M]-mu)/std
        target_fit=labels if name!='permuted' else labels[np.random.default_rng(42920+s).permutation(M)]
        w,it,err=fit(x,target_fit)
        weights[name]=np.vstack((np.r_[mu,0],np.r_[std,1],w.T))
        x[:,:-1]=(z[M:]-mu)/std
        out=x@w
        assert np.isfinite(out).all()
        np.save(f'pred/out_{name}_{s}.npy',out.reshape((n,3,2,8,2,3)))
        print(s,name,it,err,flush=True)
        rows.append([name,it,err])
        del x,z
    np.savez_compressed(f'probe_{s}.npz',**weights)
    Path(f'live/{s}.json').write_text(json.dumps(rows))
if __name__=='__main__':
    with Pool(3) as jobs:jobs.map(run,SEEDS)
