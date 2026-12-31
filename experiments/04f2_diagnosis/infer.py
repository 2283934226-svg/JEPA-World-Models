"""Development-only, candidate-order independent prediction and frozen probes."""
from common import *
import csv
from multiprocessing import Pool

def measurements(seed):
    d=data('dev')
    e=np.stack([np.random.default_rng([42211,i,seed]).normal(0,.25,(2,8,1,3,2))
                for i in range(len(d['x']))])
    resp=np.sort(d['resp'][:,:,None]+e,axis=-1)
    z=np.zeros((len(e),2,8,4,8),np.float32)
    z[...,:2,:6]=resp.reshape(len(e),2,8,2,6)/20.
    z[...,:2,7]=1
    z[...,1:3,6]=np.where(d['f'][:,-1]<=3,1.5,-1.5)[:,None,None,None]
    assert np.array_equal(z[:,0,:,2:],z[:,1,:,2:])
    return z

def train_design(d,z,c):
    h=np.repeat(d['x'].reshape(len(d['x']),16),z.shape[0]//len(d['x']),0)
    return np.c_[h,z[:,c,:]]

def nn(bank,query,c,legacy=False,omit=False):
    targets=train_y
    total=np.zeros((len(query),10,2))
    epochs=bank.shape[0] if c<2 else 1
    f0=(tr if omit else dv)['f'][:,-1]
    f0=np.repeat(f0,len(query)//len(f0))
    # For the tenth force, bracket the requested F0 using each neighbour's 10 actual forces.
    grid=tr['f'].repeat(2,0)
    for e in range(epochs):
        X=train_design(tr,bank[e],c)
        Y=query
        if legacy:
            sd=X.std(0)
            sd[sd<1e-10]=1
            mu=X.mean(0)
            X,Y=(X-mu)/sd,(Y-mu)/sd
        for i in range(0,len(Y),400):
            y=Y[i:i+400]
            dist=(y*y).sum(1,keepdims=True)+(X*X).sum(1)-2*y@X.T
            if omit:
                ids=np.arange(i,i+len(y))//2
                dist[np.arange(len(y)),2*ids]=np.inf
                dist[np.arange(len(y)),2*ids+1]=np.inf
            idx=dist.argsort(axis=1,kind='stable')[:,:10] if legacy else np.argpartition(dist,9,axis=1)[:,:10]
            tavg=targets[idx].mean(1)
            if not legacy:
                fs=grid[idx]
                u=f0[i:i+len(y),None,None]
                low=np.where(fs<=u,fs,-np.inf).argmax(2)
                high=np.where(fs>=u,fs,np.inf).argmin(2)
                v=grid[idx,low]
                w=grid[idx,high]
                assert np.all(w>=v)
                weight=np.divide(u[:,:,0]-v,w-v,out=np.zeros_like(v),where=w>v)
                tavg[:,9]=(targets[idx,low]*(1-weight[:,:,None])+targets[idx,high]*weight[:,:,None]).mean(1)
            total[i:i+len(y)]+=tavg
    return total/epochs

@t.no_grad()
def neural(net,x,z,f):
    # x per group, z per observation. Rows in group/world/draw/condition order.
    e=net.encode(t.from_numpy(x)).numpy()
    h=np.repeat(e,len(z)//len(e),axis=0)
    active=np.repeat(f,len(z)//len(e),axis=0)
    def predict(forces):
        inp=np.concatenate([np.broadcast_to(h[:,None],(len(z),10,32)),
                            forces[:,:,None]-3,np.broadcast_to(z[:,None],(len(z),10,8))],axis=2)
        latent=net.dyn(t.from_numpy(inp))
        y=net.head(latent).numpy()*20
        return y,latent[:,4].numpy()
    y,hidden=predict(active)
    perm=np.random.default_rng(42204).permutation(10)
    other,_=predict(active[:,perm])
    assert np.array_equal(other[:,perm.argsort()].astype('f'),y.astype('f'))
    return y.astype('f'),h,hidden

def readout(X,Y,truth_gap):
    # One common ridge regressor per layer, fit to train states only.
    y=Y[:1200].astype(float)
    mu=X[:1200].mean(0)
    sd=X[:1200].std(0)
    sd[sd<1e-8]=1
    x=(X-mu)/sd
    u=x[:1200]
    w=np.linalg.solve(u.T@u+1.2*np.eye(x.shape[1]),u.T@(y-y.mean()))
    pred=(x[1200:]@w+y.mean()).reshape(-1,2,8)
    diff=pred[:,0]-pred[:,1]
    actual=truth_gap[:,0]-truth_gap[:,1]
    return (1-((diff-actual)**2).sum()/(actual**2).sum(),abs(diff-actual).mean())

def worker(key):
    model,arm,s=key
    stat=ST if arm=='std' else None
    z0=measurements(s)
    query=scale(z0,stat).reshape(-1,4,8)
    bank=scale(TRAIN,stat)
    # Extra in-sample probe data with independent sensor draws.
    orig=features(tr,'train',1,37).reshape(-1,4,8)
    frozen=scale(orig,stat)
    if model=='10NN':
        legacy=arm=='legacy'
        if legacy:
            bank=features(tr,'train',1,36).reshape(1,-1,4,8)
        out=[]
        for c in range(4):
            out.append(nn(bank,train_design(dv,query,c),c,legacy))
        y=np.stack(out,1).astype('f')
        fit_out=nn(bank,train_design(tr,frozen,1),1,legacy,True)[:,4]
        layers={'input':np.vstack([train_design(tr,frozen,1),train_design(dv,query,1)])}
    else:
        net=Net(model)
        folder=BASE/'weights' if arm=='raw' else Path('weights')
        net.load_state_dict(t.load(folder/f'{model}_{s}.pt',weights_only=True,map_location='cpu'))
        net.double().eval()
        a,h1,m1=neural(net,tr['x'],frozen[:,1],tr['f'])
        b,h2,m2=neural(net,dv['x'],query.reshape(-1,8),dv['f'])
        y=b.reshape(-1,4,10,2)
        fit_out=a[:,4]
        h=np.vstack([h1,h2[1::4]])
        layers={'history':h,'input':np.c_[h,np.vstack([frozen[:,1],query[:,1]])],
                'hidden':np.vstack([m1,m2[1::4]])}
    layers['head']=np.vstack([fit_out,y[:,1,4]]).astype(float)
    gt=(z0[...,1,5]-z0[...,1,4])*20.
    train_gap=(orig[:,1,5]-orig[:,1,4])*20.
    rows=[]
    for name,X in layers.items():
        r,err=readout(X.astype(float),train_gap,gt)
        rows.append(dict(model=model,arm=arm,seed=s,layer=name,r2=r,mae_mm=err))
    a=y.reshape(len(dv['x']),2,8,4,10,2)
    assert np.isfinite(a).all() and np.array_equal(a[:,0,:,2:],a[:,1,:,2:])
    np.save(f'pred/{model}_{arm}_{s}.npy',a)
    print(key,'ready',flush=True)
    return rows

if __name__=='__main__':
    tr=data('train')
    train_y=truth('train')[:,:,:,-1].reshape(-1,10,2)
    dv=data('dev')
    TRAIN,ST=train_inputs()
    np.testing.assert_array_equal(ST,np.load('stats.npy'))
    assert Path('weights/audit.json').exists()
    Path('pred').mkdir(exist_ok=True)
    keys=[('10NN',arm,s) for arm in ('raw','std','legacy') for s in SEEDS]+[(m,arm,s) for m in MODELS for arm in ('raw','std') for s in SEEDS]
    with Pool(7) as p:
        rows=[r for rs in p.map(worker,keys,chunksize=1) for r in rs]
    with open('probe.csv','w') as fp:
        w=csv.DictWriter(fp,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
