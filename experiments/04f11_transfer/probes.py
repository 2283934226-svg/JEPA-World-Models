"""Frozen 4F-9 readouts; supplementary matched ridge fits use only the old fit partition."""
from infer11 import network,prev,t,sig,MODELS,SEEDS
from generate import publish
import numpy as np,json
from pathlib import Path
from multiprocessing import Pool
old=Path('../04f9_probe')
audit={f"{v['model']}_{v['seed']}":v for v in json.loads((prev/'audit.json').read_text()) if v['arm']=='true'}
stats=np.load(prev/'stats.npy')
def design(d,s,noise):
    n=len(d['x']);shape=(n,3,2,8,2)
    e=np.stack([np.random.default_rng([noise,s,i]).normal(0,.25,(2,8,3,2)) for i in range(n)])
    z=np.zeros((n,2,8,8),np.float32)
    z[...,:6]=np.sort(d['resp'][:,:,None]+e,axis=-1).reshape(n,2,8,6)/20
    z[...,:6]=(z[...,:6]-stats[0])/stats[1]
    z[...,6]=np.where(d['f'][:,-1]<=3,1.5,-1.5)[:,None,None];z[...,7]=1
    start=20*(d['x'][:,:,0]/3+.6).sum(1)
    np.testing.assert_allclose(start,d['origin'],atol=1e-10,rtol=0)
    cap=d['limits'][None,1:4]-start[:,None]
    return dict(hist=d['x'],shape=shape,z=z,cap=np.broadcast_to(cap[:,:,None,None,None],shape).reshape(-1,1))
def states(m,s,x):
    t.manual_seed(s);net=network(m)
    net.load_state_dict(t.load(prev/'weights'/f'{m}_{s}_true.pt',weights_only=True))
    assert sig(net)==audit[f'{m}_{s}']['final']
    net=net.eval().requires_grad_(False).double()
    ctx=net.encode(t.from_numpy(x['hist'])).numpy()
    h=np.empty((len(ctx)*96,32))
    for b in range(0,len(ctx),100):
        z=np.broadcast_to(x['z'][b:b+100,None,:,:,None],(100,3,2,8,2,8)).reshape(-1,8)
        row=np.column_stack((ctx[b:b+100].repeat(96,0),np.tile([1.5,2.],4800),z,
                    np.tile(np.repeat((np.array([128,152,180])-142)/24,32),100),np.ones(9600)))
        h[b*96:b*96+9600]=net.dyn(t.from_numpy(row)).numpy()
    return h,net.head(t.from_numpy(h)).numpy()*20
def augment(h,c,add):
    return np.column_stack((h,c)) if add else h
def run(s):
    fit=design(train,s,42911);ev=design(dev,s,43111)
    wt=dict(np.load(old/f'probe_{s}.npz'));extra={}
    y=np.broadcast_to(train['y'][:,1:4,: ,None],fit['shape']+(2,)).reshape(-1,2)
    target=np.column_stack((fit['cap']-y,y))
    for m in [*MODELS,'10NN']:
        key='10NN_distance' if m=='10NN' else m
        native=np.load(f'pred/{m}_{s}.npy').reshape(-1,2)
        if m=='10NN':he=ev['cap']-native
        else:
            he,check=states(m,s,ev)
            np.testing.assert_allclose(native,check,atol=1e-8,rtol=0)
        mu,sd,*W=wt[key]
        out=((he-mu[:-1])/sd[:-1])@np.array(W)[:,:-1].T+np.array(W)[:,-1]
        assert np.isfinite(out).all()
        np.save(f'pred/out_{m}_{s}.npy',out.reshape(ev['shape']+(3,)))
        if m=='10NN':continue
        ht,_=states(m,s,fit)
        for add in (False,True):
            z=augment(ht,fit['cap'],add)
            a=z.mean(0);b=z.std(0);b[b<1e-10]=1
            X=np.column_stack(((z-a)/b,np.ones(len(z))))
            pen=np.full(X.shape[1],1e-4);pen[-1]=0
            coeff=np.linalg.solve(X.T@X/len(X)+np.diag(pen),X.T@target/len(X))
            extra[m+str(int(add))]=np.vstack((np.r_[a,0],np.r_[b,1],coeff.T))
            v=augment(he,ev['cap'],add)
            yhat=((v-a)/b)@coeff[:-1]+coeff[-1]
            yhat[:,2:]=ev['cap']-yhat[:,2:]
            if not add:np.testing.assert_allclose(yhat[:,:2],out[:,1:],atol=1e-7,rtol=0)
            # Both blocks share c. Changing targets cannot alter their signed separation.
            np.testing.assert_allclose(yhat[:,1]-yhat[:,0],yhat[:,3]-yhat[:,2],rtol=0,atol=1e-7)
            np.save(f'pred/axes{int(add)}_{m}_{s}.npy',yhat.reshape(ev['shape']+(4,)))
            del z,X,v,yhat
        print(m,s,'frozen and coordinate checks passed',flush=True)
    np.savez_compressed(f'axes_{s}.npz',**extra)
def answers():
    ret={}
    for m in [*MODELS,'10NN']:
        ret[m]=[]
        for c in json.loads(Path('live/samples.json').read_text()):
            rows=[]
            for s in SEEDS:
                ix=(c['g'],c['j']-1)
                p=np.load(f'pred/{m}_{s}.npy',mmap_mode='r')[ix]
                g=abs(p[...,0]-p[...,1])
                score=np.load(f'pred/out_{m}_{s}.npy',mmap_mode='r')[ix][...,1,0]
                rows.append(np.stack((g[...,1]-g[...,0],score),-1).transpose(1,0,2).tolist())
            ret[m].append(rows)
    publish('answers',ret)
if __name__=='__main__':
    with np.load(old/'pool.npz') as a:
        train={k:a[k][:3200] for k in ('x','resp','f','origin','y')};train['limits']=a['limits']
    with np.load('pool.npz') as a:dev={k:a[k] for k in ('x','resp','f','origin','limits')}
    with Pool(3) as pool:pool.map(run,SEEDS)
    answers()
    publish('progress',dict(phase='score',label='冻结推理与坐标对照完成    /    正在统计 A 至 E',detail='可切换模型、种子与测量，查看相同世界下的选力',pct=.86))
