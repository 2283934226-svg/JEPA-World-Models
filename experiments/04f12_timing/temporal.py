"""Frozen 4F-9 readouts; supplementary matched ridge fits use only the old fit partition."""
from infer12 import network,prev,t,sig,MODELS,SEEDS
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
from events import delta,cohort,mode
def features(m,s,x,base):
    n=len(x['hist'])
    if m=='raw':
        return np.column_stack((x['hist'].reshape(n,16).repeat(96,axis=0),np.tile([1.5,2],n*48),
            np.tile(np.repeat((np.array([128,152,180])-142)/24,32),n),
            np.broadcast_to(x['z'][:,None,:,:,None],x['shape']+(8,)).reshape(-1,8)))
    y=np.load(base/f'pred/{m}_{s}.npy',mmap_mode='r')[:n].reshape(-1,2)
    if m=='10NN':return x['cap']-y
    h,check=states(m,s,x)
    np.testing.assert_allclose(check,y,atol=1e-8,rtol=0)
    return h

def run(s):
    fit=design(train,s,42911);ev=design(dev,s,43211)
    wt=dict(np.load(old/f'probe_{s}.npz'));extra={}
    expand=lambda a:np.broadcast_to(a[:,1:4,:,None,:,0],fit['shape']).ravel()
    times=expand(train['first']);hit=times>0
    c=mode(expand(train['velocity'])[hit]);w=1/(3*np.bincount(c)[c])
    Y=(np.load('pred/fit_paths.npy',mmap_mode='r')-train['origin'][:,None,None,None,None,None]).reshape(-1,320)
    for m in [*MODELS,'10NN','raw']:
        mu,sd,gate,*_=wt['10NN_distance' if m=='10NN' else m]
        def norm(h):
            return np.column_stack(((h-mu[:-1])/sd[:-1],np.ones(len(h))))
        h=features(m,s,fit,old)
        std=h.std(0);std[std<1e-10]=1
        np.testing.assert_allclose(h.mean(0),mu[:-1],atol=1e-10)
        np.testing.assert_allclose(std,sd[:-1],atol=1e-10)
        X=norm(h);del h
        reg=np.diag([1e-4]*(X.shape[1]-1)+[0.])
        a=X[hit]
        bt=np.linalg.solve(a.T@a/len(a)+reg,a.T@times[hit]/len(a))
        aw=a.T*w
        bc=np.linalg.solve(aw@a+reg,aw@np.eye(3)[c])
        # One target path per action shared by all 8 noisy measurements.
        avg=X.reshape(-1,8,2,X.shape[-1]).mean(1).reshape(-1,X.shape[-1])
        by=np.linalg.solve(X.T@X/len(X)+reg,avg.T@Y/len(Y))
        extra[m]=np.column_stack((bt,bc,by))
        E=norm(features(m,s,ev,Path('.')))
        clock=np.column_stack((E@gate,np.clip(E@bt,1,160),(E@bc).argmax(1))).reshape(*ev['shape'],3)
        z=E.reshape(*ev['shape'],-1)[main]
        curve=delta((z@by).reshape(len(z),2,8,2,2,160))
        assert np.isfinite(clock).all() and np.isfinite(curve).all()
        np.save(f'pred/clock_{m}_{s}.npy',clock)
        np.save(f'pred/curve_{m}_{s}.npy',curve)
        print(s,m,flush=True)
        del X,E
    np.savez(f'temporal_{s}.npz',**extra)

def answers():
    ret={}
    for m in [*MODELS,'10NN']:
        ret[m]=[]
        for a in json.loads(Path('live/samples.json').read_text()):
            ix=(a['g'],a['j']-1);rows=[]
            for s in SEEDS:
                p=np.load(f'pred/{m}_{s}.npy',mmap_mode='r')[ix]
                d=delta(p[...,None])[...,0]
                v=np.load(f'pred/clock_{m}_{s}.npy',mmap_mode='r')[ix][...,1,:2]
                rows.append(np.dstack((d,v)).transpose(1,0,2).tolist())
            ret[m].append(rows)
    publish('answers',ret)
if __name__=='__main__':
    with np.load(old/'pool.npz') as a:
        train={k:a[k][:3200] for k in ('x','resp','f','origin','first','velocity')};train['limits']=a['limits']
    with np.load('pool.npz') as a:
        dev={k:a[k] for k in ('x','resp','f','origin','limits')}
        main=cohort(a)[2]
    print('main',main.sum(),flush=True)
    with Pool(3) as pool:pool.map(run,SEEDS)
    answers()
    publish('progress',dict(phase='score',label='时间探针已拟合    /    正在统计真实翻转与预测误差',detail='可切换模型、种子与测量。探针从旧开发数据学习，原模型仅预测终点。',pct=.88))
