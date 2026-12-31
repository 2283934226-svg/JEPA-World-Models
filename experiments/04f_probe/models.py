import copy, hashlib, json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import torch as t
from torch import nn
from physics import SPLIT

t.set_num_threads(1)
t.use_deterministic_algorithms(True)
MODELS=('MLP','MLP-JEPA','GRU','GRU-JEPA')
SEEDS=(2701,2702,2703)
CONDITIONS='HPMN'

def features(d,split,reps,epoch=0):
    # n x worlds x draws x HPMN x 8, shared sensor errors for H,P.
    resp=d['resp']
    n=len(resp)
    noise=np.stack([np.random.default_rng([SPLIT[split]+10,i,epoch]).normal(
        0,.25,(2,reps,1,3,2)) for i in range(n)])
    obs=np.sort(resp[:,:,None]+noise,axis=-1)
    z=np.zeros((n,2,reps,4,8),np.float32)
    z[...,:2,:6]=obs.reshape(n,2,reps,2,6)/20.
    z[...,1:3,6]=np.where(d['f'][:,-1]<=3,1.5,-1.5)[:,None,None,None]
    z[...,:2,7]=1
    assert np.array_equal(z[:,0,:,2:],z[:,1,:,2:])
    return z

class Net(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.gru=name.startswith('GRU')
        self.enc=nn.GRU(2,32,batch_first=True) if self.gru else nn.Sequential(
            nn.Flatten(),nn.Linear(16,96),nn.SiLU(),nn.Linear(96,32))
        self.norm=nn.LayerNorm(32)
        self.dyn=nn.Sequential(nn.Linear(41,64),nn.SiLU(),nn.Linear(64,32))
        self.head=nn.Linear(32,2)

    def encode(self,x):
        z=self.enc(x)
        return self.norm(z[0][:,-1] if self.gru else z)

    def forward(self,x,a,z):
        h=self.dyn(t.cat([self.encode(x),a,z],1))
        return self.head(h),h

def fit(key):
    name,s=key
    t.manual_seed(s)
    rng=t.Generator().manual_seed(s)
    net=Net(name)
    init=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()
    digest=hashlib.sha256()
    ema=copy.deepcopy(net).requires_grad_(False) if name.endswith('JEPA') else None
    opt=t.optim.AdamW(net.parameters(),lr=.002)
    d=dict(np.load('train/obs.npz'))
    x=t.Tensor(d['x']).repeat_interleave(20,0)
    a=t.Tensor(d['f'][:,None,:].repeat(2,1).reshape(-1,1)-3)
    y=t.Tensor(np.load('train/truth.npz')['y'].reshape(-1,8,2)/20)
    offsets=y.transpose(1,2).reshape(-1,8)
    speed=t.diff(offsets,dim=1,prepend=t.zeros(len(offsets),1))*3
    force=a.repeat_interleave(2,0).expand(-1,8)
    target_input=t.stack((speed,force),2).reshape(-1,2,8,2)
    log=[]
    for epoch in range(36):
        z=t.from_numpy(features(d,'train',1,epoch)).reshape(-1,4,8)
        order=t.randperm(len(a),generator=rng)
        digest.update(order.numpy().tobytes())
        digest.update(z.numpy().tobytes())
        sums=np.zeros(2)
        for i in order.split(64):
            idx=i.repeat_interleave(4)
            pred,h=net(x[idx],a[idx],z[i//10].reshape(-1,8))
            task=(pred-y[idx,-1]).square().mean()
            aux=t.zeros(())
            if ema:
                with t.no_grad():
                    target=ema.encode(target_input[i].reshape(-1,8,2)).reshape(-1,2,32).mean(1)
                aux=(h-target.repeat_interleave(4,0)).square().mean()
            loss=task+.1*aux
            opt.zero_grad()
            loss.backward()
            opt.step()
            if ema:
                with t.no_grad():
                    for p,q in zip(ema.parameters(),net.parameters()):
                        p.lerp_(q,.03)
            sums+=len(i)*np.array([task.item(),aux.item()])
        assert np.isfinite(sums).all()
        log.append((sums/len(a)).tolist())
        if (epoch+1)%6==0:
            print(name,s,epoch+1,'/36',log[-1],flush=True)
    with t.no_grad():
        zz=z[:,2:].reshape(-1,8)
        pred=net(x[::10].repeat_interleave(2,0),a[::10].repeat_interleave(2,0),zz)[0]
        p=pred.reshape(-1,2,2,2)
        assert t.equal(p[:,0],p[:,1])
    t.save(net.state_dict(),f'weights/{name}_{s}.pt')
    return dict(model=name,seed=s,init=init,order_noise=digest.hexdigest(),mse=log)

if __name__=='__main__':
    assert json.loads(Path('dev/pilot.json').read_text())['pass']
    Path('weights').mkdir()
    with Pool(6) as pool:
        audit=pool.map(fit,[(m,s) for s in SEEDS for m in MODELS])
    for s in SEEDS:
        rows=[r for r in audit if r['seed']==s]
        assert len({r['order_noise'] for r in rows})==1
        for b in ('GRU','MLP'):
            assert len({r['init'] for r in rows if r['model'].startswith(b)})==1
    Path('weights/audit.json').write_text(json.dumps(audit,indent=2))
