import json, csv, copy, math
from pathlib import Path
import numpy as np
import torch as t
from torch import nn
t.set_num_threads(1)
t.use_deterministic_algorithms(True)
out=Path(__file__).resolve().parent
live=[]
def status(msg):
    print(msg,flush=True)
    p=out/'progress.tmp'
    p.write_text(json.dumps(dict(msg=msg,rows=live)))
    p.replace(out/'progress.json')

class Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.gru=kind=='GRU'
        self.enc=nn.GRU(2,32,batch_first=True) if self.gru else nn.Sequential(nn.Flatten(),nn.Linear(16,96),nn.SiLU(),nn.Linear(96,32))
        self.norm=nn.LayerNorm(32)
        self.dyn=nn.Sequential(nn.Linear(33,64),nn.SiLU(),nn.Linear(64,32))
        self.head=nn.Linear(32,2)
    def encode(self,x):
        z=self.enc(x)
        return self.norm(z[0][:,-1] if self.gru else z)
    def forward(self,x,a):
        z=self.encode(x)
        h=self.dyn(t.cat([z,a],1))
        return self.head(h),h

def fit(kind,s,X,F,P):
    t.manual_seed(s)
    net=Net(kind.split("-")[0])
    rng=t.Generator().manual_seed(s)
    initial=hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()
    order=hashlib.sha256()
    ema=copy.deepcopy(net).requires_grad_(False)
    opt=t.optim.AdamW(net.parameters(),lr=.002)
    x=t.Tensor(X[1:601]).repeat_interleave(10,0)
    a=t.Tensor(F[1:601].reshape(-1,1)-3)
    future=t.Tensor(P[1:601,:,:,9:].transpose(0,1,3,2).reshape(-1,8,2)/20.)
    for ep in range(36):
        status(f'Training    {kind}    |    seed {s}    |    epoch {ep+1} / 36')
        for idx in t.randperm(len(x),generator=rng).split(256):
            order.update(idx.numpy().tobytes())
            y,h=net(x[idx],a[idx])
            loss=(y-future[idx,-1]).square().mean()
            if kind.endswith("-JEPA"):
                # Target encodes one future per possible world with its force channel.
                offsets=future[idx].transpose(1,2).reshape(-1,8)
                speed=t.diff(offsets,dim=1,prepend=t.zeros(len(offsets),1))*3
                force=a[idx].repeat_interleave(2,0).expand(-1,8)
                target=ema.encode(t.stack((speed,force),2)).reshape(-1,2,32).mean(1)
                loss=loss+.1*(h-target).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            if kind.endswith("-JEPA"):
                with t.no_grad():
                    for p,q in zip(ema.parameters(),net.parameters()):p.lerp_(q,.03)
    with t.no_grad():
        y,_=net(t.Tensor(X).repeat_interleave(10,0),t.Tensor(F.reshape(-1,1)-3))
        return initial,order.hexdigest(),sum(p.numel() for p in net.parameters()),y.numpy().reshape(-1,10,2)*20

def write(name,data):
    with open(out/name,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader();w.writerows(data)

import hashlib
def evaluate():
    path=out.parent/'04b_active'/'pairs.npz'
    data=np.load(path)
    X,F,P=[data[k] for k in ('history','force','offsets_mm')]
    assert P.shape==(721,10,2,17) and np.max(abs(P[...,:9]))<1e-8
    truth=P[601:,:,:,-1]
    delta=truth[:,:,0]-truth[:,:,1]
    best=abs(delta).max(1)
    scores=[]; details=[];predictions={}
    for s in (2701,2702,2703):
        for name in ('MLP','MLP-JEPA','GRU','GRU-JEPA'):
            init,order,n,y=fit(name,s,X,F,P)
            if len(scores)%4: assert order==scores[-1]['order']
            if '-' in name: assert init==scores[-1]['init']
            predictions[f'{name}_{s}']=y[601:]
            gap=y[:,:,0]-y[:,:,1]
            pick=abs(gap).argmax(1)
            chosen=pick[601:]
            actual=delta[np.arange(120),chosen]
            regret=best-abs(actual)
            signed=gap[601:][np.arange(120),chosen]
            metrics=dict(gap_mae=abs(gap[601:]-delta).mean(1),
                         endpoint_mae=abs(y[601:]-truth).mean((1,2)),
                         optimal=(regret<1e-8).astype(int),regret=regret,
                         noisy_acc=np.array([.5*(1+math.erf(d/4)) for d in np.sign(signed)*actual]))
            for i,j in enumerate(chosen):
                details.append(dict(model=name,seed=s,pair=i+601,force=F[i+601,j],
                                    **{k:v[i] for k,v in metrics.items()}))
            scores.append(dict(model=name,seed=s,**{k:v.mean() for k,v in metrics.items()},
                               params=n,init=init,order=order))
            write('scores.csv',scores);write('pairs.csv',details)
            j=pick[0];a,b=P[0,j]
            interp=lambda arr:np.interp(np.arange(321),np.arange(0,321,20),arr).tolist()
            live.append(dict(model=name,seed=s,mae=scores[-1]['gap_mae'],hits=int(sum(metrics['optimal'])),
                             force=F[0,j],a=interp(a),b=interp(b)))
            status(f'Completed {len(live)} / 12   |   MuJoCo replay   |   Demo pair excluded from scoring')
    np.savez_compressed(out/'predictions.npz',**predictions)
    print('4B data SHA256',hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=='__main__':evaluate()
