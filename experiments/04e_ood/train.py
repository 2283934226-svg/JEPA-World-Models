"""Train on 4D only. No 4E evaluation data needed."""
import csv, copy, hashlib
from pathlib import Path
import numpy as np
import torch as t
from torch import nn

t.set_num_threads(1)
t.use_deterministic_algorithms(True)
SEEDS=(2701,2702,2703)
MODELS=('MLP','MLP-JEPA','GRU','GRU-JEPA','MLP-Diff','GRU-Diff','MLP-Traj','GRU-Traj')
SOURCE=Path('../04d_nonlinear/data.npz')
def status(s):
    print(s,flush=True)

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
    if kind.endswith("-Traj"):
        net.aux=nn.Linear(32,14)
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
            if kind.endswith(("-JEPA","-Diff")):
                # Target encodes one future per possible world with its force channel.
                offsets=future[idx].transpose(1,2).reshape(-1,8)
                speed=t.diff(offsets,dim=1,prepend=t.zeros(len(offsets),1))*3
                force=a[idx].repeat_interleave(2,0).expand(-1,8)
                branches=ema.encode(t.stack((speed,force),2)).reshape(-1,2,32)
                target=branches.mean(1) if kind.endswith("-JEPA") else (branches[:,0]-branches[:,1])*.5
                loss=loss+.1*(h-target).square().mean()
            if kind.endswith("-Traj"):
                loss=loss+.1*(net.aux(h)-future[idx,:-1].reshape(-1,14)).square().mean()
            opt.zero_grad();loss.backward();opt.step()
            if kind.endswith(("-JEPA","-Diff")):
                with t.no_grad():
                    for p,q in zip(ema.parameters(),net.parameters()):p.lerp_(q,.03)
    t.save(net.state_dict(),f'weights/{kind}_{s}.pt')
    return dict(model=kind,seed=s,init=initial,order=order.hexdigest(),
                train_params=sum(p.numel() for p in net.parameters()))

def restore(kind,s):
    net=Net(kind.split('-')[0])
    if kind.endswith('-Traj'):
        net.aux=nn.Linear(32,14)
    net.load_state_dict(t.load(f'weights/{kind}_{s}.pt',map_location='cpu',weights_only=True))
    return net.eval()

if __name__=='__main__':
    Path('weights').mkdir(exist_ok=True)
    d=np.load(SOURCE)
    p=d['position'][:601]
    p=p-p[:,0:1,0:1,8:9]
    with open('audit.csv','w') as file:
        w=csv.DictWriter(file,lineterminator='\n',fieldnames=['model','seed','init','order','train_params'])
        w.writeheader()
        for seed in SEEDS:
            batch_digest=None
            init={}
            for model in MODELS:
                row=fit(model,seed,d['history'][:601],d['force'][:601],p)
                assert init.setdefault(model.split('-')[0],row['init'])==row['init']
                if batch_digest is None:
                    batch_digest=row['order']
                assert batch_digest==row['order']
                w.writerow(row)
                file.flush()
