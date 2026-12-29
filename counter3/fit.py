import json,sys,copy,csv
from pathlib import Path
import numpy as np
sys.path.insert(0,'../lift_gate')
from decision import Decision,nn,t
import torch.nn.functional as F
t.use_deterministic_algorithms(True)
data=[json.load(open(f'raw/{i:03}.json')) for i in range(144)]
assert len({d['rows'][0]['state'] for d in data})==144
assert all(len(set(r['state'] for r in d['rows']))==1 for d in data)
rows=[r for d in data for r in d['rows']]
names=['stable','ok','risk','thumb_N','middle_N','ring_N','roll_deg','slip_mm']
def target(r):
 f=np.array(r['frames'])
 return [r['stable'],r['ok'],r['risk'],*(f[16:32,[0,2,3,6]].mean(0) if len(f)>=32 else [np.nan]*4),r['slip'] if len(f)==154 and f[:,8].sum()>=35 else np.nan]
y=np.array(list(map(target,rows))).reshape(-1,6,len(names))
T=lambda a:t.tensor(np.array(a),dtype=t.float32)
X=T([r['x'] for r in rows])
x=X[:,None].repeat(1,2,1)
future=T([r['future'] or [0]*26 for r in rows])
valid=T([r['future'] is not None for r in rows])
a=t.arange(6).repeat(144);h=t.zeros(len(X))
Y=T(y.reshape(-1,len(names)))
assert np.isfinite(y).sum((0,1)).min()>0
fold=np.arange(144)//18%4
class Net(Decision):
 def __init__(self):
    super().__init__();self.dyn[0]=nn.Linear(71,64);self.head[-1]=nn.Linear(32,len(names))
 def forward(self,x,a,h):
    z=self.encode(x);u=z[:,1]+self.dyn(t.cat([z.flatten(1),t.eye(6)[a],h[:,None]],1))
    return self.head(u),u
if __name__=="__main__":
    pred={'mean':np.zeros_like(y)}
    for k in range(4):pred['mean'][fold==k]=np.nanmean(y[fold!=k],axis=0)
    for s in [2701,2702,2703]:
     for kind in ['JEPA','MLP']:
        old=Decision();old.load_state_dict(t.load(f'../lift_gate/gate_{kind}_{s}.pt',weights_only=True))
        p=np.full_like(y,np.nan)
        with t.no_grad():
            for j,act in [(0,0),(4,1)]:p[:,j,:3]=old(x[::6],a[::6]+act,h[::6])[0].sigmoid().numpy()
        pred['old'+kind+str(s)]=p
        out=np.full_like(y,np.nan)
        for k in range(4):
            b0=t.where(t.tensor(fold!=k).repeat_interleave(6))[0]
            test=t.tensor(fold==k).repeat_interleave(6)
            t.manual_seed(s);net=Net()
            net.mu.copy_(X[b0].mean(0));net.sd.copy_(X[b0].std(0).clamp_min(.02))
            ema=copy.deepcopy(net).requires_grad_(False)
            opt=t.optim.AdamW(net.parameters(),lr=.002)
            mu=T(np.nanmean(Y[b0,3:].numpy(),0));sd=T(np.nanstd(Y[b0,3:].numpy(),0)).clamp_min(.05)
            z=(Y[:,3:]-mu)/sd
            for ep in range(36):
                for b in b0[t.randperm(len(b0))].split(96):
                    log,u=net(x[b],a[b],h[b])
                    loss=F.binary_cross_entropy_with_logits(log[:,:3],Y[b,:3])+ .25*((log[:,3:]-z[b].nan_to_num()).square()*z[b].isfinite()).mean()
                    if kind=='JEPA':loss=loss+.18*((u-ema.encode(future[b])).square().mean(1)*valid[b]).mean()
                    opt.zero_grad();loss.backward();opt.step()
                    with t.no_grad():
                        for p,q in zip(ema.enc.parameters(),net.enc.parameters()):p.lerp_(q,.03)
            with t.no_grad():
                log=net(x[test],a[test],h[test])[0]
                out[fold==k]=t.cat([log[:,:3].sigmoid(),mu+sd*log[:,3:]],1).numpy().reshape(-1,6,len(names))
            t.save((net.state_dict(),mu,sd),f'{kind}{s}_{k}.pt')
        pred[kind+str(s)]=out
        print(kind,s)
    with open('predictions.csv','w') as f:
     w=csv.writer(f);w.writerow(['case','obj','action','model',*names])
     for m,p in dict(actual=y,**pred).items():
        for i,d in enumerate(data):
            for j in range(6):
                if np.isfinite(p[i,j]).any():w.writerow([i,d['obj'],j,m,*p[i,j]])
    np.savez('results.npz',actual=y,names=names,**pred)
