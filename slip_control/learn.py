import torch as t,numpy as np,copy
from torch import nn
from pathlib import Path
t.set_num_threads(1)
class Net(nn.Module):
 def __init__(self):
    super().__init__()
    self.enc=nn.Sequential(nn.Linear(28,48),nn.SiLU(),nn.Linear(48,32),nn.LayerNorm(32))
    self.step=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,32))
    self.head=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,3))
    self.register_buffer('mu',t.zeros(28));self.register_buffer('sd',t.ones(28))
 def encode(self,x):return self.enc(((x-self.mu)/self.sd).clamp(-5,5))
 def forward(self,h):
    z=self.encode(h);future=z[:,-1]+self.step(z.flatten(1))
    return self.head(future),future
 @t.inference_mode()
 def predict(self,states):
    h=np.array(([states[0]]*2+states[-3:])[-3:],np.float32)
    return self(t.from_numpy(h)[None])[0][0].numpy().copy()
if __name__=='__main__':
 d=np.load('samples.npz');ids=d['ids'];x=t.tensor(d['x'],dtype=t.float32)
 idx=np.where((ids[:-2]==ids[2:])&(d['x'][:-2,14]>0))[0]
 start=np.searchsorted(ids,ids[idx]);hist=x[np.maximum(idx[:,None]+[-2,-1,0],start[:,None])]
 future=x[idx+2];y=(future[:,:3]-x[idx,:3]).clamp(-6,6)
 print(len(idx))
 for s in [2701,2702,2703]:
    for mode in ['MLP','JEPA']:
        t.manual_seed(s);m=Net();m.mu.copy_(x[idx].mean(0));m.sd.copy_(x[idx].std(0).clamp_min(.001))
        ema=copy.deepcopy(m).requires_grad_(False);opt=t.optim.AdamW(m.parameters(),lr=.002)
        for epoch in range(30):
            for b in t.randperm(len(idx)).split(256):
                v,z=m(hist[b])
                loss=nn.functional.smooth_l1_loss(v,y[b],beta=.25)
                if mode=='JEPA':loss=loss+.15*(z-ema.encode(future[b])).square().mean()
                opt.zero_grad();loss.backward();opt.step()
                if mode=='JEPA':
                    with t.no_grad():
                        for p,q in zip(ema.enc.parameters(),m.enc.parameters()):p.lerp_(q,.03)
            if epoch%5==4:
                msg=f'Lift + Carry | {mode} {s} | epoch {epoch+1}/30 | contact sampling replay'
                print(msg);Path('status').write_text(msg)
        t.save(m.state_dict(),f'{mode}_{s}.pt')
