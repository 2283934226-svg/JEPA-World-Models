from pathlib import Path
import torch as t, numpy as np,copy
from torch import nn
t.set_num_threads(1)
# Relative XYZ, normal forces, upward force, finger and wrist positions
dims=[0,1,2,*range(6,13),*range(17,24)]
class Net(nn.Module):
 def __init__(self):
    super().__init__()
    self.enc=nn.Sequential(nn.Linear(28,64),nn.SiLU(),nn.Linear(64,40),nn.LayerNorm(40))
    self.inv=nn.Sequential(nn.Linear(40+4+len(dims),96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,4),nn.Tanh())
    self.forward_z=nn.Sequential(nn.Linear(48,64),nn.SiLU(),nn.Linear(64,40))
    for name,size in [('mu',32),('sd',32),('scale',len(dims))]:self.register_buffer(name,t.ones(size))
 def forward(self,x,goal):
    v=((x-self.mu)/self.sd).clamp(-5,5)
    h=t.cat([self.enc(v[:,:28]),v[:,28:]],1)
    delta=((goal-x[:,dims])/self.scale).clamp(-6,6)
    return self.inv(t.cat([h,delta],1)),h
 @t.inference_mode()
 def predict(self,states):
    x=t.tensor(states[-1],dtype=t.float32)[None]
    return self(x,x[:,dims])[0][0].numpy()
def read(file):
 d=np.load(file);ids=d['ids'];ix=np.flatnonzero(ids[:-1]==ids[1:])
 x=t.tensor(d['x'],dtype=t.float32)
 return x[ix],x[ix+1],t.tensor(d['a'][ix],dtype=t.float32)
if __name__=='__main__':
 x,y,a=read('samples.npz')
 print('complete transitions',len(x))
 for seed in [2701,2702,2703]:
    for m in ['MLP','JEPA']:
        t.manual_seed(seed);net=Net()
        net.mu.copy_(x.mean(0));net.sd.copy_(x.std(0).clamp_min(.001))
        net.scale.copy_((y[:,dims]-x[:,dims]).abs().quantile(.75,dim=0).clamp_min(.0003))
        ema=copy.deepcopy(net.enc).requires_grad_(False)
        opt=t.optim.AdamW(net.parameters(),lr=.002)
        for epoch in range(40):
            for b in t.randperm(len(x)).split(192):
                pred,h=net(x[b],y[b][:,dims])
                loss=(pred-a[b]).square().mean()
                if m=='JEPA':
                    z=h[:,:40]+net.forward_z(t.cat([h,a[b]],1))
                    target=ema(((y[b,:28]-net.mu[:28])/net.sd[:28]).clamp(-5,5))
                    loss=loss+.25*(target-z).square().mean()
                opt.zero_grad();loss.backward();opt.step()
                if m=='JEPA':
                    with t.no_grad():
                        for p,q in zip(ema.parameters(),net.enc.parameters()):p.lerp_(q,.03)
            if epoch%10==9:
                s=f'IDM {m} | seed {seed} | epoch {epoch+1}/40 | exploration replay'
                print(s);Path('status').write_text(s)
        t.save(net.state_dict(),f'{m}_{seed}.pt')
