import json,copy,torch as t,numpy as np
from torch import nn
from pathlib import Path
t.set_num_threads(1)
class Decision(nn.Module):
 def __init__(self):
    super().__init__()
    self.enc=nn.Sequential(nn.Linear(26,48),nn.SiLU(),nn.Linear(48,32),nn.LayerNorm(32))
    self.dyn=nn.Sequential(nn.Linear(70,64),nn.SiLU(),nn.Linear(64,32))
    self.head=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,3))
    self.register_buffer('mu',t.zeros(26));self.register_buffer('sd',t.ones(26))
 def encode(self,x):return self.enc(((x-self.mu)/self.sd).clamp(-4,4))
 def forward(self,x,act,step):
    z=self.encode(x)
    future=z[:,1]+self.dyn(t.cat([z.flatten(1),t.eye(5)[act],step[:,None]],1))
    return self.head(future),future
 @t.inference_mode()
 def choose(self,states,fingers=True):
    step=len(states)-1
    ids=t.arange(step,5 if fingers else 3)
    x=t.tensor([states[0],states[-1]],dtype=t.float32)[None].expand(len(ids),-1,-1)
    p=self(x,ids,t.full((len(ids),),float(step)))[0].sigmoid()
    score=.65*p[:,0]+.35*p[:,1]-.18*p[:,2]-.012*(ids.clip(max=2)-step)
    return int(ids[score.argmax()]),p.tolist()
def load_gates():
 out={}
 for seed in [2701,2702,2703]:
    for m in ['MLP','JEPA']:
        net=Decision();net.load_state_dict(t.load(f'gate_{m}_{seed}.pt',weights_only=True))
        out[f'multi_{m}_{seed}']=net.eval().choose
 return out
if __name__=='__main__':
 rows=list(map(json.loads,open('train.jsonl')))
 assert len(rows)==630
 data=[([r['steps'][0],r['steps'][h]],r['action'],h,[r['stable'],r['ok'],r['risk']],r['future'] or [0]*26,r['future']!=None) for r in rows for h in range(min(len(r['steps']),2)) if h<=r['action']]
 x,a,h,y,f,valid=[t.tensor(v,dtype=t.float32) for v in zip(*data)]
 print(len(x),valid.sum().item())
 for seed in [2701,2702,2703]:
    for kind in ['MLP','JEPA']:
        t.manual_seed(seed);net=Decision()
        net.mu.copy_(x[:,1].mean(0));net.sd.copy_(x[:,1].std(0).clamp_min(.02))
        ema=copy.deepcopy(net).requires_grad_(False)
        opt=t.optim.AdamW(net.parameters(),lr=.002)
        for ep in range(36):
            for b in t.randperm(len(y)).split(96):
                pred,z=net(x[b],a[b].long(),h[b])
                loss=nn.functional.binary_cross_entropy_with_logits(pred,y[b])
                if kind=='JEPA':loss=loss+.18*((ema.encode(f[b])-z).square().mean(1)*valid[b]).mean()
                opt.zero_grad();loss.backward();opt.step()
                if kind=='JEPA':
                    with t.no_grad():
                        for p,q in zip(ema.enc.parameters(),net.enc.parameters()):p.lerp_(q,.03)
        t.save(net.state_dict(),f'gate_{kind}_{seed}.pt')
        msg=f'Lift readiness {kind} {seed} | 36 epochs | collection replay'
        print(msg);Path('status').write_text(msg)
