from motion import *
import torch as t
from torch import nn
import copy
t.set_num_threads(1)
class Dynamics(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(dim,96),nn.SiLU(),nn.Linear(96,48),nn.LayerNorm(48))
        self.transition=nn.Sequential(nn.Linear(50,96),nn.SiLU(),nn.Linear(96,48))
        self.readout=nn.Sequential(nn.Linear(48,48),nn.SiLU(),nn.Linear(48,2))
        self.register_buffer('mu',t.zeros(dim));self.register_buffer('sd',t.ones(dim))
    def encode(self,x):return self.encoder(((x-self.mu)/self.sd).clamp(-6,6))
    def forward(self,x,u):
        z=self.encode(x)
        z=z+self.transition(t.cat([z,u*2],1))
        return self.readout(z),z
def train():
    d=np.load('data.npz')
    x,u,f,y=[t.tensor(d[k]) for k in ('x','u','future','y')]
    for seed in SEEDS:
        for mode in ['mlp','jepa']:
            t.manual_seed(seed)
            net=Dynamics(x.shape[1]);net.mu.copy_(x.mean(0));net.sd.copy_(x.std(0).clamp_min(.03))
            teacher=copy.deepcopy(net).requires_grad_(False)
            opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
            for ep in range(35):
                losses=[]
                for b in t.randperm(len(x)).split(256):
                    pred,z=net(x[b],u[b])
                    loss=nn.functional.smooth_l1_loss(pred,y[b],beta=.4,reduction='none').mean(1)
                    weight=1+2*(y[b].norm(dim=1)>.5).float()
                    loss=(loss*weight).mean()
                    if mode=='jepa':
                        goal=teacher.encode(f[b])
                        loss=loss+.5*nn.functional.mse_loss(z,goal)
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
                    if mode=='jepa':
                        with t.no_grad():
                            for p,q in zip(teacher.encoder.parameters(),net.encoder.parameters()):p.lerp_(q,.02)
                    losses.append(loss.item())
                if ep%5==4:status(f'{mode.upper()} seed {seed} epoch {ep+1}/35 | loss {np.mean(losses):.4f}')
            t.save(net.state_dict(),f'{mode}_{seed}.pt')
def load_models():
    nets={}
    for seed in SEEDS:
        for mode in ['mlp','jepa']:
            w=t.load(f'../motion_jepa/{mode}_{seed}.pt',weights_only=True)
            m=Dynamics(len(w['mu']));m.load_state_dict(w);nets[mode,seed]=m.eval()
    return nets
class Policy:
    def __init__(self,net):
        self.net=net
    @t.inference_mode()
    def __call__(self,x,u,f,k):
        # A unilateral contact should wait for the other group.
        bias=np.clip((f[0]-f[1])/(f.sum()+.25),-1,1)
        target=np.array([-.30,.30])*bias
        if f.sum()>12:target-=.12
        cost=1.6*((u-target)**2).sum(1)+.00006*((x[9:11]*50+H*u)**2).sum(1)
        if self.net is None:return int(cost.argmin()),None
        pred=self.net(t.tensor(x,dtype=t.float32).expand(len(u),-1),t.tensor(u,dtype=t.float32))[0].numpy()
        drift=x[:2]*10
        # Limit model influence on small or implausibly large displacements.
        penalty=np.linalg.norm(drift+pred,axis=1)+.45*np.linalg.norm(pred,axis=1)
        cost+=np.clip(penalty-penalty[0],-.6,.6)
        idx=int(cost.argmin())
        return idx,pred[idx]
if __name__=='__main__':train()
