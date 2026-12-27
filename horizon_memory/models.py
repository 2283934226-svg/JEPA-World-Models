from motion import *
import torch as t
from torch import nn
import copy
t.set_num_threads(1)
HORIZONS=(1,2,4,8)
MODES=[a+'_'+b for b in ('single','memory','multi','both') for a in ('mlp','jepa')]
def flags(name):
    method,variant=name.split('_')
    return method=='jepa',variant in ('memory','both'),variant in ('multi','both')
def history(seq):
    # newest previous state first. Padding indicator distinguishes valid zeros.
    out=np.zeros((9,28),np.float32)
    prev=seq[-10:-1][::-1]
    if len(prev):out[:len(prev),:27]=np.asarray(prev)[:,:27];out[:len(prev),27]=1
    return out.flatten()
class Net(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.jepa,self.memory,self.multi=flags(name)
        self.enc=nn.Sequential(nn.Linear(52,96),nn.SiLU(),nn.Linear(96,48),nn.LayerNorm(48))
        self.mem=nn.Sequential(nn.Linear(252,48),nn.SiLU(),nn.Linear(48,48,bias=False))
        self.trans=nn.Sequential(nn.Linear(48+40+4,96),nn.SiLU(),nn.Linear(96,48))
        self.head=nn.Sequential(nn.Linear(48,48),nn.SiLU(),nn.Linear(48,2))
        self.register_buffer('mu',t.zeros(52));self.register_buffer('sd',t.ones(52))
        self.register_buffer('mask',t.arange(8)[None,:]<t.tensor(HORIZONS)[:,None])
    def encode(self,x):return self.enc(((x-self.mu)/self.sd).clamp(-6,6))
    def forward(self,x,h,u):
        z=self.encode(x)
        if self.memory:z=z+self.mem(h.clamp(-6,6))
        k=4 if self.multi else 1
        act=(u[:,None]*self.mask[None,:k,:,None]).flatten(2)
        code=t.eye(4)[:k].expand(len(x),-1,-1)
        z=z[:,None].expand(-1,k,-1)
        latent=z+self.trans(t.cat([z,act,code],2))
        return self.head(latent),latent
def dataset():
    d=np.load('data.npz');ids=d['ids']
    xx=[];hh=[];uu=[];yy=[];ff=[];vv=[]
    for sl in np.split(np.arange(len(ids)),np.flatnonzero(np.diff(ids))+1):
        x=d['x'][sl];f=d['future'][sl];u=d['u'][sl]
        assert np.allclose(x[1:],f[:-1])
        for i in range(min(len(sl),10)):
            jj=np.array(HORIZONS)+i-1
            valid=jj<len(sl);future=f[jj.clip(max=len(sl)-1)]
            xx.append(x[i]);hh.append(history(x[:i+1]))
            uu.append(np.pad(u[i:i+8],((0,max(0,i+8-len(sl))),(0,0))))
            yy.append((future[:,:2]-x[i,:2])*10);ff.append(future);vv.append(valid)
    return [t.tensor(np.array(a),dtype=t.float32) for a in (xx,hh,uu,yy,ff,vv)]
def train(key):
    name,seed=key
    t.manual_seed(seed);net=Net(name)
    x,h,u,y,f,valid=DATA
    net.mu.copy_(x.mean(0));net.sd.copy_(x.std(0).clamp_min(.03))
    teacher=copy.deepcopy(net).requires_grad_(False)
    opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    k=4 if net.multi else 1
    for ep in range(35):
        losses=[]
        for b in t.randperm(len(x)).split(256):
            pred,z=net(x[b],h[b],u[b])
            target=y[b,:k]
            loss=nn.functional.smooth_l1_loss(pred,target,beta=.4,reduction='none').mean(2)
            loss=loss*(1+2*(target.norm(dim=2)>.5).float())
            if net.jepa:loss=loss+.5*(z-teacher.encode(f[b,:k])).square().mean(2)
            w=valid[b,:k]*t.tensor([1.,.6,.4,.25])[:k]
            loss=(loss*w).sum()/w.sum()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            if net.jepa:
                with t.no_grad():
                    for p,q in zip(teacher.enc.parameters(),net.enc.parameters()):p.lerp_(q,.02)
            losses.append(float(loss.detach()))
        if ep%5==4:status(f'{name} | seed {seed} | epoch {ep+1}/35 | loss {np.mean(losses):.4f}')
    t.save(net.state_dict(),f'{name}_{seed}.pt')
def load_models():
    nets={}
    for mode in MODES:
        for seed in SEEDS:
            m=Net(mode);m.load_state_dict(t.load(f'{mode}_{seed}.pt',weights_only=True));nets[mode,seed]=m.eval()
    return nets
class EarlyPolicy:
    def __init__(self,net):self.net=net;self.pred=[]
    @t.inference_mode()
    def __call__(self,seq,u):
        x=seq[-1];actions=t.zeros(len(u),8,5)
        actions[:,0]=t.tensor(u)
        pred=self.net(t.tensor(x,dtype=t.float32).expand(len(u),-1),t.tensor(history(seq)).expand(len(u),-1),actions)[0].numpy()
        value=np.linalg.norm(x[:2]*10+pred,axis=2)+.4*np.linalg.norm(pred,axis=2)
        cost=np.average(value,axis=1,weights=[1,.6,.4,.25][:pred.shape[1]])
        cost+=.035*(u*u).sum(1)+.018*((x[12:17]+u)**2).sum(1)
        i=int(cost.argmin());self.pred.append(pred[i].tolist())
        return i,pred[i,0]
if __name__=='__main__':
    DATA=dataset()
    print('valid',DATA[-1].sum(0),flush=True)
    with mp.get_context('fork').Pool(6) as p:
        p.map(train,[(m,s) for m in MODES for s in SEEDS],chunksize=1)
